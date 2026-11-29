"""Region detection from graph structure alone: linear ops, linear pairs, residual branches."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .graph import Graph, attr

ELEMENTWISE = {
    "Relu", "LeakyRelu", "PRelu", "Sigmoid", "HardSigmoid", "HardSwish", "Tanh", "Erf", "Gelu",
    "Elu", "Selu", "Softplus", "Clip", "Mul", "Add", "Sub", "Div", "Pow", "Identity", "Neg", "Abs",
    "Sqrt", "Exp", "Mish", "Celu",
}
FLOAT_TYPES = {1, 10, 11, 16}  # float, float16, double, bfloat16
MAX_BRANCH_NODES = 5000


# ------------------------------------------------------------------ linear ops
@dataclass
class LinearOp:
    kind: str  # "matmul" | "gemm" | "conv"
    node: str
    bias_node: str | None
    weight: str
    bias: str | None
    input: str
    output: str
    in_features: int
    out_features: int
    channel_axis: int
    kernel: tuple[int, ...] = ()
    group: int = 1

    @property
    def nodes(self) -> list[str]:
        return [self.node] + ([self.bias_node] if self.bias_node else [])

    def param_count(self, g: Graph) -> int:
        n = int(np.prod(g.inits[self.weight].dims))
        if self.bias:
            n += int(np.prod(g.inits[self.bias].dims))
        return n


def _is_float_const(g: Graph, name: str) -> bool:
    return name in g.inits and g.inits[name].data_type in FLOAT_TYPES


def _bias_add(g: Graph, out: str, n_out: int) -> tuple[str, str] | None:
    """If `out` feeds exactly one Add with a constant per-output-channel vector, return (add node, bias name)."""
    cons = g.consumers.get(out, [])
    if len(cons) != 1 or out in g.graph_outputs:
        return None
    add = cons[0]
    if add.op_type != "Add":
        return None
    other = add.input[1] if add.input[0] == out else add.input[0]
    if other == out or not _is_float_const(g, other):
        return None
    shape = tuple(g.inits[other].dims)
    if int(np.prod(shape)) != n_out or (shape and shape[-1] != n_out):
        return None
    return add.name, other


def linear_op(g: Graph, node) -> LinearOp | None:
    op = node.op_type
    if op == "MatMul":
        if len(node.input) != 2 or not _is_float_const(g, node.input[1]) or g.is_const(node.input[0]):
            return None
        dims = tuple(g.inits[node.input[1]].dims)
        if len(dims) != 2:
            return None
        k, n = dims
        out = node.output[0]
        b = _bias_add(g, out, n)
        return LinearOp("matmul", node.name, b[0] if b else None, node.input[1], b[1] if b else None,
                        node.input[0], g.node_by_name[b[0]].output[0] if b else out, k, n, -1)
    if op == "Gemm":
        if attr(node, "transA", 0) != 0 or not _is_float_const(g, node.input[1]) or g.is_const(node.input[0]):
            return None
        dims = tuple(g.inits[node.input[1]].dims)
        if len(dims) != 2:
            return None
        k, n = (dims[1], dims[0]) if attr(node, "transB", 0) else dims
        bias = node.input[2] if len(node.input) > 2 and node.input[2] else None
        if bias is not None and (not _is_float_const(g, bias) or int(np.prod(g.inits[bias].dims)) not in (1, n)):
            return None
        return LinearOp("gemm", node.name, None, node.input[1], bias, node.input[0], node.output[0], k, n, -1)
    if op == "Conv":
        if not _is_float_const(g, node.input[1]) or g.is_const(node.input[0]):
            return None
        dims = tuple(g.inits[node.input[1]].dims)
        if len(dims) != 4:
            return None
        if attr(node, "auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
            return None
        bias = node.input[2] if len(node.input) > 2 and node.input[2] else None
        if bias is not None and not _is_float_const(g, bias):
            return None
        group = attr(node, "group", 1)
        return LinearOp("conv", node.name, None, node.input[1], bias, node.input[0], node.output[0],
                        dims[1] * group, dims[0], 1, tuple(dims[2:]), group)
    return None


def all_linear_ops(g: Graph) -> dict[str, LinearOp]:
    ops = {}
    for n in g.model.graph.node:
        lo = linear_op(g, n)
        if lo is not None:
            ops[n.name] = lo
    return ops


# --------------------------------------------------------------------- regions
@dataclass
class Region:
    id: str
    level: str  # "linear" | "pair" | "branch"
    nodes: list[str]
    output: str
    main_node: str
    op_types: str
    params: int
    children: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)


def _const_ok_for_channels(g: Graph, name: str, hidden: int, channel_axis: int, rank: int | None) -> bool:
    shape = tuple(g.inits[name].dims)
    n = int(np.prod(shape)) if shape else 1
    if n == 1:
        return True
    if n != hidden:
        return False
    if channel_axis == -1:
        return shape[-1] == hidden
    # Conv layout N, C, H, W: the vector must sit on axis 1 counted from the right as rank-1.
    if rank is None:
        return False
    padded = (1,) * (rank - len(shape)) + shape
    return padded[1] == hidden


def _pair_from(g: Graph, a: LinearOp, ops_by_input: dict[str, LinearOp]) -> tuple[list[str], LinearOp, str] | None:
    if a.group != 1:
        return None
    h = a.output
    if h in g.graph_outputs:
        return None
    rank = len(g.shape(h)) if g.shape(h) else None
    S = {h}
    E: list[str] = []
    E_set: set[str] = set()
    changed = True
    while changed:
        changed = False
        for t in list(S):
            for c in g.consumers.get(t, []):
                if c.name in E_set or c.op_type not in ELEMENTWISE:
                    continue
                ok = True
                for i in c.input:
                    if not i:
                        continue
                    if i in S:
                        continue
                    if g.is_const(i) and _const_ok_for_channels(g, i, a.out_features, a.channel_axis, rank):
                        continue
                    ok = False
                    break
                if not ok or not any(i in S for i in c.input):
                    continue
                E.append(c.name)
                E_set.add(c.name)
                S.update(o for o in c.output if o)
                changed = True
    external = []
    for t in S:
        if t in g.graph_outputs:
            return None
        for c in g.consumers.get(t, []):
            if c.name not in E_set:
                external.append((t, c))
    if len(external) != 1:
        return None
    t_out, b_node = external[0]
    b = ops_by_input.get(b_node.name)
    if b is None or b.input != t_out or b.group != 1 or b.in_features != a.out_features:
        return None
    if (a.kind == "conv") != (b.kind == "conv"):
        return None
    return E, b, t_out


def _branch(g: Graph, add, skip: str, branch_out: str) -> set[str] | None:
    nodes: set[str] = set()
    stack = [branch_out]
    seen_t: set[str] = set()
    used_skip = False
    while stack:
        t = stack.pop()
        if t in seen_t:
            continue
        seen_t.add(t)
        if t == skip:
            used_skip = True
            continue
        if g.is_const(t) or not t:
            continue
        n = g.producer.get(t)
        if n is None:
            return None
        if n.name not in nodes:
            nodes.add(n.name)
            if len(nodes) > MAX_BRANCH_NODES:
                return None
            stack.extend(n.input)
    if not used_skip or not nodes:
        return None
    for name in nodes:
        n = g.node_by_name[name]
        for o in n.output:
            if not o:
                continue
            if o in g.graph_outputs:
                return None
            for c in g.consumers.get(o, []):
                if c.name not in nodes and c.name != add.name:
                    return None
    return nodes


def detect_regions(g: Graph) -> list[Region]:
    ops = all_linear_ops(g)
    ops_by_node = dict(ops)
    pos = g.position

    def out_pos(tensor: str) -> int:
        n = g.producer.get(tensor)
        return pos[n.name] if n else -1

    found: list[tuple[int, int, Region]] = []
    linear_nodes: dict[str, str] = {}  # op node -> output tensor key

    for lo in ops.values():
        r = Region("", "linear", lo.nodes, lo.output, lo.node,
                   "+".join(g.node_by_name[n].op_type for n in lo.nodes), lo.param_count(g),
                   info={"op": asdict(lo)})
        found.append((out_pos(lo.output), 0, r))
        linear_nodes[lo.node] = lo.output

    for a in ops.values():
        res = _pair_from(g, a, ops_by_node)
        if res is None:
            continue
        E, b, hidden_t = res
        nodes = a.nodes + E + b.nodes
        r = Region("", "pair", nodes, b.output, a.node,
                   " → ".join([g.node_by_name[a.node].op_type, "elementwise" if E else "", g.node_by_name[b.node].op_type]).replace(" →  →", " →"),
                   a.param_count(g) + b.param_count(g),
                   info={"a": a.node, "b": b.node, "elementwise": E, "hidden_tensor": hidden_t, "hidden": a.out_features})
        found.append((out_pos(b.output), 1, r))

    for n in g.model.graph.node:
        if n.op_type != "Add" or len(n.input) != 2:
            continue
        p, q = n.input
        if g.is_const(p) or g.is_const(q) or p == q:
            continue
        for skip, br in ((p, q), (q, p)):
            nodes = _branch(g, n, skip, br)
            if nodes is None:
                continue
            inner = [lo for lo in ops.values() if all(x in nodes for x in lo.nodes)]
            if not inner:
                continue
            params = sum(lo.param_count(g) for lo in inner)
            ordered = sorted(nodes, key=lambda x: pos[x])
            main = min(inner, key=lambda lo: pos[lo.node]).node
            r = Region("", "branch", ordered + [n.name], n.output[0], main,
                       f"{len(nodes)} nodes, {len(inner)} linear", params,
                       info={"add": n.name, "skip": skip, "branch_output": br, "linear": [lo.node for lo in inner]})
            found.append((pos[n.name], 2, r))
            break

    found.sort(key=lambda x: (x[0], x[1]))
    regions = [r for _, _, r in found]
    for i, r in enumerate(regions, 1):
        r.id = f"R{i:03d}"
    by_nodes = {r.id: set(r.nodes) for r in regions}
    for r in regions:
        if r.level == "linear":
            continue
        mine = by_nodes[r.id]
        r.children = [o.id for o in regions if o.id != r.id and o.level != "branch" and by_nodes[o.id] <= mine]
        if r.level == "branch":
            r.children += [o.id for o in regions if o.level == "branch" and o.id != r.id and by_nodes[o.id] < mine]
    return regions


def save_regions(regions: list[Region], path: Path) -> None:
    path.write_text(json.dumps([asdict(r) for r in regions], indent=1), encoding="utf-8", newline="\n")


def load_regions(path: Path) -> list[Region]:
    return [Region(**d) for d in json.loads(path.read_text(encoding="utf-8"))]


def linear_from_info(info: dict) -> LinearOp:
    d = dict(info["op"])
    d["kernel"] = tuple(d.get("kernel", ()))
    return LinearOp(**d)


def coverage_fraction(g: Graph, regions: list[Region]) -> float:
    total = sum(int(np.prod(t.dims)) for t in g.inits.values() if t.data_type in FLOAT_TYPES)
    in_regions = sum(r.params for r in regions if r.level == "linear")
    return in_regions / total if total else 0.0
