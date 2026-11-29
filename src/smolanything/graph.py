"""Graph view of an ONNX model with the editing helpers the transforms need."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference


SKELETON_MIN_ELEMENTS = 1024  # smaller initializers keep their values (shape computations may need them)
PROTO_LIMIT = 1_800_000_000  # protobuf messages cannot exceed 2 GB


def skeleton(model: onnx.ModelProto) -> onnx.ModelProto:
    """Copy of the model whose large initializers carry shape and type but no data. Shape inference only needs
    that, and it works for models above the 2 GB protobuf limit."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    for t in m.graph.initializer:
        if int(np.prod(t.dims)) > SKELETON_MIN_ELEMENTS:
            for f in ("raw_data", "float_data", "int32_data", "int64_data", "double_data", "uint64_data"):
                t.ClearField(f)
            del t.external_data[:]
            t.data_location = onnx.TensorProto.EXTERNAL
            e = t.external_data.add()
            e.key, e.value = "location", "__smol_skeleton__"
    return m


class Graph:
    def __init__(self, model: onnx.ModelProto):
        self.model = model
        self._shapes: dict[str, tuple[int, ...]] | None = None
        self._value_infos: dict[str, onnx.ValueInfoProto] | None = None
        self._const_cache: dict[str, np.ndarray] = {}
        self._runtime_shapes: dict[str, tuple[int, ...]] = {}
        self._runtime_filled = False
        self.reindex()

    # ------------------------------------------------------------------ index
    def reindex(self) -> None:
        g = self.model.graph
        self.producer: dict[str, onnx.NodeProto] = {}
        self.consumers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
        self.node_by_name: dict[str, onnx.NodeProto] = {}
        self.position: dict[str, int] = {}
        for i, n in enumerate(g.node):
            self.node_by_name[n.name] = n
            self.position[n.name] = i
            for o in n.output:
                if o:
                    self.producer[o] = n
            for t in n.input:
                if t:
                    self.consumers[t].append(n)
        self.inits: dict[str, onnx.TensorProto] = {t.name: t for t in g.initializer}
        self.graph_inputs = [i.name for i in g.input if i.name not in self.inits]
        self.graph_outputs = [o.name for o in g.output]
        self._const_cache = {k: v for k, v in self._const_cache.items() if k in self.inits}

    def invalidate(self) -> None:
        self._shapes = None
        self._value_infos = None
        self._runtime_shapes = {}
        self._runtime_filled = False
        self.reindex()

    def copy(self) -> Graph:
        m = onnx.ModelProto()
        m.CopyFrom(self.model)
        g = Graph(m)
        g._const_cache = dict(self._const_cache)
        g._runtime_shapes = dict(self._runtime_shapes)
        g._runtime_filled = self._runtime_filled
        return g

    # -------------------------------------------------------------- constants
    def is_const(self, name: str) -> bool:
        return name in self.inits

    def const(self, name: str) -> np.ndarray | None:
        if name not in self.inits:
            return None
        if name not in self._const_cache:
            self._const_cache[name] = numpy_helper.to_array(self.inits[name])
        return self._const_cache[name]

    def unique_name(self, base: str) -> str:
        taken = set(self.inits) | set(self.producer) | set(self.node_by_name) | set(self.graph_inputs)
        if base not in taken:
            return base
        i = 1
        while f"{base}_{i}" in taken:
            i += 1
        return f"{base}_{i}"

    def set_init(self, name: str, array: np.ndarray) -> None:
        """Replace (or add) an initializer. If it is shared with other nodes, callers must use add_init instead."""
        t = numpy_helper.from_array(np.ascontiguousarray(array), name)
        g = self.model.graph
        for i, old in enumerate(g.initializer):
            if old.name == name:
                g.initializer[i].CopyFrom(t)
                break
        else:
            g.initializer.append(t)
        self.inits[name] = next(x for x in g.initializer if x.name == name)
        self._const_cache[name] = np.asarray(array)

    def add_init(self, array: np.ndarray, base: str) -> str:
        name = self.unique_name(base)
        self.model.graph.initializer.append(numpy_helper.from_array(np.ascontiguousarray(array), name))
        self.inits[name] = self.model.graph.initializer[-1]
        self._const_cache[name] = np.asarray(array)
        return name

    def private_init(self, node: onnx.NodeProto, index: int, array: np.ndarray) -> None:
        """Give `node.input[index]` a new value without affecting other users of the same initializer."""
        name = node.input[index]
        if len(self.consumers.get(name, [])) <= 1:
            self.set_init(name, array)
        else:
            node.input[index] = self.add_init(array, name + "_smol")
            self.reindex()

    # ---------------------------------------------------------------- editing
    def remove_nodes(self, names: set[str]) -> None:
        keep = [n for n in self.model.graph.node if n.name not in names]
        del self.model.graph.node[:]
        self.model.graph.node.extend(keep)
        self.invalidate()

    def insert_nodes_before(self, anchor: str, nodes: list[onnx.NodeProto]) -> None:
        g = self.model.graph
        pos = self.position[anchor]
        all_nodes = list(g.node)
        all_nodes[pos:pos] = nodes
        del g.node[:]
        g.node.extend(all_nodes)
        self.invalidate()

    def replace_node(self, old: str, nodes: list[onnx.NodeProto]) -> None:
        g = self.model.graph
        pos = self.position[old]
        all_nodes = list(g.node)
        all_nodes[pos : pos + 1] = nodes
        del g.node[:]
        g.node.extend(all_nodes)
        self.invalidate()

    def eliminate_dead_nodes(self) -> None:
        g = self.model.graph
        needed = set(self.graph_outputs)
        live = []
        for n in reversed(list(g.node)):
            if any(o in needed for o in n.output if o):
                live.append(n)
                needed.update(t for t in n.input if t)
        live.reverse()
        del g.node[:]
        g.node.extend(live)
        used = {t for n in live for t in n.input} | set(self.graph_outputs)
        inits = [t for t in g.initializer if t.name in used]
        del g.initializer[:]
        g.initializer.extend(inits)
        names = {o for n in live for o in n.output} | set(self.graph_inputs) | {t.name for t in inits}
        vis = [v for v in g.value_info if v.name in names]
        del g.value_info[:]
        g.value_info.extend(vis)
        self.invalidate()

    # ----------------------------------------------------------------- shapes
    def infer(self) -> None:
        del self.model.graph.value_info[:]
        inferred = shape_inference.infer_shapes(skeleton(self.model), strict_mode=False, data_prop=True)
        self.model.graph.value_info.extend(inferred.graph.value_info)
        self._shapes = None
        self._value_infos = None
        self._runtime_shapes = {}
        self._runtime_filled = False

    def value_infos(self) -> dict[str, onnx.ValueInfoProto]:
        if self._value_infos is None:
            g = self.model.graph
            if not g.value_info:
                self.infer()
            self._value_infos = {v.name: v for v in list(g.value_info) + list(g.input) + list(g.output)}
        return self._value_infos

    def fill_runtime_shapes(self, sample: dict) -> None:
        """Complete missing shapes of linear-op tensors by running the model once (shape inference can stop
        early, e.g. after Resize ops with computed sizes)."""
        from . import runtime

        if getattr(self, "_runtime_filled", False):
            return
        needed = []
        for n in self.model.graph.node:
            if n.op_type in ("MatMul", "Gemm", "Conv", "ConvTranspose"):
                for t in (n.input[0], n.output[0]):
                    if t and t not in self.inits and self.shape(t) is None:
                        needed.append(t)
        if needed:
            needed = sorted(set(needed))
            sess = runtime.make_session(runtime.with_outputs(self.model, needed, self.value_infos()))
            vals = sess.run(needed, sample)
            self._runtime_shapes.update({t: tuple(v.shape) for t, v in zip(needed, vals)})
        self._runtime_filled = True

    def shape(self, name: str) -> tuple[int, ...] | None:
        if name in self._runtime_shapes:
            return self._runtime_shapes[name]
        if name in self.inits:
            return tuple(self.inits[name].dims)
        vi = self.value_infos().get(name)
        if vi is None or not vi.type.tensor_type.HasField("shape"):
            return None
        dims = vi.type.tensor_type.shape.dim
        if any(not d.HasField("dim_value") for d in dims):
            return None
        return tuple(d.dim_value for d in dims)

    def check(self) -> None:
        """ONNX checker. Models above the protobuf limit are validated by running them instead."""
        if self.model.ByteSize() < PROTO_LIMIT:
            onnx.checker.check_model(self.model, full_check=False)

    def save(self, path: Path) -> None:
        path = Path(path)
        for f in (path, path.parent / (path.name + ".data")):
            if f.exists():
                f.unlink()
        m = onnx.ModelProto()
        m.CopyFrom(self.model)  # onnx.save with external data rewrites the proto it is given
        onnx.save(m, str(path), save_as_external_data=True, location=path.name + ".data", size_threshold=1024)


def attr(node: onnx.NodeProto, name: str, default=None):
    for a in node.attribute:
        if a.name == name:
            return onnx.helper.get_attribute_value(a)
    return default


def set_attr(node: onnx.NodeProto, name: str, value) -> None:
    for i, a in enumerate(node.attribute):
        if a.name == name:
            del node.attribute[i]
            break
    node.attribute.append(onnx.helper.make_attribute(name, value))


def normalize(model: onnx.ModelProto) -> onnx.ModelProto:
    """Turn Constant nodes into initializers and give every node a unique, non-empty name."""
    g = model.graph
    keep = []
    for n in g.node:
        if n.op_type == "Constant" and len(n.attribute) == 1:
            a = n.attribute[0]
            arr = None
            if a.name == "value":
                arr = numpy_helper.to_array(a.t)
            elif a.name == "value_float":
                arr = np.array(a.f, dtype=np.float32)
            elif a.name == "value_floats":
                arr = np.array(list(a.floats), dtype=np.float32)
            elif a.name == "value_int":
                arr = np.array(a.i, dtype=np.int64)
            elif a.name == "value_ints":
                arr = np.array(list(a.ints), dtype=np.int64)
            if arr is not None:
                g.initializer.append(numpy_helper.from_array(arr, n.output[0]))
                continue
        keep.append(n)
    del g.node[:]
    g.node.extend(keep)
    seen: set[str] = set()
    for i, n in enumerate(g.node):
        if not n.name or n.name in seen:
            base = n.name or f"{n.op_type}"
            name = base
            k = i
            while name in seen:
                name = f"{base}__{k}"
                k += 1
            n.name = name
        seen.add(n.name)
    # Initializers must not also be listed as graph inputs for our purposes.
    init_names = {t.name for t in g.initializer}
    inputs = [i for i in g.input if i.name not in init_names]
    del g.input[:]
    g.input.extend(inputs)
    return model
