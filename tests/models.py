"""Small ONNX test models generated in code (random weights from a fixed seed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 17


class Builder:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.nodes: list[onnx.NodeProto] = []
        self.inits: list[onnx.TensorProto] = []
        self.k = 0

    def name(self, base: str) -> str:
        self.k += 1
        return f"{base}_{self.k}"

    def const(self, arr: np.ndarray, base: str = "c") -> str:
        n = self.name(base)
        self.inits.append(numpy_helper.from_array(np.asarray(arr, dtype=np.float32), n))
        return n

    def op(self, op_type: str, inputs: list[str], base: str | None = None, **attrs) -> str:
        out = self.name((base or op_type.lower()) + "_out")
        self.nodes.append(helper.make_node(op_type, inputs, [out], name=self.name("/" + (base or op_type)), **attrs))
        return out

    def linear(self, x: str, k: int, n: int, base: str, w: np.ndarray | None = None) -> str:
        w = self.rng.normal(0, 1 / np.sqrt(k), (k, n)) if w is None else w
        h = self.op("MatMul", [x, self.const(w, base + ".weight")], base + "/MatMul")
        return self.op("Add", [h, self.const(self.rng.normal(0, 0.1, n), base + ".bias")], base + "/Add")

    def conv(self, x: str, cin: int, cout: int, k: int, base: str) -> str:
        w = self.rng.normal(0, 1 / np.sqrt(cin * k * k), (cout, cin, k, k))
        b = self.rng.normal(0, 0.1, cout)
        return self.op("Conv", [x, self.const(w, base + ".weight"), self.const(b, base + ".bias")], base,
                       kernel_shape=[k, k], pads=[k // 2] * 4)

    def bn(self, x: str, c: int, base: str) -> str:
        r = self.rng
        return self.op("BatchNormalization", [x, self.const(r.uniform(0.5, 1.5, c)), self.const(r.normal(0, 0.1, c)),
                                              self.const(r.normal(0, 0.1, c)), self.const(r.uniform(0.5, 1.5, c))],
                       base, epsilon=1e-5)

    def gelu(self, h: str) -> str:
        d = self.op("Div", [h, self.const(np.array(np.sqrt(2.0)))])
        e = self.op("Erf", [d])
        a = self.op("Add", [e, self.const(np.array(1.0))])
        m = self.op("Mul", [h, a])
        return self.op("Mul", [m, self.const(np.array(0.5))])

    def layernorm(self, x: str, d: int) -> str:
        return self.op("LayerNormalization", [x, self.const(np.ones(d)), self.const(np.zeros(d))], axis=-1)

    def model(self, x_shape, y: str, x_name: str = "x", extra_outputs: tuple[str, ...] = ()) -> onnx.ModelProto:
        inp = helper.make_tensor_value_info(x_name, TensorProto.FLOAT, x_shape)
        g = helper.make_graph(self.nodes, "test", [inp], [], self.inits)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", OPSET)])
        m.ir_version = 9
        inferred = onnx.shape_inference.infer_shapes(m)
        for name in (y, *extra_outputs):
            m.graph.output.append(next(v for v in inferred.graph.value_info if v.name == name))
        onnx.checker.check_model(m)
        return m


def mlp(fc1_weight: np.ndarray | None = None, fc2_weight: np.ndarray | None = None) -> onnx.ModelProto:
    b = Builder(1)
    h = b.linear("x", 16, 32, "fc1", fc1_weight)
    h = b.op("Relu", [h])
    y = b.linear(h, 32, 16, "fc2", fc2_weight)
    return b.model(["batch", 8, 16], y)


def residual_mlp(blocks: int = 2, d: int = 16, hidden: int = 48) -> onnx.ModelProto:
    b = Builder(2)
    x = "x"
    for i in range(blocks):
        n = b.layernorm(x, d)
        h = b.linear(n, d, hidden, f"blocks.{i}/fc1")
        h = b.gelu(h)
        h = b.linear(h, hidden, d, f"blocks.{i}/fc2")
        h = b.op("Mul", [h, b.const(b.rng.uniform(0.1, 1.0, d), f"blocks.{i}.ls")], f"blocks.{i}/ls")
        x = b.op("Add", [x, h], f"blocks.{i}/Add")
    return b.model(["batch", 10, d], x)


def residual_cnn(blocks: int = 2, c: int = 4, hidden: int = 8) -> onnx.ModelProto:
    b = Builder(3)
    x = "x"
    for i in range(blocks):
        h = b.bn(b.conv(x, c, hidden, 3, f"blocks.{i}/conv1"), hidden, f"blocks.{i}/bn1")
        h = b.op("Relu", [h])
        h = b.bn(b.conv(h, hidden, c, 1, f"blocks.{i}/conv2"), c, f"blocks.{i}/bn2")
        x = b.op("Add", [x, h], f"blocks.{i}/Add")
    return b.model(["batch", c, 8, 8], x)


def silu_mlp() -> onnx.ModelProto:
    b = Builder(4)
    h = b.linear("x", 16, 32, "fc1")
    s = b.op("Sigmoid", [h])
    h = b.op("Mul", [h, s])
    y = b.linear(h, 32, 16, "fc2")
    return b.model(["batch", 5, 16], y)


def two_outputs() -> onnx.ModelProto:
    """An MLP output `main` plus a side head `side` that does not influence `main`."""
    b = Builder(6)
    h = b.op("Relu", [b.linear("x", 16, 32, "fc1")])
    main = b.linear(h, 32, 16, "fc2")
    side = b.linear(b.op("Relu", [b.linear("x", 16, 24, "side1")]), 24, 4, "side2")
    m = b.model(["batch", 6, 16], main, extra_outputs=(side,))
    return m


def no_regions() -> onnx.ModelProto:
    """Only ops the region patterns do not cover (a data-dependent MatMul, Softmax)."""
    b = Builder(5)
    t = b.op("Transpose", ["x"], perm=[0, 2, 1])
    s = b.op("MatMul", ["x", t])
    y = b.op("Softmax", [s], axis=-1)
    return b.model(["batch", 6, 4], y)


def save(model: onnx.ModelProto, directory: Path, n_samples: int, seed: int = 0) -> tuple[Path, Path]:
    """Save the model and random calibration data. Returns (model path, calibration dir)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "model.onnx"
    onnx.save(model, str(path))
    calib = directory / "calibration"
    calib.mkdir(exist_ok=True)
    inp = model.graph.input[0]
    shape = [d.dim_value if d.HasField("dim_value") else n_samples for d in inp.type.tensor_type.shape.dim]
    shape[0] = n_samples
    rng = np.random.default_rng(seed)
    np.save(calib / f"{inp.name}.npy", rng.normal(0, 1, shape).astype(np.float32))
    return path, calib
