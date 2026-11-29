from collections import Counter

import models
import numpy as np
import onnx
import pytest

from llm_assisted_pruning import runtime
from llm_assisted_pruning.data import Calibration
from llm_assisted_pruning.loader import LoaderError, prepare_base_model
from llm_assisted_pruning.regions import detect_regions


def _prepare(model, tmp_path, n=12):
    path, calib_dir = models.save(model, tmp_path, n)
    calib = Calibration(calib_dir, [model.graph.input[0].name])
    g, notes = prepare_base_model(path, calib, calib.splits().quick)
    return g, notes, calib, path


def test_shapes_fixed_to_batch_one(tmp_path):
    g, _, _, _ = _prepare(models.residual_mlp(), tmp_path)
    dims = [d.dim_value for d in g.model.graph.input[0].type.tensor_type.shape.dim]
    assert dims == [1, 10, 16]


def test_layerscale_and_batchnorm_folded_outputs_unchanged(tmp_path):
    g, notes, calib, path = _prepare(models.residual_mlp(), tmp_path / "mlp")
    assert notes["folded_ops"] == 2
    assert not any(n.op_type == "Mul" and "ls" in n.name for n in g.model.graph.node)
    g2, notes2, calib2, path2 = _prepare(models.residual_cnn(), tmp_path / "cnn")
    assert notes2["folded_ops"] == 4
    assert not any(n.op_type == "BatchNormalization" for n in g2.model.graph.node)
    ref = runtime.make_session(path2)
    new = runtime.make_session(g2.model)
    x = calib2.sample(0)
    assert np.allclose(ref.run(None, x)[0], new.run(None, x)[0], rtol=1e-4, atol=1e-5)


def test_mismatched_calibration_shape_raises(tmp_path):
    model = models.residual_mlp()
    path, calib_dir = models.save(model, tmp_path, 4)
    np.save(calib_dir / "x.npy", np.zeros((4, 7, 16), np.float32))  # model expects 10 tokens
    calib = Calibration(calib_dir, ["x"])
    with pytest.raises(LoaderError):
        prepare_base_model(path, calib, calib.splits().quick)


@pytest.mark.parametrize("builder, expected", [
    (models.mlp, {"linear": 2, "pair": 1}),
    (models.residual_mlp, {"linear": 4, "pair": 2, "branch": 2}),
    (models.residual_cnn, {"linear": 4, "pair": 2, "branch": 2}),
    (models.silu_mlp, {"linear": 2, "pair": 1}),
    (models.no_regions, {}),
])
def test_region_counts(tmp_path, builder, expected):
    g, _, _, _ = _prepare(builder(), tmp_path)
    regions = detect_regions(g)
    assert dict(Counter(r.level for r in regions)) == expected


def test_region_ids_stable_and_nested(tmp_path):
    g, _, _, _ = _prepare(models.residual_mlp(), tmp_path)
    a = detect_regions(g)
    b = detect_regions(g)
    assert [(r.id, r.level, r.main_node) for r in a] == [(r.id, r.level, r.main_node) for r in b]
    branches = [r for r in a if r.level == "branch"]
    pairs = {r.id for r in a if r.level == "pair"}
    for br in branches:
        assert pairs & set(br.children), "each MLP branch contains its pair"
