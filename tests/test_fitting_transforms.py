import json

import models
import numpy as np
import pytest

from llm_assisted_pruning import metrics, runtime
from llm_assisted_pruning import transforms as T
from llm_assisted_pruning.data import Calibration
from llm_assisted_pruning.fitting import coverage, principal_directions, relative_error, ridge
from llm_assisted_pruning.loader import prepare_base_model
from llm_assisted_pruning.regions import detect_regions


# ------------------------------------------------------------------ fitting
def test_ridge_recovers_linear_map():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 10))
    W = rng.normal(size=(10, 3))
    Y = X @ W + 0.5
    W_hat, b_hat = ridge(X, Y, lam=1e-8)
    assert np.allclose(W_hat, W, atol=1e-6) and np.allclose(b_hat, 0.5, atol=1e-6)


def test_coverage_detects_rank_deficiency():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 3)) @ rng.normal(size=(3, 12))
    assert coverage(X) == pytest.approx(3 / 12)
    assert coverage(rng.normal(size=(5000, 12))) > 0.9


def test_principal_directions_span_low_rank_data():
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 6)) + 3.0
    U, mu = principal_directions(Y, 2)
    Y_hat = (Y - mu) @ U @ U.T + mu
    assert relative_error(Y_hat, Y) < 1e-10


# --------------------------------------------------------------- transforms
def _setup(model, tmp_path, n=40):
    path, calib_dir = models.save(model, tmp_path, n)
    calib = Calibration(calib_dir, [model.graph.input[0].name])
    g, _ = prepare_base_model(path, calib, calib.splits().quick)
    regions = detect_regions(g)
    ctx = T.FitContext(calib, calib.splits().search, g)
    ref = metrics.compute_reference(g, calib, calib.splits().search, g.graph_outputs)
    return g, regions, ctx, calib, ref


def _error(g, calib, ref):
    errs = metrics.per_sample_errors(g, calib, calib.splits().search, g.graph_outputs, ref)
    return metrics.global_error(errs)


def _edit(g, region, spec, ctx):
    fitted = T.fit(g, region, T.Spec.parse(spec), ctx)
    g2 = g.copy()
    T.apply(g2, region, fitted)
    runtime.make_session(g2.model)  # must load
    return g2, fitted


def test_remove_branch_equals_skip(tmp_path):
    g, regions, ctx, calib, ref = _setup(models.residual_mlp(blocks=1), tmp_path)
    branch = next(r for r in regions if r.level == "branch")
    g2, _ = _edit(g, branch, "remove", ctx)
    x = calib.sample(0)
    y = runtime.make_session(g2.model).run(None, x)[0]
    assert np.allclose(y, x["x"])  # the block's output is its input
    assert metrics.count_params(g2) < metrics.count_params(g)


def test_width_with_dead_channels_is_exact(tmp_path):
    rng = np.random.default_rng(0)
    fc2 = rng.normal(0, 0.2, (32, 16))
    fc2[20:] = 0.0  # hidden channels 20..31 contribute nothing
    g, regions, ctx, calib, ref = _setup(models.mlp(fc2_weight=fc2), tmp_path)
    pair = next(r for r in regions if r.level == "pair")
    g2, fitted = _edit(g, pair, "width=20", ctx)
    assert sorted(fitted.arrays["keep"].tolist()) == list(range(20))
    assert _error(g2, calib, ref) < 2e-3
    assert metrics.count_params(g) - metrics.count_params(g2) == 12 * 16 + 12 * 16 + 12


def test_width_with_explicit_channels(tmp_path):
    g, regions, ctx, calib, ref = _setup(models.silu_mlp(), tmp_path)
    pair = next(r for r in regions if r.level == "pair")
    f = tmp_path / "keep.json"
    f.write_text(json.dumps(list(range(0, 32, 2))))
    g2, fitted = _edit(g, pair, f"width=@{f}", ctx)
    assert fitted.arrays["keep"].tolist() == list(range(0, 32, 2))


def test_low_rank_reproduces_low_rank_layer(tmp_path):
    rng = np.random.default_rng(0)
    fc1 = rng.normal(0, 0.3, (16, 3)) @ rng.normal(0, 0.3, (3, 32))  # rank 3
    g, regions, ctx, calib, ref = _setup(models.mlp(fc1_weight=fc1), tmp_path)
    lin = next(r for r in regions if r.level == "linear" and "fc1" in r.main_node)
    g2, fitted = _edit(g, lin, "rank=3", ctx)
    assert fitted.meta["local_error"] < 1e-3
    assert _error(g2, calib, ref) < 1e-3
    assert metrics.count_params(g2) < metrics.count_params(g)


def test_conv_width_and_rank(tmp_path):
    g, regions, ctx, calib, ref = _setup(models.residual_cnn(), tmp_path)
    pair = next(r for r in regions if r.level == "pair")
    g2, _ = _edit(g, pair, "width=6", ctx)
    assert metrics.count_params(g2) < metrics.count_params(g)
    conv3 = next(r for r in regions if r.level == "linear" and list(r.info["op"]["kernel"]) == [3, 3])
    g3, fitted = _edit(g, conv3, "rank=2", ctx)
    assert metrics.count_params(g3) < metrics.count_params(g)
    assert np.isfinite(_error(g3, calib, ref))


def test_wrong_level_and_bad_rank_rejected(tmp_path):
    g, regions, ctx, calib, ref = _setup(models.residual_mlp(blocks=1), tmp_path)
    lin = next(r for r in regions if r.level == "linear")
    with pytest.raises(T.TransformError):
        T.fit(g, lin, T.Spec.parse("remove"), ctx)
    with pytest.raises(T.TransformError):
        T.fit(g, lin, T.Spec.parse("rank=15"), ctx)  # would not save parameters


def test_select_channels_finds_informative_channels():
    from llm_assisted_pruning.fitting import select_channels

    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 12))
    X[:, 7] = X[:, 3] + 1e-3 * rng.normal(size=3000)  # channel 7 duplicates channel 3
    Y = X[:, [1, 3, 5]] @ rng.normal(size=(3, 4))
    keep = select_channels(X, Y, 3)
    assert set(keep) in ({1, 3, 5}, {1, 7, 5})
    # grouped columns (as for a k×k conv): 4 channels of 3 columns each, only channel 2 matters
    Xg = rng.normal(size=(2000, 12))
    Yg = Xg[:, 6:9] @ rng.normal(size=(3, 2))
    assert select_channels(Xg, Yg, 1, group=3).tolist() == [2]
