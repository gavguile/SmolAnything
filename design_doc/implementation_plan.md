# SmolAnything: Implementation Plan

> **Status:** implemented (v0.1.0). This is the plan as written before implementation; where the implementation deviated (e.g. calibrated limits of 1% / 3%, least-squares channel selection, streaming activation statistics, upstream-first refit in `smol finalize`), [design.md](design.md) is authoritative.

This plan implements v1 as described in [design.md](design.md). It follows the milestones in design §11 and makes every decision needed to write the code. Like the design, it gives exactly one decision per point.

## 0. Design clarifications

Implementation planning surfaced four points where the design was ambiguous or contradictory. They are decided here and applied to design.md as well.

1. **Report ownership.** `smol` writes sections 1, 2, 3 and 5 (between generated-content markers, §2.11). The LLM writes sections 4 and 6. Previously the design said tools own 2–3 only, but `smol finalize` writes section 5.
2. **What a finding's error means.** Edits are applied sequentially, so a finding is always measured **on top of the current model**: its *error increase* is the global error of (current model + this edit) minus the global error of the current model. A finding is `verified` when its error increase on the full search split is ≤ the per-finding limit. It is `applied` when it is in `edits.json`. Previously the design measured a finding "with only this finding applied", which contradicts sequential fitting.
3. **Sensitivity analysis scope.** `smol analyze` ablates every residual branch (on the quick subset). Per-hidden-channel ablation is too expensive (DA3 alone has 12 × 1536 hidden channels). Hidden channels are ranked by the importance score from design §5.3 instead.
4. **One edit per region.** An edit is rejected if it touches a node that an earlier edit already changed or removed. Removing a branch therefore makes all regions inside it unavailable. This keeps replay simple and the edit log unambiguous.

## 1. Architecture overview

```
bin/smol ──► __main__.py (CLI) ──► commands.py
                                     │
     ┌──────────────┬────────────────┼──────────────┬───────────────┐
     ▼              ▼                ▼              ▼               ▼
  study.py       loader.py       regions.py     analysis.py      report.py
  data.py        graph.py        activations.py metrics.py       edits.py
                 runtime.py      fitting.py
                                 transforms.py
```

**State of a study:**

| Location | Committed | Contents |
|---|---|---|
| `study.json` | yes | configuration (design §3) |
| `context.md` | yes | model description, written by the user |
| `report.md` | yes | the report |
| `edits.json` | yes | the edit log |
| `.smol/` | no (gitignored) | cache: simplified base model, current model, original outputs, region list, hashes |

`.smol/` can always be deleted. Every command rebuilds what it needs from `study.json`, the model, the calibration data and `edits.json`.

**The current model** is the simplified base model with all edits from `edits.json` applied. It is cached as `.smol/current.onnx` together with the hash of `edits.json` it was built from. When the hash differs, the current model is rebuilt by replay (§2.10).

## 2. Modules

All modules live in `src/smolanything/`.

### 2.1 `study.py`: study configuration and cache

- `Study` dataclass: `root`, `model_path`, `calibration_dir`, `outputs` (list or `None`), `evaluate_cmd` (str or `None`), `cache_dir` (= `root/.smol`).
- `Study.load(root)`: reads and validates `study.json`. Unknown keys are an error. Paths are resolved relative to `root`.
- `Study.init(root, model, calibration)`: writes `study.json`, a `context.md` template, an empty `edits.json` (`{"version": 1, "edits": []}`), and a `.gitignore` containing `.smol/`.
- `file_hash(path)`: SHA-256, cached in `.smol/hashes.json` by path, size and mtime. For a model with external data, the hash covers the `.onnx` file and its data file.

### 2.2 `data.py`: calibration data and splits

- `Calibration.load(dir, input_names)`: opens `<input_name>.npy` for every model input with `mmap_mode="r"`. All arrays must have the same length N along axis 0, otherwise error.
- `sample(i)`: dict `input_name → array[i:i+1]` (batch size 1, contiguous copy).
- Splits, computed once from a fixed seed (`numpy.random.default_rng(0)` permutation of `range(N)`):
  - `search`: the first `floor(0.8 · N)` indices of the permutation, `heldout`: the rest.
  - `quick`: the first `min(64, len(search))` indices of `search`.
- Sorted index lists are stored in `.smol/splits.json` and included in the report overview (counts only).

### 2.3 `runtime.py`: ONNX Runtime

- `make_session(model_path, extra_outputs=())`: calls `ort.preload_dlls()` where available, sets `log_severity_level = 3`, providers `["CUDAExecutionProvider", "CPUExecutionProvider"]`. Returns the session and the provider actually used.
- `run(session, calibration, indices, output_names)`: iterates over samples, yields output dicts. One sample at a time (batch size 1, as fixed by the loader).
- `with_outputs(model, tensor_names)`: returns a copy of the model with extra graph outputs, with their types and shapes taken from shape inference. Used for activation capture.

### 2.4 `graph.py`: graph view and editing helpers

- `Graph` wraps an `onnx.ModelProto` and keeps:
  - `producer[tensor] → node`, `consumers[tensor] → [node]`,
  - `initializers[name] → numpy array` (loaded lazily via `onnx.numpy_helper`),
  - `shapes[tensor] → tuple` from shape inference.
- Helpers: `is_constant(tensor)` (initializer or `Constant` output), `const_value(tensor)`, `replace_initializer(name, array)`, `add_initializer(array, prefix) → name`, `insert_nodes(...)`, `rewire(old_tensor, new_tensor)` (point all consumers to the new tensor), `eliminate_dead_nodes()`, `topological_order()`.
- `save(path)`: always saves with external data (`save_as_external_data=True`, one data file next to the model), so models above 2 GB work.

### 2.5 `loader.py`: load, fix shapes, simplify, fold

`prepare_base_model(study) → .smol/base.onnx`, in this order:

1. `onnx.load(model_path)` including external data. `onnx.checker.check_model` on the path (supports external data).
2. **Fix dynamic input dimensions.** For each graph input, take the shape of its calibration array without axis 0, prepend 1. Every dim of the input must be either symbolic or equal to that value, otherwise error with a clear message. Overwrite the input's `dim_value`s.
3. **Simplify** with `onnxsim.simplify(model, check_n=0)`. If simplification fails, fall back to `onnx.shape_inference` + ONNX Runtime's offline constant folding (`SessionOptions.optimized_model_filepath` with `ORT_ENABLE_BASIC`), and record the fallback in the report.
4. **Verify equality.** Run the original model (at its original, dynamic shape) and the simplified model on 4 samples from the `quick` split. For every output: max |Δ| / max(|y_orig|, 1e-6) ≤ 1e-4. Otherwise error.
5. **Fold constant scales and BatchNorm** into the neighbouring linear op (§2.6 defines linear ops):
   - `Mul(y, c)` where `y` is the output of a linear op (incl. bias `Add`) with no other consumers and `c` is a constant broadcastable along the output-channel axis → scale the weight's output channels and the bias.
   - `BatchNormalization` directly after a `Conv` with no other consumers → standard BN folding.
   - Re-run step 4's equality check after folding.
6. Shape inference, save as `.smol/base.onnx`.
7. Compute the **original outputs** for all `search` and `heldout` samples (the evaluated outputs only) with the base model and store them in `.smol/reference.npz`. All global errors compare against these.

### 2.6 `regions.py`: region detection

**Region dataclass:** `id` (`R001`, …), `level` (`linear`, `pair`, `branch`), `nodes` (node names), `inputs`, `output`, `main_node` (name shown in the report), `children` (IDs of contained regions), plus level-specific fields below.

**Linear op** (`level = "linear"`):
- `MatMul(x, W)` with constant 2-D `W` (weight as second input only), optionally followed by `Add(·, b)` with constant `b` of shape `[out]`, where the `MatMul` output has no other consumer.
- `Gemm(x, W, b?)` with constant `W`; `transB` handled by transposing on read; `transA = 1` is not a region. `alpha`/`beta` are folded into the weights when the region is first edited.
- `Conv(x, W, b?)` with constant `W`, any `group`. Grouped convs are linear regions but cannot be low-ranked or width-reduced in v1 (`group == 1` only); they still appear in the analysis.
- Fields: `weight` (initializer name), `bias` (name or `None`), `channel_axis` (−1 for MatMul/Gemm, 1 for Conv), `in_features`, `out_features`, `kernel` (Conv only).

**Linear pair** (`level = "pair"`):
- Linear op A, then a subgraph E of elementwise nodes, then linear op B, such that:
  - A's output is consumed only by nodes of E (or directly by B if E is empty),
  - every node in E is elementwise: `Relu, LeakyRelu, PRelu, Sigmoid, HardSigmoid, HardSwish, Tanh, Erf, Gelu, Elu, Selu, Softplus, Clip, Mul, Add, Sub, Div, Pow`,
  - every non-constant input of a node in E is A's output or the output of another node in E (this admits SiLU `x · sigmoid(x)` and the `Erf`-based GELU subgraph),
  - every constant input of a node in E is a scalar or a per-channel vector along the channel axis (per-channel vectors are sliced together with the channels),
  - E has exactly one output, consumed only by B,
  - A and B have `group == 1` (Conv).
- Fields: `a`, `b` (child linear region IDs), `hidden` (A's out_features).

**Residual branch** (`level = "branch"`):
- For every `Add(p, q)` with two non-constant inputs, try both orders (T = p, branch output = q, and the reverse):
  - Walk backwards from the branch output. Stop at T and at constants. Fail if the walk reaches a graph input or any other non-constant tensor.
  - Every node in the walked set must have all of its outputs consumed only by nodes in the set or by the `Add`.
  - The set must contain at least one linear region (otherwise it is not worth a region).
- Fields: `add_node`, `skip` (T), `branch_output`.
- Nested branches are allowed and get their own regions.

**IDs and order:** regions are sorted by the topological position of their output tensor, then by level (`linear`, `pair`, `branch`), and numbered `R001`, `R002`, …. They are computed once from `base.onnx` and stored in `.smol/regions.json`. IDs therefore stay stable as long as the base model does.

**Coverage:** the report lists the fraction of all parameters that lie in at least one linear region.

### 2.7 `activations.py`: capturing (X_in, Y_out)

`capture(study, region, model, split="search", max_rows=50_000) → (X, Y)`:

- The tensors to capture depend on the region and the replacement (§2.9). They are added as extra outputs (`runtime.with_outputs`), and the model is run on the split.
- **Rows:** for MatMul/Gemm, all leading axes are flattened (one row per token). For Conv, one row per spatial position; inputs are unfolded into patches (`k_h · k_w · C_in` columns, using the conv's padding, stride and dilation) with a numpy `sliding_window_view` implementation.
- **Subsampling:** before running, the number of rows per sample is known from the shapes. Pick `ceil(max_rows / n_samples)` row indices per sample with `default_rng(hash(region.id))` and keep only those rows, so memory stays at `max_rows × columns`.
- `X` always comes from the **current** model, `Y` (the fitting target) from the **base** model (design §5.3, sequential fitting). Both are captured at the same sample and row indices.
- Data type float32 for storage, float64 for the normal equations.

### 2.8 `fitting.py`: numerical core

- `ridge(X, Y) → (W, b)`: solves `[X 1]ᵀ[X 1] θ = [X 1]ᵀ Y` with λ = 1e-3 · mean(diag(XᵀX)) added to the diagonal (not to the bias term). float64, `numpy.linalg.solve`, falling back to `lstsq` if the matrix is singular.
- `relative_error(Y_hat, Y) = ‖Y_hat − Y‖_F / ‖Y‖_F`: the local error.
- `importance(region_pair, X_hidden) → array[hidden]`: ‖row c of B's weight‖₂ × RMS of hidden channel c (design §5.3).
- `principal_directions(Y, r) → U_r`: top-r right singular vectors of the centred Y (economy SVD of `Yᵀ Y` for speed).
- `coverage(X) → float`: number of singular values of the centred X needed for 99% of the energy, divided by X's column count.

### 2.9 `transforms.py`: the three replacements

Each transform takes the current `Graph`, a region and parameters. It captures what it needs, fits, edits the graph and returns `(new_graph, EditRecord)`. The record contains everything needed to replay deterministically (§2.10).

**Replacement syntax** (CLI and `edits.json`):

| Syntax | Region level | Meaning |
|---|---|---|
| `remove` | branch | remove the branch |
| `width=<k>` | pair | keep the k hidden channels with the highest importance |
| `width=@<file>` | pair | keep the channels listed in a JSON file (list of ints), chosen by the LLM |
| `rank=<r>` | linear | low-rank with rank r (`group == 1` Conv, MatMul, Gemm) |

**`remove_branch(region)`:** `rewire(add.output, skip)`, delete the `Add`, `eliminate_dead_nodes()`. No fitting, no capture.

**`reduce_width(region, keep)`:**
1. Capture X = hidden activation (E's output, i.e. B's input) on the current model, restricted to rows; Y = B's output (incl. bias) on the base model.
2. Choose `keep` (top-k by importance, or the given list). Sort it.
3. Slice A's weight and bias along its output channels, and every per-channel constant in E, to `keep`.
4. Fit B's new weight on `X[:, keep]` → Y with `ridge`. For a Conv B with kernel > 1, X is the unfolded hidden activation and the fitted weight is reshaped back to `[C_out, k, k_h, k_w]`.
5. Write the new initializers, update shapes, re-run shape inference.

**`low_rank(region, r)`:** with `r < min(in_features, out_features)`, and only if the parameters actually shrink (`r · (in + out) < in · out`, for Conv `r · (in · k_h · k_w + out) < in · out · k_h · k_w`), otherwise error:
1. Capture X = the op's input on the current model (unfolded for Conv), Y = the op's output on the base model.
2. `U_r = principal_directions(Y, r)`.
3. Fit the first op on X → `(Y − mean(Y)) U_r` with `ridge` (weights `W₁`, bias `b₁`).
4. Second op: weight `U_rᵀ`, bias `mean(Y)`.
5. MatMul/Gemm: replace by `MatMul(x, W₁) + b₁ → MatMul(·, U_rᵀ) + mean(Y)`. Conv: replace by `Conv(k×k, r outputs, original padding/stride/dilation) → Conv(1×1)`. New nodes are named `<original>/smol_lowrank_1` and `/smol_lowrank_2`.

**Validation after every transform:** `onnx.checker.check_model`, shape inference, and one test run on one sample. Any failure raises; the caller discards the new graph.

### 2.10 `edits.py`: edit log and replay

**`edits.json`:**

```json
{
  "version": 1,
  "base_model_sha256": "…",
  "calibration_sha256": "…",
  "edits": [
    {"id": "E001", "finding": "F003", "region": "R017", "replacement": "width=768",
     "channels": [0, 3, 4, …], "global_error_after": 0.0031}
  ]
}
```

- `channels` is always stored explicitly for `width=` edits, so replay does not depend on importance ties.
- `replay(study, edits) → Graph`: start from `base.onnx`, apply each edit in order with its stored parameters. Fitting is deterministic (fixed row sampling seeds, float64 solves), so replay gives the same weights up to floating-point noise across machines.
- `check_conflict(graph_state, region)`: enforces the one-edit-per-region rule (§0.4).
- If `base_model_sha256` or `calibration_sha256` no longer match, every command stops with a clear error. The model or data changed, and the edits are no longer valid.

### 2.11 `report.py`: report.md

- Sections are delimited by HTML comment markers that the LLM must not touch:
  `<!-- smol:begin 2 -->` … `<!-- smol:end 2 -->`. `smol` replaces only the content between its own markers (sections 1, 2, 3, 5). Everything else (sections 4, 6, free text) is preserved byte for byte.
- If `report.md` does not exist, `smol analyze` creates it from a template with all six section headings, the markers, and empty LLM sections with a short instruction comment each.
- **Section 1 (Overview):** model path, base model hash, calibration hash, sample counts (search / held-out / quick), execution provider, tool version and git commit (if the plugin root is a git checkout), parameter count and MACs of base and current model, current global error.
- **Section 2 (Network map):** one table row per region: ID, level, main node, op types, shape summary, parameters, status (`available`, `edited by E00x`, `unavailable: inside removed R00x`).
- **Section 3 (Per-region analysis):** one table per level. Linear: weight norm percentiles, effective rank at 99% energy, input coverage. Pair: hidden RMS percentiles, number of channels holding 50% / 90% / 99% of total importance, coverage. Branch: branch-to-skip norm ratio, ablation error increase (quick subset).
- **Section 5 (Combined result):** written by `smol finalize` (§3).
- Numbers are formatted with 4 significant digits; tables are capped at 200 rows per level (longest first: by parameters), with a note when truncated.

### 2.12 `metrics.py`

- `global_error(outputs, reference, names) → float`: per evaluated output, mean over samples of ‖y − y_ref‖ / ‖y_ref‖ (per-sample norms over all axes); return the max over outputs.
- `count_params(graph)`: total elements of all float initializers.
- `count_macs(graph)`: MatMul `∏(leading dims) · K · N`, Gemm `M · K · N`, Conv `N · C_out · H_out · W_out · (C_in / group) · k_h · k_w`, from inferred static shapes.

### 2.13 `analysis.py`

Runs on the base model, search split:

1. Weight statistics for every linear region (no data needed).
2. One activation pass per region level using `activations.capture` with `max_rows=10_000` (enough for statistics, faster): input coverage of linear regions, hidden-channel RMS and importance of pairs, branch-to-skip norm ratio of branches.
3. Ablation of every branch on the quick subset: global error increase of `remove`.

Results are returned as plain dataclasses and rendered by `report.py`.

### 2.14 `commands.py` and `__main__.py`

All commands print compact, plain-text results meant to be read by the LLM, and exit non-zero with a one-line error on failure.

| Command | Steps |
|---|---|
| `smol init <study> --model <path> --calibration <dir>` | `Study.init` |
| `smol analyze <study>` | prepare base model (§2.5), detect regions (§2.6), analysis (§2.13), write report sections 1–3 |
| `smol fit <study> <region> <replacement> [--full]` | build current model, apply the transform to a copy, print local error, error increase (quick subset, or full search split with `--full`), parameter and MAC savings, coverage. Changes nothing |
| `smol apply <study> <region> <replacement> --finding <F-id>` | like `fit --full`; if the error increase ≤ per-finding limit, append to `edits.json`, save `.smol/current.onnx`, update report sections 1–2; otherwise print the result and exit 1 |
| `smol evaluate <study> [--quick]` | global error of the current model |
| `smol finalize <study>` | final check (§3), write `optimized.onnx` into the study directory (gitignored via `*.onnx` in the study `.gitignore`), write report sections 1, 2, 5 |
| `smol undo <study> <E-id>` | remove an edit and every later edit from `edits.json` (later edits depend on it), rebuild the current model. Printed so the LLM can re-apply the later ones if wanted |

`smol undo` is added to the design's command list: the `optimize` skill needs a way to drop findings, and `smol finalize` uses the same mechanism.

## 3. Final check (`smol finalize`)

1. Rebuild the current model by replay.
2. Global error on the **held-out** split. If it is above the combined limit: drop the applied finding with the lowest potential (design §5.7) and replay without it. Repeat until the limit holds. Every dropped finding is printed; the LLM sets its status back to `verified` in section 4.
3. Run the evaluation command (if configured) twice: `{model}` = the original model from `study.json`, then the optimized model. Capture stdout (timeout 1 hour).
4. Write section 5: list of applied edits, parameter and MAC savings, global error on search and held-out, the two evaluation outputs verbatim in code blocks.

## 4. Skills

Both skills live in `skills/<name>/SKILL.md` with `name` and `description` frontmatter.

**`setup-study`:**
1. Ask the user for the model path, the calibration directory and the outputs that matter. Check that the calibration directory has one `.npy` per model input.
2. `smol init`.
3. Write `context.md` together with the user: task, inputs, outputs and what accuracy means for them, known architecture facts.
4. Optionally configure `evaluate`.
5. Commit the study files.

**`optimize`:**
- Start: read `context.md` and `report.md`. If the report doesn't exist or the model changed, run `smol analyze`. Record the session start and the LLM model in section 6.
- Loop:
  1. Pick a candidate from the signals, with a stated reason. Add it to section 4 as `proposed` with a new `F`-ID.
  2. `smol fit … ` (quick); if promising, `smol fit … --full`. Update the finding: local error, error increase, savings, confidence, status `verified` or `rejected`.
  3. For verified findings: `smol apply … --finding F…`. Status `applied`.
  4. Add a one-line entry to section 6 for every experiment.
  5. Commit the study (`report.md`, `edits.json`) with a message summarizing the iteration.
- Stop when no remaining candidate looks promising, then `smol finalize`, update statuses of dropped findings, commit.
- Rules stated in the skill: never edit inside `smol:` markers; never delete findings; every decision gets a reason; prefer candidates with large savings and strong combined signals; do not apply findings with `low` confidence without saying why.

## 5. Tests

All tests run on CPU (CI has no GPU) and finish in under a minute. Test models are generated in code with `onnx.helper` and random weights from a fixed seed.

| Test model | Structure |
|---|---|
| `mlp` | MatMul+Add → Relu → MatMul+Add |
| `residual_mlp` | x + MLP(LayerNorm(x)) with a GELU (Erf form) and a LayerScale `Mul`, two blocks, dynamic batch dim |
| `residual_cnn` | Conv+BN → Relu → Conv+BN, plus skip, two blocks; one 3×3 and one 1×1 conv |
| `silu_mlp` | MatMul → x·sigmoid(x) → MatMul |
| `unsupported` | a graph with `Loop`, to check it loads and yields zero regions without error |

| Test file | Checks |
|---|---|
| `test_loader.py` | shape fixing from calibration arrays; LayerScale and BN folding keep outputs equal; mismatched calibration shapes raise |
| `test_regions.py` | exact region counts and levels for every test model; nested branches; SiLU and GELU pairs detected; IDs stable across runs |
| `test_fitting.py` | ridge recovers a known linear map; coverage of rank-deficient data; principal directions |
| `test_transforms.py` | `remove` equals manually rewired graph; `width=<all>` reproduces outputs (≤ 1e-4); `rank=<full>` reproduces outputs; reduced width/rank lowers parameters and keeps the checker happy; Conv k×k width and rank paths |
| `test_edits.py` | replay reproduces the current model; conflict rule; undo; hash mismatch error |
| `test_report.py` | markers updated, LLM sections preserved byte for byte |
| `test_cli.py` | `init → analyze → fit → apply → evaluate → finalize → undo` end to end on `residual_mlp` |
| `test_release.py` | exists: versions match, marketplace entry |

## 6. Milestones and tasks

Each milestone ends with all tests green, CI green, a commit and a push.

### M1: loader and regions

1. `study.py`, `data.py`, `runtime.py`, `graph.py`.
2. `loader.py` steps 1–6 (reference outputs come in M3).
3. `regions.py`.
4. Test models generator (`tests/models.py`), `test_loader.py`, `test_regions.py`.
5. Temporary command `smol regions <study>` that prints the region list (removed again in M2, when `smol analyze` covers it).
6. **DA3 check:** create `examples/depth_anything_v3/study/` with `smol init`. The loader simplifies the model and the outputs match; regions include 12 MLP pairs (fc1 → GELU → fc2) and 24 residual branches in the backbone. If not, adjust the patterns (generically) before moving on.

### M2: analysis and report

1. `metrics.py` (params, MACs), `fitting.coverage`, `activations.py` (without unfolding first, then Conv unfolding).
2. `analysis.py`, `report.py`.
3. `smol init`, `smol analyze`; remove `smol regions`.
4. `test_report.py`, Conv-related cases in `test_regions.py`.
5. **DA3 check:** `smol analyze` on the DA3 study finishes in under 10 minutes on the GPU, and `report.md` sections 1–3 are readable and plausible (e.g. branch ablation errors vary across blocks).

### M3: fitting, transforms, verification

1. `fitting.py` (ridge, importance, principal directions), reference outputs in `loader.py` step 7.
2. `transforms.py`, `edits.py`, `metrics.global_error`.
3. `smol fit`, `smol apply`, `smol evaluate`, `smol undo`, `smol finalize`.
4. `test_fitting.py`, `test_transforms.py`, `test_edits.py`, `test_cli.py`.
5. **Calibrate the acceptance limits** on DA3: apply a sweep of single edits (every branch removed, width 50% / 75% for every pair, rank 50% for qkv and fc layers), record global error and ground-truth AbsRel change from `evaluate.py` for each. Per-finding limit = the largest global error whose AbsRel change is ≤ 0.001 (≈ 1% of the baseline 0.107); combined limit = the same for ≤ 0.005. Write both numbers and the sweep summary into design §6.
6. Commit `study.json` for DA3 with `evaluate` configured.

### M4: skills and first LLM session

1. `skills/setup-study/SKILL.md`, `skills/optimize/SKILL.md`.
2. `examples/depth_anything_v3/study/context.md`.
3. Load the plugin locally (`claude --plugin-dir .`) and run `optimize` on the DA3 study until it stops by itself.
4. Review the report together: are findings plausible, is the reasoning useful, is the report readable? Fix what isn't.
5. Update README (usage), bump nothing (already 0.1.0), `claude plugin tag --push` → release `smolanything--v0.1.0`.

## 7. Definition of done for v1

- All tests and CI green; `claude plugin validate --strict` passes.
- The plugin installs from the marketplace on a clean machine with only Claude Code and uv, and `smol --version` works.
- The DA3 study contains a complete `report.md` with findings, a combined result within the calibrated limit on the held-out split, and ground-truth AbsRel of original vs optimized model from `evaluate.py`.
- No model-specific code outside `examples/`.
