# SmolAnything: Design Document

Status: **Draft (v1 scope)**. This document describes one minimal version. Each point has exactly one decision. Anything beyond it is listed in §12 *Later*.

## 1. Goal

**Find the parts of a trained ONNX model that can be well approximated or simplified, or that barely matter at all, and optimize them.**

The tool works on **any valid ONNX model**. It contains no code for any specific architecture. Model-specific material (download scripts, datasets, task metrics) lives only in `examples/` (§7).

This is a discovery tool. There is no fixed target such as a latency budget or a target size. The tool looks for *potential*:

- chunks that can be **approximated** well by something cheaper,
- chunks that can be **simplified** (smaller hidden width, lower rank),
- chunks that are **not important** to the network and can be removed.

For each chunk found, it shows the evidence and an optimized replacement. The result should be useful to the model's developer, both as an optimized model and as insight into where the network has redundancy.

### Core idea: local approximation of very small regions

The network is cut into **very small regions**, found from the graph structure alone (§5.3). For each region we record its input and output activations on the calibration data. Then we try to find a **cheaper replacement that reproduces the same input→output mapping closely enough**. Its weights are **fitted directly to the recorded activations**, not learned by training the whole network.

Why very small regions: **a small calibration set is enough, with little risk of overfitting.**

- **Few parameters per fit.** A small replacement has only a few parameters, so few samples constrain it well.
- **Many data points per sample.** Every token (in a transformer) or every spatial position (in a CNN) of every sample is one input→output pair.
- **Simple fits.** All fits are closed-form linear least squares with ridge regularization, which has very little capacity to overfit.

Risks of this approach and how v1 handles them:

- **The data may not cover all of a region's inputs.** → Ridge regularization, and the report shows how many directions of each region's inputs the calibration data covers.
- **Local errors add up.** → Sequential fitting (§5.3) and a global check after every edit (§5.6).
- **Some savings only exist across several regions.** → Regions are nested (§5.3), so the LLM can choose a larger one.

### Role of the LLM

Classical algorithms find *signals*: low activations, small weight norms, low-rank spectra, high tolerance to removal. Scripts that act on these signals automatically leave potential unused, because they don't understand the **context**. The LLM **makes the optimization decisions**: it interprets the signals in the context of the whole network and decides what to try.

This split is also what keeps the code generic: **the code knows only graph structure, the LLM brings the architectural understanding.** The LLM gets that understanding from the graph itself (op types, shapes, node names, which are often meaningful, e.g. `/backbone/blocks.3/mlp/fc1`) and from a short description of the model written by the user (`context.md`, §3). Examples of decisions:

- **What a signal means depends on where it is.** A small branch output in an early block may mean the block barely changes the network and can be removed. The same signal right before an output head may carry fine detail that matters.
- **Combining weak signals.** No single statistic decides, but several weak ones together can make a strong case.
- **Opportunities across regions.** E.g. several consecutive branches with tiny contributions, where removing one changes how much the others matter.
- **Forming hypotheses and testing them.** "The MLPs in the middle blocks look overprovisioned. Test whether their width can be halved."
- **Judging risk.** Whether the calibration data likely covers a region's behaviour, which sets the finding's confidence.

### Non-goals

- Retraining or fine-tuning the whole network.
- Unstructured sparsity. All pruning is **structured**: whole hidden channels, ranks or branches.
- Quantization.

## 2. Deliverables

The repository delivers one thing: a **Claude Code plugin** named `smolanything`. The repository root is the plugin, and the repository is also its own marketplace, so a release is installed with:

```
/plugin install smolanything --marketplace gavguile/SmolAnything
```

The plugin contains:

| Part | Location | What it is |
|---|---|---|
| Skills | `skills/` | The LLM harness (§5.5): instructions that drive the analyze → hypothesize → experiment → verify → record loop |
| Command-line tool `smol` | `bin/smol` | A thin wrapper that runs the Python package through uv. Claude Code puts `bin/` on the Bash tool's PATH while the plugin is enabled, so skills call `smol <command>` |
| Python package | `src/smolanything/` | The core tool (§5): loader, regions, analysis, fitting, transforms, verification, report |
| Manifests | `.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json` | Plugin metadata and version; the marketplace entry with source `./` |

What a user gets from running it on their model is a **study** (§3): the report `report.md`, the edit log `edits.json`, and the optimized ONNX model rebuilt from it.

Also in the repository but not used by the plugin at runtime: the DA3 example (§7), tests, and this design document.

**Requirements on the user's machine:** Claude Code and uv. On first use, `bin/smol` lets uv create the environment in `<plugin root>/.venv` from the committed `uv.lock`. Each plugin version gets its own directory, so the environment is rebuilt after an update and cleaned up with the old version.

**Known limitation:** because the plugin contains a `bin/` directory, claude.ai and Cowork don't install it. v1 runs in Claude Code only.

**Releases.**
- The version is set in `.claude-plugin/plugin.json` and `pyproject.toml`. A test checks that both match. The marketplace entry has no version of its own.
- A release is: bump the version in both files, commit, then `claude plugin tag --push`, which creates and pushes the git tag `smolanything--v<version>`.
- CI (GitHub Actions) runs on every push: the tests, `bin/smol --version`, and `claude plugin validate --strict` on both the plugin and the marketplace.

## 3. Inputs and Outputs

Everything for one model lives in a **study directory**, whose path the user chooses.

| Item | Format |
|---|---|
| `study.json` | Configuration of the study, see below |
| Model | Any valid `.onnx` file, with or without an external data file |
| Calibration data | A directory with one `<input_name>.npy` per model input, already preprocessed exactly as the model expects. If the file has the model input's rank, axis 0 is the model's batch axis (samples are fed with batch size 1); if it has one more dimension, the model input has no batch axis and axis 0 only stacks samples |
| `context.md` | A short description of the model written by the user: what it does, what its inputs and outputs mean. Read by the LLM |
| `report.md` | The report: one Markdown file (§5.7) |
| `edits.json` | Every edit applied, in order. Replaying it rebuilds the optimized model |
| Optimized model | `.onnx`: all applied findings. Rebuilt from the edit log and not stored in git |

**`study.json`** (paths are relative to the study directory):

```json
{
  "model": "../models/onnx/model.onnx",
  "calibration": "../data/calibration",
  "outputs": ["predicted_depth"],
  "evaluate": "uv run --group examples ../evaluate.py --model {model}",
  "prune_unevaluated_outputs": true
}
```

- `model`, `calibration`: required.
- `outputs`: the outputs used for the global error. Optional; default is all float outputs.
- `limits`: optional, `{"finding": 0.01, "combined": 0.03}` by default (§6). The defaults were calibrated on the DA3 example; a study with its own task metric can calibrate and set its own.
- `prune_unevaluated_outputs`: optional, default false. When true, `smol finalize` exports the optimized model with only the evaluated outputs, so graph parts that serve only the other outputs are dropped. This changes the model's interface, so it is opt-in. Independently of this setting, regions that cannot influence any evaluated output are marked `not evaluated` and cannot be edited (a change there could not be verified), and the report states how many parameters serve only the non-evaluated outputs.
- `evaluate`: optional evaluation command (§5.6). `{model}` is replaced by the path of the model to evaluate. The command runs in the study directory, and its standard output is copied unchanged into the report.

## 4. Pipeline

```
load ONNX ──► find regions ──► analyze ──► write report.md
                                               │
          ┌────────────────────────────────────┘
          ▼
   LLM reads report + context.md, picks region + replacement
          │
          ▼
   fit replacement ──► apply ──► validate ──► evaluate on search split
          │
          ▼
   accept or roll back ──► update report.md + edits.json ──► git commit
          │
          └──► repeat until the LLM finds no more promising candidates
                         │
                         ▼
   final check of the combined result: held-out split + optional evaluation command
```

## 5. Components

### 5.1 Model Loader

- Load with `onnx`, including any external data file. Models above the 2 GB protobuf limit work: shape inference runs on a "skeleton" copy whose large initializers carry shape and type but no data, sessions are created from a scratch file in `.smol/`, and the ONNX checker (which needs the data) is replaced by a test run.
- New weights are always written in the precision of the weights they replace (float32, float16, …).
- Fix every dynamic input dimension to the calibration data's shape, with batch size 1.
- Constant-fold with `onnxsim` (folding only, no op fusion, so node names and structure survive). This removes shape-computation ops (Shape, Gather, Reshape …) that dynamic exports contain, so the graph structure becomes clear.
- Folded constants larger than 100k elements that the original model computes at runtime (e.g. expanded positional encodings) are restored to their original computation, so the optimized model file does not grow.
- `Constant` nodes become initializers, and every node gets a unique name.
- Check that the simplified model gives the same outputs as the original on a few calibration samples (max relative difference ≤ 1e-4).
- Run shape inference.
- Build an internal graph view: nodes, initializers, producer/consumer maps.
- Fold constant per-channel scales (`Mul` by a constant vector, e.g. LayerScale) and `BatchNormalization` into the neighbouring linear op.
- To capture activations, add intermediate tensors as graph outputs and run the model in ONNX Runtime.

### 5.2 Analysis Tools

Per region, on the search split of the calibration data:

- **Weights:** effective rank (99% energy) of each linear op's weight matrix, output-channel norms.
- **Activations** (quick subset, up to 256 rows per sample, streamed so nothing large is kept): effective rank of each linear op's output (low → `rank` candidate); input coverage (effective rank of the input channels divided by their number); RMS and importance per hidden channel of each pair, with the number of channels holding 50/90/99% of the importance; norm of each residual branch's output relative to its skip input.
- **Sensitivity:** ablation of every residual branch: remove it and measure the global error increase on the quick subset (§5.6). Hidden channels are ranked by the importance score from §5.3 instead of being ablated one by one.

Activation passes are grouped so that the Gram matrices of one pass stay below 2 GB, and each Gram matrix is reduced to its eigenvalues as soon as its pass ends. Results are written into `report.md` as compact tables. No raw tensors.

### 5.3 Regions and Local Approximation

**Regions** are found from the graph structure alone, at three nested levels:

| Level | Pattern | Typical examples |
|---|---|---|
| **Linear op** | `MatMul` or `Gemm` with a constant weight (plus a following `Add` with a constant bias), or `Conv` with constant weights | a projection, a conv layer |
| **Linear pair** | linear op A → only elementwise ops (activations, scalar-constant arithmetic) → linear op B, where the tensor between them has no other consumers | a transformer MLP (fc1 → GELU → fc2), conv → ReLU → conv |
| **Residual branch** | an `Add` whose one input is a tensor T and whose other input is computed only from T, by a subgraph with no other outputs | an attention or MLP sub-block, a residual block in a CNN |

Each region can be edited at most once: an edit is rejected if it touches a node that an earlier edit already changed or removed (so removing a branch makes all regions inside it unavailable).

Any part of the graph that matches no pattern is simply left unchanged. The tool therefore runs on every valid ONNX model. It just finds fewer regions in unusual graphs. Each region gets a stable ID (`R001`, …) and is listed with its op types, shapes and the name of its main node.

**Activation capture.** For each region, (X_in, Y_out) pairs are computed with ONNX Runtime. Only Y (the fitting target, usually the narrower side) is stored; X is folded into the regression statistics sample by sample, so wide inputs such as unfolded convolutions never sit in memory as a whole. One row is one position: a token for `MatMul`/`Gemm` (all leading axes flattened), a spatial position for `Conv` (with the input unfolded into patches where the kernel is larger than 1×1). Rows are randomly subsampled to at most **50,000 per region** (fixed seed).

**Sequential fitting.** X_in always comes from the **current, already-modified** model. Y_out always comes from the **original** model. This way each replacement also corrects drift from earlier replacements.

**Replacement types** (all fits are linear):

| Type | Applies to | What it does | How the weights are fitted |
|---|---|---|---|
| Remove | residual branch | branch output = 0, so the `Add` passes T through | nothing to fit |
| Width reduction | linear pair | keep a subset of the hidden channels between A and B | ridge least squares for B on the kept hidden activations, target = original output of B |
| Low-rank | linear op | `MatMul`/`Gemm` → two thinner ones of rank r; `Conv` k×k → k×k with r outputs, then 1×1 | top-r principal directions of the op's output activations, then ridge least squares |

**Choosing what to keep.** For `width=<k>`, channels are chosen by **least-squares backward elimination**: starting from all hidden channels, repeatedly remove the one whose removal increases the ridge refit error of B's output least (computed exactly from the inverse Gram matrix with rank-1 downdates; for a k×k conv B, each channel is a group of k·k columns). On DA3 this gives up to 2.3× lower error than ranking by importance. The importance score (norm of outgoing weights × activation RMS) is still reported as a signal. The LLM can also pass an explicit channel list with a stated reason (`width=@<file>`).

**Fitting.** Closed-form ridge least squares in `numpy` (float64), computed from second-order statistics (means, XᵀX, XᵀY, ‖Y‖²) accumulated in row chunks, so large unfolded conv activations are never copied to float64 as a whole; local errors follow from the same statistics, with λ = 1e-5 × the mean diagonal of XᵀX. Chosen on DA3: smaller λ lowered the error consistently (e.g. 0.25% → 0.16% for a head conv pair) while held-out error stayed equal to search error, i.e. no overfitting.

**Scoring a candidate.**
1. Local error: relative error of the replacement on Y_out. Cheap, used to filter candidates.
2. Global error: output error against the original model (§5.6). Acceptance is based on this.
3. Savings: parameters and MACs. Reported, not used as a target.

### 5.4 Transform Library

The LLM can only edit through these deterministic transforms. Each one is a function: (graph, parameters) → new graph.

- `remove_branch(region)`
- `reduce_width(region, keep_channels)`
- `low_rank(region, rank)`

### 5.5 LLM Harness

Implemented as **Claude Code skills** that call the command-line tool `smol` (§2). All computation happens in `smol`; the skills contain the instructions for the LLM.

**`smol` commands** (each takes the study directory as its first argument):

| Command | What it does |
|---|---|
| `smol init <study>` | Create `study.json` and a `context.md` template |
| `smol analyze <study>` | Load and simplify the model, find regions, run the analysis (§5.2), write sections 1–3 of `report.md` |
| `smol fit <study> <region> <replacement>` | Fit a replacement and print its local error, error increase and savings. Several sizes in one call (`width=32,64,128`) share one activation capture and print one table. Changes nothing |
| `smol apply <study> <region> <replacement>` | Fit, apply and verify a replacement (§5.6). On success, append it to `edits.json`; otherwise roll back. Prints the global error |
| `smol evaluate <study>` | Global error of the current model: `--quick` on the quick subset, otherwise on the full search split |
| `smol finalize <study>` | Final check of the combined result (§5.6), write the optimized model and section 5 of `report.md` |
| `smol undo <study> <edit>` | Remove an edit and all later edits from `edits.json` and rebuild the current model |

**Skills:**

- `setup-study`: helps the user create a study: runs `smol init`, fills in `study.json`, and writes `context.md` together with the user.
- `optimize`: runs the whole loop below, including `smol finalize` at the end.

The loop:

- **Observe:** read `report.md` and `context.md`.
- **Hypothesize:** pick a region and a replacement, with a stated reason.
- **Experiment:** run fits, ablations or more analysis as needed.
- **Verify:** the harness applies the edit and measures the global error. Accept or roll back.
- **Record:** update `report.md` and `edits.json`, then commit.

### 5.6 Verification

- After each edit: ONNX checker, shape inference, and a test run in ONNX Runtime.
- **Quality metric during the loop:** relative error of each evaluated output against the **original model**, ‖y − y_orig‖ / ‖y_orig‖ per sample, averaged over samples. The global error is the largest of these over the evaluated outputs.
- **Calibration split:** samples are split once **80% search / 20% held-out** with a fixed seed. The loop only uses the search split.
- **Quick subset:** a fixed subset of **64 search samples** is used to screen candidates (`smol evaluate --quick`, and inside `smol apply` before the full check). A finding becomes `verified` only after the full search split.
- **Execution:** ONNX Runtime with the CUDA execution provider when an NVIDIA GPU is available, otherwise the CPU. TF32 is disabled on the GPU: with it, outputs differ from the CPU by up to 1e-3 (relative), without it by ~1e-6, and it is not slower. The report records which one was used.
- **Final check of the combined result:**
  0. Edits are applied in discovery order, so an edit can have been fitted before later upstream edits existed. `smol finalize` therefore refits all edits in upstream-first order (by graph position) and keeps that order if it lowers the search-split error. On DA3 this lowered the error of the final 17 edits from 0.61% to 0.53%.
  1. Global error on the held-out split.
  2. If `study.json` defines an **evaluation command**, it is run on both the original and the optimized model, and its output is copied into the report. This is how task-specific metrics against ground truth come in (e.g. depth accuracy in the example, §7), without any task-specific code in the tool.
- Savings metrics (reported only): parameters (float initializers in weight positions: linear and conv weights and biases, normalization scales, embeddings; folded constant tables are not counted) and MACs of `MatMul`/`Gemm`/`Conv` ops, computed from static shapes.

### 5.7 Report (`report.md`)

The report is both the **main output for the developer** and the **working base for the LLM**. The analysis tools fill it first. The LLM then reads it, decides what to try, and writes its findings into it. It is a single Markdown file, read and edited directly. There is no separate data store and no rendering step.

**Rules:**
- Easy for an LLM to read: headings, tables, numbers written out.
- Compact: summaries and key statistics only.
- Fixed structure, so the LLM can find and update parts reliably.
- `smol` owns sections 1, 2, 3 and 5 and writes them only between generated-content markers. The LLM owns sections 4 and 6.

**Sections:**

1. **Overview:** model, calibration data, setup (tool commit, model hash, calibration-data hash, LLM model), total savings and global error of the combined result.
2. **Network map:** table of all regions with their level, op types, shapes, main node name and potential (removable / approximable / no finding).
3. **Per-region analysis:** the signals from §5.2.
4. **Findings:** ranked by potential = parameters saved ÷ (error increase + 0.0001). A finding's **error increase** is the global error of the current model plus this edit, minus the global error of the current model (edits are applied sequentially). Each finding has a permanent ID (`F001`, `F002`, …), a status (`proposed`, `verified`, `applied`, `rejected`, or `superseded by <id>`), the region, the replacement, local and global error, savings, confidence, evidence, and the LLM's reasoning. Confidence is *high* if the region's input coverage is ≥ 0.9, *medium* if ≥ 0.5, *low* otherwise. Findings are never deleted, only given a new status.
5. **Combined result:** the findings applied together, with the final-check numbers from §5.6.
6. **Experiment log:** every experiment, including rejected ones, with a one-line reason.

**Versioning.** `report.md`, `edits.json`, `context.md` and `study.json` are committed to git. Every LLM iteration ends with a commit that summarizes what changed. Git history is the version history. The model, the calibration data and the activations are not committed. They are referenced by path and content hash.

**Resuming.** A new session starts by reading `report.md` and continues from there. The report is the LLM's memory across sessions.

## 6. Acceptance Criteria

Both limits are per-study settings (`limits` in `study.json`); the values below are the defaults.

- A finding is `verified` if its **error increase ≤ 1%** on the full search split (§5.7), **and** it saves parameters or MACs. It is `applied` once it is in `edits.json`.
- The combined result must have a **global error ≤ 3%** on the held-out split. If it fails, the applied finding with the lowest potential is removed, one at a time, until it passes.
- The developer decides which findings to keep.

**Calibration (DA3 example).** The limits come from a sweep of 79 single edits on DA3 (`examples/depth_anything_v3/calibrate_limits.py`, results in `study/calibration.json`): width 75%/50% for every pair, rank 50% of break-even for the qkv/proj/fc layers of five blocks, and removal of every head residual unit. For each edit, the global error (search split) and the change of NYUv2 test AbsRel were measured.

| Global error of a single edit | Edits | Largest AbsRel change | Mean AbsRel change |
|---|---|---|---|
| ≤ 0.5% | 40 | +0.0003 | 0.0000 |
| ≤ 1.0% | 50 | +0.0005 | +0.00004 |
| ≤ 1.25% | 54 | +0.0013 | +0.00009 |

- Per-finding limit: the largest global error below which every edit changed AbsRel by ≤ 0.001 (≈1% of the baseline 0.1071) was 1.1% → **1%**.
- Combined limit: for edits up to 3% global error, the AbsRel change stayed below 0.16 × the global error, so an AbsRel change of 0.005 (a real quality loss for this task) corresponds to ≈3.1% → **3%**.
- These numbers depend on the task metric; for other models they are a starting point, and the evaluation command shows the real effect.

## 7. Example: Depth Anything 3 Small

The first example, used to develop and demonstrate the tool. It lives entirely in `examples/depth_anything_v3/`; nothing in the core depends on it.

**Model:** the ready-made ONNX export [`onnx-community/depth-anything-v3-small`](https://huggingface.co/onnx-community/depth-anything-v3-small) (Apache-2.0): DINOv2 ViT backbone (12 blocks, width 384, 6 heads, MLP width 1536, LayerScale; RoPE and q/k norms from block 4 on) plus depth head. Opset 18, fp32, ~26M parameters in an external data file. Input `pixel_values` with dynamic shape [batch, views, 3, height, width]. Outputs `predicted_depth`, `confidence`, `extrinsics`, `intrinsics`. The study evaluates only `predicted_depth`.

**Data:** labeled NYUv2. The 795 training images are the calibration data, the 654 test images with ground-truth depth are used by the evaluation command. Images are preprocessed exactly like DA3's own input processor (longest side → 504 with area interpolation, each side rounded to a multiple of 14, ImageNet mean/std), so 640×480 becomes 504×378. Because the data is indoor-only, findings are validated on indoor scenes only.

**Files:**

| File | Purpose |
|---|---|
| `download_model.py` | downloads the ONNX model into `models/` and records the exact Hugging Face commit |
| `download_nyu.py` | downloads NYUv2 (~3 GB, resumable) and writes `data/calibration/pixel_values.npy`, `data/test/pixel_values.npy`, `data/test/depth.npy` |
| `evaluate.py` | the study's evaluation command: AbsRel and δ1 against NYUv2 ground truth (prediction resized to 480×640, Eigen crop, depth in (0.001, 10] m, median scale alignment). Run once on the original model to confirm the setup |
| `study/` | the study directory: `study.json`, `context.md`, `report.md`, `edits.json` |

`models/` and `data/` are gitignored.

A second example, NAFNet SIDD denoising (`examples/nafnet/`), follows the same layout. `examples/depth_anything_v3/greedy_baseline.py` makes the same kind of study without an LLM, to measure what the LLM adds.

## 8. Repository Layout

```
.claude-plugin/             plugin.json (metadata, version) and marketplace.json
bin/smol                     command-line entry point used by the skills
skills/                     Claude Code skills of the harness
src/smolanything/   core tool: loader, regions, analysis, fitting, transforms, verification, report
tests/                      unit tests on small ONNX graphs generated in code, plus release checks
examples/<name>/            one directory per example: scripts, study/, gitignored models/ and data/
.github/workflows/          CI: tests and plugin validation
design_doc/                 this document and the implementation plan
pyproject.toml, uv.lock     Python project; example-only dependencies are in the `examples` dependency group
```

**Rule:** nothing outside `examples/` may contain model-specific code. Region detection and transforms are tested on small generated graphs (an MLP, a residual MLP, a small residual CNN) so that their generality does not depend on any example.

## 9. Risks

- Overfitting to the calibration set → small regions, ridge fits, held-out split, optional ground-truth evaluation on separate data.
- Region patterns miss common structures in some architectures → those parts stay unchanged. The network map shows how much of the model is covered by regions.
- A dynamic-shape export does not fully simplify, or behaves differently at a fixed shape → the loader compares outputs before and after simplification.
- The LLM makes invalid edits → it can only use the transform library, and every edit is validated and can be rolled back.

## 10. Tech Stack

Python 3.13, managed with **uv** (always: `uv sync` to set up, `uv run` to run, `uv add` for dependencies; `pyproject.toml` + `uv.lock` are committed). Core packages: `onnx`, `onnxruntime-gpu` with its bundled CUDA and cuDNN libraries (plain `onnxruntime` on macOS), `onnxsim`, `numpy`. No system CUDA installation is needed. The DA3 example additionally uses `huggingface_hub`, `h5py`, `scipy` and `Pillow` (dependency group `examples`, not installed for plugin users). Delivered as a Claude Code plugin (§2).

## 11. Milestones

1. **M1: loader and regions.** Load, fix shapes, simplify, check outputs are unchanged, find regions. Tests on generated graphs (MLP, residual MLP, small residual CNN). On DA3: 12 × 2 residual branches and 12 MLP pairs are found.
2. **M2: analysis and report.** `smol init`, `smol analyze`, sections 1–3 of `report.md`.
3. **M3: fitting, transforms, verification.** `smol fit`, `smol apply`, `smol evaluate`, `smol finalize`, `edits.json` replay. Calibrate the acceptance limits (§6) on DA3.
4. **M4: skills and first LLM session.** `setup-study` and `optimize` skills, `context.md` for DA3, first full run on the DA3 example, then the first release `v0.1.0`.

## 12. Later (out of scope for v1)

- Attention-head reduction (needs reliable detection of attention patterns).
- Width reduction through gated units (split → multiply, e.g. NAFNet's SimpleGate): pair detection stops at the split, so such blocks only get `rank` and `remove`.
- Region patterns for 1-D/3-D convolutions and `ConvTranspose` (v1 covers 2-D `Conv`, `MatMul` and `Gemm`; other ops are left unchanged).
- Execution providers other than CUDA and CPU (e.g. DirectML, CoreML, ROCm).
- A generic `smol calibrate` that derives the limits from the evaluation command (v1: per-study `limits`, DA3 calibration script as the reference procedure).
- Control-flow ops (`If`, `Loop`): their subgraphs are left unchanged in v1.
- Diverse (outdoor) calibration data for the DA3 example.
- Weighting the local error by how sensitive the rest of the network is to it.
- More replacement types: op substitution, nonlinear fits.
- Synthetic test models with redundancy planted on purpose.
- Mapping ONNX node names back to the layers in the original framework's code.
- Reporting several error levels per finding.
- Letting the LLM write its own replacement types as code.
