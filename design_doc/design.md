# LLM-Assisted Pruning: Design Document

Status: **Draft (v1 scope)**. This document describes one minimal version. Each point has exactly one decision. Anything beyond it is listed in §9 *Later*.

## 1. Goal

**Find the parts of a trained ONNX model that can be well approximated or simplified, or that barely matter at all, and optimize them.**

This is a discovery tool. There is no fixed target such as a latency budget or a target size. The repo looks for *potential*:

- chunks that can be **approximated** well by something cheaper,
- chunks that can be **simplified** (fewer channels, lower rank),
- chunks that are **not important** to the network and can be removed.

For each chunk found, it shows the evidence and an optimized replacement. The result should be useful to the model's developer, both as an optimized model and as insight into where the network has redundancy.

### Core idea: local approximation of very small regions

The network is cut into **very small regions** (§4.3). For each region we record its input and output activations on the calibration data. Then we try to find a **cheaper replacement that reproduces the same input→output mapping closely enough**. Its weights are **fitted directly to the recorded activations**, not learned by training the whole network.

Why very small regions: **a small calibration set is enough, with little risk of overfitting.**

- **Few parameters per fit.** A small replacement has only a few parameters, so few samples constrain it well.
- **Many data points per sample.** In a conv, every spatial position of every sample is one input→output pair. 100 images give hundreds of thousands of rows for one fit.
- **Simple fits.** All fits are closed-form linear least squares with ridge regularization, which has very little capacity to overfit.

Risks of this approach and how v1 handles them:

- **The data may not cover all of a region's inputs.** → Ridge regularization, and the report shows how many directions of each region's inputs the calibration data covers (the rank of X_in).
- **Local errors add up.** → Sequential fitting (§4.3) and a global check after every edit (§4.6).
- **Some savings only exist across several regions.** → The LLM can merge neighbouring regions into one candidate.

### Role of the LLM

Classical algorithms find *signals*: low activations, small weight norms, low-rank spectra, high tolerance to removal. Scripts that act on these signals automatically leave potential unused, because they don't understand the **context**. The LLM **makes the optimization decisions**: it interprets the signals in the context of the whole network and decides what to try. Examples:

- **What a signal means depends on where it is.** Low activations in a residual branch may mean the block is almost an identity and can be removed. The same signal right before the classifier head may mean the channel only fires on rare classes and should be kept.
- **Combining weak signals.** No single statistic decides, but several weak ones together can make a strong case.
- **Opportunities across regions.** E.g. two neighbouring regions that could be merged into one smaller replacement.
- **Forming hypotheses and testing them.** "This stage looks overprovisioned. Test whether its width can be halved."
- **Judging risk.** Whether the calibration data likely covers a region's behaviour, which sets the finding's confidence.

### Non-goals

- Retraining or fine-tuning the whole network.
- Unstructured sparsity. All pruning is **structured**: whole channels, ranks or regions.
- Quantization.

## 2. Inputs and Outputs

| Item | Format |
|---|---|
| Model | One `.onnx` file: opset 13 or newer, static input shapes, no control-flow ops, no external data files |
| Calibration data | One `.npy` file per model input, named `<input_name>.npy`. Axis 0 is the sample axis. The data is already preprocessed exactly as the model expects |
| Report | `report.md`: one Markdown file (§4.7) |
| Edit log | `edits.json`: every edit applied, in order. Replaying it rebuilds the optimized model |
| Optimized model | `.onnx`: all applied findings. Rebuilt from the edit log and not stored in git |

## 3. Pipeline

```
load ONNX ──► split into regions ──► analyze ──► write report.md
                                                     │
          ┌──────────────────────────────────────────┘
          ▼
   LLM reads report, picks region + replacement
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
          final check of the combined result on the held-out split
```

## 4. Components

### 4.1 Model Loader

- Load with `onnx` and run shape inference.
- Build an internal graph view: nodes, initializers, producer/consumer maps.
- To capture activations, add intermediate tensors as graph outputs and run the model in ONNX Runtime.

### 4.2 Analysis Tools

Per region, on the search split of the calibration data:

- **Weights:** norm per output channel, singular-value spectrum.
- **Activations:** fraction of zeros per channel, variance per channel, rank of X_in (how many input directions the data covers).
- **Sensitivity:** ablation, i.e. remove the region or zero a channel and measure the global error (§4.6).

Results are written into `report.md` as compact tables. No raw tensors.

### 4.3 Regions and Local Approximation

**Regions.** A region is one Conv together with any directly following BatchNorm and ReLU. Residual blocks are a second, coarser level of region. The LLM can merge neighbouring regions into one candidate. Every region has clear input and output tensors.

**Activation capture.** For each region, (X_in, Y_out) pairs are computed with ONNX Runtime and kept in memory. Spatial positions are randomly subsampled to a fixed maximum number of rows per region (fixed seed).

**Sequential fitting.** X_in always comes from the **current, already-modified** model. Y_out always comes from the **original** model. This way each replacement also corrects drift from earlier replacements.

**Replacement types:**

| Type | What it does | How the weights are fitted |
|---|---|---|
| Remove | region → identity (only inside a residual block, where shapes match) | nothing to fit |
| Channel reduction | drop output channels of a conv | channels picked by importance, then the next conv's weights are re-fitted with ridge least squares |
| Low-rank | conv → two thinner convs (k×k with r outputs, then 1×1) | SVD of the region's output activations, then ridge least squares |

**Fitting.** Closed-form ridge least squares in `numpy`. Nothing else.

**Scoring a candidate.**
1. Local error: relative error of the replacement on Y_out. Cheap, used to filter candidates.
2. Global error: top-1 agreement of the full model with the original (§4.6). Acceptance is based on this.
3. Savings: parameters and FLOPs. Reported, not used as a target.

### 4.4 Transform Library

The LLM can only edit through these deterministic transforms. Each one is a function: (graph, parameters) → new graph.

- `remove_region(region)`
- `reduce_channels(region, keep_indices)`: also updates every op that consumes the pruned tensor, so shapes stay consistent.
- `low_rank(region, rank)`
- `fold_batchnorm()`: cleanup, applied once at load time.

### 4.5 LLM Harness

Implemented as **Claude Code skills**. Each analysis tool, fit, transform and verification step is a skill the LLM can call. The loop:

- **Observe:** read `report.md`.
- **Hypothesize:** pick a region and a replacement, with a stated reason.
- **Experiment:** run fits, ablations or more analysis as needed.
- **Verify:** the harness applies the edit and measures the global error. Accept or roll back.
- **Record:** update `report.md` and `edits.json`, then commit.

### 4.6 Verification

- After each edit: ONNX checker, shape inference, and a test run in ONNX Runtime.
- Quality metric: **top-1 agreement** with the original model's predictions.
- Calibration samples are split once, **80% search / 20% held-out**, with a fixed seed. The loop only uses the search split. The held-out split is only used for the final check of the combined result.
- Savings metrics (reported only): parameter count and FLOPs.

### 4.7 Report (`report.md`)

The report is both the **main output for the developer** and the **working base for the LLM**. The analysis tools fill it first. The LLM then reads it, decides what to try, and writes its findings into it. It is a single Markdown file, read and edited directly. There is no separate data store and no rendering step.

**Rules:**
- Easy for an LLM to read: headings, tables, numbers written out.
- Compact: summaries and key statistics only.
- Fixed structure, so the LLM can find and update parts reliably.
- Analysis tools own sections 2–3. The LLM owns sections 4–6.

**Sections:**

1. **Overview:** model, calibration data, setup (tool commit, model hash, calibration-data hash, LLM model), total savings and global error of the combined result.
2. **Network map:** table of all regions with their potential (removable / approximable / no finding).
3. **Per-region analysis:** the signals from §4.2.
4. **Findings:** ranked by potential (savings relative to error). Each finding has a permanent ID (`F001`, `F002`, …), a status (`proposed`, `verified`, `applied`, `rejected`, or `superseded by <id>`), the region, the replacement, local and global error, savings, confidence, evidence, and the LLM's reasoning. Findings are never deleted, only given a new status.
5. **Combined result:** the findings applied together, with the global error on the search split and on the held-out split.
6. **Experiment log:** every experiment, including rejected ones, with a one-line reason.

**Versioning.** Each model gets a study directory `studies/<name>/` in this repo, containing `report.md` and `edits.json`. Every LLM iteration ends with a git commit that summarizes what changed. Git history is the version history. The model, the calibration data and the activations are not committed. They are referenced by path and content hash.

**Resuming.** A new session starts by reading `report.md` and continues from there. The report is the LLM's memory across sessions.

## 5. Acceptance Criteria

- A finding is `verified` if the model, with only this finding applied, has **≥ 99% top-1 agreement** with the original on the search split, **and** it saves parameters or FLOPs.
- The combined result must also reach ≥ 99% top-1 agreement on the held-out split.
- The developer decides which findings to keep.

## 6. Target Model

**ResNet-18** (ImageNet, ONNX export), with a calibration set of a few hundred preprocessed ImageNet validation images.

## 7. Risks

- Overfitting to the calibration set → small regions, ridge fits, held-out split.
- Shape bugs in channel reduction → tests on graphs with residual connections.
- The LLM makes invalid edits → it can only use the transform library, and every edit is validated and can be rolled back.

## 8. Tech Stack

Python, `onnx`, `onnxruntime`, `numpy`. Claude Code skills for the harness.

## 9. Later (out of scope for v1)

- Weighting the local error by how sensitive the rest of the network is to it.
- More replacement types: kernel shrink, op substitution, nonlinear fits.
- Transformers and attention heads.
- A classical rule-based baseline to measure what the LLM adds.
- Synthetic test models with redundancy planted on purpose.
- Mapping ONNX node names back to the layers in the original framework's code.
- Reporting several error levels per finding.
- Letting the LLM write its own replacement types as code.
