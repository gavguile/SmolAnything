# LLM-Assisted Pruning: Design Document

Status: **Draft (v1 scope)**. This document describes one minimal version. Each point has exactly one decision. Anything beyond it is listed in §9 *Later*.

## 1. Goal

**Find the parts of a trained ONNX model that can be well approximated or simplified, or that barely matter at all, and optimize them.**

This is a discovery tool. There is no fixed target such as a latency budget or a target size. The repo looks for *potential*:

- chunks that can be **approximated** well by something cheaper,
- chunks that can be **simplified** (smaller MLP width, fewer attention heads, lower rank),
- chunks that are **not important** to the network and can be removed.

For each chunk found, it shows the evidence and an optimized replacement. The result should be useful to the model's developer, both as an optimized model and as insight into where the network has redundancy.

The v1 target is **Depth Anything 3 Small** (§6). The question we want to answer: can we make an even smaller version that is as good, or even a little better?

### Core idea: local approximation of very small regions

The network is cut into **very small regions** (§4.3). For each region we record its input and output activations on the calibration data. Then we try to find a **cheaper replacement that reproduces the same input→output mapping closely enough**. Its weights are **fitted directly to the recorded activations**, not learned by training the whole network.

Why very small regions: **a small calibration set is enough, with little risk of overfitting.**

- **Few parameters per fit.** A small replacement has only a few parameters, so few samples constrain it well.
- **Many data points per sample.** In a ViT, every token of every image is one input→output pair. One 518×518 image gives about 1,370 tokens per layer.
- **Simple fits.** All fits are closed-form linear least squares with ridge regularization, which has very little capacity to overfit.

Risks of this approach and how v1 handles them:

- **The data may not cover all of a region's inputs.** → Ridge regularization, and the report shows how many directions of each region's inputs the calibration data covers.
- **Local errors add up.** → Sequential fitting (§4.3) and a global check after every edit (§4.6).
- **Some savings only exist across several regions.** → The LLM can treat a whole transformer block as one candidate.

### Role of the LLM

Classical algorithms find *signals*: low activations, small weight norms, low-rank spectra, high tolerance to removal. Scripts that act on these signals automatically leave potential unused, because they don't understand the **context**. The LLM **makes the optimization decisions**: it interprets the signals in the context of the whole network and decides what to try. Examples:

- **What a signal means depends on where it is.** A small branch output in an early block may mean the block barely changes the residual stream and can be removed. The same signal in a block that feeds the depth head may carry fine edge detail that matters for depth boundaries.
- **Combining weak signals.** No single statistic decides, but several weak ones together can make a strong case.
- **Opportunities across regions.** E.g. several consecutive blocks with tiny contributions, where removing one changes how much the others matter.
- **Forming hypotheses and testing them.** "The MLPs in the middle blocks look overprovisioned. Test whether their width can be halved."
- **Judging risk.** Whether the calibration data likely covers a region's behaviour, which sets the finding's confidence.

### Non-goals

- Retraining or fine-tuning the whole network.
- Unstructured sparsity. All pruning is **structured**: whole hidden units, heads, ranks or sub-blocks.
- Quantization.

## 2. Inputs and Outputs

| Item | Format |
|---|---|
| Model | One `.onnx` file: opset 17, static input shape 1×3×518×518, single-image input, depth output only, no external data files |
| Calibration data | `pixel_values.npy` with shape N×3×518×518, already preprocessed exactly as the model expects |
| Ground-truth set | `gt_images.npy` + `gt_depth.npy`: NYUv2 test split, used only for the final check (§4.6) |
| Report | `report.md`: one Markdown file (§4.7) |
| Edit log | `edits.json`: every edit applied, in order. Replaying it rebuilds the optimized model |
| Optimized model | `.onnx`: all applied findings. Rebuilt from the edit log and not stored in git |

Two scripts outside the core tool create these inputs: `scripts/export_da3.py` (PyTorch → ONNX) and `scripts/prepare_nyu.py` (NYUv2 → `.npy`).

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
   final check of the combined result: held-out split + NYUv2 ground truth
```

## 4. Components

### 4.1 Model Loader

- Load with `onnx` and run shape inference.
- Build an internal graph view: nodes, initializers, producer/consumer maps.
- Fold LayerScale factors into the preceding linear layer at load time.
- To capture activations, add intermediate tensors as graph outputs and run the model in ONNX Runtime.

### 4.2 Analysis Tools

Per region, on the search split of the calibration data:

- **Weights:** norm per MLP hidden unit and per attention head, singular-value spectrum of each linear layer.
- **Activations:** norm of the branch output relative to the residual stream, RMS per hidden unit and per head, and input coverage: the number of singular values of X_in needed for 99% of the energy, divided by the input dimension.
- **Sensitivity:** ablation, i.e. remove a sub-block, head or hidden unit and measure the global error (§4.6).

Results are written into `report.md` as compact tables. No raw tensors.

### 4.3 Regions and Local Approximation

**Regions.** Only the transformer blocks of the backbone are regions in v1. The depth head stays unchanged. Each transformer block has two regions:

- **Attention sub-block:** LayerNorm → attention → output projection. Its output is the branch that is added to the residual stream.
- **MLP sub-block:** LayerNorm → fc1 → GELU → fc2. Same.

A whole transformer block is the coarser level of region.

**Activation capture.** For each region, (X_in, Y_out) pairs are computed with ONNX Runtime and kept in memory. Tokens are randomly subsampled to at most **50,000 rows per region** (fixed seed).

**Sequential fitting.** X_in always comes from the **current, already-modified** model. Y_out (the branch output) always comes from the **original** model. This way each replacement also corrects drift from earlier replacements.

**Replacement types** (all fits are linear):

| Type | What it does | How the weights are fitted |
|---|---|---|
| Remove | drop an attention or MLP sub-block, or a whole block (branch output = 0) | nothing to fit |
| MLP width reduction | keep a subset of fc1's hidden units | ridge least squares for fc2 on the GELU outputs of the kept units, target = original branch output |
| Head reduction | keep a subset of attention heads | ridge least squares for the output projection on the kept heads' outputs, target = original branch output |
| Low-rank | one linear layer → two thinner ones of rank r | top-r principal directions of the layer's output activations, then ridge least squares |

**Choosing what to keep.** Hidden units and heads are ranked by importance = norm of their outgoing weights × RMS of their activation. The LLM chooses how many to keep, or a different set with a stated reason.

**Fitting.** Closed-form ridge least squares in `numpy`, with λ = 1e-3 × the mean diagonal of XᵀX.

**Scoring a candidate.**
1. Local error: relative error of the replacement on Y_out. Cheap, used to filter candidates.
2. Global error: depth error against the original model (§4.6). Acceptance is based on this.
3. Savings: parameters and MACs. Reported, not used as a target.

### 4.4 Transform Library

The LLM can only edit through these deterministic transforms. Each one is a function: (graph, parameters) → new graph.

- `remove_subblock(block, part)`: `part` is `attention`, `mlp` or `block`.
- `reduce_mlp_width(block, keep_units)`
- `reduce_heads(block, keep_heads)`
- `low_rank(linear, rank)`

### 4.5 LLM Harness

Implemented as **Claude Code skills**. Each analysis tool, fit, transform and verification step is a skill the LLM can call. The loop:

- **Observe:** read `report.md`.
- **Hypothesize:** pick a region and a replacement, with a stated reason.
- **Experiment:** run fits, ablations or more analysis as needed.
- **Verify:** the harness applies the edit and measures the global error. Accept or roll back.
- **Record:** update `report.md` and `edits.json`, then commit.

### 4.6 Verification

- After each edit: ONNX checker, shape inference, and a test run in ONNX Runtime.
- **Quality metric during the loop:** AbsRel of the edited model's depth map against the **original model's** depth map, averaged over all pixels and images.
- **Calibration data:** 1,000 images from the NYUv2 training split, split once **800 search / 200 held-out** with a fixed seed. The loop only uses the search split.
- **Final check of the combined result:**
  1. AbsRel against the original model on the held-out split.
  2. AbsRel against **ground-truth depth** on the NYUv2 test split, for both the original and the optimized model, with median scale alignment. If the optimized model's AbsRel is lower, it is "a little better".
- Savings metrics (reported only): parameter count and MACs of MatMul/Gemm/Conv ops, computed from static shapes.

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
4. **Findings:** ranked by potential = parameters saved ÷ (AbsRel increase + 0.0001). Each finding has a permanent ID (`F001`, `F002`, …), a status (`proposed`, `verified`, `applied`, `rejected`, or `superseded by <id>`), the region, the replacement, local and global error, savings, confidence, evidence, and the LLM's reasoning. Confidence is *high* if the region's input coverage is ≥ 0.9, *medium* if ≥ 0.5, *low* otherwise. Findings are never deleted, only given a new status.
5. **Combined result:** the findings applied together, with the final-check numbers from §4.6.
6. **Experiment log:** every experiment, including rejected ones, with a one-line reason.

**Versioning.** Each model gets a study directory `studies/<name>/` in this repo, containing `report.md` and `edits.json`. Every LLM iteration ends with a git commit that summarizes what changed. Git history is the version history. The model, the calibration data and the activations are not committed. They are referenced by path and content hash.

**Resuming.** A new session starts by reading `report.md` and continues from there. The report is the LLM's memory across sessions.

## 5. Acceptance Criteria

- A finding is `verified` if the model, with only this finding applied, has an **AbsRel ≤ 0.5%** against the original on the search split, **and** it saves parameters or MACs.
- The combined result must have an **AbsRel ≤ 2%** against the original on the held-out split. If it fails, the applied finding with the lowest potential is removed, one at a time, until it passes.
- The final report states the ground-truth AbsRel on NYUv2 for both the original and the optimized model.
- The developer decides which findings to keep.

## 6. Target Model

**Depth Anything 3 Small** (DINOv2 ViT backbone + depth head), exported to ONNX at 518×518 with single-image input and depth output only. Calibration and ground truth come from NYUv2 (§4.6). Because of this, v1 findings are validated on indoor scenes only.

## 7. Risks

- Overfitting to the calibration set → small regions, ridge fits, held-out split, ground-truth check on a separate split.
- Indoor-only calibration data → findings may not hold outdoors. The report states this.
- ONNX export of DA3 may need fixes (e.g. ops that don't export cleanly) → handled in `scripts/export_da3.py`.
- Finding transformer blocks reliably in the ONNX graph → pattern matching on the exported graph, tested against the known block count.
- The LLM makes invalid edits → it can only use the transform library, and every edit is validated and can be rolled back.

## 8. Tech Stack

Python, `onnx`, `onnxruntime`, `numpy`. PyTorch only in `scripts/export_da3.py`. Claude Code skills for the harness.

## 9. Later (out of scope for v1)

- **Image restoration networks** (e.g. NAFNet) as a second target.
- Regions in the depth head.
- Multi-view input and the camera/ray outputs of DA3.
- Diverse (outdoor) calibration data.
- Weighting the local error by how sensitive the rest of the network is to it.
- More replacement types: op substitution, nonlinear fits.
- A classical rule-based baseline to measure what the LLM adds.
- Synthetic test models with redundancy planted on purpose.
- Mapping ONNX node names back to the layers in the original framework's code.
- Reporting several error levels per finding.
- Letting the LLM write its own replacement types as code.
