# LLM-Assisted Pruning: Design Document

Status: **Draft**. Items marked **[OPEN]** still need a decision.

## 1. Goal

**Find the parts of a trained ONNX model that can be well approximated or simplified, or that barely matter at all, and optimize them.**

This is a discovery tool, not a tool that optimizes toward a fixed target. There is no set goal such as a latency budget or a target size. The repo looks for *potential*:

- chunks that can be **approximated** well by something cheaper,
- chunks that can be **simplified** (fewer channels, lower rank, a simpler op),
- chunks that are **not important** to the network at all and can be removed.

For each chunk found, it shows the evidence and an optimized replacement. The result should be useful to the model's developer, both as an optimized model and as insight into where the network has redundancy.

An LLM drives the process. It reads analysis results, proposes candidate chunks and replacements, and accepts or rejects them based on automatic checks on the calibration dataset.

### Core idea: local approximation

The network is treated as a chain of small **regions**: one op or a small subgraph, such as a conv+BN+ReLU, an MLP block or an attention head group. For each region we record its input and output activations on the calibration data. Then we try to find a **cheaper replacement that reproduces the same input→output mapping closely enough**:

- **Remove** the region completely (identity or skip), if its output adds little.
- **Downsize** it: fewer channels, lower rank, smaller kernel.
- **Substitute** a different, cheaper op, e.g. a 3×3 conv → depthwise + pointwise, a dense MatMul → two low-rank MatMuls, an expensive activation → a cheaper one, or a whole block → a single linear op.

The replacement's weights are **fitted directly to the recorded activations** of that region, not learned by training the whole network. Each region is a small, self-contained approximation problem. The LLM decides *which* region to try and *what kind* of replacement to try. The harness fits the weights and measures the result.

### Why very small regions

The network is cut into **very small parts**, and each one is optimized on its own. The aim is that many good local optimizations together give a good optimization of the whole model.

The main benefit is that **a small calibration set is enough, with little risk of overfitting**:

- **Few parameters per fit.** A small region's replacement has only a few parameters, so even a small number of samples constrains it well. Compare this with fine-tuning the whole network on the same data.
- **Many data points per sample.** For a conv, every spatial position of every sample is one input→output pair. For a transformer, every token is one. So 100 images can give hundreds of thousands of rows for a local least-squares fit.
- **Simple models are hard to overfit.** Closed-form linear fits with ridge regularization have far less capacity than deep nonlinear training.

What we must watch for (and how):

- **The data may not cover all of a region's inputs.** With a small calibration set, a region's inputs may only vary along some directions. The fit is then good on those directions but untested on the others, which matters for unseen data. → Check how well the inputs are spread across directions (the rank of X_in) and use ridge regularization so the fit stays conservative where there's no data. Rate the calibration data by how much of each region's input space it covers, not only by how many samples it has.
- **Local errors add up.** Many small errors that are each acceptable can add up to a large error at the output. → Use sequential fitting (§4.3) so each region corrects the drift from earlier ones, and always check the global error after each edit.
- **Not every local error matters equally.** An error in one direction of a region's output may barely change the final output, while an error in another direction changes it a lot. → **[OPEN]** Weight the local loss by how sensitive the rest of the network is to it, e.g. by measuring the next layers' response to small changes or by looking a few regions ahead.
- **Some savings only exist across several regions.** For example, two consecutive layers might be replaceable by one op, but no single region can show that. → Allow the region size to grow when needed. The LLM can merge neighbouring regions into one candidate.

Sparsity is always **structured**. Removing many weights from one layer is fine, but only as whole channels, heads, ranks or layers, so the result is a genuinely smaller dense model.

### Non-goals

- Retraining or fine-tuning the whole network end to end.
- Unstructured sparsity.
- ~~Quantization~~: out of scope.

## 2. Inputs and Outputs

| Item | Format | Notes |
|---|---|---|
| Model | `.onnx` | **[OPEN]** Opset range to support; models with external data files (>2 GB)? |
| Calibration data | `.npy` (one file per model input, or `.npz` keyed by input name) | **[OPEN]** Exact layout; how many samples are needed |
| Labels (optional) | `.npy` | Lets us check task accuracy, not only how closely outputs match the original |
| **Report** | One self-contained file (Markdown or HTML) | Main output, and the shared base for LLM-assisted optimization (§4.7). Contains the analysis of the network plus all findings: for each chunk, what it is, what it could be replaced with (or that it can be removed), local and global error, what it saves, how confident we are, and the LLM's reasoning |
| Optimized model | `.onnx` | All accepted replacements applied. Must pass the ONNX checker and run in ONNX Runtime |
| Edit log | JSON/YAML | Every edit tried, with its metrics; can be replayed |

## 3. Pipeline Overview

```
load ONNX ──► analyze ──► rank candidates ──► LLM proposes edit
                                                   │
           ┌───────────────────────────────────────┘
           ▼
     apply transform ──► validate (checker, shape inference)
           │
           ▼
     evaluate on calibration split ──► accept / reject ──► log
           │
           └──► repeat until no promising candidates remain
                       │
                       ▼
               final check on held-out split
```

## 4. Components

### 4.1 Model Loader

- Load with `onnx` and run shape inference.
- Build an internal graph view: nodes, initializers, producer/consumer maps.
- Add intermediate tensors as graph outputs so activations can be captured.

### 4.2 Analysis Tools

Weight statistics (no data needed):
- Magnitude per output channel or per head, norms, rank estimates (singular-value spectrum).

Activation statistics (on calibration data):
- How often each channel is zero (dead ReLU channels), variance, mean.
- Wanda-style importance: |W| · ‖X‖.

Sensitivity (on calibration data):
- Ablation: remove or zero a channel, head or block, then measure how much the outputs change.
- Per-layer sensitivity curves: output error as a function of how much of the layer is pruned.

The tools write their results into the report (§4.7) as compact, readable text and tables. They must never dump raw tensors.

### 4.3 Regions and Local Approximation

**Region extraction.** Split the graph into candidate regions: single ops, standard patterns (conv+BN+act, MLP, attention), and residual blocks. A region must have clear input and output tensors so it can be swapped out.

**Activation capture.** For each region, store (X_in, Y_out) pairs from the calibration data.

- *Original inputs*: X_in comes from the unmodified model.
- *Sequential inputs* (preferred): X_in comes from the **already-modified** upstream model. The replacement then also corrects errors made by earlier replacements, so errors don't pile up through the network. The fitting target Y_out always comes from the original model.
- **[OPEN]** Storage: activations can get large. Keep them on disk, subsample spatial positions, or recompute them as needed?

**Replacement families** (the menu the LLM chooses from):

| Family | Example | How the weights are fitted |
|---|---|---|
| Remove | block → identity / skip | nothing to fit; check the error |
| Channel/head reduction | Conv 256→160 out channels | pick channels by importance, then least-squares re-fit of the consumer's weights |
| Low-rank | MatMul/Conv → two thinner ops | truncated SVD on the weights, or on the activations (better, uses the data) |
| Kernel shrink | 3×3 → 1×1 or 3×1+1×3 | least squares on unfolded inputs |
| Op substitution | conv → depthwise+pointwise, GELU → ReLU, block → single linear | least squares if linear; small local optimization if nonlinear |
| Merge | fold consecutive linear ops / BN | exact, closed form |

**Fitting.** Linear replacements are fitted in closed form (least squares / ridge). Nonlinear replacements may need a small iterative fit, but only on the region's own (X_in, Y_out) data. This is a local fit, not end-to-end retraining. **[OPEN]** Which optimizer (numpy, or PyTorch just for these small fits)?

**Scoring a candidate.**
1. Local error: how well the replacement reproduces Y_out on the region (fast, used to filter candidates).
2. Global error: put the replacement into the full model and measure the end-to-end metrics (§4.6). The decision to accept is made on this.
3. What it saves: parameters, FLOPs, and optionally measured latency. This is reported, not used as a target.

### 4.4 Transform Library (deterministic)

The LLM can only edit through these transforms. Each one is a pure function: (graph, parameters) → new graph, and each implements one of the replacement families above.

- `replace_region(region, replacement_spec)`: the general entry point. It builds the replacement subgraph, fits its weights, and inserts it into the graph.
- `prune_channels(node, indices)` / `prune_heads(attention_block, heads)`: updates every op that consumes the pruned tensor so shapes stay consistent.
- `remove_region(region)`: replaces the region with identity or skip, if shapes allow it.
- `low_rank_factorize(op, rank)`, `shrink_kernel(conv, kernel_shape)`, `substitute_op(region, op_type)`.
- Cleanup: `fold_batchnorm`, `fold_constants`, `remove_dead_nodes`.
- **[OPEN]** Should the LLM be allowed to write its own replacement families (as code) as an escape hatch? If so, they need to run in a sandbox, and the result must still pass the same verification.

### 4.5 LLM Agent Layer

#### Why an LLM

Classical algorithms can find *signals*: low activations, small weight norms, low-rank spectra, high ablation tolerance. Fully automatic, script-based pruning that acts on these signals works, but leaves a lot of potential unused because it doesn't understand the **context**. The LLM's job is to **make the optimization decisions**: to interpret the signals in the context of the whole network and to go beyond what classical algorithms would do.

Examples of context that scripts miss and an LLM can reason about:

- **What a signal means depends on where it is.** Low activations in a branch that feeds a residual add may mean the block is almost an identity, so it can be removed. The same low activations right before a classifier head may mean the channel only fires on rare classes, so it should be kept.
- **Combining weak signals.** No single statistic is decisive, but "small norm + low variance + high ablation tolerance + a neighbour with similar output" together makes a strong case.
- **Recognizing structure.** For example: a block that implements a known pattern which can be rewritten more cheaply, attention heads that duplicate each other, or a sequence of ops that behaves almost linearly on the calibration data and could be merged.
- **Opportunities across regions.** Seeing that two neighbouring layers could become one op, or that removing channels in one place makes another simplification possible.
- **Forming hypotheses and testing them.** "This stage looks overprovisioned. Let's test whether its width can be halved." The LLM decides which experiments are worth running.
- **Judging risk.** Is the calibration data likely to cover this region's behaviour (rare classes, edge cases)? If not, the finding is reported with lower confidence.

#### Harness

The LLM works inside a harness that gives it **programmatic skills** (analysis tools from §4.2, fitting from §4.3, transforms from §4.4, verification from §4.6) and encourages it to explore:

- **Observe:** run the analysis skills and read their compact reports.
- **Hypothesize:** pick a chunk and a candidate simplification, with a stated reason.
- **Experiment:** request fits, ablations or more detailed analysis (e.g. "sensitivity of layer X at 25/50%", "local error of a rank-32 approximation of region Y").
- **Verify:** the harness applies the edit and measures the global effect. Accept or roll back.
- **Record:** write a finding into the report (§4.7) with the evidence and the reasoning. The reasoning is part of the value for the developer.

The LLM proposes edits as structured tool calls (a region plus a replacement family and its parameters). The harness keeps the full history so the LLM can build on earlier results.

#### Measuring the LLM's value

Keep a **classical baseline**: the same analysis and transform tools, driven by a fixed rule-based policy (e.g. a magnitude/ablation threshold sweep) instead of the LLM. Comparing what the LLM finds with what the baseline finds shows whether the LLM actually adds potential, and where.

- Implemented as Claude Code skills and/or a standalone agent loop using the Claude API. **[OPEN]** Which one first?

### 4.6 Verification Loop

- After each edit: ONNX checker, shape inference, and a test run in ONNX Runtime.
- Metrics against the original model: output MSE, cosine similarity, top-1 agreement (for classifiers), and task accuracy if labels are given.
- Savings metrics (reported only): parameter count, FLOPs, measured latency, file size.
- Accept an edit only if quality stays within tolerance. Otherwise roll back.
- Calibration data is split into a *search* part (used inside the loop) and a *held-out* part (used only for the final check).

### 4.7 Report

The report is both the **main output for the developer** and the **shared working base for LLM-assisted optimization**. The analysis fills it first. The LLM then reads it, decides what to try, and adds its experiments and findings to it. In the end it documents the whole optimization.

**One self-contained file.** The report is a single file that the LLM reads and edits directly. There is no separate data store and no rendering step. The format (Markdown or self-contained HTML) matters less than one requirement: **it must be easy for an LLM to read**. In practice that means:

- plain text, headings and tables, with numbers written out rather than only shown in charts;
- compact: summaries and key statistics, not raw tensors or huge dumps;
- a consistent structure (fixed section and finding layout) so the LLM can find and update parts reliably;
- small diffs between versions, so git history stays readable.

Markdown is the default because it meets all of these and diffs cleanly. Charts are optional extras (e.g. embedded images or Mermaid), never the only place a number appears.

**Sections:**

1. **Overview:** model summary (ops, parameters, FLOPs), calibration data used, overall potential found (total savings vs. error).
2. **Network map:** the graph split into regions, with their potential (e.g. removable / approximable / no finding), as a table and optionally a diagram.
3. **Per-region analysis:** weight statistics, activation statistics, singular-value spectra, ablation sensitivity, input-space coverage. These are the signals from §4.2.
4. **Findings:** ranked by potential. Each finding has the chunk, the replacement, local and global error, savings, confidence, the evidence, and the LLM's reasoning. Where useful, it shows several error levels per chunk (e.g. "removable at 0.1% error, rank-16 at 0.02%").
5. **Combined result:** the set of findings that has been applied and verified *together* in the optimized model, with its global error. Findings are verified individually *and* in combination, because ones that are fine alone can exceed the tolerance together.
6. **Experiment log:** every hypothesis and experiment the LLM tried, including rejected ones, so the developer can see what was ruled out and why.
7. **Baseline comparison:** what the classical rule-based policy found vs. what the LLM found (§4.5).

#### Living, versioned document

The report is a **living document**, not a one-time export. The LLM iterates on it over many sessions: it adds analysis, revises findings, tries new ideas, and marks old ideas as replaced. The developer can follow how the optimization developed.

- **Study directory.** Each optimized model gets a *study*: a directory holding the report file and the edit log (JSON, needed to replay edits). Large binaries (the ONNX model, calibration data, recorded activations) are **not** stored in it. They are referenced by path and content hash.
- **Versioned with git.** Every iteration of the LLM ends with a commit to the study, with a message that summarizes what changed ("v7: tested low-rank on stage 3, two new findings, one rejected"). This gives full history, diffs, and the ability to go back to any earlier state.
- **Optimized models can be rebuilt instead of stored.** Every version stores the edit log. Applying it to the original model (identified by its hash) rebuilds the optimized model for that version. Fitted weights are deterministic given the calibration data and seed. **[OPEN]** Or store the fitted weights of accepted replacements anyway (small), so rebuilding needs no refit?
- **Findings are stable and have a lifecycle.** Each finding has a permanent ID and a status: `proposed → verified → applied`, or `rejected` / `superseded by <id>`. Findings are never deleted, only given a new status, so the history stays readable.
- **What changed is visible in the report.** The report shows a version timeline and, for the current version, what is new, changed or rejected since the previous one.
- **Recorded context.** Every version records what it was produced with: tool version (git commit of this repo), model hash, calibration-data hash, and the LLM model used. Results from different setups are never mixed up silently.
- **Resuming.** A new LLM session starts by reading the current version of the report (via its compact summary) and continues from there. The report is the LLM's memory across sessions.

**[OPEN]** Where studies live: a separate git repo per study (keeps this tool repo clean, easy to share with the model's developer), or a `studies/` folder inside this repo?


## 5. Acceptance Criteria

There is no target for size or speed. A chunk is reported as a finding if its replacement keeps the global quality within tolerance, and it saves something or makes the model simpler.

- **[OPEN]** Quality tolerance, e.g. top-1 agreement ≥ 99%, or a relative output error below a set limit. This could be set per finding, so the report can say "removable at 0.1% error, rank-16 at 0.02%".
- Findings are ranked by *potential* (what they save relative to the error they cost). The developer decides which ones to keep.

## 6. Target Models (first iteration)

- **[OPEN]** Start with a small CNN (e.g. ResNet-18) or a small transformer?

## 7. Risks

- Overfitting to the calibration set → keep the held-out split, and use enough samples.
- Shape propagation bugs in structured pruning → strong tests on graphs with residuals and concats.
- LLM produces invalid or harmful edits → it can only use the transform library, and every edit is validated and can be rolled back.
- Cost and latency of LLM calls → run cheap analysis in batches, and send the LLM only summaries.

## 8. Tech Stack (proposed)

- Python, `onnx`, `onnxruntime`, `onnx-graphsurgeon` (or own graph utilities), `numpy`.
- Claude API / Claude Code skills for the agent layer.
