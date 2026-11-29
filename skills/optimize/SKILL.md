---
name: optimize
description: Find and apply simplifications in an ONNX model study - read the report, form hypotheses about which chunks can be removed, narrowed or made low-rank, test them with `smol fit`, apply verified ones with `smol apply`, record findings and reasoning in report.md, and finish with `smol finalize`. Use when the user wants to prune, compress, shrink or optimize a model that has a study (created by the setup-study skill).
---

# Optimize a model study

You make the optimization decisions. The tool `smol` (on the PATH while this plugin is enabled; `bin/smol` in a checkout of the plugin repository) finds regions, computes signals, fits replacements and verifies them. Scripts can read signals; your job is to interpret them **in the context of the whole network** and decide what is worth trying, the way an experienced engineer would.

## Ground rules

- Every change goes through `smol apply`. Never edit `edits.json`, the model, or anything between `<!-- smol:begin N -->` and `<!-- smol:end N -->` markers in `report.md` (sections 1, 2, 3 and 5 are generated).
- You own sections **4 (Findings)** and **6 (Experiment log)** of `report.md`. Findings are never deleted, only given a new status. Every decision gets a one-line reason.
- Commit the study after every applied finding and at the end of the session (`report.md`, `edits.json`), with a message that says what changed.
- Work until no promising candidate is left, then run `smol finalize`. Do not stop after the first success.

## Start of a session

1. Read `context.md` and the whole `report.md`. If the report is missing, the analysis is outdated, or `smol evaluate` complains, run `smol analyze <study>` first.
2. Add a session header line to section 6: date, your model name, current state (from section 1).
3. Run `smol evaluate <study>` to see the current global error and parameter count.

## How to think about candidates

Signals from section 3 and what they suggest:

| Signal | Suggests | Replacement |
|---|---|---|
| Residual branch with low ablation error | the block barely changes the network | `remove` |
| Pair where few channels hold 90-99% of the importance (high Gini), or dead channels | hidden layer is over-provisioned | `width=<k>` |
| Linear op whose output rank (99% energy) is far below its width | outputs live in a low-dimensional subspace | `rank=<r>` |
| Pair without activation (`Conv → Conv`, `MatMul → MatMul`) | the two ops are one linear map | `width=<k>` with small k, or `rank` on either op |
| Low input coverage (< 0.5) | the calibration data does not exercise all input directions | lower confidence; prefer conservative sizes |

Then apply judgement the signals alone don't capture:

- **Position matters.** Early layers feed everything after them; errors there propagate. Layers right before an output head shape the final output directly. Heads and decoders of large pretrained models are often heavily over-provisioned relative to their backbones.
- **Size matters.** Rank candidates by *savings per unit of error*. A region holding 5% of the parameters at 0.1% error beats a region holding 0.5% at the same error.
- **Combine evidence.** Low output rank *and* high Gini *and* low ablation error on the same block is much stronger than any one of them.
- **Sequential fitting helps you.** Later replacements are fitted against the original model's outputs, so they partly correct errors of earlier edits. After applying edits upstream, candidates downstream may become cheaper; re-screen them.
- **Use `context.md`.** If the user says a certain output detail matters (e.g. fine edges), be careful with the layers that produce it.

## Spending the error budget

The combined limit is a budget; every applied edit spends part of it. Spend it where it buys the most:

- **Screen widely before applying.** Run size ladders (`smol fit <study> R0xx width=64,128,256,512`) on every plausible region first. A ladder costs about as much as a single size because the activations are captured once.
- **Allocate by marginal savings.** Between two sizes of the same region, look at the extra parameters saved divided by the extra error. Go smaller in a region while that marginal ratio is better than what other regions offer; stop when it drops below. This equalizes "parameters per unit of error" across regions instead of maximizing it in each one (the "Params per 1% error" column is an average, so it always favors tiny edits).
- **Don't assume where redundancy is.** In some models the late blocks of a deep backbone matter little for a given head and dataset, in others the early ones do. Measure, then explain what you found in the findings.
- **Re-measure after applying.** Errors of separate edits roughly add up, but not exactly, and later fits compensate earlier errors. After a few applies, run `smol evaluate` and re-screen the next candidates on top of the new model.
- **Pick the operating point from the goal, not only the limit.** The limits are hard bounds. If `context.md` says the model must stay "as good", stop well before the combined limit. Do not choose how many edits to keep by repeatedly running the evaluation command: it uses the user's test data, and selecting on it leaks test information into the result. Use the global error (and the calibration behind the limits) to decide; run the evaluation command at checkpoints only to report, and say so in the findings.
- **Keep a reserve.** Leave some budget unspent (e.g. 10-20% of the combined limit): the final check is on the held-out split, which is a little noisier.

## The loop

1. **Pick a candidate** with a stated reason. Add it to section 4 as `proposed` with the next finding ID (`F001`, `F002`, …).
2. **Screen quickly:** `smol fit <study> <region> <replacement>` (quick subset, seconds). For `width`/`rank`, find the smallest size within the limit by trying a few values (e.g. halve until it fails, then bisect). Screen several candidates before verifying any.
3. **Verify:** `smol fit <study> <region> <replacement> --full`. Update the finding with local error, error increase, savings and confidence, and set it to `verified` or `rejected`.
4. **Apply** verified findings, best potential first: `smol apply <study> <region> <replacement> --finding F00x`. Set the finding to `applied` and commit.
5. **Log** every experiment as one line in section 6 (command, result, decision).
6. Keep an eye on the **budget**: the combined result must stay within the combined limit (section 1) on the held-out split. When the current global error approaches it, only apply findings with very good savings per error.

If an applied finding turns out to block better options, `smol undo <study> <E-id>` removes it and every later edit (they were fitted on top of it); re-apply the later ones if wanted.

## Finish

1. `smol finalize <study>`: refits all edits in upstream-first order if that lowers the error (edits are applied in discovery order, so an early head edit was fitted before later upstream edits existed; this can take a while because every edit is refitted), checks the combined result on the held-out split (dropping the lowest-potential edits if needed), writes `optimized.onnx`, runs the evaluation command on the original and optimized model, and writes section 5.
2. Update section 4 for any dropped findings (back to `verified`) and write a short summary at the top of section 4: what was found, where the redundancy is, what was ruled out and why.
3. Commit, and tell the user the result: parameter and MAC savings, global error, and the evaluation command's numbers.
