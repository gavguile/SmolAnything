<p align="center"><img src="assets/banner.svg" alt="SmolAnything: make any ONNX model smol. An LLM decides what to cut." width="100%"></p>

<p align="center"><a href="https://github.com/gavguile/SmolAnything/actions/workflows/ci.yml"><img src="https://github.com/gavguile/SmolAnything/actions/workflows/ci.yml/badge.svg" alt="CI"></a> <img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"> <img src="https://img.shields.io/badge/Claude%20Code-plugin-d97757" alt="Claude Code plugin"></p>

**Make any ONNX model smol, with an LLM deciding what to cut.**

SmolAnything finds the parts of a trained ONNX model that can be approximated, simplified or removed, and optimizes them, with an LLM making the decisions. Its command-line tool is `smol`.

Delivered as a **Claude Code plugin**: analysis tools find the signals (low-rank activations, redundant channels, branches that barely matter), the LLM interprets them in the context of the whole network and decides what to try, and every change is fitted on calibration data and verified against the original model. The tool works on any ONNX model; nothing in it is specific to one architecture.

## Results

### Depth Anything 3 Small: 28% smaller at unchanged accuracy

The first example optimizes [Depth Anything 3 Small](https://huggingface.co/onnx-community/depth-anything-v3-small) (monocular depth, DINOv2 ViT backbone + DPT head) with 795 unlabeled NYUv2 images as calibration data, and checks the result on the 654 labeled NYUv2 test images.

| | Original | Optimized |
|---|---|---|
| Parameters | 25.8M | **18.5M (−28.1%)** |
| MACs (378×504 input) | 37.6G | **32.8G (−12.8%)** |
| NYUv2 AbsRel ↓ | 0.10712 | 0.10714 |
| NYUv2 δ1 ↑ | 0.88207 | 0.88216 |
| DIODE AbsRel ↓, indoor / outdoor | 0.10999 / 0.42684 | 0.11039 / 0.42477 |
| DIODE δ1 ↑, indoor / outdoor | 0.87414 / 0.64284 | 0.87522 / 0.64149 |
| Latency, RTX 3070 Ti | 14.4 ms | **11.7 ms (−18.8%)** |
| Latency, CPU (Ryzen 5 5600X) | 252 ms | **174 ms (−31.0%)** |
| ONNX file | 104.7 MB | **86.5 MB (−17.4%)** |

![Depth maps of the original and the optimized model on NYUv2 test images](examples/depth_anything_v3/figures/comparison.jpg)

*Columns: input image, depth from the original model, depth from the optimized model, relative difference (mostly below 1%, slightly higher at depth edges).*

What the LLM found (details and reasoning for all 32 findings in the [study report](examples/depth_anything_v3/study/report.md)):

- **The DPT depth head is heavily over-provisioned.** Its deepest projection/resize pair needs about 32 of 384 channels: 5.5% of all parameters for 0.12% output error. The DPT projections are low-rank.
- **The last backbone blocks matter little for depth.** Block 11's MLP works with 256 of its 1536 hidden units, block 10's with 512; the late attention projections are low-rank.
- **The early and middle backbone is not redundant.** Halving any MLP there costs 1.6-2.8% output error; removing any block is far more expensive.
- 4.6% of the parameters (the camera decoder) only serve the camera-pose outputs, which monocular depth does not need; the optimized model exports only the depth output.

Every finding in the report records the evidence and the reasoning behind a decision. The first one, verbatim:

> **F001: The deepest DPT projection pair is a 384-wide linear bottleneck that only needs ~32 channels**
> - Status: applied (E001)
> - Region: R108 (`/head/resize_layers.3/Conv` → `/head/layer4_rn/Conv`), replacement: width=32
> - Local error: 0.0082 · Error increase: 0.124% · Saves: 1.42M parameters (5.5%), 358M MACs
> - Confidence: medium (input coverage of `layer4_rn` is low because it sees only this pair's output)
> - Evidence: pair without activation (`Conv → Conv`), so the 384 hidden channels are one linear map; `layer4_rn` output rank 5/64 and `resize_layers.3` output rank 12/384 at 99% energy; importance Gini 0.62. Ladder (quick): width 16/32/48/64/96 → 0.205/0.12/0.086/0.063/0.037%.
> - Reasoning: the lowest-resolution DPT branch feeds a 64-channel fusion path; a 384×384 3×3 conv followed by a 384→64 3×3 conv is far more capacity than a 64-channel output can use. Width 32 instead of 16: going to 16 saves only 61k more parameters for +0.085% error (0.7M per 1%), worse than other candidates.

Notes: the parameter reduction is 23.5% from 17 edits plus 4.6% from dropping the camera outputs. Part of the latency gain comes from the simplified fixed-shape graph alone (12.6 ms on the GPU, 190 ms on the CPU); the edits account for −7% on the GPU and −8% on the CPU. Latencies are medians from `benchmark.py` (batch 1, ONNX Runtime), which runs the models alternately so that changes of the machine's speed affect all of them alike.

[DIODE](https://diode-dataset.org) is an independent test set: 325 indoor and 446 outdoor scenes that neither the optimization nor the choice of limits ever saw, scored with the same protocol as NYUv2. The calibration data are indoor scenes only, yet the optimized model matches the original outdoors as well. The low outdoor numbers belong to the original model and the protocol: with alignment in depth space, published results on the full DIODE validation set are in the same range (δ1 0.63-0.78, AbsRel 0.18-0.38 in Table 1 of [Marigold](https://arxiv.org/abs/2312.02145)). The Depth Anything papers align in disparity space and report higher numbers.

### What the LLM adds: a greedy baseline on DA3

[`greedy_baseline.py`](examples/depth_anything_v3/greedy_baseline.py) makes the same DA3 study without an LLM: same tool, data, limits and verification, but a fixed rule decides instead of Claude Opus 5.5 (medium effort). It screens every region with a fixed ladder of sizes (354 candidates: `remove`, `width` 1/8 to 3/4, `rank` 1/8 to 1/2 of the break-even rank), sorts them by parameters saved per error increase, and applies them in that order exactly as `smol apply` would. At the same output error, the LLM's edits remove 35-56% more parameters and 40-52% more MACs:

| Global error (search split) | Parameters, LLM | Parameters, greedy | MACs, LLM | MACs, greedy | AbsRel, LLM | AbsRel, greedy |
|---|---|---|---|---|---|---|
| ≤ 0.61% | **−23.5%** (17 edits) | −15.1% (16 edits) | **−12.8%** | −8.5% | 0.10711 | 0.10703 |
| ≤ 1.09% | **−25.7%** (24 edits) | −17.7% (19 edits) | **−15.7%** | −10.3% | 0.10740 | 0.10705 |
| ≤ 1.61% | **−28.0%** (32 edits) | −20.7% (27 edits) | **−18.4%** | −13.1% | 0.10771 | 0.10733 |

*Savings from the edits only, before `smol finalize`. The greedy column is its longest edit sequence within the LLM's global error. Original AbsRel 0.10712.*

The LLM's 17 edits at 0.61% error save more than the greedy's 27 edits at 1.56%. Both pick largely the same regions (the DPT head and the MLPs of the last backbone blocks); the difference is how far they cut and what they leave alone:

- **Depth of the cuts.** The LLM cut block 11's MLP to 256 of 1536 hidden units and a head projection to rank 32. The greedy cut them to 768 and rank 128. Deeper sizes were on its grid, but the milder cut has the better savings per error, so it is applied first, and each region takes only one edit.
- **Myopia.** The greedy's first edit, a low-rank cut of `resize_layers.3` (666k parameters), blocks the pair this layer belongs to. The LLM cut the whole pair to width 32 instead (F001 above, 1.42M parameters, the largest single saving).
- **Where to stop.** The greedy spends its budget on MLPs of the early and middle backbone (0.1-0.4% error each), which the LLM had found not to be redundant.

On AbsRel the two stay within 0.0004 of each other and within 0.0006 of the original; at the larger budgets the greedy model's AbsRel is slightly better. The baseline's edits and every screening and verification step are in [`baseline/`](examples/depth_anything_v3/baseline/).

### NAFNet denoising: 16% fewer parameters for 0.055 dB PSNR

A second run used the plugin on [NAFNet](https://github.com/megvii-research/NAFNet) (image restoration U-Net, SIDD real-noise denoising, width 64, ONNX export from Qualcomm AI Hub). Calibration: 640 noisy 256×256 crops from SIDD validation scenes 1-20. Test: 640 crops from the unseen scenes 21-40, scored against the clean ground truth.

| | Original | Optimized |
|---|---|---|
| Parameters | 116M | **97.5M (−15.9%)** |
| MACs (256×256 input) | 63.2G | 61.6G (−2.6%) |
| SIDD test PSNR ↑ | 40.016 dB | 39.961 dB (−0.055 dB) |
| SIDD test SSIM ↑ | 0.9182 | 0.9178 |
| PolyU PSNR ↑ (91 crops, see below) | 36.789 dB | 36.783 dB (−0.006 dB) |
| PolyU SSIM ↑ (91 crops) | 0.9546 | 0.9546 |
| Latency, RTX 3070 Ti | 32.6 ms | 32.0 ms (−1.8%) |
| Latency, CPU (Ryzen 5 5600X) | 703 ms | 700 ms (−0.4%) |
| ONNX file | 465.7 MB | **390.2 MB (−16.2%)** |

![NAFNet denoising: noisy SIDD test crop, original and optimized output, ground truth, difference](examples/nafnet/figures/comparison.jpg)

*Columns: noisy SIDD test crop, original output, optimized output, clean ground truth, absolute difference between the two outputs in 8-bit levels (mean 0.85). PSNR per crop in brackets. Chosen by rule: of the 10% most detailed test crops, the one with the median PSNR change (−0.03 dB).*

What the LLM found (12 edits; details and reasoning for all findings in the [study report](examples/nafnet/study/report.md)):

- **The redundancy sits in the 16×16 middle stack**, which holds about 80% of the parameters. The first branch of middle blocks 4 and 6 can be removed outright (8.4M parameters).
- **The channel attention degenerates into a constant deep in the network.** In the late middle blocks the attention convs (1M parameters each) barely depend on the image and work at rank 4-16. In the early middle blocks they still work at rank 32-64. Together that saves another 10M parameters.
- **Everything that processes full-resolution pixels is close to full rank.** NAFNet's SimpleGate multiplies two activations, which amplifies approximation errors. Low-rank 1×1 convs and removing encoder/decoder blocks were too expensive.

Notes: denoisers need much tighter limits than the defaults, because the output is the input plus a small predicted residual. Before optimizing, the LLM related global error to PSNR on calibration scenes (0.45% ≈ 0.1 dB) and set the limits in `study.json` to 0.2% per finding and 0.45% combined. That prediction held: 0.32% held-out error, −0.055 dB on the test scenes. The test set was evaluated only once, at the end. The saved parameters are in the low-resolution middle stack, so compute and latency barely change.

[PolyU](https://github.com/csjunxu/PolyU-Real-World-Noisy-Images-Dataset) checks that the optimized model is not overfitted to its calibration data: other scenes and other cameras (five DSLR and mirrorless models instead of SIDD's smartphones). It is not a full PolyU benchmark of NAFNet. Because of the fixed 256×256 input, each 512×512 crop is denoised as 9 overlapping tiles, and 9 of the 100 crops are left out because the original model already fails on them (dark, flat tiles; the optimized model fails on the same ones). On the remaining 91 crops the optimized model stays within 0.006 dB of the original, which improves on the noisy input by 1.0 dB.

## Model downloads

| Model | Format | Download |
|---|---|---|
| Depth Anything 3 Small, smol (18.5M parameters, depth output only, fixed 378×504 input) | ONNX, fp32 | [GavGuile/smolanything-depth-anything-3-small](https://huggingface.co/GavGuile/smolanything-depth-anything-3-small) |
| NAFNet SIDD denoising, smol (97.5M parameters, fixed 256×256 input) | ONNX, fp32 | [GavGuile/smolanything-nafnet-denoise](https://huggingface.co/GavGuile/smolanything-nafnet-denoise) |

Each optimized model is published under the license of its original (Apache-2.0 for Depth Anything 3 Small, MIT for NAFNet), with credit to the original authors. The model cards describe the required preprocessing and the differences to the original.

## How it works

1. **Load and analyze** (`smol analyze`): fix the input shapes from the calibration data, constant-fold, and split the graph into small **regions** found from structure alone: linear ops, linear pairs (linear → elementwise → linear, e.g. a transformer MLP or conv → ReLU → conv) and residual branches. For each region the report lists signals: weight and output ranks, channel importance, input coverage, branch ablation error.
2. **Decide** (the LLM, `optimize` skill): read the report and `context.md` (what the model does, which outputs matter), form hypotheses, and screen candidates: remove a branch, reduce a pair's hidden width, or make a linear op low-rank.
3. **Fit and verify** (`smol fit`, `smol apply`): the replacement's weights are fitted in closed form (ridge least squares) to reproduce the region's original outputs, using inputs from the already-modified model so that every edit also compensates earlier ones. An edit is accepted only if the error of the whole model (relative L2 against the original outputs) stays within the limits: by default 1% per edit and 3% for all edits combined.
4. **Finalize** (`smol finalize`): refit all edits upstream-first, check the combined result on held-out data, run the user's own evaluation command (e.g. accuracy against ground truth), and write `optimized.onnx`.

Everything is recorded in `report.md` (findings with evidence and reasoning, experiment log) and `edits.json` (a replayable edit log), both versioned with git. The [`optimize` skill](skills/optimize/SKILL.md) describes how the LLM works through a study.

## Limitations

- **Fixed input shapes.** The optimized model accepts only the input shape of the calibration data (378×504 for DA3, 256×256 for NAFNet).
- **Three structured replacements:** remove a residual branch, reduce the hidden width of a linear pair, make a linear op low-rank. No quantization, no unstructured sparsity, no retraining.
- **Partial coverage.** Regions are found for 2-D `Conv`, `MatMul` and `Gemm`. Other ops, attention heads and widths behind gated units (NAFNet's SimpleGate) stay unchanged. The network map in the report shows how much of a model is covered.
- **Fewer parameters are not always faster.** NAFNet's savings sit in its 16×16 middle stack, so its latency did not change.
- **Two architectures so far.** The core contains no model-specific code and is tested on small generated models, but real results exist for a ViT with a DPT head (DA3) and a convolutional U-Net (NAFNet) only.
- **Findings hold for the calibration data.** DA3 was calibrated on indoor scenes, NAFNet on SIDD smartphone noise. Independent test sets (DIODE outdoor scenes, PolyU camera noise) showed no additional loss, but other data can behave differently.
- **The decisions need Claude Code.** `smol` itself runs without it.

## Install as a Claude Code plugin

This repository is a Claude Code plugin and its own marketplace. Requires [uv](https://docs.astral.sh/uv/) (an NVIDIA GPU is used automatically when available).

Runs on Linux (x86_64, aarch64), Windows (x64) and macOS (Apple Silicon, macOS 14 or later); CI tests all three. An NVIDIA GPU is used on Linux and Windows when available, everything else runs on the CPU. On Windows, the command is `bin/smol` in Git Bash (the shell Claude Code uses there) and `bin\smol.cmd` in cmd.exe or PowerShell. Intel Macs and Windows on ARM are not supported, because ONNX Runtime publishes no matching packages.

```
/plugin marketplace add gavguile/SmolAnything
/plugin install smolanything@smolanything
```

## Usage

In Claude Code, with the plugin enabled:

1. Ask to set up a study for your model (the `setup-study` skill). You need the `.onnx` model and calibration data: one `<input_name>.npy` per model input, axis 0 = samples, already preprocessed. A few hundred samples are enough. If you only have raw files (e.g. a folder of images), Claude writes the conversion script with you.
2. Ask to optimize it (the `optimize` skill). Claude reads the report, screens candidates, applies verified simplifications, and records every finding with its reasoning in `report.md`.
3. The result: `report.md` (findings, evidence, combined result), `edits.json` (replayable edit log) and `optimized.onnx`.

**Time and cost:** a study takes about 1.5 hours on a desktop GPU (RTX 3070 Ti). All example studies ran with Claude Opus 5.5 at medium effort. The whole NAFNet session, including data preparation, took 95 minutes and 61 requests: about 5.0M input tokens (98% of them read from the prompt cache) and 33k output tokens. The DA3 study took about 90 minutes. The first `smol` call sets up a 2.9 GB Python environment (2.2 GB of it CUDA libraries).

The skills drive the command-line tool `smol`, which can also be used directly:

```sh
smol init <study> --model model.onnx --calibration calib/   # create a study
smol analyze <study>                     # base model, regions, signals → report sections 1-3
smol fit <study> R042 width=256,512,768  # screen replacements (changes nothing)
smol fit <study> R042 width=512 --full   # verify on the full search split
smol apply <study> R042 width=512 --finding F003
smol evaluate <study>                    # current global error and savings
smol undo <study> E003                   # remove an edit and all later ones
smol finalize <study>                    # held-out check, optimized.onnx, report section 5
```

Replacements: `remove` (residual branch), `width=<k>` (hidden width of a linear pair), `rank=<r>` (low-rank linear op).

## Reproduce the Depth Anything 3 example

```sh
uv sync
uv run --group examples examples/depth_anything_v3/download_model.py   # ONNX model -> examples/depth_anything_v3/models/
uv run --group examples examples/depth_anything_v3/download_nyu.py     # NYUv2 (~3 GB) -> examples/depth_anything_v3/data/
uv run --group examples examples/depth_anything_v3/evaluate.py         # original model vs. ground truth
bin/smol analyze examples/depth_anything_v3/study                       # rebuild the cache for the committed study
bin/smol finalize examples/depth_anything_v3/study                      # replay edits.json, write optimized.onnx
uv run --group examples examples/depth_anything_v3/make_figure.py      # the comparison figure above
uv run --group examples examples/depth_anything_v3/download_diode.py   # DIODE validation set (2.6 GB) -> examples/depth_anything_v3/data/diode/
uv run --group examples examples/depth_anything_v3/evaluate_diode.py --model examples/depth_anything_v3/study/optimized.onnx   # independent test set
uv run --group examples examples/depth_anything_v3/benchmark.py       # latency on the GPU and the CPU
```

`calibrate_limits.py` reproduces the sweep of 79 single edits behind the default limits (results in `study/calibration.json`): every edit with up to 1% global error changed NYUv2 AbsRel by at most 0.001, and up to 3% global error the change stayed below 0.005.

The greedy baseline (about 50 minutes on an RTX 3070 Ti):

```sh
bin/smol analyze examples/depth_anything_v3/baseline   # rebuild the cache for the committed baseline
uv run --group examples examples/depth_anything_v3/greedy_baseline.py --checkpoints 0.0061,0.0109,0.0161   # AbsRel of the committed edits
```

To rerun the greedy search itself, empty `baseline/edits.json` (`{"version": 1, "edits": []}`), delete `baseline/greedy.json` and run `greedy_baseline.py` without arguments.

## Reproduce the NAFNet example

```sh
uv sync
uv run --group examples examples/nafnet/download_model.py   # Qualcomm AI Hub ONNX export (v0.68.0) -> examples/nafnet/models/
uv run --group examples examples/nafnet/download_sidd.py    # SIDD validation crops (~315 MB) -> examples/nafnet/data/
uv run --group examples examples/nafnet/evaluate.py         # original model: PSNR 40.016 dB
bin/smol analyze examples/nafnet/study                       # rebuild the cache for the committed study
bin/smol finalize examples/nafnet/study                      # replay edits.json, write optimized.onnx
uv run --group examples examples/nafnet/make_figure.py      # the comparison figure above
uv run --group examples examples/nafnet/download_polyu.py   # PolyU crops (~4 MB) -> examples/nafnet/data/polyu/
uv run --group examples examples/nafnet/evaluate_polyu.py --model examples/nafnet/study/optimized.onnx   # independent test set
```

`calibrate_limits.py` relates global error to PSNR loss on the calibration scenes (how the study's limits were chosen); `benchmark.py` measures latency.

## Layout

- `.claude-plugin/`, `skills/`, `bin/smol` (`bin/smol.cmd` on Windows), `src/smolanything/`: the plugin (manifests, LLM skills, command-line tool, Python package).
- `examples/`: model-specific examples (download scripts, evaluation, studies).
- `tests/`: unit tests on small ONNX models generated in code.

## Development

Python 3.13 is pinned in `.python-version`. Always use uv:

```sh
uv sync                    # set up the environment
uv run pytest              # tests
bin/smol --version          # the plugin's command-line tool
claude plugin validate --strict .
```

Add dependencies with `uv add ...` (example-only ones with `uv add --group examples ...`).

## Releases

The version lives in `.claude-plugin/plugin.json` and `pyproject.toml` (a test checks they match).

1. Bump the version in both files and commit.
2. `claude plugin tag --push` creates and pushes the tag `smolanything--v<version>`.

## License

MIT, see [LICENSE](LICENSE).

SmolAnything is an independent project. It is not affiliated with Hugging Face (SmolLM, SmolVLM, smolagents) or with the authors of Depth Anything or NAFNet.
