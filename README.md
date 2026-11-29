# LLMAssistedPruning

Pruning neural networks with LLM assistance.

The project combines:

- **Analysis tools**: inspect weights, activations, and sensitivity to find pruning candidates.
- **Skills**: reusable LLM workflows (e.g. Claude Code skills) that drive the analysis and decide what to prune.
- **Direct weight editing**: let the LLM apply pruning and weight changes, then check the effect.

## Layout

- `design_doc/`: design notes and plans.
- `examples/`: model-specific examples (download scripts, data, studies).

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.13 is pinned in `.python-version`.

```sh
uv sync
```

Run everything with `uv run ...`, and add dependencies with `uv add ...`.

## Example: Depth Anything 3 Small on NYUv2

The tool itself is model-agnostic. Examples live in `examples/`, each with its own download scripts and data.

```sh
uv run examples/depth_anything_v3/download_model.py   # ONNX model -> examples/depth_anything_v3/models/
uv run examples/depth_anything_v3/download_nyu.py     # NYUv2 (~3 GB) -> examples/depth_anything_v3/data/
uv run examples/depth_anything_v3/evaluate.py         # sanity check: original model vs. ground truth
```
