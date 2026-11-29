# LLMAssistedPruning

Pruning neural networks with LLM assistance.

The project combines:

- **Analysis tools**: inspect weights, activations, and sensitivity to find pruning candidates.
- **Skills**: reusable LLM workflows (e.g. Claude Code skills) that drive the analysis and decide what to prune.
- **Direct weight editing**: let the LLM apply pruning and weight changes, then check the effect.

## Layout

- `design_doc/`: design notes and plans.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.13 is pinned in `.python-version`.

```sh
uv sync
```

Run everything with `uv run ...`, and add dependencies with `uv add ...`.
