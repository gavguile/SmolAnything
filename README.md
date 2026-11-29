# LLMAssistedPruning

Pruning neural networks with LLM assistance.

The project combines:

- **Analysis tools**: inspect weights, activations, and sensitivity to find pruning candidates.
- **Skills**: reusable LLM workflows (e.g. Claude Code skills) that drive the analysis and decide what to prune.
- **Direct weight editing**: let the LLM apply pruning and weight changes, then check the effect.

## Layout

- `design_doc/`: [design document](design_doc/design.md) and [implementation plan](design_doc/implementation_plan.md).
- `examples/`: model-specific examples (download scripts, data, studies).

## Install as a Claude Code plugin

This repository is a Claude Code plugin and its own marketplace. Requires [uv](https://docs.astral.sh/uv/) and access to the repository.

```
/plugin install llm-assisted-pruning --marketplace gavguile/LLMAssistedPruning
```

## Usage

In Claude Code, with the plugin enabled:

1. Ask to set up a study for your model (the `setup-study` skill). You need the `.onnx` model and calibration data: one `<input_name>.npy` per model input, axis 0 = samples, already preprocessed. A few hundred samples are enough.
2. Ask to optimize it (the `optimize` skill). Claude reads the report, screens candidates, applies verified simplifications, and records every finding with its reasoning in `report.md`.
3. The result: `report.md` (findings, evidence, combined result), `edits.json` (replayable edit log) and `optimized.onnx`.

The skills drive the command-line tool `lap`, which can also be used directly:

```sh
lap init <study> --model model.onnx --calibration calib/   # create a study
lap analyze <study>                     # base model, regions, signals → report sections 1-3
lap fit <study> R042 width=256,512,768  # screen replacements (changes nothing)
lap fit <study> R042 width=512 --full   # verify on the full search split
lap apply <study> R042 width=512 --finding F003
lap evaluate <study>                    # current global error and savings
lap undo <study> E003                   # remove an edit and all later ones
lap finalize <study>                    # held-out check, optimized.onnx, report section 5
```

Replacements: `remove` (residual branch), `width=<k>` (hidden width of a linear pair), `rank=<r>` (low-rank linear op).

## Development

Python 3.13 is pinned in `.python-version`. Always use uv:

```sh
uv sync                    # set up the environment
uv run pytest              # tests
bin/lap --version          # the plugin's command-line tool
claude plugin validate --strict .
```

Add dependencies with `uv add ...` (example-only ones with `uv add --group examples ...`).

## Releases

The version lives in `.claude-plugin/plugin.json` and `pyproject.toml` (a test checks they match).

1. Bump the version in both files and commit.
2. `claude plugin tag --push` creates and pushes the tag `llm-assisted-pruning--v<version>`.

## Example: Depth Anything 3 Small on NYUv2

The tool itself is model-agnostic. Examples live in `examples/`, each with its own download scripts and data.

```sh
uv run --group examples examples/depth_anything_v3/download_model.py   # ONNX model -> examples/depth_anything_v3/models/
uv run --group examples examples/depth_anything_v3/download_nyu.py     # NYUv2 (~3 GB) -> examples/depth_anything_v3/data/
uv run --group examples examples/depth_anything_v3/evaluate.py         # sanity check: original model vs. ground truth
```

## License

MIT, see [LICENSE](LICENSE).
