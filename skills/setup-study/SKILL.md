---
name: setup-study
description: Set up a pruning study for an ONNX model - create the study directory with `smol init`, check the calibration data, configure evaluated outputs and an optional evaluation command, and write context.md with the user. Use when the user wants to start optimizing, pruning, compressing or analyzing an ONNX model with LLM-assisted pruning.
---

# Set up a pruning study

A study is a directory that holds everything for optimizing one ONNX model: `study.json`, `context.md`, `report.md` and `edits.json`. The command-line tool `smol` does all computation. It is on the PATH while this plugin is enabled (in a checkout of the plugin repository, use `bin/smol`).

## Steps

1. **Collect the inputs from the user.**
   - The ONNX model path (external data files next to it are fine).
   - The calibration directory: one `<input_name>.npy` per model input. Axis 0 is the sample axis, all other axes must match the model input, and the data must already be preprocessed exactly as the model expects. A few hundred samples are enough because every fit is local (each token or pixel is one data point). If the user only has raw data (a folder of images, audio files, text, …), create the files with them in step 2.
   - Where the study directory should live. Suggest a directory next to the model, e.g. `<model dir>/study`.

2. **Create the calibration data, if the user only has raw data.** Write a short conversion script together with the user, e.g. `make_calibration.py` next to the study, so the data can be regenerated:
   - Find out the exact preprocessing the model expects: input names, shapes and dtype from the ONNX file; resizing, cropping, channel order, layout, value range and normalization from the model card, the export code or the user. Ask when it is not documented; do not guess.
   - Read the raw files, apply exactly that preprocessing, and save one `<input_name>.npy` per input (axis 0 = samples, dtype of the model input).
   - Pick a few hundred samples that represent real use. Data with ground truth for the evaluation command (step 6) must be separate samples, never the calibration samples.
   - Run the original model on a few samples and check with the user that the outputs make sense (plausible classes, depth maps, denoised images, …). Wrong preprocessing is the most common mistake, and it makes every later finding meaningless.

3. **Check the calibration data before creating anything.** Inspect the model inputs and the `.npy` files with a short Python snippet (`uv run python -c ...` works in the plugin repository; otherwise any Python with `onnx` and `numpy`). Every model input needs a file, all files need the same number of samples, and the shapes must match the model input (dynamic dimensions are fixed from the data). Tell the user what you found.

4. **Create the study:** `smol init <study> --model <model.onnx> --calibration <dir>`.

5. **Choose the evaluated outputs.** List the model outputs and ask which ones matter. Outputs that are side products (e.g. camera parameters next to a depth map) should usually be left out, because the global error is the maximum over all evaluated outputs. Write them into `study.json` as `"outputs": [...]`.

6. **Optional evaluation command.** If the user has a task metric with ground truth (accuracy, AbsRel, PSNR, …), set `"evaluate"` in `study.json` to a shell command with `{model}` where the model path goes. It runs in the study directory, and its standard output is copied into the report by `smol finalize`, for both the original and the optimized model. Run it once on the original model to make sure it works.

7. **Write `context.md` together with the user.** Short and factual:
   - what the model does and what the outputs mean,
   - what "accurate" means for this user (which errors matter, which don't),
   - known architecture facts (backbone, heads, special parts),
   - anything that should not be touched, and why.
   This file is how the optimizing LLM understands the model beyond the graph, so ask about things that are not obvious from node names.

8. **Run `smol analyze <study>`.** It builds the base model (fixed shapes, constant folding, folding of per-channel scales and BatchNorm), finds the regions, runs the analysis and writes report sections 1-3. Check section 1: the simplification must not change outputs (max difference around 1e-5 or below), and the network map should cover most parameters.

9. **Commit the study** if it lives in a git repository: `study.json`, `context.md`, `report.md`, `edits.json`, `.gitignore`. The `.smol/` cache and `.onnx` files are ignored automatically.

Then suggest the `optimize` skill to start finding and applying simplifications.
