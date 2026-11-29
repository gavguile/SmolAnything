# Model context

## Task

Depth Anything 3 Small: monocular (single-image) depth estimation. The ONNX export also supports multiple views and predicts camera parameters, but this study uses one view per sample.

## Inputs

`pixel_values`, shape 1×1×3×378×504 (batch, views, RGB, height, width). NYUv2 images (640×480, indoor scenes) resized with area interpolation so the longest side is 504 and both sides are multiples of 14 (the ViT patch size), scaled to [0, 1] and normalized with ImageNet mean/std. Calibration data: the 795 labeled NYUv2 training images.

## Outputs

- `predicted_depth` (1×1×378×504): the depth map. **This is the output that matters** and the only evaluated one.
- `confidence`, `extrinsics`, `intrinsics`: side outputs for multi-view use, not evaluated.

Accuracy means relative depth quality: the evaluation command aligns the prediction to ground truth with a per-image median scale (so a global scale change does not matter) and reports AbsRel and δ1 on the 654 NYUv2 test images. The original model reaches AbsRel 0.1071, δ1 0.8821. Small changes in AbsRel (around 0.001) are noticeable in benchmark terms; changes of 0.005 or more are a real quality loss.

## Architecture

- **Backbone:** DINOv2 ViT-S style, 12 transformer blocks, width 384, 6 attention heads of size 64, MLP width 1536 (fc1 → GELU → fc2), LayerScale on both branches (folded into the projections by the loader). Blocks 4-11 use rotary position embeddings and q/k LayerNorms. 973 tokens per image (972 patches + 1 extra token).
- **Head:** DPT-style depth head (`/head/...`): features from four backbone blocks are projected (`projects.*`), resized (`resize_layers.*`), refined in four fusion stages (`refinenet1-4`, each with residual conv units `resConfUnit1/2`), then output convolutions produce depth. `cam_dec` predicts camera parameters (not evaluated).
- The backbone holds most of the parameters (12 × ~1.77M). The head has a few large convolutions, e.g. `resize_layers.3` (1.55M parameters).

## Goal

Find out how much smaller this model can be made while keeping depth quality, and where its redundancy is. A slightly smaller model that is as good or a little better on NYUv2 would be a great result.
