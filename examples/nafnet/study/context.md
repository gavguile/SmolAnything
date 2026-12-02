# Model context

## Task

NAFNet (Chen et al., "Simple Baselines for Image Restoration", ECCV 2022), SIDD real-noise denoising variant, width 64. Exported to ONNX (opset 21) by Qualcomm AI Hub ("NAFNet-DeNoise"). Input: a noisy sRGB smartphone photo crop; output: the denoised crop.

## Inputs

`image`, shape 1×3×256×256, RGB, float32 in [0, 1] (8-bit value / 255), no mean/std normalization. Calibration data: 640 noisy 256×256 crops from SIDD validation, scenes 1-20 (32 crops per scene). Scenes 21-40 (640 crops) are held out as the test set for the evaluation command.

## Outputs

- `denoised_image` (1×3×256×256): denoised RGB in [0, 1]. The only output, and the one that matters.

Accuracy means PSNR against the clean SIDD ground truth (output clipped to [0, 1] and rounded to 8 bit). The original model reaches 40.016 dB PSNR / 0.9182 SSIM on the held-out split (NAFNet reports 40.30 dB on the full SIDD val set). Denoising quality is judged in tenths of a dB: a drop of ≤0.05 dB is negligible, ~0.1 dB is the most we want to give up, 0.2 dB or more is a real quality loss. Remember that the model output = input + predicted residual (global skip), so the relative output error looks small even when the denoising residual is damaged; small errors in flat regions are visible as leftover noise.

## Architecture

- U-Net of NAFBlocks, no nonlinear activations (SimpleGate = split channels in half and multiply instead of GELU/ReLU). Intro 3×3 conv 3→64, ending 3×3 conv 64→3, global residual add of the input.
- Encoder: 4 stages with [2, 2, 4, 8] NAFBlocks at widths 64/128/256/512 and resolutions 256/128/64/32. Downsampling: 2×2 stride-2 conv doubling channels.
- Middle: 12 NAFBlocks at width 1024, 16×16 resolution. These hold roughly three quarters of all 116M parameters but little compute (few pixels).
- Decoder: 4 stages with [2, 2, 2, 2] NAFBlocks; upsampling = 1×1 conv (c→2c) + PixelShuffle (DepthToSpace), then additive skip from the encoder.
- NAFBlock (width c), two residual branches:
  1. LayerNorm → 1×1 conv c→2c → 3×3 depthwise conv → SimpleGate (→ c) → Simplified Channel Attention (global average pool → 1×1 conv c→c → multiply) → 1×1 conv c→c → × beta (learned per-channel) → residual add.
  2. LayerNorm → 1×1 conv c→2c → SimpleGate (→ c) → 1×1 conv c→c → × gamma → residual add.
  The LayerNorms are exported as Transpose → LayerNormalization → Transpose. beta/gamma are folded into the last conv by the loader.
- Because SimpleGate multiplies two halves of the expansion conv output, the "hidden width" of a branch is the gate width c (each removed gate unit removes one channel from each half and one input channel of the projection).

## Goal

Find out how much smaller and cheaper this model can be made with at most ~0.1 dB PSNR loss on the held-out SIDD split, and where the redundancy is. The middle blocks are the obvious parameter target; the full-resolution encoder/decoder stages dominate compute (MACs). Nothing is off limits.
