# Pruning report: model.onnx

## 1. Overview

<!-- lap:begin 1 -->
- **Model:** `examples/depth_anything_v3/models/onnx/model.onnx` (sha256 `239d05034e06`)
- **Calibration:** `examples/depth_anything_v3/data/calibration`, 795 samples → search 636 / held-out 159 / quick 64 (sha256 `58a3cef21ef1`)
- **Evaluated outputs:** `predicted_depth`
- **Base model:** onnxsim (constant folding), 24 scale/BatchNorm ops folded, 2607 → 1025 nodes, max output difference 3.174e-06
- **Execution:** GPU (CUDA) · **Tool:** lap 0.1.0 (commit 7b5f45e)
- **Limits:** error increase per finding ≤ 0.5% (search split); combined ≤ 2% (held-out split). Global error = mean relative L2 error of the evaluated outputs against the original model, max over outputs.
- **Applied edits:** 0
- **Not evaluated:** outputs `confidence`, `extrinsics`, `intrinsics`. 1.19M parameters (4.61%) only serve these outputs; regions there are marked `not evaluated` and cannot be edited. `prune_unevaluated_outputs: true` in study.json makes `lap finalize` export only the evaluated outputs (enabled).

|  | Base | Current | Saved |
|---|---|---|---|
| Parameters | 25.8M | 25.8M | 0 (0%) |
| MACs | 37.4G | 37.4G | 0 (0%) |
| Global error, search split | 0 | 0% |  |
<!-- lap:end 1 -->

## 2. Network map

<!-- lap:begin 2 -->
138 regions: 84 linear, 23 pairs, 31 branches. Linear regions hold 88.5% of all parameters.

Replacements: `remove` (branch), `width=<k>` or `width=@<file>` (pair), `rank=<r>` (linear).

| ID | Level | Main node | Ops | Params | Status |
|---|---|---|---|---|---|
| R001 | linear | `/backbone/patch_embed/proj/Conv` | Conv | 226k | available |
| R002 | linear | `/backbone/blocks.0/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R003 | linear | `/backbone/blocks.0/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R004 | branch | `/backbone/blocks.0/attn/qkv/MatMul` | 18 nodes, 2 linear | 591k | available |
| R005 | linear | `/backbone/blocks.0/mlp/fc1/MatMul` | MatMul+Add | 591k | available |
| R006 | linear | `/backbone/blocks.0/mlp/fc2/MatMul` | MatMul+Add | 590k | available |
| R007 | pair | `/backbone/blocks.0/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | available |
| R008 | branch | `/backbone/blocks.0/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | available |
| R009 | linear | `/backbone/blocks.1/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R010 | linear | `/backbone/blocks.1/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R011 | branch | `/backbone/blocks.1/attn/qkv/MatMul` | 18 nodes, 2 linear | 591k | available |
| R012 | linear | `/backbone/blocks.1/mlp/fc1/MatMul` | MatMul+Add | 591k | available |
| R013 | linear | `/backbone/blocks.1/mlp/fc2/MatMul` | MatMul+Add | 590k | available |
| R014 | pair | `/backbone/blocks.1/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | available |
| R015 | branch | `/backbone/blocks.1/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | available |
| R016 | linear | `/backbone/blocks.2/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R017 | linear | `/backbone/blocks.2/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R018 | branch | `/backbone/blocks.2/attn/qkv/MatMul` | 18 nodes, 2 linear | 591k | available |
| R019 | linear | `/backbone/blocks.2/mlp/fc1/MatMul` | MatMul+Add | 591k | available |
| R020 | linear | `/backbone/blocks.2/mlp/fc2/MatMul` | MatMul+Add | 590k | available |
| R021 | pair | `/backbone/blocks.2/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | available |
| R022 | branch | `/backbone/blocks.2/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | available |
| R023 | linear | `/backbone/blocks.3/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R024 | linear | `/backbone/blocks.3/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R025 | branch | `/backbone/blocks.3/attn/qkv/MatMul` | 18 nodes, 2 linear | 591k | available |
| R026 | linear | `/backbone/blocks.3/mlp/fc1/MatMul` | MatMul+Add | 591k | available |
| R027 | linear | `/backbone/blocks.3/mlp/fc2/MatMul` | MatMul+Add | 590k | available |
| R028 | pair | `/backbone/blocks.3/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | available |
| R029 | branch | `/backbone/blocks.3/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | available |
| R030 | linear | `/backbone/blocks.4/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R031 | linear | `/backbone/blocks.4/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R032 | branch | `/backbone/blocks.4/attn/qkv/MatMul` | 54 nodes, 2 linear | 591k | available |
| R033 | linear | `/backbone/blocks.4/mlp/fc1/MatMul` | MatMul+Add | 591k | available |
| R034 | linear | `/backbone/blocks.4/mlp/fc2/MatMul` | MatMul+Add | 590k | available |
| R035 | pair | `/backbone/blocks.4/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | available |
| R036 | branch | `/backbone/blocks.4/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | available |
| R037 | linear | `/backbone/blocks.5/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R038 | linear | `/backbone/blocks.5/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R039 | branch | `/backbone/blocks.5/attn/qkv/MatMul` | 54 nodes, 2 linear | 591k | available |
| R040 | linear | `/backbone/blocks.5/mlp/fc1/MatMul` | MatMul+Add | 591k | available |
| R041 | linear | `/backbone/blocks.5/mlp/fc2/MatMul` | MatMul+Add | 590k | available |
| R042 | pair | `/backbone/blocks.5/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | available |
| R043 | branch | `/backbone/blocks.5/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | available |
| R044 | linear | `/backbone/blocks.6/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R045 | linear | `/head/projects.0/Conv` | Conv | 36.9k | available |
| R046 | linear | `/head/layer1_rn/Conv` | Conv | 27.6k | available |
| R047 | linear | `/backbone/blocks.6/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R048 | linear | `/head/refinenet1/resConfUnit1/conv1/Conv` | Conv | 36.9k | available |
| R049 | branch | `/backbone/blocks.6/attn/qkv/MatMul` | 54 nodes, 2 linear | 591k | available |
| R050 | linear | `/head/refinenet1/resConfUnit1/conv2/Conv` | Conv | 36.9k | available |
| R051 | pair | `/head/refinenet1/resConfUnit1/conv1/Conv` | Conv → elementwise → Conv | 73.9k | available |
| R052 | branch | `/head/refinenet1/resConfUnit1/conv1/Conv` | 4 nodes, 2 linear | 73.9k | available |
| R053 | linear | `/backbone/blocks.6/mlp/fc1/MatMul` | MatMul+Add | 591k | available |
| R054 | linear | `/backbone/blocks.6/mlp/fc2/MatMul` | MatMul+Add | 590k | available |
| R055 | pair | `/backbone/blocks.6/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | available |
| R056 | branch | `/backbone/blocks.6/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | available |
| R057 | linear | `/backbone/blocks.7/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R058 | linear | `/backbone/blocks.7/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R059 | branch | `/backbone/blocks.7/attn/qkv/MatMul` | 54 nodes, 2 linear | 591k | available |
| R060 | linear | `/backbone/blocks.7/mlp/fc1/MatMul` | MatMul+Add | 591k | available |
| R061 | linear | `/backbone/blocks.7/mlp/fc2/MatMul` | MatMul+Add | 590k | available |
| R062 | pair | `/backbone/blocks.7/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | available |
| R063 | branch | `/backbone/blocks.7/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | available |
| R064 | linear | `/backbone/blocks.8/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R065 | linear | `/head/projects.1/Conv` | Conv | 73.8k | available |
| R066 | linear | `/head/layer2_rn/Conv` | Conv | 55.3k | available |
| R067 | linear | `/head/refinenet2/resConfUnit1/conv1/Conv` | Conv | 36.9k | available |
| R068 | linear | `/head/refinenet2/resConfUnit1/conv2/Conv` | Conv | 36.9k | available |
| R069 | pair | `/head/refinenet2/resConfUnit1/conv1/Conv` | Conv → elementwise → Conv | 73.9k | available |
| R070 | branch | `/head/refinenet2/resConfUnit1/conv1/Conv` | 4 nodes, 2 linear | 73.9k | available |
| R071 | linear | `/backbone/blocks.8/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R072 | branch | `/backbone/blocks.8/attn/qkv/MatMul` | 54 nodes, 2 linear | 591k | available |
| R073 | linear | `/backbone/blocks.8/mlp/fc1/MatMul` | MatMul+Add | 591k | available |
| R074 | linear | `/backbone/blocks.8/mlp/fc2/MatMul` | MatMul+Add | 590k | available |
| R075 | pair | `/backbone/blocks.8/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | available |
| R076 | branch | `/backbone/blocks.8/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | available |
| R077 | linear | `/backbone/blocks.9/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R078 | linear | `/backbone/blocks.9/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R079 | branch | `/backbone/blocks.9/attn/qkv/MatMul` | 54 nodes, 2 linear | 591k | available |
| R080 | linear | `/backbone/blocks.9/mlp/fc1/MatMul` | MatMul+Add | 591k | available |
| R081 | linear | `/backbone/blocks.9/mlp/fc2/MatMul` | MatMul+Add | 590k | available |
| R082 | pair | `/backbone/blocks.9/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | available |
| R083 | branch | `/backbone/blocks.9/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | available |
| R084 | linear | `/backbone/blocks.10/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R085 | linear | `/head/projects.2/Conv` | Conv | 148k | available |
| R086 | linear | `/backbone/blocks.10/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R087 | branch | `/backbone/blocks.10/attn/qkv/MatMul` | 54 nodes, 2 linear | 591k | available |
| R088 | linear | `/backbone/blocks.10/mlp/fc1/MatMul` | MatMul+Add | 591k | available |
| R089 | linear | `/backbone/blocks.10/mlp/fc2/MatMul` | MatMul+Add | 590k | available |
| R090 | pair | `/backbone/blocks.10/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | available |
| R091 | branch | `/backbone/blocks.10/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | available |
| R092 | linear | `/backbone/blocks.11/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R093 | linear | `/backbone/blocks.11/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R094 | branch | `/backbone/blocks.11/attn/qkv/MatMul` | 54 nodes, 2 linear | 591k | available |
| R095 | linear | `/backbone/blocks.11/mlp/fc1/MatMul` | MatMul+Add | 591k | available |
| R096 | linear | `/backbone/blocks.11/mlp/fc2/MatMul` | MatMul+Add | 590k | available |
| R097 | pair | `/backbone/blocks.11/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | available |
| R098 | branch | `/backbone/blocks.11/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | available |
| R099 | linear | `/cam_dec/backbone/backbone.0/Gemm` | Gemm | 591k | not evaluated |
| R100 | linear | `/head/projects.3/Conv` | Conv | 295k | available |
| R101 | linear | `/cam_dec/backbone/backbone.2/Gemm` | Gemm | 591k | not evaluated |
| R102 | pair | `/cam_dec/backbone/backbone.0/Gemm` | Gemm → elementwise → Gemm | 1.18M | not evaluated |
| R103 | linear | `/cam_dec/fc_t/Gemm` | Gemm | 2.31k | not evaluated |
| R104 | linear | `/cam_dec/fc_qvec/Gemm` | Gemm | 3.08k | not evaluated |
| R105 | linear | `/cam_dec/fc_fov/fc_fov.0/Gemm` | Gemm | 1.54k | not evaluated |
| R106 | linear | `/head/resize_layers.3/Conv` | Conv | 1.33M | available |
| R107 | linear | `/head/layer4_rn/Conv` | Conv | 221k | available |
| R108 | pair | `/head/resize_layers.3/Conv` | Conv → Conv | 1.55M | available |
| R109 | linear | `/head/refinenet4/resConfUnit2/conv1/Conv` | Conv | 36.9k | available |
| R110 | linear | `/head/refinenet4/resConfUnit2/conv2/Conv` | Conv | 36.9k | available |
| R111 | pair | `/head/refinenet4/resConfUnit2/conv1/Conv` | Conv → elementwise → Conv | 73.9k | available |
| R112 | branch | `/head/refinenet4/resConfUnit2/conv1/Conv` | 4 nodes, 2 linear | 73.9k | available |
| R113 | linear | `/head/refinenet4/out_conv/Conv` | Conv | 4.16k | available |
| R114 | linear | `/head/layer3_rn/Conv` | Conv | 111k | available |
| R115 | linear | `/head/refinenet3/resConfUnit1/conv1/Conv` | Conv | 36.9k | available |
| R116 | linear | `/head/refinenet3/resConfUnit1/conv2/Conv` | Conv | 36.9k | available |
| R117 | pair | `/head/refinenet3/resConfUnit1/conv1/Conv` | Conv → elementwise → Conv | 73.9k | available |
| R118 | branch | `/head/refinenet3/resConfUnit1/conv1/Conv` | 4 nodes, 2 linear | 73.9k | available |
| R119 | linear | `/head/refinenet3/resConfUnit2/conv1/Conv` | Conv | 36.9k | available |
| R120 | linear | `/head/refinenet3/resConfUnit2/conv2/Conv` | Conv | 36.9k | available |
| R121 | pair | `/head/refinenet3/resConfUnit2/conv1/Conv` | Conv → elementwise → Conv | 73.9k | available |
| R122 | branch | `/head/refinenet3/resConfUnit2/conv1/Conv` | 4 nodes, 2 linear | 73.9k | available |
| R123 | linear | `/head/refinenet3/out_conv/Conv` | Conv | 4.16k | available |
| R124 | linear | `/head/refinenet2/resConfUnit2/conv1/Conv` | Conv | 36.9k | available |
| R125 | linear | `/head/refinenet2/resConfUnit2/conv2/Conv` | Conv | 36.9k | available |
| R126 | pair | `/head/refinenet2/resConfUnit2/conv1/Conv` | Conv → elementwise → Conv | 73.9k | available |
| R127 | branch | `/head/refinenet2/resConfUnit2/conv1/Conv` | 4 nodes, 2 linear | 73.9k | available |
| R128 | linear | `/head/refinenet2/out_conv/Conv` | Conv | 4.16k | available |
| R129 | linear | `/head/refinenet1/resConfUnit2/conv1/Conv` | Conv | 36.9k | available |
| R130 | linear | `/head/refinenet1/resConfUnit2/conv2/Conv` | Conv | 36.9k | available |
| R131 | pair | `/head/refinenet1/resConfUnit2/conv1/Conv` | Conv → elementwise → Conv | 73.9k | available |
| R132 | branch | `/head/refinenet1/resConfUnit2/conv1/Conv` | 4 nodes, 2 linear | 73.9k | available |
| R133 | linear | `/head/refinenet1/out_conv/Conv` | Conv | 4.16k | available |
| R134 | linear | `/head/output_conv1/Conv` | Conv | 18.5k | available |
| R135 | pair | `/head/refinenet1/out_conv/Conv` | Conv → Conv | 22.6k | available |
| R136 | linear | `/head/output_conv2/output_conv2.0/Conv` | Conv | 9.25k | available |
| R137 | linear | `/head/output_conv2/output_conv2.2/Conv` | Conv | 66 | available |
| R138 | pair | `/head/output_conv2/output_conv2.0/Conv` | Conv → elementwise → Conv | 9.31k | available |
<!-- lap:end 2 -->

## 3. Per-region analysis

<!-- lap:begin 3 -->
Computed on the base model, quick subset. See the legend under each table.

### Linear ops

| ID | Node | Params | Weight rank | Output rank | Input coverage |
|---|---|---|---|---|---|
| R001 | `/backbone/patch_embed/proj/Conv` | 226k | 189/384 | 96/384 | 0.667 |
| R002 | `/backbone/blocks.0/attn/qkv/MatMul` | 444k | 293/384 | 85/1152 | 0.341 |
| R003 | `/backbone/blocks.0/attn/proj/MatMul` | 148k | 253/384 | 75/384 | 0.26 |
| R005 | `/backbone/blocks.0/mlp/fc1/MatMul` | 591k | 327/384 | 104/1536 | 0.375 |
| R006 | `/backbone/blocks.0/mlp/fc2/MatMul` | 590k | 322/384 | 135/384 | 0.49 |
| R009 | `/backbone/blocks.1/attn/qkv/MatMul` | 444k | 347/384 | 150/1152 | 0.607 |
| R010 | `/backbone/blocks.1/attn/proj/MatMul` | 148k | 310/384 | 178/384 | 0.578 |
| R012 | `/backbone/blocks.1/mlp/fc1/MatMul` | 591k | 354/384 | 240/1536 | 0.773 |
| R013 | `/backbone/blocks.1/mlp/fc2/MatMul` | 590k | 339/384 | 290/384 | 0.788 |
| R016 | `/backbone/blocks.2/attn/qkv/MatMul` | 444k | 326/384 | 150/1152 | 0.695 |
| R017 | `/backbone/blocks.2/attn/proj/MatMul` | 148k | 267/384 | 154/384 | 0.565 |
| R019 | `/backbone/blocks.2/mlp/fc1/MatMul` | 591k | 355/384 | 247/1536 | 0.836 |
| R020 | `/backbone/blocks.2/mlp/fc2/MatMul` | 590k | 341/384 | 291/384 | 0.844 |
| R023 | `/backbone/blocks.3/attn/qkv/MatMul` | 444k | 337/384 | 148/1152 | 0.714 |
| R024 | `/backbone/blocks.3/attn/proj/MatMul` | 148k | 274/384 | 160/384 | 0.607 |
| R026 | `/backbone/blocks.3/mlp/fc1/MatMul` | 591k | 357/384 | 266/1536 | 0.872 |
| R027 | `/backbone/blocks.3/mlp/fc2/MatMul` | 590k | 344/384 | 293/384 | 0.867 |
| R030 | `/backbone/blocks.4/attn/qkv/MatMul` | 444k | 333/384 | 192/1152 | 0.841 |
| R031 | `/backbone/blocks.4/attn/proj/MatMul` | 148k | 254/384 | 148/384 | 0.594 |
| R033 | `/backbone/blocks.4/mlp/fc1/MatMul` | 591k | 347/384 | 234/1536 | 0.849 |
| R034 | `/backbone/blocks.4/mlp/fc2/MatMul` | 590k | 342/384 | 296/384 | 0.857 |
| R037 | `/backbone/blocks.5/attn/qkv/MatMul` | 444k | 341/384 | 224/1152 | 0.857 |
| R038 | `/backbone/blocks.5/attn/proj/MatMul` | 148k | 252/384 | 145/384 | 0.742 |
| R040 | `/backbone/blocks.5/mlp/fc1/MatMul` | 591k | 352/384 | 247/1536 | 0.852 |
| R041 | `/backbone/blocks.5/mlp/fc2/MatMul` | 590k | 350/384 | 308/384 | 0.829 |
| R044 | `/backbone/blocks.6/attn/qkv/MatMul` | 444k | 345/384 | 231/1152 | 0.862 |
| R045 | `/head/projects.0/Conv` | 36.9k | 46/48 | 44/48 | 0.333 |
| R046 | `/head/layer1_rn/Conv` | 27.6k | 61/64 | 49/64 | 0.958 |
| R047 | `/backbone/blocks.6/attn/proj/MatMul` | 148k | 248/384 | 117/384 | 0.57 |
| R048 | `/head/refinenet1/resConfUnit1/conv1/Conv` | 36.9k | 58/64 | 41/64 | 0.875 |
| R050 | `/head/refinenet1/resConfUnit1/conv2/Conv` | 36.9k | 57/64 | 29/64 | 0.812 |
| R053 | `/backbone/blocks.6/mlp/fc1/MatMul` | 591k | 354/384 | 260/1536 | 0.87 |
| R054 | `/backbone/blocks.6/mlp/fc2/MatMul` | 590k | 336/384 | 269/384 | 0.735 |
| R057 | `/backbone/blocks.7/attn/qkv/MatMul` | 444k | 345/384 | 231/1152 | 0.865 |
| R058 | `/backbone/blocks.7/attn/proj/MatMul` | 148k | 243/384 | 105/384 | 0.539 |
| R060 | `/backbone/blocks.7/mlp/fc1/MatMul` | 591k | 355/384 | 264/1536 | 0.872 |
| R061 | `/backbone/blocks.7/mlp/fc2/MatMul` | 590k | 334/384 | 268/384 | 0.645 |
| R064 | `/backbone/blocks.8/attn/qkv/MatMul` | 444k | 344/384 | 222/1152 | 0.846 |
| R065 | `/head/projects.1/Conv` | 73.8k | 92/96 | 84/96 | 0.421 |
| R066 | `/head/layer2_rn/Conv` | 55.3k | 62/64 | 58/64 | 0.896 |
| R067 | `/head/refinenet2/resConfUnit1/conv1/Conv` | 36.9k | 60/64 | 49/64 | 0.953 |
| R068 | `/head/refinenet2/resConfUnit1/conv2/Conv` | 36.9k | 58/64 | 27/64 | 0.875 |
| R071 | `/backbone/blocks.8/attn/proj/MatMul` | 148k | 228/384 | 78/384 | 0.438 |
| R073 | `/backbone/blocks.8/mlp/fc1/MatMul` | 591k | 352/384 | 241/1536 | 0.849 |
| R074 | `/backbone/blocks.8/mlp/fc2/MatMul` | 590k | 318/384 | 214/384 | 0.458 |
| R077 | `/backbone/blocks.9/attn/qkv/MatMul` | 444k | 336/384 | 191/1152 | 0.799 |
| R078 | `/backbone/blocks.9/attn/proj/MatMul` | 148k | 222/384 | 58/384 | 0.286 |
| R080 | `/backbone/blocks.9/mlp/fc1/MatMul` | 591k | 348/384 | 216/1536 | 0.826 |
| R081 | `/backbone/blocks.9/mlp/fc2/MatMul` | 590k | 301/384 | 162/384 | 0.494 |
| R084 | `/backbone/blocks.10/attn/qkv/MatMul` | 444k | 331/384 | 97/1152 | 0.755 |
| R085 | `/head/projects.2/Conv` | 148k | 181/192 | 53/192 | 0.414 |
| R086 | `/backbone/blocks.10/attn/proj/MatMul` | 148k | 208/384 | 32/384 | 0.146 |
| R088 | `/backbone/blocks.10/mlp/fc1/MatMul` | 591k | 337/384 | 138/1536 | 0.747 |
| R089 | `/backbone/blocks.10/mlp/fc2/MatMul` | 590k | 287/384 | 119/384 | 0.251 |
| R092 | `/backbone/blocks.11/attn/qkv/MatMul` | 444k | 326/384 | 139/1152 | 0.695 |
| R093 | `/backbone/blocks.11/attn/proj/MatMul` | 148k | 240/384 | 62/384 | 0.245 |
| R095 | `/backbone/blocks.11/mlp/fc1/MatMul` | 591k | 338/384 | 127/1536 | 0.589 |
| R096 | `/backbone/blocks.11/mlp/fc2/MatMul` | 590k | 272/384 | 42/384 | 0.133 |
| R099 | `/cam_dec/backbone/backbone.0/Gemm` | 591k | 565/768 | 46/768 | 0.069 |
| R100 | `/head/projects.3/Conv` | 295k | 344/384 | 62/384 | 0.361 |
| R101 | `/cam_dec/backbone/backbone.2/Gemm` | 591k | 578/768 | 4/768 | 0.0104 |
| R103 | `/cam_dec/fc_t/Gemm` | 2.31k | 3/3 | 3/3 | 0.00521 |
| R104 | `/cam_dec/fc_qvec/Gemm` | 3.08k | 4/4 | 1/4 | 0.00521 |
| R105 | `/cam_dec/fc_fov/fc_fov.0/Gemm` | 1.54k | 2/2 | 1/2 | 0.00521 |
| R106 | `/head/resize_layers.3/Conv` | 1.33M | 355/384 | 12/384 | 0.159 |
| R107 | `/head/layer4_rn/Conv` | 221k | 62/64 | 5/64 | 0.0312 |
| R109 | `/head/refinenet4/resConfUnit2/conv1/Conv` | 36.9k | 63/64 | 10/64 | 0.203 |
| R110 | `/head/refinenet4/resConfUnit2/conv2/Conv` | 36.9k | 62/64 | 7/64 | 0.234 |
| R113 | `/head/refinenet4/out_conv/Conv` | 4.16k | 47/64 | 21/64 | 0.156 |
| R114 | `/head/layer3_rn/Conv` | 111k | 62/64 | 15/64 | 0.276 |
| R115 | `/head/refinenet3/resConfUnit1/conv1/Conv` | 36.9k | 62/64 | 32/64 | 0.422 |
| R116 | `/head/refinenet3/resConfUnit1/conv2/Conv` | 36.9k | 62/64 | 27/64 | 0.719 |
| R119 | `/head/refinenet3/resConfUnit2/conv1/Conv` | 36.9k | 62/64 | 35/64 | 0.641 |
| R120 | `/head/refinenet3/resConfUnit2/conv2/Conv` | 36.9k | 62/64 | 25/64 | 0.656 |
| R123 | `/head/refinenet3/out_conv/Conv` | 4.16k | 47/64 | 18/64 | 0.422 |
| R124 | `/head/refinenet2/resConfUnit2/conv1/Conv` | 36.9k | 62/64 | 39/64 | 0.719 |
| R125 | `/head/refinenet2/resConfUnit2/conv2/Conv` | 36.9k | 62/64 | 45/64 | 0.734 |
| R128 | `/head/refinenet2/out_conv/Conv` | 4.16k | 49/64 | 23/64 | 0.5 |
| R129 | `/head/refinenet1/resConfUnit2/conv1/Conv` | 36.9k | 61/64 | 39/64 | 0.719 |
| R130 | `/head/refinenet1/resConfUnit2/conv2/Conv` | 36.9k | 61/64 | 37/64 | 0.797 |
| R133 | `/head/refinenet1/out_conv/Conv` | 4.16k | 50/64 | 33/64 | 0.656 |
| R134 | `/head/output_conv1/Conv` | 18.5k | 32/32 | 18/32 | 0.516 |
| R136 | `/head/output_conv2/output_conv2.0/Conv` | 9.25k | 31/32 | 10/32 | 0.531 |
| R137 | `/head/output_conv2/output_conv2.2/Conv` | 66 | 2/2 | 2/2 | 0.375 |

*Weight rank / output rank: singular values needed for 99% of the energy of the weight matrix / of the output activations (low output rank → good `rank=` candidate). Input coverage: same for the input activations, divided by the input width (low → fits are less constrained there).*

### Linear pairs

| ID | First op | Params | Hidden | Channels for 50/90/99% importance | Dead | Gini |
|---|---|---|---|---|---|---|
| R007 | `/backbone/blocks.0/mlp/fc1/MatMul` | 1.18M | 1536 | 390 / 1032 / 1352 | 0 | 0.387 |
| R014 | `/backbone/blocks.1/mlp/fc1/MatMul` | 1.18M | 1536 | 548 / 1230 / 1479 | 0 | 0.215 |
| R021 | `/backbone/blocks.2/mlp/fc1/MatMul` | 1.18M | 1536 | 560 / 1269 / 1500 | 0 | 0.194 |
| R028 | `/backbone/blocks.3/mlp/fc1/MatMul` | 1.18M | 1536 | 596 / 1286 / 1501 | 0 | 0.164 |
| R035 | `/backbone/blocks.4/mlp/fc1/MatMul` | 1.18M | 1536 | 546 / 1261 / 1495 | 0 | 0.209 |
| R042 | `/backbone/blocks.5/mlp/fc1/MatMul` | 1.18M | 1536 | 498 / 1221 / 1480 | 0 | 0.258 |
| R051 | `/head/refinenet1/resConfUnit1/conv1/Conv` | 73.9k | 64 | 19 / 47 / 61 | 0 | 0.318 |
| R055 | `/backbone/blocks.6/mlp/fc1/MatMul` | 1.18M | 1536 | 429 / 1184 / 1475 | 0 | 0.319 |
| R062 | `/backbone/blocks.7/mlp/fc1/MatMul` | 1.18M | 1536 | 342 / 1103 / 1434 | 1 | 0.408 |
| R069 | `/head/refinenet2/resConfUnit1/conv1/Conv` | 73.9k | 64 | 22 / 51 / 61 | 0 | 0.244 |
| R075 | `/backbone/blocks.8/mlp/fc1/MatMul` | 1.18M | 1536 | 320 / 1006 / 1374 | 2 | 0.447 |
| R082 | `/backbone/blocks.9/mlp/fc1/MatMul` | 1.18M | 1536 | 376 / 1128 / 1451 | 0 | 0.372 |
| R090 | `/backbone/blocks.10/mlp/fc1/MatMul` | 1.18M | 1536 | 278 / 827 / 1252 | 5 | 0.535 |
| R097 | `/backbone/blocks.11/mlp/fc1/MatMul` | 1.18M | 1536 | 261 / 816 / 1234 | 8 | 0.554 |
| R102 | `/cam_dec/backbone/backbone.0/Gemm` | 1.18M | 768 | 3 / 10 / 16 | 742 | 0.99 |
| R108 | `/head/resize_layers.3/Conv` | 1.55M | 384 | 42 / 203 / 349 | 0 | 0.624 |
| R111 | `/head/refinenet4/resConfUnit2/conv1/Conv` | 73.9k | 64 | 5 / 25 / 43 | 8 | 0.732 |
| R117 | `/head/refinenet3/resConfUnit1/conv1/Conv` | 73.9k | 64 | 19 / 45 / 59 | 0 | 0.341 |
| R121 | `/head/refinenet3/resConfUnit2/conv1/Conv` | 73.9k | 64 | 16 / 41 / 55 | 2 | 0.412 |
| R126 | `/head/refinenet2/resConfUnit2/conv1/Conv` | 73.9k | 64 | 19 / 44 / 56 | 4 | 0.347 |
| R131 | `/head/refinenet1/resConfUnit2/conv1/Conv` | 73.9k | 64 | 21 / 50 / 61 | 0 | 0.265 |
| R135 | `/head/refinenet1/out_conv/Conv` | 22.6k | 64 | 16 / 52 / 63 | 0 | 0.329 |
| R138 | `/head/output_conv2/output_conv2.0/Conv` | 9.31k | 32 | 4 / 19 / 29 | 0 | 0.582 |

*Importance of a hidden channel = norm of its outgoing weights × RMS of its activation. Few channels holding most importance (high Gini) → good `width=` candidate.*

### Residual branches

| ID | First linear op | Params | Branch / skip norm | Ablation error |
|---|---|---|---|---|
| R004 | `/backbone/blocks.0/attn/qkv/MatMul` | 591k | 0.611 | 22% |
| R008 | `/backbone/blocks.0/mlp/fc1/MatMul` | 1.18M | 0.805 | 17.8% |
| R011 | `/backbone/blocks.1/attn/qkv/MatMul` | 591k | 0.64 | 11.5% |
| R015 | `/backbone/blocks.1/mlp/fc1/MatMul` | 1.18M | 0.672 | 17.4% |
| R018 | `/backbone/blocks.2/attn/qkv/MatMul` | 591k | 0.511 | 10.7% |
| R022 | `/backbone/blocks.2/mlp/fc1/MatMul` | 1.18M | 0.632 | 26.7% |
| R025 | `/backbone/blocks.3/attn/qkv/MatMul` | 591k | 0.596 | 18.6% |
| R029 | `/backbone/blocks.3/mlp/fc1/MatMul` | 1.18M | 0.908 | 21.5% |
| R032 | `/backbone/blocks.4/attn/qkv/MatMul` | 591k | 0.693 | 43.6% |
| R036 | `/backbone/blocks.4/mlp/fc1/MatMul` | 1.18M | 0.405 | 18% |
| R039 | `/backbone/blocks.5/attn/qkv/MatMul` | 591k | 0.777 | 80.9% |
| R043 | `/backbone/blocks.5/mlp/fc1/MatMul` | 1.18M | 0.707 | 22.2% |
| R049 | `/backbone/blocks.6/attn/qkv/MatMul` | 591k | 0.521 | 17.6% |
| R052 | `/head/refinenet1/resConfUnit1/conv1/Conv` | 73.9k | 2.27 | 4.06% |
| R056 | `/backbone/blocks.6/mlp/fc1/MatMul` | 1.18M | 0.872 | 28.5% |
| R059 | `/backbone/blocks.7/attn/qkv/MatMul` | 591k | 0.597 | 23.3% |
| R063 | `/backbone/blocks.7/mlp/fc1/MatMul` | 1.18M | 0.827 | 224% |
| R070 | `/head/refinenet2/resConfUnit1/conv1/Conv` | 73.9k | 2.37 | 3.31% |
| R072 | `/backbone/blocks.8/attn/qkv/MatMul` | 591k | 0.49 | 20.1% |
| R076 | `/backbone/blocks.8/mlp/fc1/MatMul` | 1.18M | 0.617 | 7.63% |
| R079 | `/backbone/blocks.9/attn/qkv/MatMul` | 591k | 0.503 | 15.5% |
| R083 | `/backbone/blocks.9/mlp/fc1/MatMul` | 1.18M | 0.612 | 11.6% |
| R087 | `/backbone/blocks.10/attn/qkv/MatMul` | 591k | 1.48 | 14.8% |
| R091 | `/backbone/blocks.10/mlp/fc1/MatMul` | 1.18M | 0.243 | 4.85% |
| R094 | `/backbone/blocks.11/attn/qkv/MatMul` | 591k | 0.563 | 12.4% |
| R098 | `/backbone/blocks.11/mlp/fc1/MatMul` | 1.18M | 0.5 | 4.19% |
| R112 | `/head/refinenet4/resConfUnit2/conv1/Conv` | 73.9k | 0.654 | 1.41% |
| R118 | `/head/refinenet3/resConfUnit1/conv1/Conv` | 73.9k | 0.364 | 3.7% |
| R122 | `/head/refinenet3/resConfUnit2/conv1/Conv` | 73.9k | 0.244 | 2.34% |
| R127 | `/head/refinenet2/resConfUnit2/conv1/Conv` | 73.9k | 0.303 | 3.58% |
| R132 | `/head/refinenet1/resConfUnit2/conv1/Conv` | 73.9k | 0.509 | 14.3% |

*Ablation error: global error when the branch is removed (quick subset). Low → `remove` candidate.*
<!-- lap:end 3 -->

## 4. Findings

<!-- Written by the LLM. One subsection per finding, never deleted, ranked by potential.
Template:

### F001: <short title>
- Status: proposed | verified | applied | rejected | superseded by F00x
- Region: R0xx (<main node>), replacement: <remove | width=k | rank=r>
- Local error: … · Error increase: … · Saves: … parameters, … MACs
- Confidence: high | medium | low (input coverage …)
- Evidence: <signals from sections 2-3 and experiments>
- Reasoning: <why this chunk can be simplified, in the context of the whole network>
-->

## 5. Combined result

<!-- lap:begin 5 -->
_Not generated yet._
<!-- lap:end 5 -->

## 6. Experiment log

<!-- Written by the LLM. One line per experiment, newest last:
- <date> <session/LLM model> · <command> · <result> · <decision and one-line reason>
-->
