# Pruning report: model.onnx

## 1. Overview

<!-- smol:begin 1 -->
- **Model:** `examples/depth_anything_v3/models/onnx/model.onnx` (sha256 `239d05034e06`)
- **Calibration:** `examples/depth_anything_v3/data/calibration`, 795 samples → search 636 / held-out 159 / quick 64 (sha256 `58a3cef21ef1`)
- **Evaluated outputs:** `predicted_depth`
- **Base model:** onnxsim (constant folding), 24 scale/BatchNorm ops folded, 2607 → 1025 nodes, max output difference 3.174e-06
- **Execution:** GPU (CUDA) · **Tool:** smol 0.2.0 (commit cfc6bbb)
- **Limits:** error increase per finding ≤ 1% (search split); combined ≤ 3% (held-out split) (defaults, calibrated on the DA3 example; set `limits` in study.json to override). Global error = mean relative L2 error of the evaluated outputs against the original model, max over outputs.
- **Applied edits:** 17
- **Not evaluated:** outputs `confidence`, `extrinsics`, `intrinsics`. 1.19M parameters (4.61%) only serve these outputs; regions there are marked `not evaluated` and cannot be edited. `prune_unevaluated_outputs: true` in study.json makes `smol finalize` export only the evaluated outputs (enabled).

|  | Base | Current | Saved |
|---|---|---|---|
| Parameters | 25.8M | 19.7M | 6.06M (23.5%) |
| MACs | 37.6G | 32.8G | 4.83G (12.8%) |
| Global error, search split | 0 | 0.533% |  |
| Global error, held-out split | 0 | 0.56% |  |
<!-- smol:end 1 -->

## 2. Network map

<!-- smol:begin 2 -->
138 regions: 84 linear, 23 pairs, 31 branches. Linear regions hold 88.5% of all parameters.

Replacements: `remove` (branch), `width=<k>` or `width=@<file>` (pair), `rank=<r>` (linear).

| ID | Level | Main node | Ops | Params | Status |
|---|---|---|---|---|---|
| R001 | linear | `/backbone/patch_embed/proj/Conv` | Conv | 226k | available |
| R002 | linear | `/backbone/blocks.0/attn/qkv/MatMul` | MatMul+Add | 444k | edited (E007) |
| R003 | linear | `/backbone/blocks.0/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R004 | branch | `/backbone/blocks.0/attn/qkv/MatMul` | 18 nodes, 2 linear | 591k | unavailable (E007) |
| R005 | linear | `/backbone/blocks.0/mlp/fc1/MatMul` | MatMul+Add | 591k | unavailable (E013) |
| R006 | linear | `/backbone/blocks.0/mlp/fc2/MatMul` | MatMul+Add | 590k | unavailable (E013) |
| R007 | pair | `/backbone/blocks.0/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | edited (E013) |
| R008 | branch | `/backbone/blocks.0/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | unavailable (E013) |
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
| R053 | linear | `/backbone/blocks.6/mlp/fc1/MatMul` | MatMul+Add | 591k | unavailable (E017) |
| R054 | linear | `/backbone/blocks.6/mlp/fc2/MatMul` | MatMul+Add | 590k | unavailable (E017) |
| R055 | pair | `/backbone/blocks.6/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | edited (E017) |
| R056 | branch | `/backbone/blocks.6/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | unavailable (E017) |
| R057 | linear | `/backbone/blocks.7/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R058 | linear | `/backbone/blocks.7/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R059 | branch | `/backbone/blocks.7/attn/qkv/MatMul` | 54 nodes, 2 linear | 591k | available |
| R060 | linear | `/backbone/blocks.7/mlp/fc1/MatMul` | MatMul+Add | 591k | unavailable (E016) |
| R061 | linear | `/backbone/blocks.7/mlp/fc2/MatMul` | MatMul+Add | 590k | unavailable (E016) |
| R062 | pair | `/backbone/blocks.7/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | edited (E016) |
| R063 | branch | `/backbone/blocks.7/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | unavailable (E016) |
| R064 | linear | `/backbone/blocks.8/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R065 | linear | `/head/projects.1/Conv` | Conv | 73.8k | available |
| R066 | linear | `/head/layer2_rn/Conv` | Conv | 55.3k | available |
| R067 | linear | `/head/refinenet2/resConfUnit1/conv1/Conv` | Conv | 36.9k | available |
| R068 | linear | `/head/refinenet2/resConfUnit1/conv2/Conv` | Conv | 36.9k | available |
| R069 | pair | `/head/refinenet2/resConfUnit1/conv1/Conv` | Conv → elementwise → Conv | 73.9k | available |
| R070 | branch | `/head/refinenet2/resConfUnit1/conv1/Conv` | 4 nodes, 2 linear | 73.9k | available |
| R071 | linear | `/backbone/blocks.8/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R072 | branch | `/backbone/blocks.8/attn/qkv/MatMul` | 54 nodes, 2 linear | 591k | available |
| R073 | linear | `/backbone/blocks.8/mlp/fc1/MatMul` | MatMul+Add | 591k | unavailable (E011) |
| R074 | linear | `/backbone/blocks.8/mlp/fc2/MatMul` | MatMul+Add | 590k | unavailable (E011) |
| R075 | pair | `/backbone/blocks.8/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | edited (E011) |
| R076 | branch | `/backbone/blocks.8/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | unavailable (E011) |
| R077 | linear | `/backbone/blocks.9/attn/qkv/MatMul` | MatMul+Add | 444k | available |
| R078 | linear | `/backbone/blocks.9/attn/proj/MatMul` | MatMul+Add | 148k | available |
| R079 | branch | `/backbone/blocks.9/attn/qkv/MatMul` | 54 nodes, 2 linear | 591k | available |
| R080 | linear | `/backbone/blocks.9/mlp/fc1/MatMul` | MatMul+Add | 591k | unavailable (E005) |
| R081 | linear | `/backbone/blocks.9/mlp/fc2/MatMul` | MatMul+Add | 590k | unavailable (E005) |
| R082 | pair | `/backbone/blocks.9/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | edited (E005) |
| R083 | branch | `/backbone/blocks.9/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | unavailable (E005) |
| R084 | linear | `/backbone/blocks.10/attn/qkv/MatMul` | MatMul+Add | 444k | edited (E006) |
| R085 | linear | `/head/projects.2/Conv` | Conv | 148k | edited (E014) |
| R086 | linear | `/backbone/blocks.10/attn/proj/MatMul` | MatMul+Add | 148k | edited (E008) |
| R087 | branch | `/backbone/blocks.10/attn/qkv/MatMul` | 54 nodes, 2 linear | 591k | unavailable (E006) |
| R088 | linear | `/backbone/blocks.10/mlp/fc1/MatMul` | MatMul+Add | 591k | unavailable (E003) |
| R089 | linear | `/backbone/blocks.10/mlp/fc2/MatMul` | MatMul+Add | 590k | unavailable (E003) |
| R090 | pair | `/backbone/blocks.10/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | edited (E003) |
| R091 | branch | `/backbone/blocks.10/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | unavailable (E003) |
| R092 | linear | `/backbone/blocks.11/attn/qkv/MatMul` | MatMul+Add | 444k | edited (E010) |
| R093 | linear | `/backbone/blocks.11/attn/proj/MatMul` | MatMul+Add | 148k | edited (E009) |
| R094 | branch | `/backbone/blocks.11/attn/qkv/MatMul` | 54 nodes, 2 linear | 591k | unavailable (E010) |
| R095 | linear | `/backbone/blocks.11/mlp/fc1/MatMul` | MatMul+Add | 591k | unavailable (E002) |
| R096 | linear | `/backbone/blocks.11/mlp/fc2/MatMul` | MatMul+Add | 590k | unavailable (E002) |
| R097 | pair | `/backbone/blocks.11/mlp/fc1/MatMul` | MatMul → elementwise → MatMul | 1.18M | edited (E002) |
| R098 | branch | `/backbone/blocks.11/mlp/fc1/MatMul` | 10 nodes, 2 linear | 1.18M | unavailable (E002) |
| R099 | linear | `/cam_dec/backbone/backbone.0/Gemm` | Gemm | 591k | not evaluated |
| R100 | linear | `/head/projects.3/Conv` | Conv | 295k | edited (E004) |
| R101 | linear | `/cam_dec/backbone/backbone.2/Gemm` | Gemm | 591k | not evaluated |
| R102 | pair | `/cam_dec/backbone/backbone.0/Gemm` | Gemm → elementwise → Gemm | 1.18M | not evaluated |
| R103 | linear | `/cam_dec/fc_t/Gemm` | Gemm | 2.31k | not evaluated |
| R104 | linear | `/cam_dec/fc_qvec/Gemm` | Gemm | 3.08k | not evaluated |
| R105 | linear | `/cam_dec/fc_fov/fc_fov.0/Gemm` | Gemm | 1.54k | not evaluated |
| R106 | linear | `/head/resize_layers.3/Conv` | Conv | 1.33M | unavailable (E001) |
| R107 | linear | `/head/layer4_rn/Conv` | Conv | 221k | unavailable (E001) |
| R108 | pair | `/head/resize_layers.3/Conv` | Conv → Conv | 1.55M | edited (E001) |
| R109 | linear | `/head/refinenet4/resConfUnit2/conv1/Conv` | Conv | 36.9k | unavailable (E012) |
| R110 | linear | `/head/refinenet4/resConfUnit2/conv2/Conv` | Conv | 36.9k | unavailable (E012) |
| R111 | pair | `/head/refinenet4/resConfUnit2/conv1/Conv` | Conv → elementwise → Conv | 73.9k | edited (E012) |
| R112 | branch | `/head/refinenet4/resConfUnit2/conv1/Conv` | 4 nodes, 2 linear | 73.9k | unavailable (E012) |
| R113 | linear | `/head/refinenet4/out_conv/Conv` | Conv | 4.16k | available |
| R114 | linear | `/head/layer3_rn/Conv` | Conv | 111k | edited (E015) |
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
<!-- smol:end 2 -->

## 3. Per-region analysis

<!-- smol:begin 3 -->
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
| R114 | `/head/layer3_rn/Conv` | 111k | 62/64 | 11/64 | 0.276 |
| R115 | `/head/refinenet3/resConfUnit1/conv1/Conv` | 36.9k | 62/64 | 32/64 | 0.422 |
| R116 | `/head/refinenet3/resConfUnit1/conv2/Conv` | 36.9k | 62/64 | 44/64 | 0.719 |
| R119 | `/head/refinenet3/resConfUnit2/conv1/Conv` | 36.9k | 62/64 | 35/64 | 0.641 |
| R120 | `/head/refinenet3/resConfUnit2/conv2/Conv` | 36.9k | 62/64 | 45/64 | 0.656 |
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
| R118 | `/head/refinenet3/resConfUnit1/conv1/Conv` | 73.9k | 0.318 | 3.7% |
| R122 | `/head/refinenet3/resConfUnit2/conv1/Conv` | 73.9k | 0.214 | 2.34% |
| R127 | `/head/refinenet2/resConfUnit2/conv1/Conv` | 73.9k | 0.303 | 3.58% |
| R132 | `/head/refinenet1/resConfUnit2/conv1/Conv` | 73.9k | 0.509 | 14.3% |

*Ablation error: global error when the branch is removed (quick subset). Low → `remove` candidate.*
<!-- smol:end 3 -->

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

### Summary (session 1)

**Result:** 17 applied findings (F001-F017) plus dropping the outputs that are not evaluated give a model with **28.1% fewer parameters** (25.8M → 18.5M; 23.5% from the edits, 4.6% from the camera decoder that only serves `extrinsics`/`intrinsics`) and **12.8% fewer MACs**, at 0.53% global error (held-out 0.56%). **NYUv2 depth accuracy is unchanged:** AbsRel 0.10714 vs. 0.10712, δ1 0.88216 vs. 0.88207 (section 5). Latency on this machine (RTX 3070 Ti / CPU): 17.8 → 14.0 ms on the GPU, 334 → 173 ms on the CPU; of that, 15.6 ms / 264 ms comes from the simplified fixed-shape graph alone, so the edits account for −10% (GPU) and −34% (CPU). Model file 104.7 MB → 86.5 MB.

**Where the redundancy is:**
- **The DPT depth head** is heavily over-provisioned relative to its 64-channel fusion path: the deepest projection/resize pair needs ~32 of 384 channels (F001, 5.5% of all parameters at 0.12% error), the DPT projections are low-rank (F004, F014, F015), and the fusion residual units have slack.
- **The last backbone blocks** contribute little to depth on this data: block 11's MLP works with 256 of 1536 hidden units (F002), block 10's with 512 (F003), blocks 8-9 with 1024 (F005, F011); the attention projections of blocks 10-11 are low-rank (F006, F008-F010).
- **The early and middle backbone is not redundant:** halving any MLP in blocks 1-5 costs 1.6-2.8% global error, removing any backbone branch 4-81%, and the patch embedding is very sensitive (rank 128 already costs 0.6%).
- **Block 0** is the exception among early blocks: its qkv output spans only 85 of 1152 dimensions (F007), but the calibration data covers few input directions there, so its findings carry low confidence for non-indoor images.

**Operating point:** findings F018-F032 were verified and applied as well (up to −28.0% parameters / −18.4% MACs from edits alone at 1.61% global error), then undone because the goal in `context.md` is "as good or a little better" and they trade measurable accuracy for ~4.5% more parameters. Checkpoints measured with the evaluation command during the session (test data, so reported for transparency, not used to tune individual edits):

| Edits | Parameters (edits only) | MACs | Global error | AbsRel | δ1 |
|---|---|---|---|---|---|
| 0 | 25.8M | 37.6G | 0 | 0.10712 | 0.88207 |
| F001-F017 | −23.5% | −12.8% | 0.61% (0.53% after reordering) | 0.10711 (final 0.10714) | 0.88222 (final 0.88216) |
| F001-F024 | −25.7% | −15.7% | 1.09% | 0.10740 | 0.88113 |
| F001-F032 | −28.0% | −18.4% | 1.61% | 0.10771 | 0.87993 |

To take more savings: `smol undo` is not needed; re-apply F018-F032 in order with `smol apply` (their fits are verified and documented below), then `smol finalize`.

**Caveats:** calibration and evaluation data are indoor-only (NYUv2); low-confidence findings (F007, F013) should be re-checked on outdoor images before deployment. The exported model has only the `predicted_depth` output.

### F001: <short title>
- Status: proposed | verified | applied | rejected | superseded by F00x
- Region: R0xx (<main node>), replacement: <remove | width=k | rank=r>
- Local error: … · Error increase: … · Saves: … parameters, … MACs
- Confidence: high | medium | low (input coverage …)
- Evidence: <signals from sections 2-3 and experiments>
- Reasoning: <why this chunk can be simplified, in the context of the whole network>
-->

### Summary (session 1, in progress)

The depth head and the last backbone blocks carry most of the redundancy. Seventeen edits remove 23.5% of the parameters and 12.8% of the MACs at 0.61% global error, with unchanged NYUv2 accuracy. Early and middle backbone MLPs are not redundant (halving one costs 1.6-2.8% global error), and removing any backbone branch is far too expensive (ablation errors 4-81%).

### F001: The deepest DPT projection pair is a 384-wide linear bottleneck that only needs ~32 channels
- Status: applied (E001)
- Region: R108 (`/head/resize_layers.3/Conv` → `/head/layer4_rn/Conv`), replacement: width=32
- Local error: 0.0082 · Error increase: 0.124% · Saves: 1.42M parameters (5.5%), 358M MACs
- Confidence: medium (input coverage of `layer4_rn` is low because it sees only this pair's output)
- Evidence: pair without activation (`Conv → Conv`), so the 384 hidden channels are one linear map; `layer4_rn` output rank 5/64 and `resize_layers.3` output rank 12/384 at 99% energy; importance Gini 0.62. Ladder (quick): width 16/32/48/64/96 → 0.205/0.12/0.086/0.063/0.037%.
- Reasoning: the lowest-resolution DPT branch feeds a 64-channel fusion path; a 384×384 3×3 conv followed by a 384→64 3×3 conv is far more capacity than a 64-channel output can use. Width 32 instead of 16: going to 16 saves only 61k more parameters for +0.085% error (0.7M per 1%), worse than other candidates.

### F002: Block 11's MLP is almost unused by the depth head
- Status: applied (E002)
- Region: R097 (`/backbone/blocks.11/mlp`), replacement: width=256 (of 1536)
- Local error: 0.021 · Error increase: 0.035% · Saves: 984k parameters (3.8%), 956M MACs (2.6%)
- Confidence: high (input coverage 0.87)
- Evidence: highest importance Gini of all MLPs (0.55), 8 dead channels, 99% of importance in 1234 channels; branch ablation only 4.2%. Ladder (quick): width 128/256/512/768/1024 → 0.18/0.089/0.029/0.011/0.004%.
- Reasoning: the last block's MLP refines features that the depth head (which also taps earlier blocks) barely uses for relative depth on this data; the least-squares fit of fc2 recovers almost all of its effect from 256 channels.

### F003: Block 10's MLP needs a third of its width
- Status: applied (E003)
- Region: R090 (`/backbone/blocks.10/mlp`), replacement: width=512
- Local error: 0.032 · Error increase: 0.048% · Saves: 787k parameters (3.1%), 765M MACs (2.0%)
- Confidence: high (input coverage 0.87)
- Evidence: Gini 0.54, 5 dead channels, branch ablation 4.9%. Ladder (quick): 256/512/768 → 0.24/0.11/0.059%.
- Reasoning: same pattern as F002, slightly more important; 512 keeps the marginal ratio above the other candidates.

### F004: `projects.3` (DPT projection of the deepest features) is low-rank
- Status: applied (E004)
- Region: R100 (`/head/projects.3/Conv`, 1×1, 384→384), replacement: rank=32
- Local error: 0.085 · Error increase: −0.011% (the downstream F001 fit absorbs it) · Saves: 258k parameters (1.0%), 251M MACs
- Confidence: medium (input coverage 0.36)
- Evidence: output rank 62/384. Ladder (quick, before F001): rank 16/32/64 → 0.21/0.12/0.065%.
- Reasoning: it feeds `resize_layers.3`, which F001 already reduced to 32 effective channels, so a rank-32 projection loses almost nothing.

### F005: Block 9's MLP tolerates a one-third cut
- Status: applied (E005)
- Region: R082 (`/backbone/blocks.9/mlp`), replacement: width=1024
- Local error: 0.030 · Error increase: 0.058% · Saves: 394k parameters (1.5%), 383M MACs
- Confidence: high
- Evidence: ladder (quick): 768/1024/1152 → 0.22/0.12/0.089%; Gini 0.37.
- Reasoning: redundancy fades towards the middle of the backbone; 1024 is the knee.

### F006: Block 10's qkv projection is low-rank
- Status: applied (E006)
- Region: R084 (`/backbone/blocks.10/attn/qkv/MatMul`, 384→1152), replacement: rank=96
- Local error: 0.065 · Error increase: 0.030% · Saves: 295k parameters (1.1%), 287M MACs
- Confidence: high
- Evidence: ladder (quick): rank 48/96/144 → 0.29/0.12/0.074%.
- Reasoning: queries, keys and values of a late block share a small subspace for this task.

### F007: Block 0's qkv is strongly low-rank
- Status: applied (E007)
- Region: R002 (`/backbone/blocks.0/attn/qkv/MatMul`), replacement: rank=144
- Local error: 0.012 · Error increase: 0.011% · Saves: 221k parameters (0.9%), 215M MACs
- Confidence: low (input coverage 0.34: patch embeddings of indoor images span a small subspace)
- Evidence: output rank 85/1152, lowest of all qkv layers. Ladder (quick): 96/144/192 → 0.35/0.067/0.023%.
- Reasoning: an early edit propagates through all blocks, so a conservative rank (144, not 96). Low coverage means outdoor images may use directions the fit never saw; flag for the developer.

### F008: Block 10's attention output projection is low-rank
- Status: applied (E008)
- Region: R086 (`/backbone/blocks.10/attn/proj/MatMul`), replacement: rank=64
- Local error: 0.016 · Error increase: −0.007% · Saves: 98k parameters (0.4%), 96M MACs
- Confidence: medium
- Evidence: ladder (quick): 32/64/96 → 0.16/0.048/0.021%.
- Reasoning: consistent with F006: the attention in block 10 operates in a ~100-dimensional subspace.

### F009: Block 11's attention output projection is low-rank
- Status: applied (E009)
- Region: R093 (`/backbone/blocks.11/attn/proj/MatMul`), replacement: rank=64
- Local error: 0.035 · Error increase: 0.005% · Saves: 98k parameters (0.4%), 96M MACs
- Confidence: medium
- Evidence: ladder (quick): 32/64/96 → 0.16/0.034/0.015%.
- Reasoning: as F008.

### F010: Block 11's qkv projection is low-rank
- Status: applied (E010)
- Region: R092 (`/backbone/blocks.11/attn/qkv/MatMul`), replacement: rank=96
- Local error: 0.077 · Error increase: 0.118% · Saves: 295k parameters (1.1%), 287M MACs
- Confidence: high
- Evidence: ladder (quick): 48/96/144 → 0.58/0.24/0.14%.
- Reasoning: the most expensive of the late-block edits so far; still 2.5M parameters per 1% error, above the remaining candidates' typical ratio at the time.

### F011: Block 8's MLP tolerates a one-third cut
- Status: applied (E011)
- Region: R075 (`/backbone/blocks.8/mlp`), replacement: width=1024
- Local error: 0.028 · Error increase: 0.049% · Saves: 394k parameters (1.5%), 383M MACs
- Confidence: high
- Evidence: Gini 0.45, 2 dead channels. Ladder on the edited model (quick): 768/1024 → +0.14/+0.031%.
- Reasoning: continues the late-block pattern of F002/F003/F005 with diminishing redundancy; 768 would cost 0.11% more for 197k parameters (1.8M per 1%), not worth it yet.

### F012: refinenet4's second residual unit has 16 useful channels
- Status: applied (E012)
- Region: R111 (`/head/refinenet4/resConfUnit2`), replacement: width=16 (of 64)
- Local error: 0.017 · Error increase: 0.004% · Saves: 55k parameters (0.2%), 14M MACs
- Confidence: medium
- Evidence: highest Gini of the head pairs (0.73), 8 dead channels, 90% of importance in 25 channels.
- Reasoning: the coarsest fusion stage after F001 already works on a ~32-channel signal.

### F013: Block 0's MLP can lose a quarter of its width
- Status: applied (E013)
- Region: R007 (`/backbone/blocks.0/mlp`), replacement: width=1152
- Local error: 0.013 · Error increase: 0.062% · Saves: 295k parameters (1.1%), 287M MACs
- Confidence: low (input coverage 0.38)
- Evidence: Gini 0.39, the highest of the early blocks. Ladder (quick): 1024/1152/1344 → +0.21/+0.054/+0.011%.
- Reasoning: the first block sees low-dimensional patch features (see F007); kept conservative because early errors propagate.

### F014: `projects.2` is low-rank
- Status: applied (E014)
- Region: R085 (`/head/projects.2/Conv`, 1×1, 384→192), replacement: rank=32
- Local error: 0.11 · Error increase: 0.025% · Saves: 117k parameters (0.5%), 113M MACs
- Confidence: medium (input coverage 0.41)
- Evidence: output rank 53/192. Ladder (quick): 16/32 → +0.15/+0.042%.
- Reasoning: like F004 for the third DPT branch.

### F015: `layer3_rn` is low-rank
- Status: applied (E015)
- Region: R114 (`/head/layer3_rn/Conv`, 3×3, 192→64), replacement: rank=32
- Local error: 0.027 · Error increase: 0.007% · Saves: 53k parameters (0.2%), 52M MACs
- Confidence: medium
- Evidence: output rank 15/64. Ladder (quick): 8/16/32 → +1.04/+0.20/+0.016%.
- Reasoning: rank 16 matches the output rank but costs 0.2%; 32 is the safe knee.

### F016: Block 7's MLP has slack
- Status: applied (E016)
- Region: R062 (`/backbone/blocks.7/mlp`), replacement: width=1344
- Local error: 0.021 · Error increase: 0.021% · Saves: 148k parameters (0.6%), 143M MACs
- Confidence: high
- Evidence: Gini 0.41. Ladder (quick): 1024/1152/1344 → +0.15/+0.091/+0.018%.
- Reasoning: a small cut at a good marginal ratio; deeper cuts get expensive in the middle of the backbone.

### F017: Block 6's MLP has slack
- Status: applied (E017)
- Region: R055 (`/backbone/blocks.6/mlp`), replacement: width=1344
- Local error: 0.026 · Error increase: 0.033% · Saves: 148k parameters (0.6%), 143M MACs
- Confidence: high
- Evidence: ladder (quick): 1152/1344 → +0.19/+0.028%.
- Reasoning: as F016.

**Checkpoint after F017:** 17 edits, −23.5% parameters, −12.8% MACs, global error 0.61%. NYUv2 test (evaluation command, run manually): AbsRel 0.10711 / δ1 0.88222 vs. original 0.10712 / 0.88207, i.e. no loss.

### F018: Block 9's attention output projection is low-rank
- Status: verified (was E018; undone: beyond the chosen operating point, see summary)
- Region: R078 (`/backbone/blocks.9/attn/proj/MatMul`), replacement: rank=64
- Local error: 0.070 · Error increase: 0.063% · Saves: 98k (0.4%) parameters, 96M MACs
- Confidence: medium
- Evidence: ladder (quick): 32/64/96/144 → +0.21/−0.004/−0.025/−0.027%
- Reasoning: same subspace pattern as F008/F009; the full split shows a small positive cost the quick subset missed

### F019: Block 8's attention output projection is low-rank
- Status: verified (was E019; undone: beyond the chosen operating point, see summary)
- Region: R071 (`/backbone/blocks.8/attn/proj/MatMul`), replacement: rank=96
- Local error: 0.051 · Error increase: 0.062% · Saves: 74k (0.3%) parameters, 72M MACs
- Confidence: medium
- Evidence: ladder (quick): 32/64/96 → +0.57/+0.11/+0.020%
- Reasoning: rank 64 would cost +0.09% for 25k more parameters, not worth it

### F020: Block 9's qkv projection is moderately low-rank
- Status: verified (was E020; undone: beyond the chosen operating point, see summary)
- Region: R077 (`/backbone/blocks.9/attn/qkv/MatMul`), replacement: rank=192
- Local error: 0.068 · Error increase: 0.103% · Saves: 147k (0.6%) parameters, 143M MACs
- Confidence: high
- Evidence: ladder (quick): 144/192 → +0.20/+0.11%
- Reasoning: the cheapest of the mid-depth qkv layers (blocks 1-8 cost 0.15-0.8% for the same cut)

### F021: Block 5's MLP has a little slack
- Status: verified (was E021; undone: beyond the chosen operating point, see summary)
- Region: R042 (`/backbone/blocks.5/mlp`), replacement: width=1344
- Local error: 0.063 · Error increase: 0.110% · Saves: 148k (0.6%) parameters, 143M MACs
- Confidence: high
- Evidence: ladder (quick): 1152/1344 → +0.29/+0.085%; blocks 1-4 cost 0.15-0.26% for the same cut
- Reasoning: the most compressible of the middle MLPs

### F022: refinenet3's second residual unit can be halved
- Status: verified (was E022; undone: beyond the chosen operating point, see summary)
- Region: R121 (`/head/refinenet3/resConfUnit2`), replacement: width=32
- Local error: 0.138 · Error increase: 0.041% · Saves: 37k (0.1%) parameters, 36M MACs
- Confidence: medium
- Evidence: ladder (quick): 16/32/48 → +0.24/+0.053/+0.007%
- Reasoning: fusion stage after the low-rank `projects.2`/`layer3_rn` edits (F014, F015)

### F023: refinenet3's first residual unit has slack
- Status: verified (was E023; undone: beyond the chosen operating point, see summary)
- Region: R117 (`/head/refinenet3/resConfUnit1`), replacement: width=48
- Local error: 0.081 · Error increase: 0.015% · Saves: 18k (0.07%) parameters, 18M MACs
- Confidence: medium
- Evidence: ladder (quick): 16/32/48 → +0.37/+0.11/+0.020%
- Reasoning: small, cheap cut

### F024: refinenet1's first residual unit (full resolution) can be halved
- Status: verified (was E024; undone: beyond the chosen operating point, see summary)
- Region: R051 (`/head/refinenet1/resConfUnit1`), replacement: width=32
- Local error: 0.135 · Error increase: 0.082% · Saves: 37k (0.1%) parameters, 573M (1.5%) MACs
- Confidence: medium
- Evidence: ladder (quick): 16/32/48 → +0.47/+0.13/+0.036%
- Reasoning: few parameters but many MACs: it runs at the highest resolution of the head

### F025: Block 7's attention output projection is slightly low-rank
- Status: verified (was E025; undone: beyond the chosen operating point, see summary)
- Region: R058 (`/backbone/blocks.7/attn/proj/MatMul`), replacement: rank=144
- Local error: 0.046 · Error increase: 0.046% · Saves: 37k (0.1%) parameters, 36M MACs
- Confidence: medium
- Evidence: ladder (quick): 96/144 → +0.27/+0.069%
- Reasoning: small

### F026: refinenet2's second residual unit has slack
- Status: verified (was E026; undone: beyond the chosen operating point, see summary)
- Region: R126 (`/head/refinenet2/resConfUnit2`), replacement: width=48
- Local error: 0.111 · Error increase: 0.029% · Saves: 18k (0.07%) parameters, 72M (0.2%) MACs
- Confidence: medium
- Evidence: ladder (quick): 16/32/48 → +0.56/+0.23/+0.045%
- Reasoning: MAC-oriented cut

### F027: refinenet2's first residual unit can be halved
- Status: verified (was E027; undone: beyond the chosen operating point, see summary)
- Region: R069 (`/head/refinenet2/resConfUnit1`), replacement: width=32
- Local error: 0.129 · Error increase: 0.086% · Saves: 37k (0.1%) parameters, 143M (0.4%) MACs
- Confidence: medium
- Evidence: ladder (quick): 16/32/48 → +0.46/+0.12/+0.040%
- Reasoning: MAC-oriented cut

### F028: Block 8's qkv projection is moderately low-rank
- Status: verified (was E028; undone: beyond the chosen operating point, see summary)
- Region: R064 (`/backbone/blocks.8/attn/qkv/MatMul`), replacement: rank=192
- Local error: 0.097 · Error increase: 0.117% · Saves: 147k (0.6%) parameters, 143M MACs
- Confidence: high
- Evidence: ladder (quick): 144/192 → +0.41/+0.17%
- Reasoning: next-cheapest qkv after F020

### F029: Block 6's attention output projection is slightly low-rank
- Status: verified (was E029; undone: beyond the chosen operating point, see summary)
- Region: R047 (`/backbone/blocks.6/attn/proj/MatMul`), replacement: rank=144
- Local error: 0.057 · Error increase: 0.075% · Saves: 37k (0.1%) parameters, 36M MACs
- Confidence: medium
- Evidence: ladder (quick): 96/144 → +0.39/+0.12%
- Reasoning: small

### F030: Block 2's qkv projection is moderately low-rank
- Status: verified (was E030; undone: beyond the chosen operating point, see summary)
- Region: R016 (`/backbone/blocks.2/attn/qkv/MatMul`), replacement: rank=192
- Local error: 0.052 · Error increase: 0.046% · Saves: 147k (0.6%) parameters, 143M MACs
- Confidence: low (input coverage 0.70)
- Evidence: ladder (quick): 144/192 → +0.41/+0.16%; cheaper on the full split
- Reasoning: an early-block edit, kept at the conservative rank

### F031: Block 1's MLP has a little slack
- Status: verified (was E031; undone: beyond the chosen operating point, see summary)
- Region: R014 (`/backbone/blocks.1/mlp`), replacement: width=1344
- Local error: 0.065 · Error increase: 0.080% · Saves: 148k (0.6%) parameters, 143M MACs
- Confidence: high
- Evidence: ladder (quick): 1152/1344 → +0.43/+0.15%
- Reasoning: last of the affordable MLP cuts

### F032: refinenet1's second residual unit has slack
- Status: verified (was E032; undone: beyond the chosen operating point, see summary)
- Region: R131 (`/head/refinenet1/resConfUnit2`), replacement: width=48
- Local error: 0.119 · Error increase: 0.042% · Saves: 18k (0.07%) parameters, 287M (0.8%) MACs
- Confidence: medium
- Evidence: ladder (quick): 16/32/48 → +0.79/+0.36/+0.11%
- Reasoning: MAC-oriented cut at full resolution

## 5. Combined result

<!-- smol:begin 5 -->
- **Applied edits:** 17
- **Parameters:** 25.8M → 18.5M (−28.1%) — 6.06M from the edits, 1.19M from dropping the outputs that are not evaluated (`prune_unevaluated_outputs`)
- **MACs:** 37.6G → 32.8G (−12.8%)
- **Global error:** search 0.533%, held-out 0.56%
- **Optimized model:** `optimized.onnx` in the study directory (rebuilt from `edits.json`, not committed)

| Edit | Finding | Region | Replacement | Error increase | Params saved |
|---|---|---|---|---|---|
| E007 | F007 | R002 | rank=144 | 0.0105% | 221k |
| E013 | F013 | R007 | width=1152 | 0.0617% | 295k |
| E017 | F017 | R055 | width=1344 | 0.0327% | 148k |
| E016 | F016 | R062 | width=1344 | 0.0214% | 148k |
| E011 | F011 | R075 | width=1024 | 0.0489% | 394k |
| E005 | F005 | R082 | width=1024 | 0.0575% | 394k |
| E006 | F006 | R084 | rank=96 | 0.03% | 295k |
| E014 | F014 | R085 | rank=32 | 0.0252% | 117k |
| E008 | F008 | R086 | rank=64 | -0.00661% | 98.2k |
| E003 | F003 | R090 | width=512 | 0.0479% | 787k |
| E010 | F010 | R092 | rank=96 | 0.118% | 295k |
| E009 | F009 | R093 | rank=64 | 0.00543% | 98.2k |
| E002 | F002 | R097 | width=256 | 0.0353% | 984k |
| E004 | F004 | R100 | rank=32 | -0.0113% | 258k |
| E001 | F001 | R108 | width=32 | 0.124% | 1.42M |
| E012 | F012 | R111 | width=16 | 0.00417% | 55.3k |
| E015 | F015 | R114 | rank=32 | 0.00695% | 53.2k |

**Evaluation command, original model:**

```
NYUv2 test, 654 images, CUDAExecutionProvider, 15.6s
AbsRel  0.10712
delta1  0.88207
```

**Evaluation command, optimized model:**

```
NYUv2 test, 654 images, CUDAExecutionProvider, 13.0s
AbsRel  0.10714
delta1  0.88216
```
<!-- smol:end 5 -->

## 6. Experiment log

<!-- Written by the LLM. One line per experiment, newest last:
- <date> <session/LLM model> · <command> · <result> · <decision and one-line reason>
-->

- 2026-11-29 · session 1 · Claude Opus 5.5 · start: 0 edits, limits 1% per finding / 3% combined (calibrated on NYUv2, see `calibration.json`)
- Observed: `cam_dec` (camera decoder, 1.19M parameters) only serves non-evaluated outputs → not edited; exported model drops those outputs (`prune_unevaluated_outputs`).
- Screen R108 width=16..96 · 0.205% … 0.037% · candidate (F001)
- Screen R100 rank=16,32,64 · 0.21/0.12/0.065% · candidate (F004)
- Screen R085 rank=16,32,64 · 0.38/0.19/0.094% · keep for later (small savings)
- Screen R002 rank=96,144,192 · 0.35/0.067/0.023% · candidate (F007)
- Screen R003 rank=48,96,144 · 0.84/0.32/0.17% · rejected: only 74k parameters at 0.32%
- Screen R005 rank=96,144,192 · 2.16/0.57/0.26% · rejected: block 0 fc1 is expensive (errors propagate through all blocks)
- Screen R097 width=128..1344 · 0.18% at 128 · candidate (F002)
- Screen R090 width=256..1344 · 0.24% at 256 · candidate (F003)
- Screen R082, R075 width=768..1152 · knee at 1024 · R082 candidate (F005), R075 later
- Screen R084/R086/R092/R093 ranks · late attention projections low-rank · candidates (F006, F008-F010)
- Apply F001-F010 (E001-E010) in order of marginal value; all within limits · global error 0.41%, −18.8% parameters, −9.9% MACs
- Fix in the tool during the session: activation capture and MAC counts no longer depend on complete shape inference (DA3's head stops shape inference after a Resize).
- Screen R075/R062/R055/R007/R111/R085/R114 on the edited model · all small increases · candidates F011-F017
- Apply F011-F017 (E011-E017) · global error 0.61%, −23.5% parameters, −12.8% MACs
- Evaluation command on the current model · AbsRel 0.10711, δ1 0.88222 (original 0.10712, 0.88207) · no accuracy loss; continue
- Screen MLPs of blocks 1-5 (1152/1344) · 0.085-0.64% · only 1344 on blocks 1 and 5 affordable
- Screen patch embedding R001 rank=64..128 · 0.6-4.6% · rejected: the first layer is very sensitive
- Screen qkv (rank 144/192) and proj (rank 96/144) of blocks 1-9 · blocks 2, 8, 9 qkv and blocks 6-9 proj affordable, others 0.25-1.6%
- Screen head residual units (width 16/32/48), refinenet1 out_conv, output_conv2 · MAC-heavy units at full resolution; output_conv2 rejected (1.9-3.4%)
- Apply F018-F024 (E018-E024) · global error 1.09%, −25.7% parameters, −15.7% MACs · evaluation: AbsRel 0.10740, δ1 0.88113
- Apply F025-F032 (E025-E032) · global error 1.61% (held-out 1.61%), −28.0% parameters, −18.4% MACs · evaluation: AbsRel 0.10771, δ1 0.87993
- Observation: edits were applied in discovery order, so head edits (e.g. E001) were fitted before later upstream backbone edits existed. Testing a rebuild of the same edits in topological order (upstream first), so every fit compensates all upstream changes.
- Topological rebuild test on the 32-edit chain · search 1.61% → 1.42%, held-out 1.61% → 1.58%, AbsRel 0.10771 → 0.10766 · adopted in `smol finalize`
- Decision: operating point F001-F017 (goal "as good"); `smol undo E018` (F018-F032 back to verified)
- First `smol finalize` attempt was killed by the OS (out of memory); fitting rewritten to work from chunked second-order statistics, rerun succeeded (peak 5.6 GB before the rewrite)
- `smol finalize` · reordered upstream-first: 0.611% → 0.533% (held-out 0.56%) · 28.1% fewer parameters, 12.8% fewer MACs · NYUv2 AbsRel 0.10714 (original 0.10712), δ1 0.88216 (0.88207)
- Latency (batch 1, 378×504): GPU 17.8 → 14.0 ms, CPU 334 → 173 ms (simplified base alone: 15.6 / 264 ms)
