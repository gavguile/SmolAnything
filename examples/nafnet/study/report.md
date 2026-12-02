# Pruning report: nafnet_denoise.onnx

## 1. Overview

<!-- smol:begin 1 -->
- **Model:** `../models/nafnet_denoise-onnx-float/nafnet_denoise_onnx/nafnet_denoise.onnx` (sha256 `c2ecca2c0a5d`)
- **Calibration:** `../data/calibration`, 640 samples → search 512 / held-out 128 / quick 64 (sha256 `cc6a996f0b79`)
- **Evaluated outputs:** `denoised_image`
- **Base model:** onnxsim (constant folding), 0 scale/BatchNorm ops folded, 739 → 739 nodes, max output difference 0
- **Execution:** GPU (CUDA) · **Tool:** smol 0.3.0 (commit 7b32391)
- **Limits:** error increase per finding ≤ 0.2% (search split); combined ≤ 0.45% (held-out split) (from study.json). Global error = mean relative L2 error of the evaluated outputs against the original model, max over outputs.
- **Applied edits:** 12

|  | Base | Current | Saved |
|---|---|---|---|
| Parameters | 116M | 97.5M | 18.4M (15.9%) |
| MACs | 63.2G | 61.6G | 1.63G (2.58%) |
| Global error, search split | 0 | 0.27% |  |
| Global error, held-out split | 0 | 0.318% |  |
<!-- smol:end 1 -->

## 2. Network map

<!-- smol:begin 2 -->
303 regions: 226 linear, 0 pairs, 77 branches. Linear regions hold 99.9% of all parameters.

Replacements: `remove` (branch), `width=<k>` or `width=@<file>` (pair), `rank=<r>` (linear).

| ID | Level | Main node | Ops | Params | Status |
|---|---|---|---|---|---|
| R001 | linear | `node_conv2d` | Conv | 1.79k | available |
| R002 | linear | `node_conv2d_1` | Conv | 8.32k | available |
| R003 | linear | `node_conv2d_2` | Conv | 1.28k | available |
| R004 | linear | `node_conv2d_3` | Conv | 4.16k | available |
| R005 | linear | `node_Conv_383` | Conv | 4.16k | available |
| R006 | branch | `node_conv2d_1` | 11 nodes, 4 linear | 17.9k | available |
| R007 | linear | `node_conv2d_5` | Conv | 8.32k | available |
| R008 | linear | `node_Conv_390` | Conv | 4.16k | available |
| R009 | branch | `node_conv2d_5` | 7 nodes, 2 linear | 12.5k | available |
| R010 | linear | `node_conv2d_7` | Conv | 8.32k | available |
| R011 | linear | `node_conv2d_8` | Conv | 1.28k | available |
| R012 | linear | `node_conv2d_9` | Conv | 4.16k | available |
| R013 | linear | `node_Conv_397` | Conv | 4.16k | available |
| R014 | branch | `node_conv2d_7` | 11 nodes, 4 linear | 17.9k | available |
| R015 | linear | `node_conv2d_11` | Conv | 8.32k | available |
| R016 | linear | `node_Conv_404` | Conv | 4.16k | available |
| R017 | branch | `node_conv2d_11` | 7 nodes, 2 linear | 12.5k | available |
| R018 | linear | `node_conv2d_13` | Conv | 32.9k | available |
| R019 | linear | `node_conv2d_14` | Conv | 33k | available |
| R020 | linear | `node_conv2d_15` | Conv | 2.56k | available |
| R021 | linear | `node_conv2d_16` | Conv | 16.5k | available |
| R022 | linear | `node_Conv_411` | Conv | 16.5k | available |
| R023 | branch | `node_conv2d_14` | 11 nodes, 4 linear | 68.6k | available |
| R024 | linear | `node_conv2d_18` | Conv | 33k | available |
| R025 | linear | `node_Conv_418` | Conv | 16.5k | available |
| R026 | branch | `node_conv2d_18` | 7 nodes, 2 linear | 49.5k | available |
| R027 | linear | `node_conv2d_20` | Conv | 33k | available |
| R028 | linear | `node_conv2d_21` | Conv | 2.56k | available |
| R029 | linear | `node_conv2d_22` | Conv | 16.5k | available |
| R030 | linear | `node_Conv_425` | Conv | 16.5k | available |
| R031 | branch | `node_conv2d_20` | 11 nodes, 4 linear | 68.6k | available |
| R032 | linear | `node_conv2d_24` | Conv | 33k | available |
| R033 | linear | `node_Conv_432` | Conv | 16.5k | available |
| R034 | branch | `node_conv2d_24` | 7 nodes, 2 linear | 49.5k | available |
| R035 | linear | `node_conv2d_26` | Conv | 131k | available |
| R036 | linear | `node_conv2d_27` | Conv | 132k | available |
| R037 | linear | `node_conv2d_28` | Conv | 5.12k | available |
| R038 | linear | `node_conv2d_29` | Conv | 65.8k | available |
| R039 | linear | `node_Conv_439` | Conv | 65.8k | available |
| R040 | branch | `node_conv2d_27` | 11 nodes, 4 linear | 268k | available |
| R041 | linear | `node_conv2d_31` | Conv | 132k | available |
| R042 | linear | `node_Conv_446` | Conv | 65.8k | available |
| R043 | branch | `node_conv2d_31` | 7 nodes, 2 linear | 197k | available |
| R044 | linear | `node_conv2d_33` | Conv | 132k | available |
| R045 | linear | `node_conv2d_34` | Conv | 5.12k | available |
| R046 | linear | `node_conv2d_35` | Conv | 65.8k | available |
| R047 | linear | `node_Conv_453` | Conv | 65.8k | available |
| R048 | branch | `node_conv2d_33` | 11 nodes, 4 linear | 268k | available |
| R049 | linear | `node_conv2d_37` | Conv | 132k | available |
| R050 | linear | `node_Conv_460` | Conv | 65.8k | available |
| R051 | branch | `node_conv2d_37` | 7 nodes, 2 linear | 197k | available |
| R052 | linear | `node_conv2d_39` | Conv | 132k | available |
| R053 | linear | `node_conv2d_40` | Conv | 5.12k | available |
| R054 | linear | `node_conv2d_41` | Conv | 65.8k | available |
| R055 | linear | `node_Conv_467` | Conv | 65.8k | available |
| R056 | branch | `node_conv2d_39` | 11 nodes, 4 linear | 268k | available |
| R057 | linear | `node_conv2d_43` | Conv | 132k | available |
| R058 | linear | `node_Conv_474` | Conv | 65.8k | available |
| R059 | branch | `node_conv2d_43` | 7 nodes, 2 linear | 197k | available |
| R060 | linear | `node_conv2d_45` | Conv | 132k | available |
| R061 | linear | `node_conv2d_46` | Conv | 5.12k | available |
| R062 | linear | `node_conv2d_47` | Conv | 65.8k | available |
| R063 | linear | `node_Conv_481` | Conv | 65.8k | available |
| R064 | branch | `node_conv2d_45` | 11 nodes, 4 linear | 268k | available |
| R065 | linear | `node_conv2d_49` | Conv | 132k | available |
| R066 | linear | `node_Conv_488` | Conv | 65.8k | available |
| R067 | branch | `node_conv2d_49` | 7 nodes, 2 linear | 197k | available |
| R068 | linear | `node_conv2d_51` | Conv | 525k | available |
| R069 | linear | `node_conv2d_52` | Conv | 525k | available |
| R070 | linear | `node_conv2d_53` | Conv | 10.2k | available |
| R071 | linear | `node_conv2d_54` | Conv | 263k | available |
| R072 | linear | `node_Conv_495` | Conv | 263k | available |
| R073 | branch | `node_conv2d_52` | 11 nodes, 4 linear | 1.06M | available |
| R074 | linear | `node_conv2d_56` | Conv | 525k | available |
| R075 | linear | `node_Conv_502` | Conv | 263k | available |
| R076 | branch | `node_conv2d_56` | 7 nodes, 2 linear | 788k | available |
| R077 | linear | `node_conv2d_58` | Conv | 525k | available |
| R078 | linear | `node_conv2d_59` | Conv | 10.2k | available |
| R079 | linear | `node_conv2d_60` | Conv | 263k | available |
| R080 | linear | `node_Conv_509` | Conv | 263k | available |
| R081 | branch | `node_conv2d_58` | 11 nodes, 4 linear | 1.06M | available |
| R082 | linear | `node_conv2d_62` | Conv | 525k | available |
| R083 | linear | `node_Conv_516` | Conv | 263k | available |
| R084 | branch | `node_conv2d_62` | 7 nodes, 2 linear | 788k | available |
| R085 | linear | `node_conv2d_64` | Conv | 525k | available |
| R086 | linear | `node_conv2d_65` | Conv | 10.2k | available |
| R087 | linear | `node_conv2d_66` | Conv | 263k | available |
| R088 | linear | `node_Conv_523` | Conv | 263k | available |
| R089 | branch | `node_conv2d_64` | 11 nodes, 4 linear | 1.06M | available |
| R090 | linear | `node_conv2d_68` | Conv | 525k | available |
| R091 | linear | `node_Conv_530` | Conv | 263k | available |
| R092 | branch | `node_conv2d_68` | 7 nodes, 2 linear | 788k | available |
| R093 | linear | `node_conv2d_70` | Conv | 525k | available |
| R094 | linear | `node_conv2d_71` | Conv | 10.2k | available |
| R095 | linear | `node_conv2d_72` | Conv | 263k | available |
| R096 | linear | `node_Conv_537` | Conv | 263k | available |
| R097 | branch | `node_conv2d_70` | 11 nodes, 4 linear | 1.06M | available |
| R098 | linear | `node_conv2d_74` | Conv | 525k | available |
| R099 | linear | `node_Conv_544` | Conv | 263k | available |
| R100 | branch | `node_conv2d_74` | 7 nodes, 2 linear | 788k | available |
| R101 | linear | `node_conv2d_76` | Conv | 525k | available |
| R102 | linear | `node_conv2d_77` | Conv | 10.2k | available |
| R103 | linear | `node_conv2d_78` | Conv | 263k | available |
| R104 | linear | `node_Conv_551` | Conv | 263k | available |
| R105 | branch | `node_conv2d_76` | 11 nodes, 4 linear | 1.06M | available |
| R106 | linear | `node_conv2d_80` | Conv | 525k | available |
| R107 | linear | `node_Conv_558` | Conv | 263k | available |
| R108 | branch | `node_conv2d_80` | 7 nodes, 2 linear | 788k | available |
| R109 | linear | `node_conv2d_82` | Conv | 525k | available |
| R110 | linear | `node_conv2d_83` | Conv | 10.2k | available |
| R111 | linear | `node_conv2d_84` | Conv | 263k | available |
| R112 | linear | `node_Conv_565` | Conv | 263k | available |
| R113 | branch | `node_conv2d_82` | 11 nodes, 4 linear | 1.06M | available |
| R114 | linear | `node_conv2d_86` | Conv | 525k | available |
| R115 | linear | `node_Conv_572` | Conv | 263k | available |
| R116 | branch | `node_conv2d_86` | 7 nodes, 2 linear | 788k | available |
| R117 | linear | `node_conv2d_88` | Conv | 525k | available |
| R118 | linear | `node_conv2d_89` | Conv | 10.2k | available |
| R119 | linear | `node_conv2d_90` | Conv | 263k | available |
| R120 | linear | `node_Conv_579` | Conv | 263k | available |
| R121 | branch | `node_conv2d_88` | 11 nodes, 4 linear | 1.06M | available |
| R122 | linear | `node_conv2d_92` | Conv | 525k | available |
| R123 | linear | `node_Conv_586` | Conv | 263k | available |
| R124 | branch | `node_conv2d_92` | 7 nodes, 2 linear | 788k | available |
| R125 | linear | `node_conv2d_94` | Conv | 525k | available |
| R126 | linear | `node_conv2d_95` | Conv | 10.2k | available |
| R127 | linear | `node_conv2d_96` | Conv | 263k | available |
| R128 | linear | `node_Conv_593` | Conv | 263k | available |
| R129 | branch | `node_conv2d_94` | 11 nodes, 4 linear | 1.06M | available |
| R130 | linear | `node_conv2d_98` | Conv | 525k | available |
| R131 | linear | `node_Conv_600` | Conv | 263k | available |
| R132 | branch | `node_conv2d_98` | 7 nodes, 2 linear | 788k | available |
| R133 | linear | `node_conv2d_100` | Conv | 2.1M | available |
| R134 | linear | `node_conv2d_101` | Conv | 2.1M | available |
| R135 | linear | `node_conv2d_102` | Conv | 20.5k | available |
| R136 | linear | `node_conv2d_103` | Conv | 1.05M | edited (E012) |
| R137 | linear | `node_Conv_607` | Conv | 1.05M | available |
| R138 | branch | `node_conv2d_101` | 11 nodes, 4 linear | 4.22M | unavailable (E012) |
| R139 | linear | `node_conv2d_105` | Conv | 2.1M | available |
| R140 | linear | `node_Conv_614` | Conv | 1.05M | available |
| R141 | branch | `node_conv2d_105` | 7 nodes, 2 linear | 3.15M | available |
| R142 | linear | `node_conv2d_107` | Conv | 2.1M | available |
| R143 | linear | `node_conv2d_108` | Conv | 20.5k | available |
| R144 | linear | `node_conv2d_109` | Conv | 1.05M | edited (E011) |
| R145 | linear | `node_Conv_621` | Conv | 1.05M | available |
| R146 | branch | `node_conv2d_107` | 11 nodes, 4 linear | 4.22M | unavailable (E011) |
| R147 | linear | `node_conv2d_111` | Conv | 2.1M | available |
| R148 | linear | `node_Conv_628` | Conv | 1.05M | available |
| R149 | branch | `node_conv2d_111` | 7 nodes, 2 linear | 3.15M | available |
| R150 | linear | `node_conv2d_113` | Conv | 2.1M | available |
| R151 | linear | `node_conv2d_114` | Conv | 20.5k | available |
| R152 | linear | `node_conv2d_115` | Conv | 1.05M | edited (E010) |
| R153 | linear | `node_Conv_635` | Conv | 1.05M | available |
| R154 | branch | `node_conv2d_113` | 11 nodes, 4 linear | 4.22M | unavailable (E010) |
| R155 | linear | `node_conv2d_117` | Conv | 2.1M | available |
| R156 | linear | `node_Conv_642` | Conv | 1.05M | available |
| R157 | branch | `node_conv2d_117` | 7 nodes, 2 linear | 3.15M | available |
| R158 | linear | `node_conv2d_119` | Conv | 2.1M | available |
| R159 | linear | `node_conv2d_120` | Conv | 20.5k | available |
| R160 | linear | `node_conv2d_121` | Conv | 1.05M | edited (E009) |
| R161 | linear | `node_Conv_649` | Conv | 1.05M | available |
| R162 | branch | `node_conv2d_119` | 11 nodes, 4 linear | 4.22M | unavailable (E009) |
| R163 | linear | `node_conv2d_123` | Conv | 2.1M | available |
| R164 | linear | `node_Conv_656` | Conv | 1.05M | available |
| R165 | branch | `node_conv2d_123` | 7 nodes, 2 linear | 3.15M | available |
| R166 | linear | `node_conv2d_125` | Conv | 2.1M | available |
| R167 | linear | `node_conv2d_126` | Conv | 20.5k | available |
| R168 | linear | `node_conv2d_127` | Conv | 1.05M | edited (E006) |
| R169 | linear | `node_Conv_663` | Conv | 1.05M | available |
| R170 | branch | `node_conv2d_125` | 11 nodes, 4 linear | 4.22M | unavailable (E006) |
| R171 | linear | `node_conv2d_129` | Conv | 2.1M | available |
| R172 | linear | `node_Conv_670` | Conv | 1.05M | available |
| R173 | branch | `node_conv2d_129` | 7 nodes, 2 linear | 3.15M | available |
| R174 | linear | `node_conv2d_131` | Conv | 2.1M | available |
| R175 | linear | `node_conv2d_132` | Conv | 20.5k | available |
| R176 | linear | `node_conv2d_133` | Conv | 1.05M | edited (E007) |
| R177 | linear | `node_Conv_677` | Conv | 1.05M | available |
| R178 | branch | `node_conv2d_131` | 11 nodes, 4 linear | 4.22M | unavailable (E007) |
| R179 | linear | `node_conv2d_135` | Conv | 2.1M | available |
| R180 | linear | `node_Conv_684` | Conv | 1.05M | available |
| R181 | branch | `node_conv2d_135` | 7 nodes, 2 linear | 3.15M | available |
| R182 | linear | `node_conv2d_137` | Conv | 2.1M | unavailable (E002) |
| R183 | linear | `node_conv2d_138` | Conv | 20.5k | unavailable (E002) |
| R184 | linear | `node_conv2d_139` | Conv | 1.05M | unavailable (E002) |
| R185 | linear | `node_Conv_691` | Conv | 1.05M | unavailable (E002) |
| R186 | branch | `node_conv2d_137` | 11 nodes, 4 linear | 4.22M | edited (E002) |
| R187 | linear | `node_conv2d_141` | Conv | 2.1M | available |
| R188 | linear | `node_Conv_698` | Conv | 1.05M | available |
| R189 | branch | `node_conv2d_141` | 7 nodes, 2 linear | 3.15M | available |
| R190 | linear | `node_conv2d_143` | Conv | 2.1M | available |
| R191 | linear | `node_conv2d_144` | Conv | 20.5k | available |
| R192 | linear | `node_conv2d_145` | Conv | 1.05M | edited (E004) |
| R193 | linear | `node_Conv_705` | Conv | 1.05M | available |
| R194 | branch | `node_conv2d_143` | 11 nodes, 4 linear | 4.22M | unavailable (E004) |
| R195 | linear | `node_conv2d_147` | Conv | 2.1M | available |
| R196 | linear | `node_Conv_712` | Conv | 1.05M | available |
| R197 | branch | `node_conv2d_147` | 7 nodes, 2 linear | 3.15M | available |
| R198 | linear | `node_conv2d_149` | Conv | 2.1M | unavailable (E001) |
| R199 | linear | `node_conv2d_150` | Conv | 20.5k | unavailable (E001) |
| R200 | linear | `node_conv2d_151` | Conv | 1.05M | unavailable (E001) |
| R201 | linear | `node_Conv_719` | Conv | 1.05M | unavailable (E001) |
| R202 | branch | `node_conv2d_149` | 11 nodes, 4 linear | 4.22M | edited (E001) |
| R203 | linear | `node_conv2d_153` | Conv | 2.1M | available |
| R204 | linear | `node_Conv_726` | Conv | 1.05M | available |
| R205 | branch | `node_conv2d_153` | 7 nodes, 2 linear | 3.15M | available |
| R206 | linear | `node_conv2d_155` | Conv | 2.1M | available |
| R207 | linear | `node_conv2d_156` | Conv | 20.5k | available |
| R208 | linear | `node_conv2d_157` | Conv | 1.05M | edited (E003) |
| R209 | linear | `node_Conv_733` | Conv | 1.05M | available |
| R210 | branch | `node_conv2d_155` | 11 nodes, 4 linear | 4.22M | unavailable (E003) |
| R211 | linear | `node_conv2d_159` | Conv | 2.1M | available |
| R212 | linear | `node_Conv_740` | Conv | 1.05M | available |
| R213 | branch | `node_conv2d_159` | 7 nodes, 2 linear | 3.15M | available |
| R214 | linear | `node_conv2d_161` | Conv | 2.1M | available |
| R215 | linear | `node_conv2d_162` | Conv | 20.5k | available |
| R216 | linear | `node_conv2d_163` | Conv | 1.05M | edited (E005) |
| R217 | linear | `node_Conv_747` | Conv | 1.05M | available |
| R218 | branch | `node_conv2d_161` | 11 nodes, 4 linear | 4.22M | unavailable (E005) |
| R219 | linear | `node_conv2d_165` | Conv | 2.1M | available |
| R220 | linear | `node_Conv_754` | Conv | 1.05M | available |
| R221 | branch | `node_conv2d_165` | 7 nodes, 2 linear | 3.15M | available |
| R222 | linear | `node_conv2d_167` | Conv | 2.1M | available |
| R223 | linear | `node_conv2d_168` | Conv | 20.5k | available |
| R224 | linear | `node_conv2d_169` | Conv | 1.05M | edited (E008) |
| R225 | linear | `node_Conv_761` | Conv | 1.05M | available |
| R226 | branch | `node_conv2d_167` | 11 nodes, 4 linear | 4.22M | unavailable (E008) |
| R227 | linear | `node_conv2d_171` | Conv | 2.1M | available |
| R228 | linear | `node_Conv_768` | Conv | 1.05M | available |
| R229 | branch | `node_conv2d_171` | 7 nodes, 2 linear | 3.15M | available |
| R230 | linear | `node_Conv_372` | Conv | 2.1M | available |
| R231 | branch | `node_conv2d_100` | 243 nodes, 74 linear | 92.6M | unavailable (E012) |
| R232 | linear | `node_conv2d_174` | Conv | 525k | available |
| R233 | linear | `node_conv2d_175` | Conv | 10.2k | available |
| R234 | linear | `node_conv2d_176` | Conv | 263k | available |
| R235 | linear | `node_Conv_775` | Conv | 263k | available |
| R236 | branch | `node_conv2d_174` | 11 nodes, 4 linear | 1.06M | available |
| R237 | linear | `node_conv2d_178` | Conv | 525k | available |
| R238 | linear | `node_Conv_782` | Conv | 263k | available |
| R239 | branch | `node_conv2d_178` | 7 nodes, 2 linear | 788k | available |
| R240 | linear | `node_conv2d_180` | Conv | 525k | available |
| R241 | linear | `node_conv2d_181` | Conv | 10.2k | available |
| R242 | linear | `node_conv2d_182` | Conv | 263k | available |
| R243 | linear | `node_Conv_789` | Conv | 263k | available |
| R244 | branch | `node_conv2d_180` | 11 nodes, 4 linear | 1.06M | available |
| R245 | linear | `node_conv2d_184` | Conv | 525k | available |
| R246 | linear | `node_Conv_796` | Conv | 263k | available |
| R247 | branch | `node_conv2d_184` | 7 nodes, 2 linear | 788k | available |
| R248 | linear | `node_Conv_373` | Conv | 524k | available |
| R249 | branch | `node_conv2d_51` | 447 nodes, 136 linear | 112M | unavailable (E012) |
| R250 | linear | `node_conv2d_187` | Conv | 132k | available |
| R251 | linear | `node_conv2d_188` | Conv | 5.12k | available |
| R252 | linear | `node_conv2d_189` | Conv | 65.8k | available |
| R253 | linear | `node_Conv_803` | Conv | 65.8k | available |
| R254 | branch | `node_conv2d_187` | 11 nodes, 4 linear | 268k | available |
| R255 | linear | `node_conv2d_191` | Conv | 132k | available |
| R256 | linear | `node_Conv_810` | Conv | 65.8k | available |
| R257 | branch | `node_conv2d_191` | 7 nodes, 2 linear | 197k | available |
| R258 | linear | `node_conv2d_193` | Conv | 132k | available |
| R259 | linear | `node_conv2d_194` | Conv | 5.12k | available |
| R260 | linear | `node_conv2d_195` | Conv | 65.8k | available |
| R261 | linear | `node_Conv_817` | Conv | 65.8k | available |
| R262 | branch | `node_conv2d_193` | 11 nodes, 4 linear | 268k | available |
| R263 | linear | `node_conv2d_197` | Conv | 132k | available |
| R264 | linear | `node_Conv_824` | Conv | 65.8k | available |
| R265 | branch | `node_conv2d_197` | 7 nodes, 2 linear | 197k | available |
| R266 | linear | `node_Conv_374` | Conv | 131k | available |
| R267 | branch | `node_conv2d_26` | 571 nodes, 174 linear | 115M | unavailable (E012) |
| R268 | linear | `node_conv2d_200` | Conv | 33k | available |
| R269 | linear | `node_conv2d_201` | Conv | 2.56k | available |
| R270 | linear | `node_conv2d_202` | Conv | 16.5k | available |
| R271 | linear | `node_Conv_831` | Conv | 16.5k | available |
| R272 | branch | `node_conv2d_200` | 11 nodes, 4 linear | 68.6k | available |
| R273 | linear | `node_conv2d_204` | Conv | 33k | available |
| R274 | linear | `node_Conv_838` | Conv | 16.5k | available |
| R275 | branch | `node_conv2d_204` | 7 nodes, 2 linear | 49.5k | available |
| R276 | linear | `node_conv2d_206` | Conv | 33k | available |
| R277 | linear | `node_conv2d_207` | Conv | 2.56k | available |
| R278 | linear | `node_conv2d_208` | Conv | 16.5k | available |
| R279 | linear | `node_Conv_845` | Conv | 16.5k | available |
| R280 | branch | `node_conv2d_206` | 11 nodes, 4 linear | 68.6k | available |
| R281 | linear | `node_conv2d_210` | Conv | 33k | available |
| R282 | linear | `node_Conv_852` | Conv | 16.5k | available |
| R283 | branch | `node_conv2d_210` | 7 nodes, 2 linear | 49.5k | available |
| R284 | linear | `node_Conv_375` | Conv | 32.8k | available |
| R285 | branch | `node_conv2d_13` | 655 nodes, 200 linear | 116M | unavailable (E012) |
| R286 | linear | `node_conv2d_213` | Conv | 8.32k | available |
| R287 | linear | `node_conv2d_214` | Conv | 1.28k | available |
| R288 | linear | `node_conv2d_215` | Conv | 4.16k | available |
| R289 | linear | `node_Conv_859` | Conv | 4.16k | available |
| R290 | branch | `node_conv2d_213` | 11 nodes, 4 linear | 17.9k | available |
| R291 | linear | `node_conv2d_217` | Conv | 8.32k | available |
| R292 | linear | `node_Conv_866` | Conv | 4.16k | available |
| R293 | branch | `node_conv2d_217` | 7 nodes, 2 linear | 12.5k | available |
| R294 | linear | `node_conv2d_219` | Conv | 8.32k | available |
| R295 | linear | `node_conv2d_220` | Conv | 1.28k | available |
| R296 | linear | `node_conv2d_221` | Conv | 4.16k | available |
| R297 | linear | `node_Conv_873` | Conv | 4.16k | available |
| R298 | branch | `node_conv2d_219` | 11 nodes, 4 linear | 17.9k | available |
| R299 | linear | `node_conv2d_223` | Conv | 8.32k | available |
| R300 | linear | `node_Conv_880` | Conv | 4.16k | available |
| R301 | branch | `node_conv2d_223` | 7 nodes, 2 linear | 12.5k | available |
| R302 | linear | `node_conv2d_225` | Conv | 1.73k | available |
| R303 | branch | `node_conv2d` | 738 nodes, 226 linear | 116M | unavailable (E012) |
<!-- smol:end 2 -->

## 3. Per-region analysis

<!-- smol:begin 3 -->
Computed on the base model, quick subset. See the legend under each table.

### Linear ops

| ID | Node | Params | Weight rank | Output rank | Input coverage |
|---|---|---|---|---|---|
| R001 | `node_conv2d` | 1.79k | 25/27 | 24/64 | 1 |
| R002 | `node_conv2d_1` | 8.32k | 54/64 | 24/128 | 0.406 |
| R003 | `node_conv2d_2` | 1.28k | 9/9 | 44/128 | 0.188 |
| R004 | `node_conv2d_3` | 4.16k | 40/64 | 4/64 | 0.109 |
| R005 | `node_Conv_383` | 4.16k | 36/64 | 15/64 | 0.719 |
| R007 | `node_conv2d_5` | 8.32k | 57/64 | 36/128 | 0.625 |
| R008 | `node_Conv_390` | 4.16k | 26/64 | 19/64 | 0.875 |
| R010 | `node_conv2d_7` | 8.32k | 56/64 | 32/128 | 0.641 |
| R011 | `node_conv2d_8` | 1.28k | 9/9 | 47/128 | 0.25 |
| R012 | `node_conv2d_9` | 4.16k | 42/64 | 5/64 | 0.141 |
| R013 | `node_Conv_397` | 4.16k | 37/64 | 13/64 | 0.625 |
| R015 | `node_conv2d_11` | 8.32k | 53/64 | 37/128 | 0.688 |
| R016 | `node_Conv_404` | 4.16k | 27/64 | 18/64 | 0.859 |
| R018 | `node_conv2d_13` | 32.9k | 102/128 | 42/128 | 0.641 |
| R019 | `node_conv2d_14` | 33k | 107/128 | 37/256 | 0.43 |
| R020 | `node_conv2d_15` | 2.56k | 9/9 | 81/256 | 0.145 |
| R021 | `node_conv2d_16` | 16.5k | 78/128 | 11/128 | 0.125 |
| R022 | `node_Conv_411` | 16.5k | 88/128 | 53/128 | 0.594 |
| R024 | `node_conv2d_18` | 33k | 111/128 | 62/256 | 0.617 |
| R025 | `node_Conv_418` | 16.5k | 76/128 | 54/128 | 0.852 |
| R027 | `node_conv2d_20` | 33k | 111/128 | 58/256 | 0.672 |
| R028 | `node_conv2d_21` | 2.56k | 9/9 | 97/256 | 0.227 |
| R029 | `node_conv2d_22` | 16.5k | 80/128 | 11/128 | 0.148 |
| R030 | `node_Conv_425` | 16.5k | 89/128 | 56/128 | 0.656 |
| R032 | `node_conv2d_24` | 33k | 112/128 | 75/256 | 0.758 |
| R033 | `node_Conv_432` | 16.5k | 86/128 | 67/128 | 0.883 |
| R035 | `node_conv2d_26` | 131k | 199/256 | 57/256 | 0.703 |
| R036 | `node_conv2d_27` | 132k | 199/256 | 40/512 | 0.305 |
| R037 | `node_conv2d_28` | 5.12k | 9/9 | 113/512 | 0.0781 |
| R038 | `node_conv2d_29` | 65.8k | 150/256 | 21/256 | 0.113 |
| R039 | `node_Conv_439` | 65.8k | 178/256 | 101/256 | 0.711 |
| R041 | `node_conv2d_31` | 132k | 214/256 | 100/512 | 0.555 |
| R042 | `node_Conv_446` | 65.8k | 154/256 | 108/256 | 0.895 |
| R044 | `node_conv2d_33` | 132k | 215/256 | 86/512 | 0.594 |
| R045 | `node_conv2d_34` | 5.12k | 9/9 | 160/512 | 0.168 |
| R046 | `node_conv2d_35` | 65.8k | 161/256 | 30/256 | 0.156 |
| R047 | `node_Conv_453` | 65.8k | 177/256 | 120/256 | 0.766 |
| R049 | `node_conv2d_37` | 132k | 223/256 | 123/512 | 0.703 |
| R050 | `node_Conv_460` | 65.8k | 176/256 | 140/256 | 0.91 |
| R052 | `node_conv2d_39` | 132k | 224/256 | 111/512 | 0.719 |
| R053 | `node_conv2d_40` | 5.12k | 9/9 | 206/512 | 0.217 |
| R054 | `node_conv2d_41` | 65.8k | 169/256 | 31/256 | 0.168 |
| R055 | `node_Conv_467` | 65.8k | 180/256 | 132/256 | 0.809 |
| R057 | `node_conv2d_43` | 132k | 226/256 | 148/512 | 0.785 |
| R058 | `node_Conv_474` | 65.8k | 180/256 | 148/256 | 0.926 |
| R060 | `node_conv2d_45` | 132k | 224/256 | 127/512 | 0.777 |
| R061 | `node_conv2d_46` | 5.12k | 9/9 | 191/512 | 0.248 |
| R062 | `node_conv2d_47` | 65.8k | 174/256 | 36/256 | 0.18 |
| R063 | `node_Conv_481` | 65.8k | 179/256 | 107/256 | 0.711 |
| R065 | `node_conv2d_49` | 132k | 227/256 | 153/512 | 0.809 |
| R066 | `node_Conv_488` | 65.8k | 161/256 | 82/256 | 0.898 |
| R068 | `node_conv2d_51` | 525k | 380/512 | 136/512 | 0.801 |
| R069 | `node_conv2d_52` | 525k | 370/512 | 70/1024 | 0.32 |
| R070 | `node_conv2d_53` | 10.2k | 9/9 | 208/1024 | 0.0684 |
| R071 | `node_conv2d_54` | 263k | 308/512 | 42/512 | 0.104 |
| R072 | `node_Conv_495` | 263k | 327/512 | 209/512 | 0.734 |
| R074 | `node_conv2d_56` | 525k | 419/512 | 164/1024 | 0.568 |
| R075 | `node_Conv_502` | 263k | 357/512 | 257/512 | 0.902 |
| R077 | `node_conv2d_58` | 525k | 419/512 | 146/1024 | 0.637 |
| R078 | `node_conv2d_59` | 10.2k | 9/9 | 344/1024 | 0.143 |
| R079 | `node_conv2d_60` | 263k | 313/512 | 46/512 | 0.107 |
| R080 | `node_Conv_509` | 263k | 338/512 | 250/512 | 0.711 |
| R082 | `node_conv2d_62` | 525k | 442/512 | 237/1024 | 0.73 |
| R083 | `node_Conv_516` | 263k | 372/512 | 313/512 | 0.938 |
| R085 | `node_conv2d_64` | 525k | 431/512 | 227/1024 | 0.775 |
| R086 | `node_conv2d_65` | 10.2k | 9/9 | 429/1024 | 0.222 |
| R087 | `node_conv2d_66` | 263k | 311/512 | 48/512 | 0.109 |
| R088 | `node_Conv_523` | 263k | 329/512 | 261/512 | 0.727 |
| R090 | `node_conv2d_68` | 525k | 452/512 | 291/1024 | 0.811 |
| R091 | `node_Conv_530` | 263k | 372/512 | 328/512 | 0.947 |
| R093 | `node_conv2d_70` | 525k | 450/512 | 274/1024 | 0.832 |
| R094 | `node_conv2d_71` | 10.2k | 9/9 | 540/1024 | 0.268 |
| R095 | `node_conv2d_72` | 263k | 344/512 | 47/512 | 0.111 |
| R096 | `node_Conv_537` | 263k | 366/512 | 304/512 | 0.855 |
| R098 | `node_conv2d_74` | 525k | 457/512 | 325/1024 | 0.859 |
| R099 | `node_Conv_544` | 263k | 370/512 | 315/512 | 0.953 |
| R101 | `node_conv2d_76` | 525k | 415/512 | 296/1024 | 0.873 |
| R102 | `node_conv2d_77` | 10.2k | 9/9 | 403/1024 | 0.289 |
| R103 | `node_conv2d_78` | 263k | 311/512 | 49/512 | 0.111 |
| R104 | `node_Conv_551` | 263k | 261/512 | 186/512 | 0.508 |
| R106 | `node_conv2d_80` | 525k | 458/512 | 350/1024 | 0.879 |
| R107 | `node_Conv_558` | 263k | 371/512 | 332/512 | 0.957 |
| R109 | `node_conv2d_82` | 525k | 452/512 | 341/1024 | 0.891 |
| R110 | `node_conv2d_83` | 10.2k | 9/9 | 570/1024 | 0.333 |
| R111 | `node_conv2d_84` | 263k | 345/512 | 53/512 | 0.113 |
| R112 | `node_Conv_565` | 263k | 350/512 | 272/512 | 0.824 |
| R114 | `node_conv2d_86` | 525k | 459/512 | 366/1024 | 0.9 |
| R115 | `node_Conv_572` | 263k | 364/512 | 311/512 | 0.953 |
| R117 | `node_conv2d_88` | 525k | 444/512 | 346/1024 | 0.904 |
| R118 | `node_conv2d_89` | 10.2k | 9/9 | 508/1024 | 0.338 |
| R119 | `node_conv2d_90` | 263k | 310/512 | 53/512 | 0.113 |
| R120 | `node_Conv_579` | 263k | 326/512 | 229/512 | 0.715 |
| R122 | `node_conv2d_92` | 525k | 460/512 | 378/1024 | 0.908 |
| R123 | `node_Conv_586` | 263k | 366/512 | 310/512 | 0.947 |
| R125 | `node_conv2d_94` | 525k | 445/512 | 359/1024 | 0.91 |
| R126 | `node_conv2d_95` | 10.2k | 9/9 | 527/1024 | 0.351 |
| R127 | `node_conv2d_96` | 263k | 299/512 | 52/512 | 0.111 |
| R128 | `node_Conv_593` | 263k | 286/512 | 153/512 | 0.699 |
| R130 | `node_conv2d_98` | 525k | 457/512 | 382/1024 | 0.912 |
| R131 | `node_Conv_600` | 263k | 309/512 | 259/512 | 0.93 |
| R133 | `node_conv2d_100` | 2.1M | 818/1024 | 460/1024 | 0.887 |
| R134 | `node_conv2d_101` | 2.1M | 794/1024 | 273/2048 | 0.449 |
| R135 | `node_conv2d_102` | 20.5k | 9/9 | 780/2048 | 0.133 |
| R136 | `node_conv2d_103` | 1.05M | 685/1024 | 56/1024 | 0.0576 |
| R137 | `node_Conv_607` | 1.05M | 697/1024 | 549/1024 | 0.778 |
| R139 | `node_conv2d_105` | 2.1M | 884/1024 | 286/2048 | 0.607 |
| R140 | `node_Conv_614` | 1.05M | 795/1024 | 661/1024 | 0.896 |
| R142 | `node_conv2d_107` | 2.1M | 924/1024 | 594/2048 | 0.796 |
| R143 | `node_conv2d_108` | 20.5k | 9/9 | 1268/2048 | 0.29 |
| R144 | `node_conv2d_109` | 1.05M | 740/1024 | 58/1024 | 0.0586 |
| R145 | `node_Conv_621` | 1.05M | 756/1024 | 693/1024 | 0.91 |
| R147 | `node_conv2d_111` | 2.1M | 921/1024 | 538/2048 | 0.837 |
| R148 | `node_Conv_628` | 1.05M | 788/1024 | 688/1024 | 0.926 |
| R150 | `node_conv2d_113` | 2.1M | 932/1024 | 750/2048 | 0.88 |
| R151 | `node_conv2d_114` | 20.5k | 9/9 | 1443/2048 | 0.366 |
| R152 | `node_conv2d_115` | 1.05M | 744/1024 | 57/1024 | 0.0586 |
| R153 | `node_Conv_635` | 1.05M | 743/1024 | 690/1024 | 0.889 |
| R155 | `node_conv2d_117` | 2.1M | 928/1024 | 652/2048 | 0.883 |
| R156 | `node_Conv_642` | 1.05M | 784/1024 | 697/1024 | 0.938 |
| R158 | `node_conv2d_119` | 2.1M | 932/1024 | 790/2048 | 0.904 |
| R159 | `node_conv2d_120` | 20.5k | 9/9 | 1471/2048 | 0.386 |
| R160 | `node_conv2d_121` | 1.05M | 747/1024 | 53/1024 | 0.0586 |
| R161 | `node_Conv_649` | 1.05M | 739/1024 | 684/1024 | 0.869 |
| R163 | `node_conv2d_123` | 2.1M | 931/1024 | 723/2048 | 0.906 |
| R164 | `node_Conv_656` | 1.05M | 781/1024 | 704/1024 | 0.944 |
| R166 | `node_conv2d_125` | 2.1M | 941/1024 | 836/2048 | 0.92 |
| R167 | `node_conv2d_126` | 20.5k | 9/9 | 1622/2048 | 0.408 |
| R168 | `node_conv2d_127` | 1.05M | 764/1024 | 13/1024 | 0.0566 |
| R169 | `node_Conv_663` | 1.05M | 766/1024 | 736/1024 | 0.941 |
| R171 | `node_conv2d_129` | 2.1M | 934/1024 | 767/2048 | 0.919 |
| R172 | `node_Conv_670` | 1.05M | 781/1024 | 712/1024 | 0.95 |
| R174 | `node_conv2d_131` | 2.1M | 926/1024 | 820/2048 | 0.929 |
| R175 | `node_conv2d_132` | 20.5k | 9/9 | 1474/2048 | 0.4 |
| R176 | `node_conv2d_133` | 1.05M | 745/1024 | 8/1024 | 0.0537 |
| R177 | `node_Conv_677` | 1.05M | 733/1024 | 632/1024 | 0.817 |
| R179 | `node_conv2d_135` | 2.1M | 936/1024 | 797/2048 | 0.927 |
| R180 | `node_Conv_684` | 1.05M | 777/1024 | 712/1024 | 0.954 |
| R182 | `node_conv2d_137` | 2.1M | 894/1024 | 770/2048 | 0.934 |
| R183 | `node_conv2d_138` | 20.5k | 9/9 | 1040/2048 | 0.376 |
| R184 | `node_conv2d_139` | 1.05M | 759/1024 | 2/1024 | 0.0527 |
| R185 | `node_Conv_691` | 1.05M | 705/1024 | 284/1024 | 0.331 |
| R187 | `node_conv2d_141` | 2.1M | 939/1024 | 817/2048 | 0.933 |
| R188 | `node_Conv_698` | 1.05M | 777/1024 | 714/1024 | 0.956 |
| R190 | `node_conv2d_143` | 2.1M | 944/1024 | 871/2048 | 0.939 |
| R191 | `node_conv2d_144` | 20.5k | 9/9 | 1715/2048 | 0.425 |
| R192 | `node_conv2d_145` | 1.05M | 770/1024 | 1/1024 | 0.0479 |
| R193 | `node_Conv_705` | 1.05M | 773/1024 | 748/1024 | 0.963 |
| R195 | `node_conv2d_147` | 2.1M | 941/1024 | 839/2048 | 0.939 |
| R196 | `node_Conv_712` | 1.05M | 776/1024 | 716/1024 | 0.959 |
| R198 | `node_conv2d_149` | 2.1M | 947/1024 | 863/2048 | 0.935 |
| R199 | `node_conv2d_150` | 20.5k | 9/9 | 1604/2048 | 0.421 |
| R200 | `node_conv2d_151` | 1.05M | 787/1024 | 1/1024 | 0.000977 |
| R201 | `node_Conv_719` | 1.05M | 756/1024 | 403/1024 | 0.521 |
| R203 | `node_conv2d_153` | 2.1M | 943/1024 | 853/2048 | 0.942 |
| R204 | `node_Conv_726` | 1.05M | 773/1024 | 712/1024 | 0.96 |
| R206 | `node_conv2d_155` | 2.1M | 945/1024 | 879/2048 | 0.943 |
| R207 | `node_conv2d_156` | 20.5k | 9/9 | 1745/2048 | 0.429 |
| R208 | `node_conv2d_157` | 1.05M | 781/1024 | 1/1024 | 0.000977 |
| R209 | `node_Conv_733` | 1.05M | 766/1024 | 734/1024 | 0.949 |
| R211 | `node_conv2d_159` | 2.1M | 946/1024 | 866/2048 | 0.946 |
| R212 | `node_Conv_740` | 1.05M | 768/1024 | 701/1024 | 0.96 |
| R214 | `node_conv2d_161` | 2.1M | 941/1024 | 882/2048 | 0.948 |
| R215 | `node_conv2d_162` | 20.5k | 9/9 | 1743/2048 | 0.431 |
| R216 | `node_conv2d_163` | 1.05M | 764/1024 | 1/1024 | 0.043 |
| R217 | `node_Conv_747` | 1.05M | 751/1024 | 723/1024 | 0.952 |
| R219 | `node_conv2d_165` | 2.1M | 947/1024 | 875/2048 | 0.949 |
| R220 | `node_Conv_754` | 1.05M | 754/1024 | 670/1024 | 0.955 |
| R222 | `node_conv2d_167` | 2.1M | 824/1024 | 703/2048 | 0.943 |
| R223 | `node_conv2d_168` | 20.5k | 9/9 | 1003/2048 | 0.343 |
| R224 | `node_conv2d_169` | 1.05M | 741/1024 | 49/1024 | 0.0557 |
| R225 | `node_Conv_761` | 1.05M | 595/1024 | 263/1024 | 0.332 |
| R227 | `node_conv2d_171` | 2.1M | 946/1024 | 870/2048 | 0.945 |
| R228 | `node_Conv_768` | 1.05M | 663/1024 | 554/1024 | 0.937 |
| R230 | `node_Conv_372` | 2.1M | 676/1024 | 616/2048 | 0.943 |
| R232 | `node_conv2d_174` | 525k | 458/512 | 345/1024 | 0.854 |
| R233 | `node_conv2d_175` | 10.2k | 9/9 | 544/1024 | 0.337 |
| R234 | `node_conv2d_176` | 263k | 320/512 | 44/512 | 0.107 |
| R235 | `node_Conv_775` | 263k | 342/512 | 247/512 | 0.732 |
| R237 | `node_conv2d_178` | 525k | 461/512 | 365/1024 | 0.877 |
| R238 | `node_Conv_782` | 263k | 410/512 | 345/512 | 0.832 |
| R240 | `node_conv2d_180` | 525k | 447/512 | 329/1024 | 0.816 |
| R241 | `node_conv2d_181` | 10.2k | 9/9 | 536/1024 | 0.321 |
| R242 | `node_conv2d_182` | 263k | 323/512 | 45/512 | 0.104 |
| R243 | `node_Conv_789` | 263k | 313/512 | 233/512 | 0.734 |
| R245 | `node_conv2d_184` | 525k | 462/512 | 370/1024 | 0.838 |
| R246 | `node_Conv_796` | 263k | 391/512 | 342/512 | 0.828 |
| R248 | `node_Conv_373` | 524k | 347/512 | 272/1024 | 0.83 |
| R250 | `node_conv2d_187` | 132k | 230/256 | 158/512 | 0.801 |
| R251 | `node_conv2d_188` | 5.12k | 9/9 | 232/512 | 0.309 |
| R252 | `node_conv2d_189` | 65.8k | 176/256 | 37/256 | 0.18 |
| R253 | `node_Conv_803` | 65.8k | 179/256 | 124/256 | 0.68 |
| R255 | `node_conv2d_191` | 132k | 230/256 | 174/512 | 0.848 |
| R256 | `node_Conv_810` | 65.8k | 195/256 | 156/256 | 0.824 |
| R258 | `node_conv2d_193` | 132k | 230/256 | 158/512 | 0.766 |
| R259 | `node_conv2d_194` | 5.12k | 9/9 | 219/512 | 0.309 |
| R260 | `node_conv2d_195` | 65.8k | 178/256 | 39/256 | 0.176 |
| R261 | `node_Conv_817` | 65.8k | 168/256 | 116/256 | 0.633 |
| R263 | `node_conv2d_197` | 132k | 237/256 | 182/512 | 0.801 |
| R264 | `node_Conv_824` | 65.8k | 196/256 | 161/256 | 0.797 |
| R266 | `node_Conv_374` | 131k | 189/256 | 145/512 | 0.734 |
| R268 | `node_conv2d_200` | 33k | 115/128 | 80/256 | 0.711 |
| R269 | `node_conv2d_201` | 2.56k | 9/9 | 126/256 | 0.312 |
| R270 | `node_conv2d_202` | 16.5k | 90/128 | 23/128 | 0.242 |
| R271 | `node_Conv_831` | 16.5k | 89/128 | 66/128 | 0.695 |
| R273 | `node_conv2d_204` | 33k | 116/128 | 92/256 | 0.852 |
| R274 | `node_Conv_838` | 16.5k | 100/128 | 81/128 | 0.766 |
| R276 | `node_conv2d_206` | 33k | 115/128 | 78/256 | 0.641 |
| R277 | `node_conv2d_207` | 2.56k | 9/9 | 127/256 | 0.305 |
| R278 | `node_conv2d_208` | 16.5k | 89/128 | 31/128 | 0.258 |
| R279 | `node_Conv_845` | 16.5k | 80/128 | 60/128 | 0.703 |
| R281 | `node_conv2d_210` | 33k | 119/128 | 89/256 | 0.75 |
| R282 | `node_Conv_852` | 16.5k | 90/128 | 70/128 | 0.727 |
| R284 | `node_Conv_375` | 32.8k | 92/128 | 58/256 | 0.422 |
| R286 | `node_conv2d_213` | 8.32k | 57/64 | 35/128 | 0.625 |
| R287 | `node_conv2d_214` | 1.28k | 9/9 | 44/128 | 0.273 |
| R288 | `node_conv2d_215` | 4.16k | 43/64 | 11/64 | 0.266 |
| R289 | `node_Conv_859` | 4.16k | 36/64 | 16/64 | 0.656 |
| R291 | `node_conv2d_217` | 8.32k | 53/64 | 39/128 | 0.781 |
| R292 | `node_Conv_866` | 4.16k | 39/64 | 24/64 | 0.75 |
| R294 | `node_conv2d_219` | 8.32k | 56/64 | 31/128 | 0.594 |
| R295 | `node_conv2d_220` | 1.28k | 9/9 | 43/128 | 0.242 |
| R296 | `node_conv2d_221` | 4.16k | 43/64 | 12/64 | 0.219 |
| R297 | `node_Conv_873` | 4.16k | 36/64 | 26/64 | 0.625 |
| R299 | `node_conv2d_223` | 8.32k | 55/64 | 45/128 | 0.797 |
| R300 | `node_Conv_880` | 4.16k | 42/64 | 37/64 | 0.703 |
| R302 | `node_conv2d_225` | 1.73k | 3/3 | 3/3 | 0.266 |

*Weight rank / output rank: singular values needed for 99% of the energy of the weight matrix / of the output activations (low output rank → good `rank=` candidate). Input coverage: same for the input activations, divided by the input width (low → fits are less constrained there).*

### Linear pairs

| ID | First op | Params | Hidden | Channels for 50/90/99% importance | Dead | Gini |
|---|---|---|---|---|---|---|

*Importance of a hidden channel = norm of its outgoing weights × RMS of its activation. Few channels holding most importance (high Gini) → good `width=` candidate.*

### Residual branches

| ID | First linear op | Params | Branch / skip norm | Ablation error |
|---|---|---|---|---|
| R006 | `node_conv2d_1` | 17.9k | 0.762 | 3.85e+04% |
| R009 | `node_conv2d_5` | 12.5k | 0.189 | 1.74e+03% |
| R014 | `node_conv2d_7` | 17.9k | 0.774 | 5.4e+03% |
| R017 | `node_conv2d_11` | 12.5k | 0.47 | 2.19% |
| R023 | `node_conv2d_14` | 68.6k | 0.191 | 2.14% |
| R026 | `node_conv2d_18` | 49.5k | 0.108 | 1.23% |
| R031 | `node_conv2d_20` | 68.6k | 0.138 | 1.73% |
| R034 | `node_conv2d_24` | 49.5k | 0.101 | 1.3% |
| R040 | `node_conv2d_27` | 268k | 0.101 | 1.38% |
| R043 | `node_conv2d_31` | 197k | 0.0723 | 0.756% |
| R048 | `node_conv2d_33` | 268k | 0.0836 | 1.09% |
| R051 | `node_conv2d_37` | 197k | 0.0584 | 0.801% |
| R056 | `node_conv2d_39` | 268k | 0.0633 | 1% |
| R059 | `node_conv2d_43` | 197k | 0.0508 | 0.611% |
| R064 | `node_conv2d_45` | 268k | 0.0895 | 1.44% |
| R067 | `node_conv2d_49` | 197k | 0.967 | 1.83% |
| R073 | `node_conv2d_52` | 1.06M | 1.53 | 3.17% |
| R076 | `node_conv2d_56` | 788k | 0.166 | 1.18% |
| R081 | `node_conv2d_58` | 1.06M | 0.0851 | 0.99% |
| R084 | `node_conv2d_62` | 788k | 0.0745 | 0.737% |
| R089 | `node_conv2d_64` | 1.06M | 0.0776 | 0.778% |
| R092 | `node_conv2d_68` | 788k | 0.0624 | 0.688% |
| R097 | `node_conv2d_70` | 1.06M | 0.083 | 1.41% |
| R100 | `node_conv2d_74` | 788k | 0.0777 | 0.741% |
| R105 | `node_conv2d_76` | 1.06M | 0.0476 | 0.481% |
| R108 | `node_conv2d_80` | 788k | 0.0581 | 0.631% |
| R113 | `node_conv2d_82` | 1.06M | 0.0658 | 1.06% |
| R116 | `node_conv2d_86` | 788k | 0.0693 | 0.671% |
| R121 | `node_conv2d_88` | 1.06M | 0.0581 | 0.842% |
| R124 | `node_conv2d_92` | 788k | 0.0702 | 0.699% |
| R129 | `node_conv2d_94` | 1.06M | 0.183 | 0.89% |
| R132 | `node_conv2d_98` | 788k | 0.961 | 1.21% |
| R138 | `node_conv2d_101` | 4.22M | 0.666 | 1.45% |
| R141 | `node_conv2d_105` | 3.15M | 0.426 | 1.35% |
| R146 | `node_conv2d_107` | 4.22M | 0.25 | 0.819% |
| R149 | `node_conv2d_111` | 3.15M | 0.328 | 1.16% |
| R154 | `node_conv2d_113` | 4.22M | 0.137 | 0.575% |
| R157 | `node_conv2d_117` | 3.15M | 0.291 | 1.13% |
| R162 | `node_conv2d_119` | 4.22M | 0.132 | 0.448% |
| R165 | `node_conv2d_123` | 3.15M | 0.272 | 1.08% |
| R170 | `node_conv2d_125` | 4.22M | 0.0879 | 0.317% |
| R173 | `node_conv2d_129` | 3.15M | 0.255 | 1.02% |
| R178 | `node_conv2d_131` | 4.22M | 0.129 | 0.535% |
| R181 | `node_conv2d_135` | 3.15M | 0.238 | 1.03% |
| R186 | `node_conv2d_137` | 4.22M | 0.0368 | 0.177% |
| R189 | `node_conv2d_141` | 3.15M | 0.235 | 1.01% |
| R194 | `node_conv2d_143` | 4.22M | 0.0889 | 0.314% |
| R197 | `node_conv2d_147` | 3.15M | 0.233 | 1.02% |
| R202 | `node_conv2d_149` | 4.22M | 0.0195 | 0.0772% |
| R205 | `node_conv2d_153` | 3.15M | 0.232 | 1.02% |
| R210 | `node_conv2d_155` | 4.22M | 0.0675 | 0.232% |
| R213 | `node_conv2d_159` | 3.15M | 0.246 | 1.08% |
| R218 | `node_conv2d_161` | 4.22M | 0.105 | 0.34% |
| R221 | `node_conv2d_165` | 3.15M | 0.287 | 1.13% |
| R226 | `node_conv2d_167` | 4.22M | 0.12 | 0.567% |
| R229 | `node_conv2d_171` | 3.15M | 0.929 | 1.34% |
| R231 | `node_conv2d_100` | 92.6M | 5.5 | 1.23e+03% |
| R236 | `node_conv2d_174` | 1.06M | 0.645 | 255% |
| R239 | `node_conv2d_178` | 788k | 0.35 | 1.6% |
| R244 | `node_conv2d_180` | 1.06M | 0.455 | 1.1% |
| R247 | `node_conv2d_184` | 788k | 0.991 | 1.29% |
| R249 | `node_conv2d_51` | 112M | 4.57 | 4.55e+04% |
| R254 | `node_conv2d_187` | 268k | 1.1 | 518% |
| R257 | `node_conv2d_191` | 197k | 0.169 | 1.01% |
| R262 | `node_conv2d_193` | 268k | 0.133 | 0.724% |
| R265 | `node_conv2d_197` | 197k | 0.995 | 1.14% |
| R267 | `node_conv2d_26` | 115M | 0.476 | 5.57% |
| R272 | `node_conv2d_200` | 68.6k | 1.28 | 76.1% |
| R275 | `node_conv2d_204` | 49.5k | 0.13 | 1.19% |
| R280 | `node_conv2d_206` | 68.6k | 0.109 | 1.01% |
| R283 | `node_conv2d_210` | 49.5k | 0.997 | 1.24% |
| R285 | `node_conv2d_13` | 116M | 0.274 | 8.6% |
| R290 | `node_conv2d_213` | 17.9k | 1.36 | 6.5% |
| R293 | `node_conv2d_217` | 12.5k | 0.273 | 1.78% |
| R298 | `node_conv2d_219` | 17.9k | 0.199 | 3% |
| R301 | `node_conv2d_223` | 12.5k | 0.99 | 1.44% |
| R303 | `node_conv2d` | 116M | 0.245 | 32.7% |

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

### F001: Remove the first (conv/SCA) branch of middle block 6
- Status: applied (E001)
- Region: R202 (`node_conv2d_149`), replacement: remove
- Local error: – · Error increase: 0.0827% (full search) · Saves: 4.22M parameters (3.64%), 811M MACs (1.28%)
- Confidence: high (branch ablation, no fit involved)
- Evidence: branch/skip norm 0.0195, the lowest of all 77 branches; ablation error 0.0772% (quick), 0.0827% (full). Its SCA conv R200 has input coverage 0.001 (the pooled attention input is almost constant).
- Reasoning: in the deep 16×16 middle stack the residual stream is large and several first branches contribute little; this one almost nothing. Best savings per error of all screened candidates (51M params per 1%).

### F002: Low-rank SCA (channel attention) convs in the middle blocks
- Status: rejected
- Region: R152 (`node_conv2d_115`) as representative of R136…R224, replacement: rank=8…256
- Local error: 0.053-0.21 (full) · Error increase: rank=256 0.0216%, rank=32 0.086% (full) · Saves: 0.52-0.98M parameters each, negligible MACs
- Confidence: medium
- Evidence: the report's output rank (1-58/1024) and the quick-subset fit (rank=64 at 7e-6%) are artifacts: the SCA conv acts on a globally pooled 1×1 vector, so the quick subset holds only 64 data points and rank 64 fits them exactly. On the 512-sample search split the error grows steadily with lower rank.
- Reasoning: ~11-24M params per 1% error, about 2-5× worse than branch removal; with a 0.45% budget not worth it. Also risky to generalize (fits with ≤512 data points for a 1024-dim map).

### F003: Low-rank 1×1 convs in the middle blocks
- Status: rejected
- Region: R150, R153, R155, R156 (block 5 expansion/projection convs), replacement: rank=256…640
- Local error: 0.09-0.44 · Error increase: 0.06-0.47% · Saves: 0.13-1.3M each
- Confidence: high
- Evidence: params per 1% error 0.8-7.8M, versus 24-51M for branch removals. Weight ranks (99%) are 740-950 of 1024, so the convs are close to full rank; the FFN branch (R155/R156) is much more sensitive than the conv branch.
- Reasoning: NAFNet's SimpleGate multiplies the two halves of the expansion output, so low-rank errors are amplified quadratically; not usable under a ~0.1 dB budget.

### F004: Remove the first branch of middle block 4
- Status: applied (E002)
- Region: R186 (`node_conv2d_137`), replacement: remove
- Local error: – · Error increase: 0.107% on top of F001 (full search; 0.177% alone, quick) · Saves: 4.22M parameters (3.64%), 811M MACs (1.28%)
- Confidence: high (branch ablation)
- Evidence: branch/skip norm 0.0368 (second lowest); after F001 the removal is cheaper (+0.12% quick) than alone, i.e. the two branches partly cancel.
- Reasoning: second-best savings per error (40M params per 1%). Other middle first branches cost 0.28-0.52% each after F001 (R218, R162, R178, R154) and exceed the per-finding limit.

### F005: Channel attention (SCA) is nearly constant in the late middle blocks
- Status: applied (E003-E008)
- Region: R168, R176, R192, R208, R216, R224 (SCA 1×1 convs of middle blocks 4-11, minus those removed by F001/F004), replacement: rank=4 (R168, R192, R208, R216), rank=16 (R176, R224)
- Local error: 0.0015-0.065 · Error increase: −0.00002% to +0.006% each (full search, after E002) · Saves: ~1.04M parameters each (≈6.2M total, 5.4%), negligible MACs
- Confidence: high for R192/R208/R216/R168 (increase ≤0.002% even at rank 1); medium for R176/R224 (fits use only 512 pooled data points, rank kept at 16)
- Evidence: input coverage of these convs is 0.001-0.057 (the pooled block features barely vary between images); rank=1 already reaches ≤0.004% increase for R168/R192/R208/R216. In contrast the SCA of middle blocks 0-3 (R136-R160: rank=16 costs 0.025-0.047%) and of the encoder/decoder stages (R071-R127, R234, R242: 0.016-0.21% at rank 16 for only 0.25M each) carry real image-dependent attention.
- Reasoning: deep in the 16×16 bottleneck the channel attention degenerates into a fixed per-channel scale. A low-rank map (in the rank=1 limit an affine constant) reproduces it; each removes ~1M parameters for essentially no error. These are the best savings per error in the model (>100M params per 1%).

### F006: Channel attention of the early middle blocks is low-rank enough at rank 32-64
- Status: applied (E009-E012)
- Region: R160, R152 (rank=32), R144, R136 (rank=64): SCA convs of middle blocks 0-3
- Local error: 0.10-0.21 · Error increase: +0.018 / +0.018 / +0.017 / +0.014% (full search) · Saves: 0.98M + 0.98M + 0.92M + 0.92M = 3.8M parameters (3.3%), negligible MACs
- Confidence: medium (pooled input: only 512 data points per fit; checked on the held-out split by finalize)
- Evidence: rank ladders 8/16/32 (R152, R160) and 32/64 (R136, R144); the marginal ratio (~50-60M params per 1%) was still the best available after F005 and better than the remaining branch removal (R210, ~24M per 1% once its SCA was already reduced by F005).
- Reasoning: unlike the late middle blocks, the SCA here is image-dependent, but still lives in a modest subspace; rank 32-64 keeps most of it.

### F007: Remaining candidates not worth the budget
- Status: rejected
- Region: R210/R194 remove (blocked by F005 edits inside them; ≤3.2M extra for ≥0.13%), SCA of encoder/decoder stages (R071-R127, R234, R242: ≤0.25M each, ≤15M params per 1%), all other branch removals (≥0.2% each), low-rank 1×1 convs (F003)
- Reasoning: at 0.27% global error (search), the next best option buys ≤15M params per 1% error, ~4× worse than what was applied. The remaining 0.18% of the combined budget is kept as reserve because the SCA fits are data-limited and the held-out split (128 samples) is noisier.

### Summary
NAFNet-SIDD-64 has little redundancy under a ~0.1 dB PSNR budget (global error 0.45%). The model is close to full rank everywhere that processes pixels: low-rank 1×1 convs and removing full-resolution blocks are expensive, because errors in the SimpleGate products are amplified and the output is input + a small residual. The redundancy sits in the 16×16 middle stack (80% of parameters): two first branches (blocks 4 and 6) can be removed outright (8.4M params), and the Simplified Channel Attention convs, 1M parameters each, are nearly constant in the late middle blocks (rank 4-16) and low-rank in the early ones (rank 32-64), another 10M parameters. MAC savings are small (−2.6%) because the middle stack runs at 16×16; compute is dominated by the full-resolution encoder/decoder stages, which turned out to be the most sensitive parts.

## 5. Combined result

<!-- smol:begin 5 -->
- **Applied edits:** 12
- **Parameters:** 116M → 97.5M (−15.9%)
- **MACs:** 63.2G → 61.6G (−2.58%)
- **Global error:** search 0.27%, held-out 0.318%
- **Optimized model:** `optimized.onnx` in the study directory (rebuilt from `edits.json`, not committed)

| Edit | Finding | Region | Replacement | Error increase | Params saved |
|---|---|---|---|---|---|
| E012 | F006 | R136 | rank=64 | 0.0143% | 917k |
| E011 | F006 | R144 | rank=64 | 0.0172% | 917k |
| E010 | F006 | R152 | rank=32 | 0.0174% | 983k |
| E009 | F006 | R160 | rank=32 | 0.0178% | 983k |
| E006 | F005 | R168 | rank=4 | 0.00199% | 1.04M |
| E007 | F005 | R176 | rank=16 | 0.00524% | 1.02M |
| E002 | F004 | R186 | remove | 0.107% | 4.22M |
| E004 | F005 | R192 | rank=4 | 0.000189% | 1.04M |
| E001 | F001 | R202 | remove | 0.0827% | 4.22M |
| E003 | F005 | R208 | rank=4 | -1.7e-05% | 1.04M |
| E005 | F005 | R216 | rank=4 | 0.00102% | 1.04M |
| E008 | F005 | R224 | rank=16 | 0.00591% | 1.02M |

**Evaluation command, original model:**

```
SIDD test split (640 crops, scenes 21-40): PSNR 40.016 dB, SSIM 0.9182
```

**Evaluation command, optimized model:**

```
SIDD test split (640 crops, scenes 21-40): PSNR 39.961 dB, SSIM 0.9178
```
<!-- smol:end 5 -->

## 6. Experiment log

<!-- Written by the LLM. One line per experiment, newest last:
- <date> <session/LLM model> · <command> · <result> · <decision and one-line reason>
-->
- 2026-11-29 session 1, Claude Opus 5.5, medium effort · start: 0 edits, 116M params, 63.2G MACs. Limits set in study.json to finding 0.2% / combined 0.45% (calibrate_limits.py on calibration scenes: global error 0.45% ≈ 0.1 dB PSNR, 1% ≈ 0.44 dB, 3% ≈ 2.5 dB, so the DA3 defaults are far too loose for a residual denoiser)
- 2026-11-29 Claude Opus 5.5 · `smol fit R152 rank=8,16,32,64,128` (quick) · rank=64 → 7e-6% · suspicious: 64 pooled data points, exact fit
- 2026-11-29 Claude Opus 5.5 · `smol fit R152 rank=32,64,128,256 --full` · 0.086 / 0.069 / 0.047 / 0.022% · F002 rejected, poor savings per error
- 2026-11-29 Claude Opus 5.5 · `smol fit R202/R186/R210/R194/R170 remove` (quick) · 0.077 / 0.177 / 0.232 / 0.314 / 0.317% · R202 and R186 candidates, the rest over the per-finding limit
- 2026-11-29 Claude Opus 5.5 · `smol fit R150/R153/R155/R156 rank=256…640` (quick) · 0.06-0.47%, ≤7.8M params per 1% · F003 rejected
- 2026-11-29 Claude Opus 5.5 · `smol fit R202 remove --full` · 0.0827% · F001 verified
- 2026-11-29 Claude Opus 5.5 · `smol apply R202 remove --finding F001` · E001, global 0.0827% · applied
- 2026-11-29 Claude Opus 5.5 · re-screen `smol fit R186/R178/R218/R154/R162 remove` (quick, after E001) · increase 0.12 / 0.48 / 0.28 / 0.52 / 0.38% · only R186 within limit
- 2026-11-29 Claude Opus 5.5 · `smol fit R186 remove --full` · +0.107% (global 0.189%) · F004 verified
- 2026-11-29 Claude Opus 5.5 · `smol apply R186 remove --finding F004` · E002, global 0.189% · applied
- 2026-11-29 Claude Opus 5.5 · `smol fit R146/R170/R194/R210/R226 remove --full` (after E002) · +0.72 / 0.22 / 0.19 / 0.13 / 0.45% · R210 the only reasonable one, 32M params per 1%; kept as reserve option
- 2026-11-29 Claude Opus 5.5 · `smol fit <all SCA convs> rank=1,4,16 --full` · late middle (R168-R224) ≤0.02% even at rank 1; early middle R136-R160 0.025-0.1%; encoder/decoder 0.016-0.8% · F005 verified for R168/R176/R192/R208/R216/R224; R184 is inside the removed R186
- 2026-11-29 Claude Opus 5.5 · `smol apply R208/R192/R216/R168 rank=4, R176/R224 rank=16 --finding F005` · E003-E008, global 0.204% · applied
- 2026-11-29 Claude Opus 5.5 · `smol fit R160/R152 rank=8,16,32 --full` · +0.018-0.029% · R210/R194 remove now blocked (overlap with E003/E004)
- 2026-11-29 Claude Opus 5.5 · `smol apply R160/R152 rank=32 --finding F006` · E009-E010, global 0.239%
- 2026-11-29 Claude Opus 5.5 · `smol fit R144/R136 rank=32,64 --full` · rank=64 +0.017 / +0.015% · apply rank=64
- 2026-11-29 Claude Opus 5.5 · `smol apply R144/R136 rank=64 --finding F006` · E011-E012, global 0.27%, 97.5M params (−15.9%) · stop: next options ≤15M params per 1%; reserve 0.18%
- 2026-11-29 Claude Opus 5.5 · `smol finalize` · all 12 edits kept, held-out 0.318% (limit 0.45%); SIDD test PSNR 40.016 → 39.961 dB (−0.055), SSIM 0.9182 → 0.9178 · matches the limit calibration (0.32% ≈ 0.05 dB predicted); evaluation command run only here, not used for selection
