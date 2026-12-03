# R16 样式完整对照：合法外部资产＋实际 C-final

M1 与 M2 的 C-final 四域各 500 问已全部实际闭合。本文件在独立新版本中保留合法外部参照，加入真正的 `C_final_VID_C_mid_v1`，原 R16 表保持不变。

C-final 的四域 500 仍是原来观察过的固定基准。每模型 1,488 条新 GPU 回答＋Info/Text 各256条历史真实VID复用，完整两模型共 **2,976 新推＋1,024 复用＝4,000 条 C-final 预测**。旧 C-reference、旧低/高档、R7、R 和 P_best 的分数只通过[原M1历史发布](https://github.com/zhouz4884-coder/TrajKV/blob/a9758800c9309e84f8d97e1765e205a0235ceb73/external_baselines/baseline_matrix_v3/reports/round16_20261130_v1/M1_QUALITY_STORAGE.csv)及[原M2历史发布](https://github.com/zhouz4884-coder/TrajKV/blob/a9758800c9309e84f8d97e1765e205a0235ceb73/external_baselines/baseline_matrix_v3/reports/round16_20261130_v1/M2_QUALITY_STORAGE.csv)保留，不填新 C 行。

## 直接看竞争力

每格为“任务分数×100 / 完整视觉 owner 平均 bit/元素”。Info/Doc 为冻结 ANLS，Text 为 MMF 十票 accuracy，Chart 为 Pix2Struct relaxed accuracy；各域保留原指标。名义 payload bit 不代替完整费用。— 表示没有该合法完整格，不代表分数为0。

### M1 · InternVL3-8B FP16

| 方法配置 | InfoVQA | TextVQA | DocVQA | ChartQA | 四域点均值 |
|---|---:|---:|---:|---:|---:|
| C-final (C-mid full-owner budget) | 72.70 / 1.5564 | 80.34 / 1.5514 | 91.74 / 1.5490 | 90.20 / 1.5545 | 83.74 |
| Native FP16 | 76.01 / 16.0000 | 80.14 / 16.0000 | 93.30 / 16.0000 | 90.00 / 16.0000 | 84.86 |
| KIVI g32/R32 (2-bit payload) | 73.63 / 3.2125 | 79.04 / 3.1946 | 91.04 / 3.1822 | 89.80 / 3.2094 | 83.38 |
| KVzip matched mid-fee | 65.55 / 1.5563 | 78.58 / 1.5513 | 88.26 / 1.5489 | 89.60 / 1.5544 | 80.50 |
| CalibQuant FP32Affine Text32-v2 (1-bit) | 43.10 / 1.0250 | 56.58 / 1.0222 | 58.14 / 1.0203 | 64.40 / 1.0245 | 55.55 |
| CalibQuant FP32Affine Text32-v2 (2-bit) | 62.30 / 2.0251 | 77.16 / 2.0223 | 83.73 / 2.0204 | 84.80 / 2.0246 | 77.00 |
| PyramidKV W8 drop=0.888 | 28.76 / 1.7813 | 45.58 / 1.7865 | 17.67 / 1.7902 | 45.00 / 1.7823 | 34.25 |
| PyramidKV W8 drop=0.91875 | 27.95 / 1.2808 | 57.26 / 1.2857 | 25.86 / 1.2894 | 53.80 / 1.2812 | 41.22 |
| OnlyTerp MSE/QJL0 Hmix1/2 | 22.98 / 1.7578 | 59.36 / 1.7574 | 60.24 / 1.7571 | 66.80 / 1.7577 | 52.34 |
| OnlyTerp MSE/QJL0 Hmix2/3 | 71.38 / 3.0078 | 74.88 / 3.0074 | 87.66 / 3.0071 | 84.40 / 3.0077 | 79.58 |
| KIVI g128/R0 (2-bit payload) | 71.89 / 2.3147 | 79.64 / 2.3147 | 90.99 / 2.3147 | 88.80 / 2.3147 | 82.83 |
| PyramidKV W64 drop=0.888 | — | 65.38 / 1.7849 | 32.29 / 1.7883 | 55.40 / 1.8697 | — |
| KIVI g128/R0 (4-bit payload) | — | 79.34 / 4.3147 | — | — | — |
| CalibQuant FP32Bias (R13 1-bit adapter) | — | 56.98 / 1.0222 | — | — | — |
| CommVQ b2 visual adaptation | 75.43 / 15.5462 | 80.70 / 13.9088 | 92.10 / 12.7858 | 90.20 / 15.2620 | 84.61 |
| Centered-K visual TQ34 adaptation | 74.56 / 4.0981 | 80.98 / 4.0941 | 92.79 / 4.0913 | 89.00 / 4.0974 | 84.33 |
| CommVQ b1 visual adaptation | 71.59 / 8.0293 | — | — | — | — |
| TaSQ b8 visual adaptation | 68.42 / 4.0248 | — | — | — | — |
| TaSQ b10 visual adaptation | 71.73 / 13.0057 | — | — | — | — |

### M2 · Qwen2.5-VL-7B FP16

| 方法配置 | InfoVQA | TextVQA | DocVQA | ChartQA | 四域点均值 |
|---|---:|---:|---:|---:|---:|
| C-final (C-mid full-owner budget) | 78.61 / 1.5724 | 82.52 / 1.5800 | 93.75 / 1.5644 | 85.80 / 1.6274 | 85.17 |
| Native FP16 | 81.41 / 16.0000 | 81.52 / 16.0000 | 95.07 / 16.0000 | 88.20 / 16.0000 | 86.55 |
| KIVI g32/R32 (2-bit payload) | 80.84 / 3.3474 | 80.68 / 3.3890 | 95.88 / 3.3441 | 87.00 / 3.5490 | 86.10 |
| KVzip matched mid-fee | 66.80 / 1.5723 | 77.60 / 1.5799 | 91.21 / 1.5644 | 78.60 / 1.6272 | 78.55 |
| CalibQuant Text32-v2 b1 | 41.68 / 1.0323 | 59.70 / 1.0362 | 55.39 / 1.0285 | — | — |
| CalibQuant Text32-v2 b2 | — | 81.18 / 2.0363 | — | — | — |

## 区间、身份和费用的解释

长表同时保留两套明确区分的区间：`row95` 对已有参照保留其原 2,000/10,000 次区间，C-final 使用当前20,000次区间；`current_uniform20k95`另列实际核心同题重评分的20,000次区间。旧来源没有改名成新实验。重复的Native/KIVI/KVzip只在点值和完整费用经精确一致核对后合并，原source group和原区间仍保留。

配对CSV只复制新 C-final 与 Native/KIVI g32R32/同费用KVzip 的实际逐ID来源簇20,000次配对结果。其它历史方法仅给原点值/原CI，没有用减均值伪造新 C 配对。四域均值只在四格完整时计算点值，不附宏置信区间或新p值。

原四域协议是 EOS 最多64 token。新增8192上限补充另立任务，不混入本表。完整费用是视觉前缀的owner收费，不是模型总显存；FP16为原生缓存的逻辑视觉区及共同字段。C-mid实际bpe随N变化，不是每题严格1.55bit。Comm/TaSQ等固定decoder或码本的跨前缀共享应另按原共享池合同计算，不能把单前缀均费直接当真实服务成本。

已有56格M1参照与4格M2Calib已做同冻结500、评分源和原source审计。M1的16个历史缺域与M2 Calib的4个原未做格继续为空；本次不为对称表追加GPU。原raw TurboQuant适用性失败点维持隔离，不用作正常强基线输给C的证据。原reader、reference重建、校准适配身份均在长表中保留，质量/字节不替代速度实测。

## 子范围和材料

这是两模型旧四域的 C-final 迁移与完整已有竞争资产对照子范围；Round20其它模型、任务及补充仍按总执行计划推进。

- [R16_STYLE_PLUS_CFINAL_M1_v1.csv](R16_STYLE_PLUS_CFINAL_M1_v1.csv)、[R16_STYLE_PLUS_CFINAL_M2_v1.csv](R16_STYLE_PLUS_CFINAL_M2_v1.csv)：原CI、当前20k区间、费用与fresh/reuse来源长表。
- [R16_STYLE_PLUS_CFINAL_WIDE_v1.csv](R16_STYLE_PLUS_CFINAL_WIDE_v1.csv)：与上面同结构的四域宽表。
- [R16_STYLE_PLUS_CFINAL_PAIRED_v1.csv](R16_STYLE_PLUS_CFINAL_PAIRED_v1.csv)：实际C-final核心配对，保原方向和区间。
- [R16_STYLE_PLUS_CFINAL_SOURCES_v1.json](R16_STYLE_PLUS_CFINAL_SOURCES_v1.json)：输入小材料身份与当前实际score SHA。

大型原始问答、logits、张量和图片留在服务器。这里交付轻量聚合，不声称公开了逐题原始重放。
