# Info/Doc：双模型完整三档码率与近预算比较

本专题的M1/M2、Info/Doc三档比较已完整闭合。每模型每域500题，Native与冻结mid精确继承；low/high为另立profile的真实新结果。全部数字逐字段复制已有实际聚合，没有重新评分、bootstrap或选择点。完整原精度、所有合法单域点、配对区间及费用见[数据JSON](INFO_DOC_RATE_COMPARISON.json)。正文分数显示四位小数、BPE九位；JSON不作该舍入。

M1为InternVL3-8B，M2为Qwen2.5-VL-7B，均保留原生FP16模型、文本KV及生成协议。标准mid为冻结`C_final_VID_C_mid_v1`，low43/high另立profile；本页不转移历史C-reference质量。完整方法与费用合同见[方法协议](METHOD_PROTOCOL_AND_REPRODUCTION.zh.md)。

来源快照整体为16/24个新端点格，其余8格是两模型Text/Chart的CoreKV低高档。因此本材料完整的是Info/Doc任务，不是完整四域三档宏；后续四域最终数据另行报告，不覆盖这一原partial快照。

## 原生质量与真实费用

Info/Doc均沿原ANLS，质量为原指标×100。下表每格写作“质量 / pooled完整owner BPE”。两域质量宏是在每次同一联合来源簇抽样中，先各域question ratio再等权；pooled费用按本scope总字节/总元素计算，并非域BPE的简单平均。逐题均值BPE、parent去重口径、整数费用分子分母也全部保留于JSON。

### M1

| 配置 | Info：质量 / BPE | Doc：质量 / BPE | Info/Doc等权宏：质量 / BPE |
|---|---:|---:|---:|
| Native | 76.0117 / 16.000000000 | 93.2982 / 16.000000000 | 84.6549 / 16.000000000 |
| CoreKV low43 | 69.6657 / 1.353885340 | 91.3357 / 1.352716230 | 80.5007 / 1.353266982 |
| CoreKV frozen mid | 72.7023 / 1.552794767 | 91.7372 / 1.548770754 | 82.2197 / 1.550666414 |
| CoreKV high | 71.3953 / 1.798417271 | 92.0012 / 1.799538972 | 81.6983 / 1.799010553 |
| KVzip low cap | 60.4762 / 1.353835505 | 85.1279 / 1.352669937 | 72.8021 / 1.353219021 |
| KVzip mid cap | 65.5509 / 1.552745938 | 88.2560 / 1.548710726 | 76.9034 / 1.550611662 |
| KVzip high cap | 68.2551 / 1.798378512 | 89.5902 / 1.799511665 | 78.9227 / 1.798977851 |

### M2

| 配置 | Info：质量 / BPE | Doc：质量 / BPE | Info/Doc等权宏：质量 / BPE |
|---|---:|---:|---:|
| Native | 81.4125 / 16.000001949 | 95.0749 / 16.000001813 | 88.2437 / 16.000001878 |
| CoreKV low43 | 75.4863 / 1.358069419 | 92.5585 / 1.357029233 | 84.0224 / 1.357530485 |
| CoreKV frozen mid | 78.6079 / 1.569025966 | 93.7503 / 1.564009690 | 86.1791 / 1.566426971 |
| CoreKV high | 78.6913 / 1.798738297 | 93.9506 / 1.798812721 | 86.3209 / 1.798776857 |
| KVzip low cap | 63.3326 / 1.358003030 | 88.3029 / 1.356946847 | 75.8178 / 1.357455809 |
| KVzip mid cap | 66.8006 / 1.568966126 | 91.2057 / 1.563942340 | 79.0032 / 1.566363240 |
| KVzip high cap | 68.1261 / 1.798671954 | 92.6757 / 1.798783421 | 80.4009 / 1.798729706 |

## 同题配对：两域等权宏差

差值方向严格为a−b，下面全部取原`KVzip_Info_Doc.paired_comparisons`的宏差与宏CI；没有平均或相加两个域的区间。每模型两域共1000个连通来源，20,000次joint source-cluster ratio bootstrap，seed20261205。跨模型共享同一问题/图像面板，不增加独立n。区间为描述性边际95%，没有新p检验、NI或等价结论。

| 模型 | a−b | 宏差pp | 95% CI pp |
|---|---|---:|---|
| M1 | CoreKV low43 − CoreKV frozen mid | -1.7190 | [-3.0678, -0.3764] |
| M1 | CoreKV high − CoreKV frozen mid | -0.5215 | [-1.2442, +0.1650] |
| M1 | CoreKV low43 − KVzip low cap | +7.6986 | [+5.3353, +10.0725] |
| M1 | CoreKV frozen mid − KVzip mid cap | +5.3163 | [+3.2219, +7.4715] |
| M1 | CoreKV high − KVzip high cap | +2.7756 | [+0.8482, +4.7196] |
| M2 | CoreKV low43 − CoreKV frozen mid | -2.1568 | [-3.6341, -0.7374] |
| M2 | CoreKV high − CoreKV frozen mid | +0.1418 | [-0.5149, +0.8120] |
| M2 | CoreKV low43 − KVzip low cap | +8.2046 | [+5.8918, +10.5707] |
| M2 | CoreKV frozen mid − KVzip mid cap | +7.1760 | [+5.0620, +9.2669] |
| M2 | CoreKV high − KVzip high cap | +5.9200 | [+3.9155, +7.9255] |

单域scope与两域联合scope各自的原区间均保留于JSON；它们来自不同的声明抽样范围，不因点估计相同而混换区间。

## 逐域high与mid：保留非单调

| 模型 | 域 | high−mid pp | 原单域95% CI pp |
|---|---|---:|---|
| M1 | Info | -1.3070 | [-2.7019, -0.0143] |
| M1 | Doc | +0.2640 | [-0.0261, +0.7449] |
| M2 | Info | +0.0833 | [-0.9267, +1.0817] |
| M2 | Doc | +0.2003 | [-0.6435, +1.1022] |

M1 Info的high点低于mid；Doc的high点则高于mid，但Doc区间跨零，不能据此称稳定提升。两域方向不同不产生连续码率单调保证，也不能用其中一域外推另一域。M2的两个high−mid区间也应按原值解释，不能因点差为正推断非劣。合法点全部保留，未据质量调整保护、分配或重跑到有利结果。

## 完整cap、signed差与严格byte-matched

ΔB固定为KVzip−同题对应CoreKV owner；负值表示KVzip略少用字节。必须逐题同时满足|ΔB|≤1024 B且|ΔB|×1000≤CoreKV实际owner，不能用均值接近代替核验。以下12项均500/500通过这两个条件，near-cap计数均为0；方法标签沿原`KVzip_nearcap_mid`保留，逐题严格匹配事实另报。

| 模型 | 域 | 档位 | 严格匹配 / 题数 | mean ΔB [min,max] | pooled ΔBPE |
|---|---|---|---:|---:|---:|
| M1 | Info | low | 500/500 | -284.584 [-329,-201] | -0.0000498348 |
| M1 | Info | mid | 500/500 | -278.840 [-425,-17] | -0.0000488290 |
| M1 | Info | high | 500/500 | -221.336 [-377,-9] | -0.0000387592 |
| M1 | Doc | low | 500/500 | -296.808 [-329,-233] | -0.0000462929 |
| M1 | Doc | mid | 500/500 | -384.872 [-425,-17] | -0.0000600282 |
| M1 | Doc | high | 500/500 | -175.080 [-377,-153] | -0.0000273071 |
| M2 | Info | low | 500/500 | -272.528 [-519,-1] | -0.0000663881 |
| M2 | Info | mid | 500/500 | -245.648 [-513,-1] | -0.0000598401 |
| M2 | Info | high | 500/500 | -272.340 [-515,-9] | -0.0000663423 |
| M2 | Doc | low | 500/500 | -363.620 [-497,-1] | -0.0000823851 |
| M2 | Doc | mid | 500/500 | -297.260 [-513,-9] | -0.0000673500 |
| M2 | Doc | high | 500/500 | -129.324 [-515,-3] | -0.0000293009 |

12项×500形成6000次paired prefix比较，不是6000个独立来源。同一题被三个档位及两个模型复用；不能以重复比较数扩大n。该summary不宣称将原生前缀按parent物理去重。

## 已测Pareto与固定质量目标

以下按两域CoreKV/KVzip七点scope报告，包括Native参照；严格的点估计支配判定使用原实际费用，微小整数费用差也不抹平。它不是显著性支配或连续frontier。全部被支配点仍在上表和JSON中。

- M1：Native：未被支配；CoreKV low43：未被支配；CoreKV frozen mid：未被支配；CoreKV high：被CoreKV frozen mid支配；KVzip low cap：未被支配；KVzip mid cap：被CoreKV low43支配；KVzip high cap：被CoreKV low43、CoreKV frozen mid支配。
- M2：Native：未被支配；CoreKV low43：未被支配；CoreKV frozen mid：未被支配；CoreKV high：未被支配；KVzip low cap：未被支配；KVzip mid cap：被CoreKV low43支配；KVzip high cap：被CoreKV low43、CoreKV frozen mid支配。

下表native−1.5/−2/−3 pp的最低费用，候选仅为此两域scope中六个合法已测压缩点（CoreKV/KVzip三档），不把Native自身当候选、不插值。单域scope另外包含原合法外部中档点，其全部候选、Pareto和阈值结论在JSON原样保留，不能与这个候选集混为一表。

| 模型 | Native−pp | 目标质量 | 最低已测pooled BPE | 达到最低费用的点 |
|---|---:|---:|---:|---|
| M1 | 1.5 | 83.1549 | 未达到 | 无 |
| M1 | 2.0 | 82.6549 | 未达到 | 无 |
| M1 | 3.0 | 81.6549 | 1.550666414 | CoreKV frozen mid |
| M2 | 1.5 | 86.7437 | 未达到 | 无 |
| M2 | 2.0 | 86.2437 | 1.798776857 | CoreKV high |
| M2 | 3.0 | 85.2437 | 1.566426971 | CoreKV frozen mid |

本结果仅覆盖所测离散点、冻结profile及既有来源。未达目标就报告未达；不据Pareto删除负点、不把跨零称等价、不借两域宏补全四域结果。

来源artifact：`RATE_BOTH_INFO_DOC16_ACTUAL_v3`，原聚合418127 B，SHA256 `3ecd9fcfa03e18b44026d41875c2cc6c51e6a997c96751041398d1b35ef76f35`。只导出两个指定统计scope和12条nearcap summary，剥除内部source锁/运行路径；问题、答案、预测、逐题分数、scorebank与张量未读取或公开。
