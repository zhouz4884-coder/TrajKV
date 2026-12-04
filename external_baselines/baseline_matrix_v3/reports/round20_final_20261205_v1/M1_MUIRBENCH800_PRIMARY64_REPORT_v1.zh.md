# M1 muirbench 全800题：primary64

本比较沿图像前缀先编码、问题suffix后到的image-first协议；它与官方interleaved输入安排不同，结果只在本轮冻结共同协议下比较，不直接复现作者leaderboard。

四方法完整分母为800题、300个connected来源簇；仅复制既有20,000次ratio/配对统计，未重评分或重采样。C仅指冻结 `C_final_VID_C_mid_v1`。

MathVista采用冻结作者归一化与预定Final/boxed/direct规则，无收费judge；MuirBench采用冻结官方MC解析与INVALID合同，保留每题全部2–9图。Math1024 primary与8192敏感性分列，不将本结果混入四OCR域macro。

| 方法 | 分数×100 [95% CI] | mean视觉owner B | mean实际bpe |
|---|---:|---:|---:|
| FP16 | 44.3750 [41.1137, 47.5389] | 328723333.120 | 16.000000000 |
| KIVI_g32_R32 | 43.0000 [40.0510, 45.9950] | 63711032.320 | 3.148936480 |
| KVzip | 41.1250 [37.9201, 44.5205] | 31499443.390 | 1.542691919 |
| C_final | 42.5000 [39.2031, 45.8333] | 31499713.960 | 1.542726941 |

| C-final 减参照 | 差值pp [95% CI] |
|---|---:|
| FP16 | -1.8750 [-3.7210, +0.3632] |
| KIVI_g32_R32 | -0.5000 [-3.0556, +2.0882] |
| KVzip | +1.3750 [-1.0737, +3.5135] |

区间跨零不证明等价或非劣效。mean bpe与pooled bpe按原字段分别保留；初始视觉owner、完整初始prefix、生成历史、workspace和全进程峰值为不同口径，后几项缺失仍为null。等于长度cap不推断EOS失败。

执行来源：{"kind": "original256_plus_qualified544", "original147_reused_questions": 256, "qualified150_fresh_questions": 544, "actual_GPU_new_method_events": 2176, "exact_existing_method_events_reused": 1024, "failed_partial34_reused": false}。原raw QA/token/tensor留在服务器；本材料仅读小型已验收汇总，不修改冻结输入、旧报告、renderer或发布程序。
