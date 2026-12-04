# M2 muirbench 全800题：primary64

四方法完整分母为800题、300个connected来源簇；仅复制既有20,000次ratio/配对统计，未重评分或重采样。C仅指冻结 `C_final_VID_C_mid_v1`。

MathVista采用冻结作者归一化与预定Final/boxed/direct规则，无收费judge；MuirBench采用冻结官方MC解析与INVALID合同，保留每题全部2–9图。Math1024 primary与8192敏感性分列，不将本结果混入四OCR域macro。

| 方法 | 分数×100 [95% CI] | mean视觉owner B | mean实际bpe |
|---|---:|---:|---:|
| FP16 | 56.1250 [52.2248, 59.9744] | 161787430.720 | 16.000001485 |
| KIVI_g32_R32 | 54.3750 [50.5634, 58.1718] | 32064783.950 | 3.263219907 |
| KVzip | 52.5000 [48.2889, 57.2650] | 15616271.540 | 1.559299767 |
| C_final | 54.6250 [51.2673, 58.2032] | 15616523.110 | 1.559349596 |

| C-final 减参照 | 差值pp [95% CI] |
|---|---:|
| FP16 | -1.5000 [-3.5252, +0.4808] |
| KIVI_g32_R32 | +0.2500 [-1.8648, +2.4217] |
| KVzip | +2.1250 [-0.7481, +4.4872] |

区间跨零不证明等价或非劣效。mean bpe与pooled bpe按原字段分别保留；初始视觉owner、完整初始prefix、生成历史、workspace和全进程峰值为不同口径，后几项缺失仍为null。等于长度cap不推断EOS失败。

执行来源：{"kind": "original147_full_task", "actual_GPU_new_method_events": 3200, "exact_existing_method_events_reused": 0}。原raw QA/token/tensor留在服务器；本材料仅读小型已验收汇总，不修改冻结输入、旧报告、renderer或发布程序。
