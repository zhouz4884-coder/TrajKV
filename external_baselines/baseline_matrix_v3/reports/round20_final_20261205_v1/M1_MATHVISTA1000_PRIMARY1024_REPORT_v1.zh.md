# M1 mathvista 全1000题：primary1024

四方法完整分母为1000题、972个connected来源簇；仅复制既有20,000次ratio/配对统计，未重评分或重采样。C仅指冻结 `C_final_VID_C_mid_v1`。

MathVista采用冻结作者归一化与预定Final/boxed/direct规则，无收费judge。Math1024 primary与8192敏感性分列，不将本结果混入四OCR域macro。

| 方法 | 分数×100 [95% CI] | mean视觉owner B | mean实际bpe |
|---|---:|---:|---:|
| FP16 | 68.5000 [65.5721, 71.4430] | 73429680.128 | 16.000000000 |
| KIVI_g32_R32 | 67.9000 [65.0000, 70.8210] | 14810615.808 | 3.361171156 |
| KVzip | 66.2000 [63.2323, 69.1089] | 7151477.376 | 1.585655980 |
| C_final | 68.6000 [65.6971, 71.5008] | 7151832.872 | 1.585789921 |

| C-final 减参照 | 差值pp [95% CI] |
|---|---:|
| FP16 | +0.1000 [-2.0121, +2.2245] |
| KIVI_g32_R32 | +0.7000 [-1.6064, +3.0181] |
| KVzip | +2.4000 [+0.0000, +4.7952] |

区间跨零不证明等价或非劣效。mean bpe与pooled bpe按原字段分别保留；初始视觉owner、完整初始prefix、生成历史、workspace和全进程峰值为不同口径，后几项缺失仍为null。等于长度cap不推断EOS失败。

执行来源：{"kind": "original147_full_task", "actual_GPU_new_method_events": 4000, "exact_existing_method_events_reused": 0}。原raw QA/token/tensor留在服务器；本材料仅读小型已验收汇总，不修改冻结输入、旧报告、renderer或发布程序。

配对区间触及零，不据此宣称统计显著。

聚合表：[M1_MATHVISTA1000_PRIMARY1024_QUALITY_STORAGE_v1.csv](M1_MATHVISTA1000_PRIMARY1024_QUALITY_STORAGE_v1.csv)、[M1_MATHVISTA1000_PRIMARY1024_PAIRED_v1.csv](M1_MATHVISTA1000_PRIMARY1024_PAIRED_v1.csv)、[M1_MATHVISTA1000_PRIMARY1024_PARSE_LENGTH_v1.csv](M1_MATHVISTA1000_PRIMARY1024_PARSE_LENGTH_v1.csv)、[M1_MATHVISTA1000_PRIMARY1024_INITIAL_PREFIX_RESOURCES_v1.csv](M1_MATHVISTA1000_PRIMARY1024_INITIAL_PREFIX_RESOURCES_v1.csv)。
