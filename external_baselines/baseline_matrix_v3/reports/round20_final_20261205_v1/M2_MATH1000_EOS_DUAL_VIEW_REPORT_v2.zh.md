> primary1024仍为冻结主视图。四法均增加0.1pp，每法8192处仍有2条censored，fully_EOS_completed=false；不能解释为全部自然完成。

# M2 MathVista1000：冻结primary1024与EOS-first8192敏感性

两视图均保留完整1000题、972个connected来源簇、四方法；quality和配对区间逐数复制已有20,000次ratio统计。这里不重评分、不重采样，也不替换原1024主表。解析/停止/长度来自绑定同一实际raw及manifest/complete SHA的CPU companion；primary解析与既有审计精确交叉核验。

selectedS在读取GT之前仅按“任一原方法达到1024且没有实际native EOS”选取。正常EOS原记录精确复用；每个新臂的原1024 token前缀、首完整vocabulary、图像/问题/prefix及owner费用由原冻结scorer重新核验。所有新臂以8192作为异常兜底，达到cap时仍按实际native-stop/token分类，不能只凭长度推断截断。

本次完整选择：16个原问题case。它们不是独立新确认来源，仍按原972 connected簇统计。

原始4000个primary GPU回答、新的技术/补充返回、精确旧记录复用与视图实际应用数分账；下列ledger保留付费重复返回，不能将unique-applied数当总GPU新返回：

`{"supplementary_new_returns": 26, "technical_new_returns": 4}`

各方法extension实际应用数：`{"C_final": 8, "FP16": 8, "KIVI_g32_R32": 7, "KVzip": 4}`。本材料/CPU companion新增GPU回答均为0。

## primary1024

| 方法 | 分数×100 [95% CI] | mean/max tokens | valid/INVALID | 实际停止分类 |
|---|---:|---:|---:|---|
| FP16 | 69.9000 [67.0330, 72.8283] | 180.507/1024 | 981/19 | {"CAP_WITHOUT_EOS": 8, "CENSORED_AT_8192": 0, "NATURAL_EOS": 992, "OTHER_NON_EOS_STOP": 0} |
| KIVI_g32_R32 | 69.8000 [66.9347, 72.6815] | 182.113/1024 | 984/16 | {"CAP_WITHOUT_EOS": 7, "CENSORED_AT_8192": 0, "NATURAL_EOS": 993, "OTHER_NON_EOS_STOP": 0} |
| KVzip | 61.7000 [58.6171, 64.7295] | 174.573/1024 | 965/35 | {"CAP_WITHOUT_EOS": 4, "CENSORED_AT_8192": 0, "NATURAL_EOS": 996, "OTHER_NON_EOS_STOP": 0} |
| C_final | 68.1000 [65.1256, 71.0317] | 180.978/1024 | 971/29 | {"CAP_WITHOUT_EOS": 8, "CENSORED_AT_8192": 0, "NATURAL_EOS": 992, "OTHER_NON_EOS_STOP": 0} |

| C-final 减参照 | 差值pp [95% CI] |
|---|---:|
| FP16 | -1.8000 [-3.8846, +0.2982] |
| KIVI_g32_R32 | -1.7000 [-3.8806, +0.4077] |
| KVzip | +6.4000 [+3.9354, +8.8911] |

## EOS_first8192

| 方法 | 分数×100 [95% CI] | mean/max tokens | valid/INVALID | 实际停止分类 |
|---|---:|---:|---:|---|
| FP16 | 70.0000 [67.1371, 72.9271] | 195.604/8192 | 987/13 | {"CAP_WITHOUT_EOS": 0, "CENSORED_AT_8192": 2, "NATURAL_EOS": 998, "OTHER_NON_EOS_STOP": 0} |
| KIVI_g32_R32 | 69.9000 [67.0635, 72.7817] | 204.404/8192 | 988/12 | {"CAP_WITHOUT_EOS": 0, "CENSORED_AT_8192": 2, "NATURAL_EOS": 998, "OTHER_NON_EOS_STOP": 0} |
| KVzip | 61.8000 [58.6935, 64.8352] | 189.229/8192 | 967/33 | {"CAP_WITHOUT_EOS": 0, "CENSORED_AT_8192": 2, "NATURAL_EOS": 998, "OTHER_NON_EOS_STOP": 0} |
| C_final | 68.2000 [65.2261, 71.1289] | 199.806/8192 | 975/25 | {"CAP_WITHOUT_EOS": 0, "CENSORED_AT_8192": 2, "NATURAL_EOS": 998, "OTHER_NON_EOS_STOP": 0} |

| C-final 减参照 | 差值pp [95% CI] |
|---|---:|
| FP16 | -1.8000 [-3.8846, +0.2982] |
| KIVI_g32_R32 | -1.7000 [-3.8806, +0.4077] |
| KVzip | +6.4000 [+3.9315, +8.9089] |

8192处仍未自然结束的记录保持censored；预算内冻结parser评分不等于 eventual-EOS质量。源中的eventual-EOS识别界在CSV单列，单位为0..1 fraction，不是百分数或bootstrap CI。区间含0不证明非劣效或等价。长生成history、workspace和进程峰值未由同prefix owner证明。

CSV保留全部解析rule、停止计数、长度指标和cap命中含EOS分项，所有分母仍为各方法1000。只公开aggregate与artifact标识/SHA，不导出QA、逐题ID、token、private score或机器路径。此项为次要预算敏感性，不是新算法改进，不新增服务/主表事件。

源：`M2_FULL1000_EOS_DUAL_ACTUAL_v1/complete.json` SHA `64cffe98b22a4e54b8ee4c55c070f3b154864692510aeaa75c277411e7082c9f`, `M2_EOS_COMPANION_ACTUAL_v3/complete.json` SHA `f26c15eee32ed97f0ba5073973312d4515935ac0dd206a3afea203faa3c32e5f`
