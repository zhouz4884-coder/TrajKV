# M1 MathVista1000：冻结primary1024与EOS-first8192敏感性

两视图均保留完整1000题、972个connected来源簇、四方法；quality和配对区间逐数复制已有20,000次ratio统计。这里不重评分、不重采样，也不替换原1024主表。解析/停止/长度来自绑定同一实际raw及manifest/complete SHA的CPU companion；primary解析与既有审计精确交叉核验。

selectedS在读取GT之前仅按“任一原方法达到1024且没有实际native EOS”选取。正常EOS原记录精确复用；每个新臂的原1024 token前缀、首完整vocabulary、图像/问题/prefix及owner费用由原冻结scorer重新核验。所有新臂以8192作为异常兜底，达到cap时仍按实际native-stop/token分类，不能只凭长度推断截断。

本次完整选择：31个原问题case。它们不是独立新确认来源，仍按原972 connected簇统计。

原始4000个primary GPU回答、新的技术/补充返回、精确旧记录复用与视图实际应用数分账；下列ledger保留付费重复返回，不能将unique-applied数当总GPU新返回：

`{"supplementary_new_returns": 45, "technical_new_returns": 4}`

各方法extension实际应用数：`{"C_final": 10, "FP16": 11, "KIVI_g32_R32": 11, "KVzip": 14}`。本材料/CPU companion新增GPU回答均为0。

## primary1024

| 方法 | 分数×100 [95% CI] | mean/max tokens | valid/INVALID | 实际停止分类 |
|---|---:|---:|---:|---|
| FP16 | 68.5000 [65.5721, 71.4430] | 212.533/1024 | 960/40 | {"CAP_WITHOUT_EOS": 11, "CENSORED_AT_8192": 0, "NATURAL_EOS": 989, "OTHER_NON_EOS_STOP": 0} |
| KIVI_g32_R32 | 67.9000 [65.0000, 70.8210] | 208.899/1024 | 961/39 | {"CAP_WITHOUT_EOS": 11, "CENSORED_AT_8192": 0, "NATURAL_EOS": 989, "OTHER_NON_EOS_STOP": 0} |
| KVzip | 66.2000 [63.2323, 69.1089] | 242.685/1024 | 932/68 | {"CAP_WITHOUT_EOS": 14, "CENSORED_AT_8192": 0, "NATURAL_EOS": 986, "OTHER_NON_EOS_STOP": 0} |
| C_final | 68.6000 [65.6971, 71.5008] | 213.140/1024 | 963/37 | {"CAP_WITHOUT_EOS": 10, "CENSORED_AT_8192": 0, "NATURAL_EOS": 990, "OTHER_NON_EOS_STOP": 0} |

| C-final 减参照 | 差值pp [95% CI] |
|---|---:|
| FP16 | +0.1000 [-2.0121, +2.2245] |
| KIVI_g32_R32 | +0.7000 [-1.6064, +3.0181] |
| KVzip | +2.4000 [+0.0000, +4.7952] |

## EOS_first8192

| 方法 | 分数×100 [95% CI] | mean/max tokens | valid/INVALID | 实际停止分类 |
|---|---:|---:|---:|---|
| FP16 | 68.5000 [65.5721, 71.4430] | 270.937/8192 | 961/39 | {"CAP_WITHOUT_EOS": 0, "CENSORED_AT_8192": 8, "NATURAL_EOS": 992, "OTHER_NON_EOS_STOP": 0} |
| KIVI_g32_R32 | 67.9000 [65.0000, 70.8210] | 259.848/8192 | 963/37 | {"CAP_WITHOUT_EOS": 0, "CENSORED_AT_8192": 7, "NATURAL_EOS": 993, "OTHER_NON_EOS_STOP": 0} |
| KVzip | 66.3000 [63.3267, 69.2076] | 315.397/8192 | 935/65 | {"CAP_WITHOUT_EOS": 0, "CENSORED_AT_8192": 10, "NATURAL_EOS": 990, "OTHER_NON_EOS_STOP": 0} |
| C_final | 68.7000 [65.7841, 71.6123] | 264.211/8192 | 966/34 | {"CAP_WITHOUT_EOS": 0, "CENSORED_AT_8192": 7, "NATURAL_EOS": 993, "OTHER_NON_EOS_STOP": 0} |

| C-final 减参照 | 差值pp [95% CI] |
|---|---:|
| FP16 | +0.2000 [-1.9057, +2.3092] |
| KIVI_g32_R32 | +0.8000 [-1.5060, +3.1156] |
| KVzip | +2.4000 [+0.0987, +4.7852] |

8192处仍未自然结束的记录保持censored；预算内冻结parser评分不等于 eventual-EOS质量。源中的eventual-EOS识别界在CSV单列，单位为0..1 fraction，不是百分数或bootstrap CI。区间含0不证明非劣效或等价。长生成history、workspace和进程峰值未由同prefix owner证明。

CSV保留全部解析rule、停止计数、长度指标和cap命中含EOS分项，所有分母仍为各方法1000。只公开aggregate与artifact标识/SHA，不导出QA、逐题ID、token、private score或机器路径。此项为次要预算敏感性，不是新算法改进，不新增服务/主表事件。

源：`M1_FULL1000_EOS_DUAL_ACTUAL_v1/complete.json` SHA `fed601e2a161539ed9555e9b5b1c08705fdc266769968d391ad1d08372573e87`, `M1_EOS_COMPANION_ACTUAL_v3/complete.json` SHA `12acc9c2bb324cce90c7103a35d6c5ab9c0b3353787fad42bf18923744634945`
