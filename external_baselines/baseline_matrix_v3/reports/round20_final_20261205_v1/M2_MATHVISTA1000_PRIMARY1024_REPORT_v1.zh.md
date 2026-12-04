# M2 MathVista testmini1000：primary1024完整结果

原固定testmini1000的四方法已全部实际完成，十个100题分片合计**4000条原GPU新回答**。primary上限为1024 tokens。C-final分数为**68.1%**；对近预算KVzip的配对差为 **+6.4 pp [3.9354, 8.8911]**；对Native FP16为 **−1.8 pp [−3.8846, +0.2982]**，对KIVI为 **−1.7 pp [−3.8806, +0.4077]**。后两个区间跨零，不证明质量等价或非劣效。

本报告使用完整1000题，不以首100题外推分数、解析或触顶比例。MathVista单列，不进入四个OCR/VQA域的宏平均。8192补充视图已另报于[完整EOS敏感性](M2_MATH1000_EOS_DUAL_VIEW_REPORT_v2.zh.md)，本表保留primary1024结果。

## 模型、来源与评分合同

M2为Qwen2.5-VL-7B原FP16路径；C唯一指冻结 `C_final_VID_C_mid_v1`。原图、原问题、位置、处理设置和四方法完整分母保持一致，实际视觉N为256–1273，每题1图。全部bank在读取参考前已闭合且SHA锁定。

评分使用固定MathVista作者源码的normalize/safe-equal函数，ignore_empty_extractions=true；作者可选LLM extraction由预定Final answer行、完整boxed表达式或直接答案literal规则替代。没有收费judge或外部API。本结果不是外部官方leaderboard原prompt及完整抽取流水线的复现。INVALID按冻结合同计0，不删除分母。

1000题属于972个实际connected来源簇。既有服务器CPU采用问题加权ratio：总得分或配对差之和除以总题数，簇重采样时携带其全部问题和方法；保留不等簇题数，不无权平均簇均值。下面直接复制原20,000次percentile区间和seed。

## 完整1000题质量

| 方法 | 分数×100 [95% CI] | 有效解析 / INVALID |
| --- | ---: | ---: |
| Native FP16 | 69.9000 [67.0330, 72.8283] | 981 / 19 |
| KIVI g32/R32 | 69.8000 [66.9347, 72.6815] | 984 / 16 |
| KVzip matched C | 61.7000 [58.6171, 64.7295] | 965 / 35 |
| C-final (VID) | 68.1000 [65.1256, 71.0317] | 971 / 29 |

### C-final减参照

| 参照 | 差值pp [95% CI] |
| --- | ---: |
| Native FP16 | -1.8000 [-3.8846, +0.2982] |
| KIVI g32/R32 | -1.7000 [-3.8806, +0.4077] |
| KVzip matched C | +6.4000 [+3.9354, +8.8911] |

仅近预算KVzip差值区间全正。C相对Native/KIVI的点值较低且区间跨零；没有新增p值、等价、NI或联合宏区间。

## 实际初始prefix费用与bpe

单位MiB=2^20B，保留原B。资源来自闭合GPU bank所捕获的真实资源对象，与raw身份逐题连接；本CPU汇总不新测tensor或allocator。mean bpe直接复制逐题8B_visual/(28672N)的均值，pooled bpe直接复制总bit/总元素；两者均不由平均字节推算。

| 方法 | 视觉owner均值B / MiB | 完整初始prefix均值B / MiB | mean实际视觉bpe | pooled视觉bpe |
| --- | ---: | ---: | ---: | ---: |
| Native FP16 | 24255373.120 / 23.131726 | 25115533.120 / 23.952039 | 16.000006719 | 16.000005277 |
| KIVI g32/R32 | 5704683.744 / 5.440410 | 6568203.744 / 6.263927 | 3.948907854 | 3.763082495 |
| KVzip matched C | 2492975.000 / 2.377486 | 3356495.000 / 3.201003 | 1.676722749 | 1.644485655 |
| C-final (VID) | 2493223.750 / 2.377723 | 3356743.750 / 3.201240 | 1.676934182 | 1.644649743 |

C的实际mean bpe为1.676934181839、pooled为1.644649742547；沿原冻结M2费用合同，名义约1.55不当作逐题硬cap或本域实测均值。C平均视觉owner为2,493,223.75B，完整初始prefix为3,356,743.75B，二者不可混用。

每方法均有15个原生非视觉prefix tokens，对应860,160B精确KV；三个压缩方法另有3,360B非视觉位置，Native显式位置项为0。故压缩路径在视觉owner外另计863,520B；视觉owner本身已有原完整字段费用，不重复加账。C−KVzip的整prefix余量逐题为1–513B，平均为248.75B。

这些是初始尚未使用的不可变prefix，不含问题后缀/生成历史增长、encode workspace或全进程峰值；对应字段为null。质量runner资源插桩不承担受控service速度、SLO、峰值或驻留容量证据，不能用其它场景的codec读数补成本任务全程峰值。

## 解析、输出长度与触顶

| 方法 | valid / INVALID | 显式Final行 | 全回复numeric | 完整boxed | 未声明Final | 长度均值 / median | max | 等于1024条数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native FP16 | 981 / 19 | 971 | 21 | 0 | 8 | 180.507 / 141.0 | 1024 | 8 |
| KIVI g32/R32 | 984 / 16 | 973 | 19 | 1 | 7 | 182.113 / 145.5 | 1024 | 7 |
| KVzip matched C | 965 / 35 | 985 | 8 | 1 | 6 | 174.573 / 135.0 | 1024 | 4 |
| C-final (VID) | 971 / 29 | 973 | 19 | 1 | 7 | 180.978 / 145.0 | 1024 | 8 |

valid/INVALID是归一化结果，rule列是候选抽取路径，两者为不同轴，不能相加。候选来自Final行也可能无法合法归一化；parse审计不读GT，parser/cap没有按输出修改。

长度等于1024共27条，这项长度计数本身不判定EOS。实际native-stop核验与8192补充见[长回答报告](M2_MATH1000_EOS_DUAL_VIEW_REPORT_v2.zh.md)。本表不从首100的EOS现象估计全1000。

长度表采用PUBLIC_PARSE_AUDIT的statistics.median。KIVI为145.5；TASK_SUMMARY采用排序后upper-middle值146，定义不同。CSV保留两字段，不静默混用或当作结果变化。

## 轻量材料与完成边界

- [完整质量/费用CSV](M2_MATHVISTA1000_PRIMARY1024_QUALITY_STORAGE_v1.csv)、[三配对CSV](M2_MATHVISTA1000_PRIMARY1024_PAIRED_v1.csv)。
- [解析/长度CSV](M2_MATHVISTA1000_PRIMARY1024_PARSE_LENGTH_v1.csv)、初始prefix资源CSV。
- 源metadata与协议、构建QA。
- M2 Math四格已绑定[最终四表](ROUND20_FINAL_FOUR_TABLES_v1.zh.md)，原primary结果不变。

postprocess complete SHA256为 `f41ba76e0f5c70e7d9d4759c1d6897d50316877af2dea920cfae776e29d18fc0`，完整PUBLIC_TASK_SUMMARY SHA256为 `fa7a4210635a56b8a7ed4415428613707e785656217c1191e0ae95143bfc17ad`；十片原raw锁保留于source小metadata，未复制逐题问答、token/logits、图像或私有张量。

原4000条是实际完整模型GPU生成；既有CPU评分/投影及本材料新增回答均0。本材料没有读取GT、执行scorer、bootstrap、GPU、SSH、网络或凭据。原主生成队列与8192补充均已完成，整轮结果见[最终研究报告](REPORT_ROUND20_FINAL.zh.md)。
