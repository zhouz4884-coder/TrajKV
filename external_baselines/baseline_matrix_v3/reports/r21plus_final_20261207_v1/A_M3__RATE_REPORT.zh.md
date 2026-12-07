# A：M3 low135/high180四域500正式结果

A已完成四域各500题、low/high两档共4,000次新正式回答及冻结官方评分；原同题Native BF16和标准mid各2,000条合法复用。原451bc消费者已实际完成16质量格、8,000条新/参照评分与20,000次来源簇联合bootstrap。本目录只精确投影原聚合，不重生成、重评分或重统计。

## 质量与完整物理费用

分数为百分制：Info/Doc为冻结ANLS、Text为十参考VQA、Chart为5% relaxed评分。宏为四域等权；BPE使用完整owner总字节/原元素数的pooled实际费用，不混同进程峰值或单题cap。

| 域 | Native BF16 | low135 | 原mid | high180 |
|---|---:|---:|---:|---:|
| Info | 81.7378 | 73.8654 | 78.5261 | 80.9401 |
| Text | 82.6200 | 81.1600 | 79.7800 | 81.0200 |
| Doc | 95.9499 | 93.6619 | 94.9179 | 95.9997 |
| Chart | 89.2000 | 84.6000 | 85.4000 | 87.4000 |
| 四域等权宏 | 87.3769 | 83.3218 | 84.6560 | 86.3400 |

| 域 | Native实际pooled BPE | low实际pooled BPE | mid实际pooled BPE | high实际pooled BPE |
|---|---:|---:|---:|---:|
| Info | 16.0000 | 1.3491 | 1.5490 | 1.7990 |
| Text | 16.0000 | 1.3490 | 1.5490 | 1.7990 |
| Doc | 16.0000 | 1.3491 | 1.5485 | 1.7985 |
| Chart | 16.0000 | 1.3492 | 1.5489 | 1.7989 |
| 四域合并pooled | 16.0000 | 1.3491 | 1.5488 | 1.7988 |

完整原精度、owner总字节、元素分母及逐题均值费用见[质量与owner CSV](A_M3__QUALITY_OWNER.csv)。Native、mid是本模型原同题实际结果，不将历史C-reference或旧1.38点改名。

## 与原mid的配对差

| 域 | low − 原mid (pp, 95% CI) | high − 原mid (pp, 95% CI) |
|---|---:|---:|
| Info | -4.6607 [-7.2937, -2.0697] | +2.4139 [0.5046, 4.3490] |
| Text | +1.3800 [0.1538, 2.7183] | +1.2400 [-0.1898, 2.6946] |
| Doc | -1.2560 [-2.5868, 0.0559] | +1.0818 [0.1864, 2.1380] |
| Chart | -0.8000 [-2.1825, 0.5682] | +2.0000 [0.4264, 3.6145] |
| 四域等权宏 | -1.3342 [-2.2006, -0.4674] | +1.6839 [0.9262, 2.4426] |

这些区间来自原同一联合抽样；endpoint−mid视图是原统计已提供的符号翻转，不另造CI。完整原族以mid为参照，包含mid−Native/mid−low/mid−high及其物理费用差；全部保留在[统计JSON](A_M3__FULL_RATE_STATISTICS.json)和[配对CI/费用CSV](A_M3__PAIRED_INTERVALS_COSTS.csv)。原统计没有直接提供high−low CI，不通过现有区间相减制造它。跨零不表示非劣或等价。

## 必须保留的非单调点与低档例外

Text的low135点估计高于high180（81.16对81.02），保留真实非单调结果；不能为单调曲线换名、删域或改cap。更高预算不被预设成每域质量全面升级。

Chart low有1个实际`low_target_infeasible`：N=64时最低完整表示超过请求1.35 cap，沿预冻结规则保留该源并使用明确标注的最低可行格式。该域low的pooled BPE为1.3492336949610688，**这不是逐题严格1.35 cap**；均值低于1.35不能掩盖该例外。完整逐域原官方计数全部保留在[官方端点聚合](A_M3__OFFICIAL_ENDPOINT_SUMMARIES.json)。没有筛掉或重答此题。

## 冻结身份与统计边界

标准mid仍是`C_final_VID_C_mid_v1`（方法SHA `d29b1d5e058e51431c0f906a28a42630fb89cdef9b450f48c66f1fc3067e86ee`）。M3保持自己的native BF16、36层/KV8/Q32/D128、own576固定rank、真实N及8 B mRoPE状态，不继承M1/M2保护43。low从原mid单级覆盖合法裁减；high从原mid按冻结rank追加单级，cap为max(原mid实际费用,floor(1.80E/8))，E=2LhND。没有按质量选域、改book/rank或强制单调。

原JSON的`final_108_grid_closed=false`是通用serializer遗留ABI；本A实际闭合16格/8,000记录并且`scope_complete=true`，不声称108格闭合，也不改动原字段。

原固定500是已有观察面板，本次端点扩展不称全新盲测。来源簇联合bootstrap保留相同parent/image连接，不将模型数当独立来源复制；宏CI直接由联合replicate差产生，不求分域CI平均。原P0统计/家族、B旧Info/Text族及本次A视图身份分开，没有覆盖旧证据。单个观测工作点和CI不证明连续费率最优前沿。

Info/Text既有官方评分直接复用；Chart在GPU0的新运行及Doc原GPU1运行均按原协议，已失败的迁移/评分metadata run保留。Chart producer回答没有为修复嵌套身份SHA而重新生成；严格scorer原式不改。统计文件中的new_answers=0/GPU_calls=0指CPU统计过程不新增推理，不表示A没有4,000次真实GPU回答。

## 文件与发布范围

- [完整统计及原CI/cost gaps](A_M3__FULL_RATE_STATISTICS.json)：仅去除operator source-lock locators，数值/模型子树及全部原视图保持。
- [四域官方端点聚合](A_M3__OFFICIAL_ENDPOINT_SUMMARIES.json)：各域500×2评分、解析/截断和最低格式例外计数原样保留。
- [质量/owner表](A_M3__QUALITY_OWNER.csv)与[配对CI/费用表](A_M3__PAIRED_INTERVALS_COSTS.csv)：全精度UTF8/LF。

大逐题回答、tokens、owner详情及运行记录留服务器，本目录不公开逐题原始重放；不绘图，不在此宣称整个阶段或GitHub发布已完成。
