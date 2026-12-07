# 主表方法的编码、保护与真实读端合同

本表解释实际视觉前缀适配，使用已经完成的原生模型准入、冻结执行源码和正式主表来源绑定。它不从外部论文表格搬运分数，不把源论文的完整语言模型 KV 系统改称本实验的同一执行器。当前主表为92格/20个等四域宏比较；原P0的88格/19比较保留为合法旧快照。

## 方法级实际合同

| 方法 | 实际视觉表示与分配 | 保护、余数和固定资产 | 实际质量读取 |
|---|---|---|---|
| Native | 原生完整模型的视觉 KV 逻辑区域；精确文本另计 | M1无独立delta，M2/M3各8 B；并非独立分配的压缩视觉owner | 原生 FP16 / M3 BF16 路径 |
| KIVI g32/R32 | K沿token轴分组的per-channel量化，V沿128维行的per-token分组；双轴2bit，g32 | K量化长度 `N−N%32`；V量化长度 `max(0,N−32)`，其余为原生完整精度尾部；每层位置副本与全局位置、实际scale/min均收费 | 作者冻结packed格式及实际Triton视觉适配；M3用自身BF16 packed特化及独立BF16准入 |
| KIVI g128/R0 | 同轴策略，双轴2bit，g128；这是明确标注的技术工作点 | R0仍保留K的 `N%128` 原生尾；V全长量化。不能把R0写成任何N均无完整精度字段；所有真实位置副本计费 | 真实packed reader。M3从原生BF16直接量化，scale/min和K尾也为BF16，不套M1/M2准入 |
| CalibQuant1/2 | 两轴per-channel普通整数packed量化；原发布的score-range校准、scale/zero及实际LUT | 无人为新增完整精度视觉滑窗；全部scale/zero/LUT、原生位置/delta按实际storage收费。新M2部分格采用声明过的source-first合法JIT preset | 原packed QK/PV定义；FP32临时视觉仿射与精确文本QK的明确FP16兼容适配。preset改变launch，不声称旧autotuned整条执行器逐位复现 |
| CommVQ-b2 | 全28层自身拟合；pre-RoPE结构化可交换K编码、学习式二进制加性V编码与真实scale；M1/M2各自资产 | 标称2bit不是完整BPE。theta、embedding、channel scale、频率、描述及实际位置等全部收费；单前缀、可共享decoder与边际费用分列 | 原生源与明确BF16-GEMM/缩放、双噪声等原配方兼容链；materialized/reference-quality读端不承担packed服务速度结论 |
| Centered-K TQ34 | 明确的K中心化扩展；96 regular/32 outlier通道，完整Beta/Haar-QR MSE码与独立Gaussian QJL校正，V用MSE量化 | K基码+QJL sign、FP32行norm/残差norm、FP32中心、channel map和全体固定表均收费；不能只计3/4bit码索引 | 显式FP32 Beta/QJL质量参考；临时物化不作为融合kernel性能。独立typed参照与原始舍入边界已准入 |
| KVzip near-cap | 当前问题未知，按固定重建指令回放原连续图像前缀嵌入，沿原重建attention分数选择真实axis/layer/head支持；不是tile均值或merged post-RoPE token | 实际稀疏原生K/V、每保留pair的位置、head offset、完整原视觉位置和native delta全收费；按真实Core cap取最大合法整数集合，剩余不足一pair的余量保留 | 原生位置、因果mask、mRoPE不压缩编号；紧凑ragged sparse质量reader。M2/M3有各自原生适配和独立准入 |
| CoreKV标准mid | 全视觉位置，中心化WHT、G4_16联合码字、逐行gain、冻结功能排序的depth0符号残差；活动V为native identity | 全部实际book/rank/f0兼容表、lookup、位置、native状态及整数覆盖计费；M1/M2合法43保护及退款规则，M3自身576顺序无43保护 | 实际packed视觉读取、精确文本共同online softmax，保持原Half/BF16算术。当前新A/C profile单独验收，不改标准mid |

本表中的“无新增字段”以真实实现与实际owner为依据，不把文档未提及的字段推为0。完整单前缀包括所有保留的副本；数值相同不自动构成跨前缀共享。M2 CommVQ固定decoder完整F为67,924,591 B（含623 B描述），M1历史对应固定张量组为67,924,224 B；二者不互换。实际共享池驻留未测时，不把代数摊销改称服务实测。

## 公平的主表分母与费用

四域各500为相同冻结问题集合，完整后缀、原生processor/位置、greedy、真实EOS与64-token cap按模型原合同保留。M1 repetition penalty=1.0，M2=1.05，M3沿自身原生生成；不在方法间按分数改这些设置。M1/M2完整模型与文本为FP16；M3为BF16。视觉长度由各自原生图像处理生成，不能将M1的N或位宽直接移作M2/M3费用。

Info/Doc沿冻结vendor ANLS，Text沿十标注共识，Chart沿冻结relaxed correctness；GQA补充实验仅用已冻结社区评分。所有方法先锁原输出、输入身份、程序与资源，再读参考答案评分。来源簇配对区间不是两个方法边际CI相减；四域宏等权，pooled BPE另按总真实字节/总元素计算。

只有每源绝对差≤1024 B且相对差≤0.1%同时通过才称byte-matched，否则报告near-cap。低、中、高以及Info/Doc端点的实际费用和余量由各自原记录承担。不得将pool marginal、名义payload、native逻辑区域、完整owner和进程峰值放在同一列而不注明范围。

## 字段证据及读取身份

- [Core完整字段例子及复现入口](APPENDIX__CORE_FINAL_FIELDS_AND_REPRODUCTION.zh.md)直接复用R20已闭合格式；18项可加字段与原完整owner均零差额。
- [四个实际外部owner字段例子](APPENDIX__BASELINE_FOUR_ACTUAL_FIELD_EXAMPLES.csv)来自本轮对既有实际metadata的CPU投影，覆盖M2/M3不规则N的KIVI及M2 Calib2/TQ34；[完整leaf费用](APPENDIX__BASELINE_FOUR_ACTUAL_FIELD_EXAMPLES.json)保留原metadata SHA、全部组件和闭合检查。后续旧方法例子另列，不能把这四例称全92格逐字段新测。
- [最新D费用与主表](D__RESULTS.zh.md)包含M2 own-Comm完整费用、共享F及当前主表；[正式近邻原文区别](APPENDIX__NEIGHBOR_METHODS_AND_FAIRNESS.zh.md)说明GSRQ、NSNQuant、PatternKV、CalibQuant的已有设计范围。

字节来源是原实际storage元数据和别名去重，非名义bit重建。KIVI余数native尾、Calib packed完整分配、TQ多张存留表、KVzip整数pair和Core整数槽是实际rounding责任；它们不是一个可统一补0的“rounding字段”。当前字段例子不重新运行外部SOTA，也不把reference-quality路径的wall写成正式服务速度。
