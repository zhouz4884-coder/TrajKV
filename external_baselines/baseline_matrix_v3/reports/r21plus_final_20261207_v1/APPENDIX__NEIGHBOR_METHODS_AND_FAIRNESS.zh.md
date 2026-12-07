# 近邻方法与比较合同

本表核查方法关系，不增加外部算法GPU复现，也不把论文原表分数与本项目同题矩阵横向相减。正式出处和版本边界见 [核验记录](APPENDIX__NEIGHBOR_REFERENCES_VERIFIED.json)。

| 方法 | 原文的核心处理 | 与本文可比较的关系 | 本项目必须保留的区别 |
|---|---|---|---|
| GSRQ | Gain-Shape K-means改进方向保持，结合加权残差VQ，面向极低码率KV。 | 范数、方向和残差已有明确先行方法。 | 本文不声称首次分解gain/shape或首次残差编码；固定视觉前缀、真实完整费用和未知视觉问题下的任务证据是另一个验证范围。没有本项目GSRQ同题成绩。 |
| NSNQuant | token归一化、channel中心化、再次token归一化与Hadamard，使用可复用Gaussian匹配码本，完整方法不依赖外部校准数据。 | 中心化、幅度归一化、Hadamard和通用码本已有直接先行方法。 | 本文标准mid仍依赖自身fK与排序校准，不能因128B书可跨模型共享而称全方法免校准；规范应区分native位置后的视觉K表示与该方法pre-RoPE分支。 |
| PatternKV | 在线提取pattern，将向量对齐pattern后量化残差，以降低分布范围。 | 去除共有结构再压缩差异不是本文独占思想。 | 本文的每图/层/head共享项与冻结静态精化不是在线多pattern分配；两者字段、索引和预算需分别核验。未复现PatternKV，不宣称同预算胜过它。 |
| CalibQuant | 视觉K/V均沿channel做低bit标量量化，代数post-scaling及attention-score范围校准，配合专用Triton读端。 | 它已直接研究低bit视觉KV，不应把“视觉KV量化”本身写作新问题。 | 本项目有原生模型适配后的真实CalibQuant1/2结果；自定义reader、原生文本段、窗口、生成与评分不同于原论文，需使用本项目完整费用。其校准不是本文的joint336 teacher-KL拟合。 |

GSRQ的正式方法及题录来自 [ICML 2026论文页](https://proceedings.mlr.press/v306/kim26bf.html)。NSNQuant的算法、校准性质及pre-RoPE说明以 [NeurIPS 2025正式原文](https://papers.neurips.cc/paper_files/paper/2025/file/3d8ee933c215fbb7b4d1948ff4906299-Paper-Conference.pdf) 为准。PatternKV的正式出处采用 [ICML 2026论文页](https://proceedings.mlr.press/v306/zhang26ci.html)，上述在线pattern描述也由其正式摘要支持；更细实现解释若引用作者v1，应标版本。CalibQuant采用 [作者v2原文](https://arxiv.org/html/2502.14882v2) 与 [官方代码](https://github.com/insuhan/calibquant)，不把其工作坊发布描述为主会论文。

## 费用与协议的统一口径

实际复现行要核对：packed payload、scales/centers/row gains、位置与原生mRoPE状态、符号残差、lookup与book、固定共享辅助资产、真实rounding边界。分组轴与打包轴分列，保留保护窗口及文本KV策略。没有真实owner或配置证据的字段保持未核验，不能从“1/2bit”补出费用、用零占位或将dense参考读取写成packed serving速度。

上述三种未新增复现的近邻仅进入方法关系表，其文献中的额外字段可以说明核账要求，不能替代本项目实测owner。已复现的KIVI、CalibQuant、Centered-TQ、CommVQ、KVzip和CoreKV以本项目冻结合同与实际预算为准。不同原生precision、图像处理、生成cap、评分、保护窗口和辅助书摊销均需公开差异；论文原H100/A100速度不直接移植到本项目RTX3090。
