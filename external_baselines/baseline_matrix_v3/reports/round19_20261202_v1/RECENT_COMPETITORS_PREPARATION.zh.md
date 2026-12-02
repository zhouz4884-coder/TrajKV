# 近期竞争方法：静态审计与后续候选储备

**MixKV与OSCAR仅为静态储备，未纳入Round20已冻结GPU清单；不增加本轮或下一轮外部矩阵。** 本文件保留原主来源、固定commit、预算推算、信息条件、准入计划及unknown，不把静态源码审计改称已GPU复现。

核查时间：2026-12-02。原审计已完成主来源与少量作者源码静态检查，没有安装、编译、拟合或运行这些方法。以下为后续候选储备；任何新的适配须在已有阶段范围之外另行决定，不承诺接入耗时或方法分数。

## 1. 结论与候选顺序

优先准备两种互补对手：**MixKV的作者视觉剪枝路径**与**OSCAR的作者低比特量化路径**。前者能挑战全位置表示的价值，后者能挑战固定WHT与更强离线功能几何校准之间的取舍。是否形成正式任务点，取决于下述信息条件、原生位置、实际费用和数值验收；本文不承诺接入耗时。

GSRQ、AKVQ-VL与ODM-KV的论文身份已核，但本次没有定位到足够明确的作者官方可运行仓库。此处unknown不表示它们没有实现、也不表示方法弱；暂不以自实现冒充作者实现。相关预印本仍可提供组合设计与消融灵感。

| 方法 | 已核主来源身份 | 本轮准备状态 |
|---|---|---|
| MixKV | arXiv:2510.20707v2，2026-01-28；作者声明ICLR2026，作者repo亦作同样标注 | 储备候选；冻结作者main commit及实际选择分支，解决prompt query可见性与离线head表差异 |
| OSCAR | arXiv:2605.17757v2，2026-11-10；NeurIPS2026官方Downloads列有该题目 | 储备候选；确有packed INT2写/读源码，当前M1/M2视觉前缀适配仍未验收 |
| GSRQ | ICML2026，PMLR306:58743–58756；arXiv:2607.01065v1 | 论文与近邻思想资产；作者可运行代码入口本次未找到 |
| AKVQ-VL | arXiv:2501.15021v1，2025-01-25 | 视觉混合精度论文资产；作者代码与正式会议状态保持unknown |
| ODM-KV | NeurIPS2026官方Downloads标题及作者Yixuan Cao主页交叉确认 | 原论文/作者代码入口仍需与项目已有资产绑定；本次不采用第三方评审聚合器代替技术原文 |

MixKV的录用信息由作者自述与作者仓库支持，本次未取得其完整评审/AC决定。OSCAR/ODM会议标题已在官方列表找到，但对应poster页读取被限制；没有据此编造review内容。

## 2. MixKV：直接视觉竞争者，但信息条件必须单列

作者论文从prompt末尾观察窗口的query计算importance，再与V范数和K多样性结合选择KV；因此原方法通常已经看到当前prompt问题。这与C在问题到达前编码、跨问题复用同一视觉前缀的信息合同不同。[作者论文](https://arxiv.org/html/2510.20707v2)

固定作者仓库为[MixKV@eeb708bc3be65beade00e231a7b2c2160995f3c5](https://github.com/xuyang-liu16/MixKV/tree/eeb708bc3be65beade00e231a7b2c2160995f3c5)。读取README、mixkv_utils.py与qwen_model.py：utils的SnapKVCluster、AdaKVCluster及后续分支中，headwisemixkv实际使用外部qwen_kv_similarity.json表；在线redundancy虽被计算，所读分支取值使用离线表。论文另说明在线与OCRBench离线权重两种控制。因此必须命名所用代码分支，不能将固定离线实现静默称为论文在线版本。[固定源码](https://github.com/xuyang-liu16/MixKV/blob/eeb708bc3be65beade00e231a7b2c2160995f3c5/mixkv/mixkv_utils.py)

qwen_model.py在多token prefill时把当步query传入选择器，保留mRoPE调用；压缩结果写入cache，而当前prefill attention仍使用原native K/V。端到端比较需要保留该时刻语义，不能只压视觉前缀后假称完整复现。README提供InternVL3-8B、Qwen2-VL和LLaVA-NeXT示例，但并未证明本项目InternVL3-hf/Qwen2.5-VL现成入口直接兼容。[固定模型入口](https://github.com/xuyang-liu16/MixKV/blob/eeb708bc3be65beade00e231a7b2c2160995f3c5/mixkv/qwen_model.py)

**最小接入准备**：

1. 保留作者实现的prompt-aware方法身份，独立列“当前问题可见”；不把它填进query-blind同信息条件表。
2. 若需要图像前缀适配，只允许显式命名MixKV-prefix-adaptation，并冻结用于评分的图像前缀query/回放来源。它是信息条件改变后的适配，不等同作者原版。
3. 用与C相同的图像/问题、原生位置、suffix和EOS合同，核选择token身份、逻辑长度、query到达时刻及GQA归组；先小型native无压缩/满支持控制，再生成正式任务。
4. 预算按实际紧凑K/V、位置索引、head长度/offset、保留窗口及所需离线head表收费。预算单位是保留KV数量，不能直接当bit/元素。作者代码有真实flatten cache与扩展接口，但本次没有编译其CUDA或验证3090路径；禁止用dense mask冒充实际省存储。

适配成本主要是HF版本、ragged cache与原生位置接入，属于中等以上工程量；当前未实测小时数。

## 3. OSCAR：packed量化可信度较高，实际工作点需要重新核价

固定作者仓库为[OSCAR@11c11ab3c6a462d048fe89909c56454031407caf](https://github.com/FutureMLS-Lab/OSCAR/tree/11c11ab3c6a462d048fe89909c56454031407caf)。源码检查覆盖旋转计算、memory_pool、量化写kernel及Triton decode四个核心文件。

compute_kv_rotation.py由校准Q/K/V形成query协方差和score加权V协方差，分层计算旋转并保存FP32矩阵。它使用离线校准query，并不要求部署时提前知道未来问题；图像前缀部署是否query-blind仍须在适配中锁定。[旋转计算](https://github.com/FutureMLS-Lab/OSCAR/blob/11c11ab3c6a462d048fe89909c56454031407caf/rotation/compute_kv_rotation.py)

memory_pool分配真实uint8四合一INT2 payload及scale/zero张量；decode_attention有内联解包和分组重建，因此作者路径具有真实packed读端，并非只有fake-quant张量。该静态事实不代表本项目已验收其数值、性能或owner。[分配源码](https://github.com/FutureMLS-Lab/OSCAR/blob/11c11ab3c6a462d048fe89909c56454031407caf/sglang-research/python/sglang/srt/mem_cache/memory_pool.py)、[读取源码](https://github.com/FutureMLS-Lab/OSCAR/blob/11c11ab3c6a462d048fe89909c56454031407caf/sglang-research/python/sglang/srt/layers/attention/triton_ops/decode_attention.py)

**费用需要区分设置**：所读pool默认scale_dtype为FP32，每组存scale/zero两个值。g=128时，bulk理论价为2+64/128=2.5 bit/元素；若显式用Half/BF16元数据，则为2.25。还须计入高精度sink/recent窗口、页空间、位置/分配表、共享旋转、临时或持续dense缓冲。README的2.28 BPE是在128K长上下文下给出的另一完整工作点，不能直接套到短视觉前缀，也不能仅凭默认代码与表格不同认定作者记账错误。

按28层、d128且K/V各一矩阵，若运行时两组旋转均以BF16持续保存，理论常量为1835008 B；FP32保存则3670016 B。实际是否吸收到模型、按别名共享或保留其它矩阵，要由真实owner核查；这些是源码形状推算，不是本项目测量。

**最小接入准备**：

1. 先保持原模型dtype与原生RoPE/mRoPE语义，固定独立校准数据、旋转/clip、scale dtype及高精度窗口；不使用测试问题或标签调旋转。
2. 建立作者数值参考与真实packed write/decode的一致性门，并核满精度/恒等变换控制。旋转V吸收进输出投影涉及重参数化与舍入边界，不能仅凭理想代数假定逐位等价。
3. 当前main的论文支持以Qwen3/GLM语言模型为主；README将Qwen3-VL列为另一分支preview。该分支本次只见README声明，未取得可靠pinned源码；M1/M2视觉适配保持未验证。
4. 本轮只准备接口和预算合同。若运行需要导入完整SGLang fork，只能在后续另行立项时评估；不纳入已冻结Round20，也不借对手储备启动完整推理引擎重构。

OSCAR当前作者栈的Torch/Transformers/FlashInfer与本项目冻结HF栈不同；3090可运行性、编译成本与吞吐均未实测。方法质量移植与作者服务性能分别报告。

## 4. 其余三个方法的已知与未知

**GSRQ**：正式论文研究gain–shape聚类与梯度加权残差量化；LongBench等语言任务使用离线校准。论文bit公式为残差级数×索引位数/子空间维数，不能据名义1bit直接填入本项目包含码本/位置/元数据的owner轴。本次原文没有明确作者repo链接，公开实现状态保持unknown；若后续按论文自实现必须单独标识。[正式论文页](https://proceedings.mlr.press/v306/kim26bf.html)、[原文](https://arxiv.org/html/2607.01065v1)

**AKVQ-VL**：论文以文本、recent及激活识别的pivot区分精度，结合WHT；其混合高精度字段和阈值需要核价，不能概括为所有视觉token均2bit。原文描述Triton量化/反量化与FWHT CUDA，但本次未定位到作者公开源码，无法验证真实packed布局、运行成本或直接适配当前两模型。[作者原文](https://arxiv.org/html/2501.15021v1)

**ODM-KV**：作者机构说明将attention-output失真近似为token风险与位宽误差因子，通过拉格朗日松弛分配，并称实现原生混合位宽系统。当前query信息时刻、具体packed格式和作者可运行代码尚未在本次主来源中核实。NeurIPS标题与作者主页只确认身份，不替代完整技术原文；不采用第三方聚合评审中的数字当作本项目可复核基线。[作者主页](https://yixuancao.github.io/publication/2026-09-19-NeurIPS-KV-cache-compression)、[作者机构说明](https://iip.ict.ac.cn/xwdt/kydt/202610/t20261016_861948.html)

## 5. 明确的交付边界

本轮准备只形成候选身份、信息条件、最小接入与准入计划。上述新对手在本项目的任务分数、完整owner bytes、编码时间、解码速度和峰值显存均保持空值。已有R16强点仍按原身份复用；不把失败适配、未运行项或第三方移植数字当作者方法负结果。

近期方法存在相似构件不影响组合探索；论文需准确归因并通过本项目同信息条件/同实际资源的实验建立新增价值。这份储备不改变已冻结Round20的模型、MathVista、多图和有界外部比较安排。

主来源入口：[MixKV作者repo](https://github.com/xuyang-liu16/MixKV)、[OSCAR作者repo](https://github.com/FutureMLS-Lab/OSCAR)、[NeurIPS2026官方Downloads](https://nips.cc/Downloads/2026)。本文不包含作者源码副本、私有审计metadata或机器信息。
