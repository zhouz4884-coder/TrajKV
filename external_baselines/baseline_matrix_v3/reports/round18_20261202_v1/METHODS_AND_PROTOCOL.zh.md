# 方法与评测协议

本轮研究在问题尚未知时编码的视觉 KV 前缀，分别检验支持位置、低比特表示、固定状态读取损伤与真实自由生成答案。方法、四项主要比较、预测器和确认来源数在正式推理前冻结；格式审计在开发发现后、正式质量读取前登记。结果与解释见本目录的结果报告，物理费用及数据范围见[模型、数据与资源](MODELS_DATA_RESOURCES.zh.md)。

## 1. 不可变前缀与独立问题历史

前缀边界为最后一个实际视觉 token 的位置加一。编码器只接收边界之前的原生状态；边界之后全部原 token，包括图像结束符、问题和 assistant 模板后缀，按原顺序重放。当前问题、参考答案及答案历史不进入 C 的编码、覆盖或码本选择。

同图每问从同一不可变前缀创建新的 cache 与层对象：初始前缀张量可共享，追加文本及其元数据私有。每问结束核对原前缀的长度、形状和张量版本，上一问的答案不传给下一问。非视觉文本 KV 保持 FP16。M1 保留原串行位置；M2 保留三轴位置及原生 mRoPE delta，每问激活相应 delta，并向原生成入口保留完整输入 IDs，以维持 repetition penalty 的语义。

两模型均调用冻结的 HF 缓存生成接口，关闭采样，最多生成64个新 token，按原 EOS 结束；M2 单 beam、repetition penalty 1.05。提示后缀为 `Answer the question using a single word or phrase.`，评分不从原回答中另取首词。

## 2. 当前 C-mid 的真实表示

`C_reference` 是已冻结的 C-mid，简称 C。它保留全部视觉位置，以共享 G4_16 码本、逐行增益、每通道中心及固定覆盖的符号残差压缩 K/V。当前主方法不包含历史 GAIN8 候选。

G4_16 为一个 $16\times4$ FP16 Gaussian 码本，K/V 及各层引用同一份128 B storage。每个128维行分为32个四维块，每块保存4 bit 索引，共16 B uint8 payload。四维块宽与4个 KV heads 是不同概念。K/V 行增益均为 FP16，形状为 ([1,4,N,1])；两组通道中心均为 FP16，形状为 ([1,4,1,128])。

K 沿视觉 token 求每通道均值并落 Half，中心化后进行固定归一化 Walsh–Hadamard 变换（WHT），按原四维最近码字规则编码。行增益进行范数匹配，先落 Half，再折入冻结的每层、每 KV-head 因子并再次落 Half；centered 规则不将该因子乘入 K 中心。

V 先使用冻结仿射参数。令原二元 Lloyd 操作给出的通道尺度和下端点为 (s,m)，则

$$
c=m+\tfrac12s,\qquad X=gV+(1-g)c+ug\,s.
$$

对 (X) 求跨 token 的 Half 通道中心，对中心化行在固定 H-frame 中编码，并保存 FP16 行增益。K/V 重建和残差均保留原逐级 Half 边界；V 残差相对于真实原生 V 合法重编码。三组 f0 为冻结 FP32 数组，M2 使用自己的 f0 和 ranking。

每个被覆盖的层、轴、KV-head 项，每 token 保存128个符号 bit 和一个 FP16 幅度，共18 B。覆盖由本模型冻结的224项排序和实际 (N) 决定：保护原前43项，只从允许的非保护 V donors 退款，K 覆盖不变。规则不读取当前问题或质量，不作在线位宽搜索。真实 owner 的完整费用须与本模型报价一致。

## 3. f0 的原校准与冻结继承

基础模型权重冻结，但 f0 是离线校准的编码器参数。每模型有 $28\times4\times3=336$ 个参数，对应 K gain、V gain 和 V center offset。

| 项目 | M1：InternVL3-8B | M2：Qwen2.5-VL-7B |
|---|---|---|
| 来源 | 官方 DocVQA validation，32图、83个单问 case；同图可多问 | 自身校准32来源、32问：InfoVQA16/TextVQA8/DocVQA8 |
| 目标 | 原生 teacher next-token 分布到 student 的平均 KL；不使用 GT | 自身原生 teacher 的同类 KL；不移植 M1 拟合值 |
| 历史长度 | 最多8个 greedy teacher token，遇 stop 提前结束 | 最多8个 teacher token；实际32次 teacher generation、123 token |
| 更新 | 400步 Adam，lr0.003，正则0.01，seed1212；按 case 顺序循环 | 400步，Adam lr0.003、正则0.01，原生协议 seed14 |
| 前向/反向 | 实际 packed 前向恒等核验、dense STE 反向 | 实际 packed 前向恒等核验、dense STE 反向 |
| 拟合时表示 | G4_256/K2 与 channel-Lloyd V | 自身 G4_256/K2 与原 channel-V |
| 当前继承 | 三张数值表原样复制至 G4_16；未对当前 row-V C 重拟合 | G4_16 继承自身 K2 f0；ranking 另行校准 |

M1 原目标包含 $0.01[\operatorname{mean}(k_g^2)+\operatorname{mean}(v_g^2)+\operatorname{mean}(v_o^2)]$，其中正增益由 log 参数指数化，offset 直接参数化。dense STE 不等于离散码字索引的精确导数。原 manifest 身份为 `06a52978…`，原 f0 为 `d60fe4ff…`，当前继承资产为 `8f47c56a…`；当时来源隔离只相对于登记排除集，不能外推为全部后续测试都未暴露。

M2 当前 f0 为 `36970a89…`。新鲜核对的原 complete `1705d228…` 与 manifest `b784724d…` 记录400次 backward、555次总模型 forward、0个自由任务答案，且 `labels_used=false`、`model_weights_frozen=true`；这些是历史校准成本，不是本轮任务回答。元数据核验收据为 `4ebb2f80…`。

上述“无 GT”仅限 f0。M1 的继承 conditional ranking 和 M2 的自身 ranking 另使用参考答案相关的离线选择，因此整个 C 不能称 label-free 或完全 training-free。编码时未知当前问题仍是部署合同。R18 另有34个 OLS 诊断系数，只在开发集合拟合，不更新 C、f0、码本或覆盖。

## 4. 正式方法与同费表示控制

| 臂 | 定义 |
|---|---|
| FP16 | 原生视觉 K/V、原位置及原 HF 生成 |
| C_reference | 冻结 C-mid，全视觉位置保留 |
| KVzip | 既有重放评分机制的视觉前缀适配，保留实际逐层、逐 KV-head 紧凑支持及原位置，文本仍为 FP16 |
| C_shared_scalar_product | 将整张 K/V 共享书替换为同为128 B 的 Cartesian 标量乘积书，并按原规则合法重编码 |
| C_V_affine_identity | 仅 M1，令 V 仿射 $g=1,u=0$，保留其余格式及同费覆盖合同 |

M1 五臂、M2 四臂。KVzip 是本轮适配，不代表作者原系统或最优引擎上限；scorer、重放和原生捕获另计成本。

Cartesian 书由四个独立 Gaussian 二元标量量化器的乘积构成16个词，采用闭式电平 ±sqrt(2/π) 后仅转 Half，不作视觉数据拟合或搜索。控制同时改变 K/V 共享书，保留 f0、中心化与 norm-match、ranking、残差位置、格式和完整费用；两轴的索引、gain、残差数值可随合法重编码变化。因此它不是纯 K 控制，也不能代表所有重新校准的 scalar codec。V-affine-identity 是当前 f0 整包控制，通道中心、方向、行增益和残差仍存在，并不是移除全部 V 几何。

## 5. 原生状态上的读取特征与覆盖

机制主分析固定在原 FP16 轨迹：每问首个 suffix 的最后一行，全部28层、4个 KV heads 和其七个 query heads，保留实际文本状态。原 Half q/K/text 经指定 FP64 dense 诊断桥接分析；该桥接不声称与生产 Half reader 位级等价，也不以压缩臂后续分歧的 query 替换原参考。

令视觉条件分布为 $\alpha$，视觉质量为 $m$，重建引起的视觉 logit 扰动为 $\delta$。四个冻结来源特征为：K 重建均方误差除以原生中心化方差 $E$；$F=m\operatorname{Var}_{\alpha}(\delta)$；原生 joint 视觉权重作用于 V 误差后的输出能量、除以实际原生 head 输出能量 $V$；视觉/text 质量分配的 Bernoulli KL $M$。分母使用 $10^{-12}$ 下界并记录触及次数。按冻结规则汇总所有 heads、28层和三个主问题。

覆盖分别计算条件视觉分布和 joint 视觉权重，不将两者混用。对原 KVzip 每层/KV-head 的实际支持 $S_0$ 和大小 $k$，令 $C_q(S)=\sum_{i\in S}\alpha_{q,i}$。三问经验量为

$$
G_3=\tfrac13\sum_q\max_{|S|=k}C_q(S)-\max_{|S|=k}\tfrac13\sum_q C_q(S),
$$
$$
R_3=\max_{|S|=k}\tfrac13\sum_q C_q(S)-\tfrac13\sum_q C_q(S_0),\quad
U=1-\tfrac13\sum_q\max_{|S|=k}C_q(S).
$$

绝对缺口 $D=1-\tfrac13\sum_qC_q(S_0)=U+G_3+R_3$。$G_3+R_3$ 只是相对同 k 逐问题 oracle 的 regret。各组 k 不变，不能跨组转移预算。固定32来源/模型（每域16）的真实支持干预比较 $S_0$、三问 shared hindsight、per-query oracle，使用紧凑 ragged owner、原位置与同费用生成。它们是事后 attention oracle，不是可部署编码器或任务质量上限；scorer-native 与主表 main-native 身份分开。

## 6. 冻结预测器及四项主要比较

每模型仅用共享64个开发来源，按来源平均三个问题分数，拟合四个 OLS。所有任务分数 s 均按 [0,1] 标度定义，DocVQA 为原 ANLS、GQA 为原严格 accuracy。目标为 $y_{CK}=s_C-s_{KVzip}$、$y_{FC}=s_{FP16}-s_C$。每个设计矩阵包含两个域截距，不另加全局截距：

| 模型 | 目标 | 其它特征 |
|---|---|---|
| CK_R | $y_{CK}$ | R |
| CK_GR | $y_{CK}$ | G、R |
| FC_E | $y_{FC}$ | $\phi(E),\phi(V),\phi(M)$ |
| FC_F | $y_{FC}$ | $\phi(F),\phi(V),\phi(M)$ |

实际变换为 $\phi(x)=\log(1+\max(0,x))$。[冻结系数表](FROZEN_OLS_MODELS.csv) 中 logE/logF/logV/logM 是这些列的别名，不能解释为 $\log x$；描述性几何图中的自然对数坐标另行标注。最小范数 OLS 使用 lstsq rcond $10^{-12}$，预测固定 clip 至 $[-1,1]$。逐来源 leave-one-out 只用于开发方差规划；正式数据、bootstrap 和 Q4 均不重拟合。

M1 的四项来源级主效应依次为：任务差 $s_C-s_{KVzip}$；加入 G 的预测平方损失降低 $(y_{CK}-\hat y_R)^2-(y_{CK}-\hat y_{GR})^2$；F 相对 E 的预测平方损失降低 $(y_{FC}-\hat y_E)^2-(y_{FC}-\hat y_F)^2$；局部干预任务差 $s_{common}-s_{contrast}$。任务差可乘100显示为 pp，平方损失差单位为 score²，不能当任务百分点。M2 是同来源第二模型复测，不扩大 M1 主家族。

重采样单位为父图像/文档，携带同源三个问题与配对方法。分别在两域内有放回 bootstrap 20,000次，域均值各占一半；256/202来源数不改变域权重。模型、层、heads 或重复问不增加独立 n。冻结双侧中心化 source bootstrap 与95%区间，四项到齐后统一在 $\alpha=0.05$ 下作 Holm4 校正。

点 bootstrap 退化时使用预定有界 Hoeffding 回退；任务/因果绝对界为1，平方损失差为4，不用观察极值估界。常规 bootstrap 是近似推断，不能保证未观察稀有尾部的统一有限样本覆盖。规划尺度为任务/因果0.05 score、预测损失差0.01 score²，近似功效目标0.80、保守规划 $\alpha/4$。请求每域697来源超出可审计池，最终冻结为 GQA256/DocVQA202，保留容量与功效缺口，不按正式结果扩样。

## 7. 原生 cache 上的匹配干预

common 与 contrast 各从新鲜 native FP16 前缀创建独立问题 cache；C 的同源归档只提供诊断 bridge 的剂量，不在生成 cache 中安装 C packed owner。所识别的是原生状态上的局部扰动差，不是压缩 C 修复或 C 全部收益的因果分解。

干预固定第20层、首个 suffix 最后一行，每 KV 组第0个 query head 为参考，组内七头共享既定结构。剂量为同源冻结 C 在 native bridge 下的每 KV-head RMS 向量误差，倍率1。实际落 Half 后的组聚合误差能量差不超过1%；逐 head log-partition anchor 控制 Double 局部参考视觉 mass 差不超过 $10^{-10}$。干预前 q/K/V、原始输出与位置身份匹配，文本项共享。

实际输出为原生输出加同一 dense 后端的“扰动项减基线项”，保留共同后端残差。理想共同偏移在 anchor 后消失是构造的 null，不是新的经验成功；首决策后的 query 随真实生成自由演化。非零传导、完整32步 null 与最终答案分别核验。数值仪器依据见[验证说明](NUMERICAL_INSTRUMENT_VALIDATION.zh.md)。

## 8. Q4、语义与评分合同

两模型主三问评分、冻结预测器与全部实际视觉前缀字节身份锁定后，才解锁同图 GQA 第四问；其前缀张量内容必须与主三问一致，归档文件序列化 SHA 不要求相同。Q4 不增加独立图像，不证明任意自然问题分布 IID。覆盖辅助固定原 support seed 中16张 GQA 图/模型，三问共享支持不因第四问重选。语义标注仅作辅助交叉核查，缺失、歧义、未解析显式列出，不推断精确像素–token 对应。

GQA 使用**沿官方精确比较规则、按声明边界空白提取的 strict exact accuracy**：仅对预测去首尾空白，与原参考直接比较，保留大小写、内部空白和标点。官方 eval.py 的直接相等规则与此提取后的比较相符，但不能将原始完整管线称为无条件等同；本轮固定官方脚本 SHA 为 `4433a895…`。[官方评测说明](https://cs.stanford.edu/people/dorarad/gqa/evaluate.html)。

DocVQA 沿用冻结 matrix ANLS：编辑距离作用于去首尾空白、转小写并合并空白的文本，归一化分母取原字符串 uppercase 后长度的最大值，对参考取最佳匹配，低于0.5记零；不删除标点或冠词。normalized-length ANLS 只作诊断，不替换主合同。

正式格式审计在八个模型–阶段推理、原 main3/family/Q4 评分均闭合后，只读已付 GQA 回答。依次计原严格正确、剩余错中仅 casefold 匹配、再剩余错中仅去预测一个末尾 ASCII 句点并 casefold 匹配、其余错误；不二次 strip、不修改 gold。四桶按模型/阶段/方法报告计数和长度，边际桶差不等于同题转换或语义因果归因。审计不产生新的官方容错分数、CI、OLS、主家族或样本数。

## 协议身份

当前 M1 authority 为 `c514d42c…`，M2 为 `77f9ad6c…`；统计冻结为 `5d341500…`，主三问锁为 `d3378f4f…`，正式格式协议为 `5cf8c9a1…`。这些是原材料的可解释身份，不表示本次公开了实现代码、参数张量或逐题原始记录。数学适用条件与历史资产边界见[理论与历史连接](THEORY_AND_HISTORICAL_BRIDGE.zh.md)。
