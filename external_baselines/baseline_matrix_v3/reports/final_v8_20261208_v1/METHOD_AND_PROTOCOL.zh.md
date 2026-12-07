# CoreKV：冻结表示、校准流程与三模型适配

本文说明当前冻结的 CoreKV 标准方法 `C_final_VID_C_mid_v1`，冻结身份为 `d29b1d5e058e51431c0f906a28a42630fb89cdef9b450f48c66f1fc3067e86ee`。历史执行标签为 `C_V_Identity`。不同预算、结构替代和重新校准配置分别保留自己的结果身份。

X与E的完整实际结果、配对区间和真实费用由本包的REPORT及聚合CSV/JSON报告。

## 1. 编码对象与设计

模型先以原生视觉处理、位置编码和精度生成图像前缀。CoreKV只编码其中的视觉K/V，保留全部真实视觉位置；未来问题、参考答案和未来query不进入部署编码。问题到达后，使用同一不可变视觉表示重算完整问题后缀；同图多问各自重置文本历史。模型权重不参与校准更新，文本K/V保持原生精度。

一个视觉head中的共同中心和位置差异承担不同作用。对固定query，共同K中心产生相同的视觉logit偏移，不改变图内相对差异，但会改变视觉与文本的注意力竞争。因此中心单独保存并在完整softmax中恢复；中心化的位置变化以行幅度、紧凑联合码字及有限残差表示。

流程分为：**离线功能校准和排序 → 图像前缀编码 → 按完整物理预算选择残差 → 与精确文本共同读取。**

## 2. 因子校准与排序怎样获得

离线原生teacher提供自生成目标；学生代理为较高容量的K2/G4_256和逐通道binary V1。学生从压缩前缀重新形成问题状态，以共同teacher历史的token均值KL及固定正则拟合K gain、V gain、V offset三张表，400次更新。最终部署只活动使用正K因子；V目标为native identity，保留逐行gain、中心和残差。联合拟合依赖仍然存在，不能将其成本改写为仅训练活动K标量。

| 项目 | M1：InternVL3-8B | M2：Qwen2.5-VL-7B | M3：Qwen3-VL-4B-Instruct |
|---|---|---|---|
| 原生模型、query和精确文本 | FP16 | FP16 | BF16 |
| 层／KV-head／query-head／每头维度 | 28／4／28／128 | 28／4／28／128 | 36／8／32／128 |
| 完整联合标量／活动K因子 | 336／112 | 336／112 | 864／288 |
| 校准来源 | Doc32父源、83个case | own32：Info16、Text8、Doc8 | own32：Info16、Text8、Doc8 |
| teacher与更新 | 原生自生成至多8 token；400更新 | 同左，本模型参数 | 本模型原生BF16 teacher；400更新 |
| 完整残差顺序 | 224项 | 224项 | 576项 |

M1先在16个来源上用原生teacher目标得到梯度加权初排，再在预先固定的Doc4源8问、Text4源6问上做有限GT条件交换。M2/M3从各自拟合后的K2/V1学生状态，在固定32来源上重新执行suffix，并以第一参考答案前至多2个token作TF。每个axis×layer×KV-head比较base与一次native sign修复的实际head输出，再经本模型真实输出投影计算平方误差下降 (C_0-C_1)，生成完整顺序。负收益不裁零，原来源归并与tie规则保留。

因此三个模型采用同一表示原则，但排序获取程序并不相同；M1的条件交换也不是M2/M3的统一替代。因子KL拟合不读GT，M1有限交换和M2/M3离线排序读GT。部署只使用冻结数值因子和静态顺序，不在线访问GT，也不根据当前问题重新挑选精度。

## 3. 中心、行幅度与四维联合基码

令 \(\mathcal H\) 为归一化128维WHT，\(Q_{16}\) 为Half舍入。部署码本含16个四维Half码字，共128 B，在K/V及所有层、head间共享；码本来自固定Gaussian先验，不由评测图像或标签训练。每128维行分32个四维块，每块4bit索引，故每轴每行基码为16 B。

K取自原生视觉cache，在其实际位置编码之后计算中心：

\[
\mu_K=Q_{16}(\operatorname{mean}_i\operatorname{FP32}(K_i)),\qquad z_i=\mathcal H(\operatorname{FP32}(K_i)-\operatorname{FP32}(\mu_K)).
\]

赋码使用RMS尺度：将 \(z_i/\max(\|z_i\|_2/\sqrt{128},10^{-20})\) 分成四维块寻找最近码字，拼接为 \(T_i\)；不是将整行归一化为范数1。以norm-match得到行gain；K保留先Half、乘离线正因子、再Half的两次边界：

\[
a_{K,i}=Q_{16}\!\left(\operatorname{FP32}\!\left[Q_{16}(\|z_i\|_2/\|T_i\|_2)\right]f_K\right),\qquad
L^0_{K,i}=Q_{16}(T_i\operatorname{FP32}(a_{K,i})).
\]

\(f_K\)只作用于中心化分量，不缩放共同中心，也不提前改变NN索引。V直接以原生V为目标，先计算Half中心及未旋转中心化行 \(y_i=\operatorname{FP32}(V_i)-\operatorname{FP32}(\mu_V)\) 的范数 \(r_{V,i}=\|y_i\|_2\)，再对 \(\mathcal H(y_i)/\max(r_{V,i}/\sqrt{128},10^{-20})\) 分块赋码。它在WHT坐标使用同一码本和norm-match行gain，范数仍取旋转前的y，不应用学习的V仿射。V零范数行使用零索引／零gain；K保持原最近码字规则。实际计算保留各profile的FP32归约及Half边界。

## 4. 有限符号残差与预算分配

残差单元为axis×layer×KV-head，选中后覆盖该head的全部真实视觉位置，每单元只使用depth0。每行存128个sign bit及一个Half幅度，共18 B；因此一个单元成本为 \(18N\) B。

K残差对原生中心化WHT目标求误差；V先由最终物理base逆WHT并恢复中心，再对原生V求误差并旋回WHT域。幅度为各行误差的平均绝对值，sign零取正；残差加入后再次Half舍入。改base、gain或覆盖集合时，必须针对最终base重新编码sign与幅度。

分配顺序离线冻结，随真实视觉长度及完整字节上限确定最终集合，不是未来query的触发器，也不声称给出了任意预算下的全局最优组合。M1/M2标准mid保留原43个受保护项，从本模型排序的合法V尾部退款，形成实际带孔集合；K及保护项不被退款。M2还保留原ceil(N/32)费用兼容规则，不以ghost token改变真实N。M3使用自身576项顺序、protected=0，在完整cap内取可负担前缀。

令层数为 \(L\)、KV-head数为 \(h\)、每头维度 \(D=128\)、选中单元数为 \(r\)，完整视觉owner为

\[
B(N,r)=(36Lh+8+18r)N+4LhD+32Lh+137+e,\qquad
b_{\rm phys}=8B/(2LhDN).
\]

其中包含双轴索引、Half中心／行gain／残差幅度、sign、位置、lookup、共享书、完整顺序、三张FP32兼容表及policy/format。原生delta额外状态 \(e\) 在M1为0，M2/M3为8 B。未活动V兼容表仍保存并收费。M1/M2为 \((4040+18r)N+61065+e\)；M3为 \((10376+18r)N+156809+8\)。最终费用逐例按唯一backing storage核实，view和共享storage不重复收费。

标准mid是完整预算工作点，不是每个元素严格固定1.55 bit。M1/M2实际码率随固定字段摊销和离散槽位变化；M3按预定完整cap取整。low/high保持各自合法定义和实际集合，不要求质量单调。单前缀费用、真实共享固定费用、池边际、活动workspace和全进程峰值分别统计。

## 5. 保留原生精度的packed读取

原生query已执行模型规定的norm与RoPE。视觉K在WHT局部重建上点积，并以FP32共同中心项恢复视觉—文本竞争；未压缩文本使用原生query/K/V。两部分按原位置与causal mask参加同一个online softmax。读取按块从packed索引、gain和符号残差重建局部值，不持久保存完整重建视觉K/V。

视觉V局部分子在WHT域累积，逆WHT后以视觉概率质量恢复V中心，再与文本分子合并。score、online最大值、分母和累计状态为FP32；进入分子乘法的未归一化权重保留本模型声明的操作数精度。

M1/M2的点积操作数、权重及输出为Half。M3模型与精确文本始终为BF16：原生BF16 K/V直接进入FP32编码，持久视觉书／中心／gain／残差仍为Half；局部视觉stage先按Half规则落地，再转BF16参与dot。M3旋转query、分子权重及最终输出为BF16，累计为FP32，保留其mRoPE与DeepStack。持久Half表示不等于把M3整模型降成FP16。

M1/M2/M3分别使用自身数值资产与完整顺序；M3的实际输出投影为2560×4096，不能套用M1/M2的head列映射。独立读取参照按相同表示、dtype与归约边界验证；实数中的WHT恒等式不能直接证明机器结果逐位相同。

## 6. 已完成的清洁学习再构建与成本边界

本轮已实际完成一次M2清洁再构建：精确复用原32个native teacher case及其producer／SHA承诺，**不新增teacher capture**；从零初始化的336个联合标量重新执行400更新，再重新生成224项功能顺序，最终用固定部署书、native-V行表示及新学K因子／顺序完成packing和实际读取验证。没有读取旧学得的factors或rank，也不要求新浮点SHA等于历史。

该次实际流程为fit、technical、rank、final-read四个进程；400次backward／optimizer更新完成，最终56个原物理读端检查通过。总wall为612.7411 s，包含复用缓存teacher输入条件下的四进程管理开销，**不是从原图开始完整重新采集teacher的端到端成本**。新teacher prefix/decode forward为0，新质量回答为0；完整历史teacher采集wall、从原图开始全流程wall及active GPUh仍留空。

这证明一个已有模型可依据明确配方重新学得并使用数值资产，不是只冷读旧参数的parity，也不是第三模型fresh完整重建或独立新质量确认。冻结标准reference未被该重建实例替换。X与E的最终质量、置信区间与当前实际费用由完成后的专门聚合表报告。

## 7. 外部参考的数值适配身份

本轮NSNQuant外部参考保留其原码本、N-S-N、DQ/VQ、scale adjustment、尾组及V/O正交融合。K由实际原生pre-RoPE投影输出捕获，编码顺序为N-S-N → 原生RoPE/mRoPE → 归一化Hadamard → VQ；读取恢复H域基码与旋转后的均值项，再回到原生post-RoPE K帧。它不是从已舍入的post-RoPE K逆转，也不是直接对pre-RoPE数值做NN。W64/R64表示分组与flush合同：\(N_q=N-(N\bmod 64)\)，仅最后 \(N\bmod 64\) 个视觉token保留原生值；整除64时尾组为0，不是永久保留64个原生token的保护窗。

在真实VLM输入中观察到Half未缩放QK超出动态范围后，采用明确的 `NSNQuant_VLMStable32Logits_v1` 质量读取：score累积、保存及缩放为FP32，query/K/V、概率cast和PV/output仍沿原生Half角色。它不关闭Hadamard，不跳过失败样本，也不改变压缩位流或持久价格。

这是原codec上的VLM稳定读取适配，不宣称与作者Half-score fast kernel位级相同，也不把reference-quality读端当作服务测速。它不改变CoreKV主方法；X的两费率及E的一个预锁近mid费率均在任务质量读取前确定，实际质量由完整闭合结果另报。

## 来源依据

本文核对冻结表示／预算／三模型原生读取实现，并复用已发布的三模型方法、原排序来源与逐字段账本；M2清洁再构建依据本轮实际complete及其公开小汇总。公开材料仅含方法、协议、聚合数字及身份承诺，原图、权重、逐题回复和张量留在数据服务器。输入文件与实现摘要SHA由配套来源清单单列，不以文档存在代替新的实验完成。
