# C-final：三模型统一表示、校准与物理预算

C-final把问题尚未到达时生成的原生视觉KV前缀编码为低比特表示，保留全部原生视觉位置，并在同一前缀上回答后续独立问题。它将图像共享中心、逐行幅度、四维联合码字和有限的符号残差分别存储；离线功能校准及静态顺序决定不同层、KV-head和K/V轴的精化覆盖。本说明给出三个已实际使用的模型profile，区分共同算法、模型专属校准和运行精度。

当前方法唯一身份是 **`C_final_VID_C_mid_v1`**，父冻结SHA256为 `d29b1d5e058e51431c0f906a28a42630fb89cdef9b450f48c66f1fc3067e86ee`。旧执行器中的原始臂名为`C_V_Identity`；新任务和M3执行器使用各自绑定到同一方法的标签。旧C-reference、R7及其low/high结果保留历史身份，不迁移为当前方法的结果。

## 1. 问题设定与三个profile

编码器接收图像前缀的原生K/V、真实视觉位置和固定数值资产，输出packed视觉owner。部署时，图像编码器不读取本次待回答的问题、参考答案或未来query；压缩位流、残差覆盖和码率由图像前缀与固定离线资产确定。离线校准与排序仍使用下文披露的校准问题、teacher及GT，并保留已披露的评测来源曝光。问题到达后，模型重算原问题后缀并生成答案；多问实验每问重置私有文本历史，复用同一不可变视觉前缀。文本KV保持模型原生精度，causal mask、原生位置和必要的RoPE状态继续有效。

| Profile | M1 | M2 | M3 |
|---|---|---|---|
| 模型 | InternVL3-8B | Qwen2.5-VL-7B | Qwen3-VL-4B-Instruct |
| 原生模型／文本KV | FP16 | FP16 | BF16 |
| 层数 $L$／KV-head数 $h$／query-head数 | 28／4／28 | 28／4／28 | 36／8／32 |
| 每head维度 $D$ | 128 | 128 | 128 |
| 每KV-head对应query heads | 7 | 7 | 4 |
| 完整K/V残差排序项数 $2Lh$ | 224 | 224 | 576 |
| 图像处理 | 原生8-patch设置 | 原生200704–1003520 pixels | 原生65536–16777216 pixels，patch16／merge2 |
| K的WHT／赋码chunk | 原CUDA WHT／65536 | 原Torch WHT／4096 | 原Torch WHT／4096 |
| V赋码chunk | 65536 | 65536 | 65536 |
| 部署数值资产SHA256 | `cfa4e8e84920bf38816ac24fb6181f68b8b7a80106e8adbb180b636df1731592` | `a5afc0b241ec087d0c5135ecff5f886054afd75c9eeabd16507fcdd14104e83f` | `4b3a8d8c4b626aec185f55388ed1aacd89110f2d09c0f8f9fa11166a17faaa2e` |
| 额外原生prefix状态 | 无独立delta字段 | 一个int64 mRoPE delta，8 B | 一个int64 mRoPE delta，8 B |
| 预算程序 | 原中档静态排序与V槽退款 | 本模型原中档静态排序、尾部对齐退款 | 本模型排序前缀，完整owner explicit cap |

M3使用revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`，实际 $W_O$ 为2560×4096，每KV-head对应512列。其BF16 teacher、factors、576项顺序和技术准入均由本模型重新产生；未使用旧同名FP16结果或M1/M2数值参数。三个profile沿各自原生processor运行，不用填充的ghost token改变真实视觉长度 $N$。多图任务保留全部原图和顺序，并在已准入的扩展长度范围内沿用同一表示及预算规则。

下文 $\mathcal H$ 表示固定归一化128维Walsh–Hadamard变换（WHT），$Q_{16}$ 表示实际Half舍入，$\operatorname{float}$ 表示FP32计算。$h$ 始终是KV-head数，不与变换符号混用。以下编码式逐层、逐KV-head成立，省略这些下标。

## 2. 中心、行幅度与联合基码

部署码本 $\mathcal B$ 含16个四维Half码字，共128 B，在所有层、head和K/V轴间共享。它由固定标准Gaussian先验生成：seed20261116、65536个训练向量、16384个验证向量、40次迭代，不使用模型图像、问题或标签。每128维行分为32个四维块，每块保存一个4bit索引；每轴每行的基础payload为16 B。相邻两个索引装入同一byte的低、高nibble。

中心与位置变化分别表示。一个head的中心对所有视觉位置相同；在理想算术下，它对同一query产生共同视觉logit偏移，不改变图内位置之间的差值，却仍影响视觉位置与文本位置的注意力竞争。因此编码前减中心、读取时恢复中心，两步都属于方法；不能把共享中心从完整视觉—文本softmax中丢弃。

### K的赋码与离线标量

先从原生K计算并存储Half中心，再转入旋转坐标：

\[
\mu_K=Q_{16}\!\left(\frac1N\sum_i\operatorname{float}(K_i)\right),\quad
z_i=\mathcal H\!\left(\operatorname{float}(K_i)-\operatorname{float}(\mu_K)\right),\quad r_i=\|z_i\|_2.
\]

将 $z_i/\max(r_i/\sqrt D,10^{-20})$ 分成四维块，按FP32距离 $\|p\|^2+\|b\|^2-2p^Tb$ 选择最近码字，保持冻结码字顺序及tie规则。拼接结果记为 $T_{K,i}$。逐行Half幅度及基础重建为

\[
a_{K,i}=Q_{16}\!\left(\operatorname{float}\!\left[Q_{16}\!\left(\frac{r_i}{\max(\|T_{K,i}\|_2,10^{-20})}\right)\right]f_K\right),\qquad
L^0_{K,i}=Q_{16}\!\left(T_{K,i}\operatorname{float}(a_{K,i})\right).
\]

$f_K>0$ 是每层、KV-head的离线标量，只缩放中心化分量，不乘 $\mu_K$，也不提前改变最近码字选择。式中的两次Half舍入保持原顺序。K零行仍按最近码字规则赋码。

### V的原生目标与行尺度

最终活动V目标是原生V，不应用学习的V仿射。先以保留原identity零符号行为的正零加法形成FP32目标，再计算中心与行幅度：

\[
X_i=\operatorname{float}(V_i)+\mathrm{positive\_zero},\quad
\mu_V=Q_{16}\!\left(\frac1N\sum_iX_i\right),\quad
y_i=X_i-\operatorname{float}(\mu_V),\quad r_{V,i}=\|y_i\|_2.
\]

对 $\mathcal H(y_i)/\max(r_{V,i}/\sqrt D,10^{-20})$ 使用同一码本赋码，得到 $T_{V,i}$，再保存

\[
a_{V,i}=Q_{16}\!\left(\frac{r_{V,i}}{\max(\|T_{V,i}\|_2,10^{-20})}\right),\qquad
L^0_{V,i}=Q_{16}\!\left(T_{V,i}\operatorname{float}(a_{V,i})\right).
\]

V零范数行使用全零索引和零gain。$r_{V,i}$ 由旋转前的 $y_i$ 计算，保持实际reduction。移除V活动仿射不移除V逐行尺度、中心或残差。正常分支不计算Lloyd端点；极端输入的identity兼容分支沿原三轮Lloyd和Half边界执行，要求最终目标及字段有限，不以clamp改变原生输入。M3原生BF16视觉数据直接转FP32进入编码，不先把整个K/V转为Half。

## 3. 对原生目标编码符号残差

残差单元是一个axis×layer×KV-head的depth0，选中后覆盖该head的全部 $N$ 个视觉位置。每行存128个sign bit和一个Half幅度，因此每个单元增量为 $18N$ B。当前方法每单元至多一次修复；零误差的符号取正。

K残差的目标是原生中心化、旋转后的 $z_i$，不再次乘 $f_K$：

\[
e_{K,i}=z_i-\operatorname{float}(L^0_{K,i}),\quad
\alpha_{K,i}=Q_{16}\!\left(\frac1D\sum_c|e_{K,ic}|\right),
\]
\[
L^1_{K,i}=Q_{16}\!\left(\operatorname{float}(L^0_{K,i})+
\operatorname{float}(\alpha_{K,i})\operatorname{sign}_+(e_{K,i})\right).
\]

V先按最终物理base恢复到原生坐标，再对原生V求误差：

\[
\widehat V_i^0=\operatorname{float}(\mu_V)+\mathcal H(\operatorname{float}(L^0_{V,i})),\qquad
e_{V,i}=\mathcal H\!\left(\operatorname{float}(V_i)-\widehat V_i^0\right),
\]
\[
\alpha_{V,i}=Q_{16}\!\left(\frac1D\sum_c|e_{V,ic}|\right),\quad
L^1_{V,i}=Q_{16}\!\left(\operatorname{float}(L^0_{V,i})+
\operatorname{float}(\alpha_{V,i})\operatorname{sign}_+(e_{V,i})\right).
\]

中心、基码或V目标变化后，残差须对最终base重新编码，不能复制其它表示下的旧sign和幅度。模板乘gain及残差相加处分别舍入Half；逆WHT及均值恢复不额外插入Half。sign按通道顺序打包为四个int32。未选单元只使用 $L^0$，选中单元使用 $L^1$。

## 4. 与精确文本共同读取

原生query已经执行模型规定的norm和RoPE。令 $\mathsf Q$ 为点积操作数精度：M1/M2为Half，M3为BF16。视觉logit由旋转坐标的局部重建和独立中心项共同形成：

\[
\ell_i=\mathsf Q(\mathcal H(q))^T\mathsf Q(L_{K,i})D^{-1/2}
+\operatorname{float}(q)^T\operatorname{float}(\mu_K)D^{-1/2}.
\]

这是表示含义；实际实现保留各profile的乘除及reduction顺序。M1中心项按除 $\sqrt D$ 执行，M2按乘逆平方根执行。M3的query经FP32 WHT后转BF16，局部视觉行先按各stage经过Half舍入再转BF16。文本分支使用原生query和未压缩原生文本KV，保留原位置causal mask，与视觉分支参加同一个online softmax。

读取先处理视觉块，再处理文本块，KV块32行、query tile16行。score、运行最大值、分母和累积状态为FP32；未归一化矩阵乘权重 $w$ 以 $\mathsf Q$ 精度保存。视觉局部V分子 $A_V$、文本分子 $A_T$ 和视觉权重质量 $M_V$ 按同一online最大值重标定，最终

\[
o=\mathsf Q\!\left(\frac{\mathcal H(A_V)+M_V\operatorname{float}(\mu_V)+A_T}{\mathrm{denom}}\right).
\]

$M_V$ 来自Half或BF16权重和，分母来自FP32未归一化概率和。不能将二者混用，也不能依赖实数恒等式把逆WHT移到逐token计算而宣称机器结果不变。M3实际PV累积使用重标定后的FP32历史状态作为MMA初值；独立物理参照匹配这一融合位置。原始全坐标参照、compact支持集顺序和原生whole/split前向仍可因有限精度归约顺序不同而产生差异。

持久视觉字段为Half不意味着M3全模型转成FP16。M3模型、query、精确文本、点积操作数、乘积权重和最终输出保持声明的BF16角色；softmax及累积为FP32。实际准入针对相同表示的独立物理读取、首词表和原生stop进行，不能由“EOS相同”推导所有logits逐位相同。

## 5. 完整owner与随N变化的预算

费用按返回owner的实际唯一backing storage去重。令 $s$ 为所有层最终选中的残差单元总数，$e$ 为额外原生delta：M1为0 B，M2/M3为8 B。$D=128$ 时的完整字段为：

| 字段 | 字节 |
|---|---:|
| K/V基础索引 | $32LhN$ |
| K/V逐行Half gain | $4LhN$ |
| 两轴Half中心 | $4LhD$ |
| $s$ 个sign＋Half幅度残差 | $18Ns$ |
| 原生视觉位置int64 map | $8N$ |
| int32 lookup，保留两depth容量 | $16Lh$ |
| fK、V gain、V offset三张FP32表 | $12Lh$ |
| 完整uint16静态顺序 | $4Lh$ |
| Half书、policy和format | $128+5+4=137$ |
| 额外原生delta | $e$ |

因此

\[
B(N,s)=(36Lh+8+18s)N+4LhD+32Lh+137+e,\qquad
b_{\mathrm{phys}}=\frac{8B(N,s)}{2LhDN}.
\]

两轴逐行gain总贡献 $16/D=0.125$ bit/元素；在1.55 bit/元素处约占完整owner的8.1%，没有再重复乘K/V两轴。未活动的V gain/offset兼容表仍保存并收费，M1/M2为896 B、M3为2304 B。book/rank/三表/policy/format小计 $G=16Lh+137$ 已包含在公式中，不能重复相加。

### M1/M2：保留原中档程序

两模型完整费用为

\[
B(N,s)=(4040+18s)N+61065+e.
\]

给定本模型静态顺序 $P$，先取

\[
R_N=\left\lfloor\frac{1670N+65408}{18N}\right\rfloor,\qquad S_0=P[:R_N].
\]

令 $\tau_N=32\lceil N/32\rceil-N$，应退V单元数为

\[
u_N^{M1}=\max\!\left(0,\left\lceil\frac{224N-28672}{18N}\right\rceil\right),\qquad
u_N^{M2}=\max\!\left(0,\left\lceil\frac{224N-28672-1792\tau_N}{18N}\right\rceil\right).
\]

仅从保护前43项之后的合法V单元，按原顺序尾部移除 $u_N$ 项；所有K单元与受保护项保持。M1保护项为K23/V20，M2为K16/V27。合法V donor不足则拒绝。最终 $s=R_N-u_N$，保留原codec cap及M2原生8 B的合同。Round20多图适配扩展已准入的长度边界，不改变这一排序、退款或表示规则。

对应codec上限为M1的 $(3816+18R_N)N+89737$ B，以及M2的 $(2024+18R_N)N+57344\lceil N/32\rceil+89737$ B；M2完整上限另加原生8 B。最终实际owner必须满足相应上限，不能通过删K、改保护项或填空token绕过合法性。

实际码率同时受固定字段摊销和离散 $s(N)$ 影响，不是每个元素严格固定1.55 bit。例：M1 $N=256,s=99$ 时完整owner为1,551,497 B、1.690998 bit/元素；$N=1792,s=82$ 时为9,945,737 B、1.548570 bit/元素。M2 $N=1271,s=84$ 时为7,117,665 B、1.562514 bit/元素。例子来源与CPU报价、实际owner对账见逐N费用说明。

### M3：自身几何下的explicit cap

M3完整费用为

\[
B_3(N,s)=(10376+18s)N+156809+8.
\]

在正式测量前固定完整owner上限

\[
C_3(N)=\left\lfloor\frac{1.55\times73728N}{8}\right\rfloor,\qquad
s_3(N)=\min\!\left(576,\left\lfloor\frac{C_3(N)-(10376N+156809+8)}{18N}\right\rfloor\right),
\]

按本模型完整576项顺序取前缀 $P[:s_3(N)]$。基础表示无法放入cap则拒绝。M3不继承旧43保护表、旧head身份或M1/M2退款式；合法profile内使用真实 $N$，实际owner逐例核验≤1.55 bit/元素。$N=3710,s=214$ 的实际完整owner为52,942,697 B。

独立前缀完整费用、共享池边际价格、精确非视觉初始prefix、活动生成历史、workspace和全进程峰值分别统计。M1实际DirectShared runtime可在executor内共享固定 $G=1929$ B registry；M2/M3当前portable owner仍逐prefix保存固定数值字段，不能仅因数值相同就当作共享存储。上述价格公式不替代实测驻留、峰值或吞吐。

## 6. 原生teacher、离线学生代理与部署校准

校准模型权重始终冻结。三个角色必须区分：原生teacher提供目标；较高容量的压缩学生代理产生离线校准与排序；最终部署使用前述G4_16/native-row-V表示。G4_256 K2/V1是压缩学生代理，不是原生teacher。

| 项目 | M1 | M2 | M3 |
|---|---|---|---|
| 固定校准来源 | DocVQA validation32图、83个case，每源至多前三个numeric问题ID | 自身32来源／问题：Info16、Text8、Doc8 | 自身32来源／问题：Info16、Text8、Doc8 |
| 原生teacher | FP16，自生成≤8 greedy token，原生stop | FP16，自生成≤8 token | BF16，自生成≤8 token；实际32来源共123 token |
| 学生代理 | G4_256 K2＋逐通道双质心binary V，无已选残差 | 同类代理，自己的参数 | 同类代理，自己的BF16 query／text合同 |
| joint变量 | 三张28×4表，共336标量 | 三张28×4表，共336标量 | 三张36×8表，共864标量 |
| 固定拟合预算 | Adam400步、lr0.003；seed1212；step modulo83 | Adam400步、lr0.003；seed14；step modulo32 | Adam400步、lr0.003；seed14；step modulo32 |

三张FP32变量为 $k_g,v_g,u$，零初始化，导出 $f_K=e^{k_g},g=e^{v_g},u$。代理K保持中心化、WHT、norm gain与factor的Half顺序。代理V以三轮Lloyd得到Half电平最小值 $m$ 和间隔 $\ell$，令 $c=m+\ell/2$，按固定顺序折入

\[
\ell'=Q_{16}\!\left(\operatorname{float}(\ell)e^{v_g}\right),\qquad
m'=Q_{16}\!\left(c+(u-\tfrac12)\operatorname{float}(\ell')\right).
\]

binary重建保持乘法Half、加法Half的实际边界。校准G4_256书为2048 B的固定Gaussian资产，只用于离线代理，不是部署隐藏书。

学生在压缩前缀下重新形成问题suffix状态，沿固定teacher token历史做teacher forcing（TF）。目标为token均值KL及三表正则：

\[
\mathcal L=\operatorname{mean}_t\,KL(p_T(\cdot\mid t)\|p_S(\cdot\mid t))
+0.01\left[\operatorname{mean}(k_g^2)+\operatorname{mean}(v_g^2)+\operatorname{mean}(u^2)\right].
\]

实际packed代理提供前向值，dense straight-through estimator提供反向导数；objective乘128后反向，参数gradient再除128。每步一个case，更新后log gain夹到[−0.7,0.7]、offset夹到[−0.35,0.35]。原生teacher与KL拟合不读参考答案。

**部署V identity保留了离线joint校准依赖。** 最终K使用该joint流程得到的 $f_K$，V不活动使用学习的 $g/u$，但兼容表仍保存并收费。没有用112参数或288参数的K-only重训替代336／864 joint流程，也不据此宣称校准成本已经下降。

## 7. 模型专属静态排序与GT角色

排序在部署前固定，每个合法单元具有axis、layer、KV-head身份。它是离线资源顺序，不是当前问题的触发器。M1与M2/M3实际采用不同排序程序，不能合并写成一次统一算法调用。

### M1：梯度初排，再做有限GT交换

从M1校准来源取16图各首问，以原生自生成≤8 token作target，在原生prefix K/V上求共同answer-CE尺度的梯度。对单元 $j$、case $x$，计算native坐标梯度平方权重 $w_{xj}$ 和K2/channel-V基础到一次原生sign修复的归一化误差下降 $\Delta D_{xj}$。初排分数为 $S_j=\operatorname{mean}_x(w_{xj})\operatorname{mean}_x(\Delta D_{xj})$，不是先逐case相乘再均值；按分数降序，tie为K先V、层／头升序。

随后固定8来源14问作有限交换：Doc4源8问、Text4源6问，按预定来源／问题身份选取，不看测试分数。在G4_16/channel-V、43 active stages状态，从共同active与inactive项形成互不重叠的8对，固定4批、每批2对；每批至多接受一个严格正改善。目标是当前packed学生的GT-TF NLL下降，先问题均值、再source均值、再Doc/Text等权；GT长度含一个EOS且≤32。接受后更新完整rank及下一批学生状态。该离线交换使用参考答案，不属于label-free方法。

### M2/M3：自身压缩状态的单轴功能排序

完成本模型joint拟合后，在其固定32来源上使用已拟合K2/channel-V1 base0学生。学生重新执行问题suffix，并用第一参考答案前至多2个token进行TF，取suffix末query及每个TF步末query。这里的query来自压缩学生状态，不以原生teacher query替代。

对每个axis、层、KV-head，比较基础 $d=0$ 与一次native sign修复 $d=1$。K的参考为native K＋base V，V的参考为base K＋native V；候选只改对应轴。完整视觉与文本共同softmax，取该KV-head对应的query-head组输出 $o_d$，按模型原生Half／BF16落地，再经实际 $W_O$ 对应列的FP32投影：

\[
C_d^{a,l,h}=\left\|W_{O,h}(o_d^{a,l,h}-o_{\mathrm{ref},a}^{a,l,h})\right\|_2^2,\qquad
\mathrm{benefit}=C_0-C_1.
\]

先对该source的全部事件均值，再32来源均值，保持16/8/8来源混合，不改为三域等权。按benefit降序、K先V、层／头升序生成完整224或576项，负benefit不裁零。M3实际完成自己的teacher32、joint864 fit400、rank576 v5及数值导出；rank恢复32个原生prefix，真实重算32次学生suffix和56次reference TF，3168次声明的物理reader检查通过。

该功能目标是固定学生状态下的单轴代理，不保证多head损伤可加，也不是预算全局最优的证明。GT用于离线排序／交换，另用于评测评分；测试问题、参考答案和oracle支持集不进入部署编码。M1校准来源与后来的fixed500存在已披露曝光，M2保留其own32排除链，M3 own32与自身四域500隔离；不将这些局部隔离结论推广成预训练未见或全项目完全独立。

## 8. 已完成证据与使用边界

当前完整结果覆盖M1/M2四域各500、两模型GQA256图×4问及Doc202源×3问；M3自己的原生BF16四域各500、四方法共8000条新正式回答也已完成。M3中心化控制另有256条新控制回答与256条同题C复用，不替换完整500题的主分数。已完成结果、费用、原配对区间与协议限制分别见下列报告：

- [M1/M2完整四域与已有外部方法](R16_STYLE_PLUS_CFINAL_REPORT_v1.zh.md)
- [M3完整四域与实际8000回答](M3_FOUR_DOMAIN_CFINAL_REPORT_v1.zh.md)
- [两模型GQA1024五方法及社区评分](GQA1024_FIVE_METHOD_REPORT_v1.zh.md)
- [两模型Doc606五方法](DOC606_CFINAL_REPORT_v1.zh.md)
- [M3同费用中心化控制](THREE_MODEL_K_CENTERING_EVIDENCE_v1.zh.md)
- [三个模型的中心化控制证据](THREE_MODEL_K_CENTERING_EVIDENCE_v1.zh.md)
- [三profile字段与实际owner核账](TABLE4_CFINAL_FIELD_LEDGER_v1.zh.md)
- [三profile编码与命名phase显存探针](TABLE4_CODEC_PEAK_THREE_PROFILE_SUMMARY_v1.zh.md)
- 原生teacher、学生代理与部署角色

这些实验支持声明范围内的质量—完整存储比较，不构成“无损”“所有任务同质量”“普遍超过更高bit方法”或服务加速的结论。G4_16联合码字、逐行尺度、中心和残差的作用须依赖对应同费用／同格式控制，不把几何动机直接写成数学最优性。M3完整四域中C相对KIVI仍有质量差距；完整Math长回答敏感性与真实服务结果分别见[M1双视图](M1_MATH1000_EOS_DUAL_VIEW_REPORT_v2.zh.md)、[M2双视图](M2_MATH1000_EOS_DUAL_VIEW_REPORT_v2.zh.md)及[服务汇总](SERVICE3072_QUALITY_THROUGHPUT_SUMMARY_v1.zh.md)；1024主结果与8192补充分列，系统测量作用域以相应报告为准。

进一步复用所需的固定输入是G4_16精确Half书、本模型三张FP32表、完整静态顺序、profile及原生位置适配；编码器不读取校准样本或研究聊天。重新校准仍须遵循上述模型专属recipe，现有数值包的推理复现不等于已实现一个统一的从零训练接口。大型原始回答、teacher/KV/logits、参数张量、图像和权重留在项目服务器；本说明仅提供方法、协议和聚合结果，不宣称公开逐题原始重放。

历史精确规范：[R19方法](https://github.com/zhouz4884-coder/TrajKV/blob/a9758800c9309e84f8d97e1765e205a0235ceb73/external_baselines/baseline_matrix_v3/reports/round19_20261202_v1/METHOD.zh.md)、[R19校准与排序recipe](https://github.com/zhouz4884-coder/TrajKV/blob/a9758800c9309e84f8d97e1765e205a0235ceb73/external_baselines/baseline_matrix_v3/reports/round19_20261202_v1/CALIBRATION_RECIPE.zh.md)；M3特定数值细节：typed预算与算术合同、自身校准记录。这些历史文档保留当时进度身份，当前完成状态以以上完整结果报告为准。
