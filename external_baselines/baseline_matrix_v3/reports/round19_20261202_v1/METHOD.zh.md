# C_final_VID_C_mid_v1：最终方法定义

最终方法已冻结为 **C_final_VID_C_mid_v1**，实际评测臂名为C_V_Identity。冻结记录SHA256为 `d29b1d5e058e51431c0f906a28a42630fb89cdef9b450f48c66f1fc3067e86ee`。本文定义M1/M2的中档活动算法、离线资产产生程序与完整视觉owner费用。既有C-reference的低/高档、四域500题及系统结果保留其原身份。

## 1. 输入、资产与模型合同

图像先编码、测试问题后到。编码器仅使用截至最后一个视觉token的原生KV、原绝对视觉位置、固定数值资产及预算。保留全部真实视觉位置，文本KV保持原FP16；问题到来后使用独立文本状态，沿原生suffix、causal mask和位置/RoPE读取同一不可变视觉前缀。

每模型资产为一个共享Gaussian码本、三张FP32校准表、完整静态rank及格式策略。图像相关均值、行尺度、码字和残差由编码产生；当前问题、答案或未来query不参与编码与分配。

| 合同 | M1 | M2 |
|---|---|---|
| 模型 | InternVL3-8B | Qwen2.5-VL-7B |
| 层数L / query heads / KV heads h / 维度D | 28 / 28 / 4 / 128 | 28 / 28 / 4 / 128 |
| 运行与图像处理 | FP16，seed0，8 patches | FP16，seed14，200704–1003520 pixels |
| 问题后缀 | 以单词或短语回答的固定原生后缀 | 同左 |
| 评测生成 | greedy，最多64 tokens | greedy，最多64 tokens，repetition penalty1.05 |
| K变换与NN chunk | 原CUDA WHT / 65536 | 原Torch WHT / 4096 |
| V赋码 | 全层一次NN，chunk65536 | 同左 |
| 合法真实视觉N | 256–2304，32对齐 | 256–1280，不填ghost token |
| 附加原生状态 | 按真实storage计 | 一个独立int64 mRoPE delta，8B |

每个KV head对应7个query heads。autocast与TF32关闭。下文H为固定归一化128维WHT，Q16为实际Half舍入。理想正交恒等式不能用于改写有限精度的reduction或运算顺序。

## 2. 基码、中心与逐行尺度

码本B为16个4维Half向量，共128B，由所有层、head和K/V共享。每128维行划为32个4维块，各保存4bit索引，共16B。相邻两个索引依次占一个byte的低/高nibble。

码本由标准Gaussian先验产生：seed20261116，65536个训练向量、16384个验证向量、40次拟合迭代，不使用模型图像或问题。实际推理使用冻结导出的精确Half数值。4维Gaussian是实现选择，不是已证明不可替代的先验。

### K：中心化赋码与fK作用域

逐层、KV-head，在FP32按全部真实N位置计算并存Half中心：

$$\mu_K=Q16\!\left(N^{-1}\sum_i K_i\right),\quad
z_i=H(\mathrm{float}(K_i)-\mathrm{float}(\mu_K)),\quad r_i=\|z_i\|_2.$$

将 $z_i/\max(r_i/\sqrt D,10^{-20})$ 分块，对每块按FP32距离 $\|p\|^2+\|b\|^2-2p^Tb$ 取argmin，并保持固定码字顺序的tie规则。拼成128维模板 $T_{K,i}$ 后保存

$$a_{K,i}=Q16\!\left(\mathrm{float}\!\left[Q16\!\left(\frac{r_i}{\max(\|T_{K,i}\|_2,10^{-20})}\right)\right] f_K\right),$$
$$L^0_{K,i}=Q16(T_{K,i}\,\mathrm{float}(a_{K,i})).$$

fK是每层/head的正离线标量，不乘中心，也不提前放入赋码输入。两次Half不能合并。K零行仍按原最近码字规则赋码，不使用V的index0覆盖。

### V：native目标，保留逐行尺度

一般仿射目标可写成 $X_i=gV_i+(1-g)c+ug\ell$：g/u为head标量，c/ℓ为该图像逐通道、跨位置共享的Lloyd统计。**最终活动V目标取native V**，不使用该学习仿射：

$$X_i=\mathrm{float}(V_i)+\mathrm{positive\_zero},\quad
\mu_V=Q16\!\left(N^{-1}\sum_iX_i\right),\quad y_i=X_i-\mathrm{float}(\mu_V),\quad r_{V,i}=\|y_i\|_2.$$

对 $H(y_i)/\max(r_{V,i}/\sqrt D,10^{-20})$ 作同一G4_16赋码，得到模板 $T_{V,i}$，保存

$$a_{V,i}=Q16\!\left(\frac{r_{V,i}}{\max(\|T_{V,i}\|_2,10^{-20})}\right),\qquad
L^0_{V,i}=Q16(T_{V,i}\,\mathrm{float}(a_{V,i})).$$

V零范数行的所有index强制为0、gain为0。rV来自旋转前y，保持原reduction。删除V仿射没有删除逐行V尺度。

正常分支不计算Lloyd端点。正零加法保留原identity表达式的零符号行为；若任一通道跨N的FP32跨度超过Half最大有限值65504，则使用三轮Lloyd的精确identity兼容表达式并要求其X有限，否则拒绝，不clamp输入。Lloyd初始阈值为min/max中点，以严格大于分组；每轮计算双类均值，空类以另一类替代，前两轮更新中点，最后存Half最小电平m与Half间隔ℓ，c=m+ℓ/2。该分支保证原合法数值行为，不是搜索阈值。

## 3. Native-target符号残差

分配单元是axis×layer×KV-head的depth0，选中一次即精化该head全部N位置。每行存128个sign bit和一个Half幅度。零误差符号取正。

K的误差及修复为

$$e_{K,i}=z_i-\mathrm{float}(L^0_{K,i}),\quad
\alpha_{K,i}=Q16(D^{-1}\sum_c|e_{K,ic}|),$$
$$L^1_{K,i}=Q16\!\left(\mathrm{float}(L^0_{K,i})+\mathrm{float}(\alpha_{K,i})\operatorname{sign}_+(e_{K,i})\right).$$

其target是native中心化K，不再次乘fK。V先按实际base解码，再对native V求误差：

$$\widehat V_i^0=\mathrm{float}(\mu_V)+H(\mathrm{float}(L^0_{V,i})),\quad
e_{V,i}=H(\mathrm{float}(V_i)-\widehat V_i^0),$$
$$\alpha_{V,i}=Q16(D^{-1}\sum_c|e_{V,ic}|),\quad
L^1_{V,i}=Q16\!\left(\mathrm{float}(L^0_{V,i})+\mathrm{float}(\alpha_{V,i})\operatorname{sign}_+(e_{V,i})\right).$$

逆H和加mean后不额外Half；局部模板乘gain、残差相加处有Half。V中心、基码或target改变时，残差必须对最终物理base重新编码。当前只使用一个depth0 stage，不复制其它target的旧sign/alpha。

128个sign按通道顺序打包为四个int32。每stage占 $16N+2N=18N$ B；未选单元不加残差。

## 4. 实际packed读取

query已经通过原生模型的norm/RoPE。对视觉行，令LK为实际选定的局部Half行，视觉logit为

$$z_i=Q16(H(q))^TL_{K,i}/\sqrt D+q^T\mu_K/\sqrt D.$$

M1的mean项实际除sqrtD，M2实际乘D的逆平方根，保持原顺序。这是K mean-logit缩放差异，不是V offset映射。文本分支使用原生q与FP16文本KV；视觉和文本参加同一个causal online softmax。

kernel按原顺序先处理视觉块、再处理文本块，KV块32行、query tile16行。每块更新FP32运行最大值m，令新旧最大值的rescale为ρ；当前FP32未归一化权重为p，矩阵乘权重为 $w=Q16(p)$。分母累计ρ乘旧值加当前Σp；视觉分子AV、文本分子AT及视觉Half-weight质量MV分别作同一rescale，再加当前 $\sum wL_V$、$\sum wV_{text}$ 与视觉Σw。最终

$$o=Q16\!\left(\frac{H(A_V)+M_V\,\mathrm{float}(\mu_V)+A_T}{\mathrm{denom}}\right).$$

MV来自Half权重，不换为FP32权重和或token数。H在视觉聚合后执行，保持原online rescale、block与Half边界；不以实数下“先逆H再求和”等式替代。读取不持续materialize完整dense视觉KV。编码临时native KV与Lloyd workspace不作为返回owner保存。

## 5. 静态rank、中档cap与完整费用

每模型P为224个合法depth0单元的固定全排列，axis、layer、head均有明确身份。测试query不改变P。令

$$r=\left\lfloor\frac{1670N+65408}{18N}\right\rfloor,\qquad S_0=P[:r].$$

定义中档codec cap及应退V槽数t：

| 模型 | codec cap | t |
|---|---|---|
| M1 | $(3816+18r)N+89737$ | $\max(0,\lceil(224N-28672)/(18N)\rceil)$ |
| M2，$G_N=\lceil N/32\rceil$ | $(2024+18r)N+57344G_N+89737$ | $\max(0,\lceil[224N-28672-1792(32G_N-N)]/(18N)\rceil)$ |

从S0中只移除保护前43项之后、按原顺序尾部的t个V单元，保留全部K与各自前43项。合法V donor不足即拒绝。M1保护43为K23/V20；M2为K16/V27，使用自身排序。最终选中数记为s，实际codec费用必须不超过上述cap；M2完整cap另加实际native delta8B。

完整唯一tensor storage包含：

| 字段 | 字节 |
|---|---:|
| K/V索引 | $2Lh(D/8)N$ |
| K/V逐行Half gain | $4LhN$ |
| 两轴图像专属Half mean | $4LhD$ |
| s个sign＋Half幅度stage | $(D/8+2)Ns$ |
| int64视觉位置map | $8N$ |
| int32 lookup（保留两depth容量） | $16Lh$ |
| fK/g/u三张FP32表 | $12Lh$ |
| 完整uint16 priority | $4Lh$ |
| 共享码本、policy、格式头 | $128+5+4$ |

故

$$B_{codec}=[2Lh(D/8+2)+8]N+(D/8+2)Ns+4LhD+32Lh+137.$$

当前两模型为 $(4040+18s)N+61065$ B；M2另计实际单个int64 delta8B。有效bpd为 $8B_{complete}/(2LhDN)$，随真实N与离散s变化，不是每图同一固定bit数。

未使用的V gain/offset兼容表896B仍在owner中，最终方法相对同合同Cref省字节为0。按实际backing storage去重；图像mean、位置与残差不可当跨图全局常量。驻留owner费不等于编码峰值或全进程显存。当前中档以外的low/high不是本方法自动覆盖的已测工作点。

## 6. 离线校准：joint336依赖完整保留

模型权重冻结。三张FP32变量为log K gain、log V gain与V offset，每张28×4，零初始化，共336参数；导出 $f_K=e^{k_g},g=e^{v_g},u=v_o$。最终V不使用g/u活动变换，但K仍使用该joint336流程产生的fK，未定义112-only重训替代。

校准proxy采用G4_256 K2与逐通道双质心binary V，无已选残差。K保留中心化WHT、norm gain与factor Half顺序；V的三轮Lloyd电平先存Half间隔ℓ与最小值m，c=m+ℓ/2，折入顺序为 $\ell'=Q16(\ell e^{v_g})$、$m'=Q16[c+(u-.5)\mathrm{float}(\ell')]$，binary重建按乘法Half再加法Half。G4_256书2048B只用于校准proxy，不作为部署隐藏书收费。

原生teacher自生成至多8个greedy tokens，含实际stop；学生在压缩前缀下重算问题suffix，沿固定teacher历史做TF。目标为token均值 $KL(p_T\|p_S)$ 加 $.01[\mathrm{mean}(k_g^2)+\mathrm{mean}(v_g^2)+\mathrm{mean}(v_o^2)]$。factor目标不读GT。实际packed前向配dense STE反向；objective乘128后gradient除128，保持该分工。Adam lr0.003固定400步，每步一个case；更新后log gains夹至[−.7,.7]，offset夹至[−.35,.35]。

| 校准项 | M1 | M2 |
|---|---|---|
| 来源与case | DocVQA validation32图、83问case，每源至多前三个numeric qid | 本模型固定32来源/问：Info16、Text8、Doc8 |
| 来源固定规则 | 排除声明的legacy1000 UCSF父文档，按固定source/page哈希选每源一页 | 固定own32清单与声明排除链，不使用M1参数 |
| seed与调度 | 1212，step modulo83 | 原生seed14，step modulo32 |
| 教师目标 | 原生自生成，不用GT | 同左 |

这些来源与数值资产按模型分别固定。正式独立确认另有来源隔离；不将部署资产存在等同重新从零执行过校准。

## 7. 两套ranking程序及GT角色

### M1：梯度初排与有限GT交换

从M1校准来源取16图各首问，Full自生成最多8token作为固定target，不读GT。native prefix KV作为autograd leaves，以共同answer-CE尺度反向，保留128缩放/还原；不分别归一化K/V梯度。对每个单元，G为native坐标梯度，e0/e1为K2/channel-V基础与一次native sign修复的离线字典重建误差，计算

$$w_j=N^{-1}\sum_{i,c}G_{j,ic}^2,\quad
\Delta D_j=(\|e_{0,j}\|^2-\|e_{1,j}\|^2)/(ND),\quad
S=\mathrm{mean}_j(w_j)\,\mathrm{mean}_j(\Delta D_j).$$

按S降序，tie按K先V、layer/head升序产生完整224项初排；不改为逐case乘积均值。

有限交换使用固定8来源14问：Doc4源8问、Text4源6问。每域source ID固定SHA顺序前4，每源按问题身份至多2问。Doc取第一参考；Text按原EvalAI归一化取十票plurality，平票按规范文字字典序，再取匹配的首个raw答案。GT加入一个EOS且长度≤32。

在G4_16/channel-V、43 active stages状态，按S从共同active项取8个低分removal、共同inactive项取8个高分addition，组成互不重叠8对，固定4批、每批2对。每批在当前packed student下测合法joint swap的GT-TF NLL改善：先question均值、再source均值、再Doc/Text等权。每批最多接受一个严格正改善，tie按pair ID；交换完整rank中的位置，并更新student供下一批。完整224项P全部保存。并行采集的Full自生成≤4token诊断不替代GT目标。

### M2：自身压缩状态的单轴W_O功能排序

先完成本模型joint336拟合，再在同32来源上使用其第一参考答案，构造own-fitted K2/V1 base0学生，不用identity f0。对suffix末query及第一参考前至多2个TF token的末query，取与每KV head对应的7个query heads，保留完整视觉＋文本softmax。

逐axis/head比较基础d0与一次native sign修复d1。K的reference为native K＋base V，候选仅改K；V的reference为base K＋native V，候选仅改V。局部head-group输出按原Half落地，误差经实际W_O对应列的FP32投影，成本 $C_d=\|W_{O,h}(o_d-o_{ref,axis})\|_2^2$。先在每source的全部事件均值，再32source均值，保持16/8/8混合，不改为三域等权。benefit=C0−C1；按benefit降序、K先V及layer/head升序生成完整224项P，负benefit不裁零。

因此M1的GT进入有限交换，M2的GT进入排序query/history；两者都不是测试query调度或统一label-free排名。局部benefit不作为可加的全预算最优证书。

## 8. 最终实现与证据身份

活动编码、费用和上述两套校准/ranking共同定义本方法。精确数值依赖是共享Half书、本模型三表FP32、完整P与profile；不依赖旧研究聊天、失败结果或报告。完整校准身份与源码对应保留在[校准流程附件](CALIBRATION_RECIPE.zh.md)。本稿不包含代码或配置片段。

两个模型的选定VID已在同一已安装环境的新隔离GPU包进程中，对原实现字段/别名/费用、首步全词表、full32及自由EOS精确匹配。NI与Doc守卫、最终活动组件的配对消融见[设计原则](DESIGN_PRINCIPLES.zh.md)及本轮证据文档。方法未宣称统一提分、受控加速、省字节或112参数重训收益。
