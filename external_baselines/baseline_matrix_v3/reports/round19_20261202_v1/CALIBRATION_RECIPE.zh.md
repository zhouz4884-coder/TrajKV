# C-reference：方法、校准与完整物理预算 recipe v1

2026-12-03。本文保留原C-reference的完整数值与校准规范；最终冻结方法为C_final_VID_C_mid_v1，继承关系见末节。M1/M2原C-reference已在相同已安装环境的新隔离GPU进程中精确复现，见同目录REPRODUCTION_CREF.zh.md；该结果不是重新拟合全部校准、重装环境或新模型质量验收。

本文将部署数值机制与产生资产的校准流程分开。更完整的旧兼容算式见METHOD_ROUND16_FINAL_v7.zh.md；包内CALIBRATION_RECIPES.md定义历史两套校准身份。这里补齐执行顺序、目标和逐N预算，不复述研发时间线。

## 1. 部署合同与公开接口

图像先到、当前问题未知。原生前缀截至最后一个视觉token；编码器仅接收该前缀的native KV、原visual positions、本模型数值资产和预算，不接收当前测试问题、答案或未来query。所有视觉位置保留，不以padding或ghost token凑预算。问题到来后重置私有文本状态，沿原生suffix、mask、position/RoPE与HF greedy EOS协议读取同一不可变视觉前缀；非视觉文本KV保持原FP16。

包已实现：

编码接口接收本模型的原生前缀KV、视觉位置、profile、纯数字资产和预算，返回各层owner及费用元数据；读取接口接收当前query、原位置和原FP16文本KV。此文档包不包含实现源码或运行配置。

`budget=None`调用相应兼容中档程序，不等于一般cap前缀贪心。主干模型、processor与原生位置适配由调用者显式绑定。encode返回后不持续保存native视觉KV或旧Lloyd payload；实际费用由返回owner和原生必要状态的storage union计算。

|原兼容profile|M1|M2|
|---|---|---|
|骨干|InternVL3-8B|Qwen2.5-VL-7B|
|L / H_query / H_KV / D|28 / 28 / 4 / 128|28 / 28 / 4 / 128|
|GQA group|7|7|
|native模型、文本/query合同|原FP16，seed0，8 patches|原FP16，seed14，200704–1003520 pixels|
|生成|原greedy，最多64 token|原greedy，最多64 token，repetition_penalty=1.05|
|K WHT / K NN chunk|原CUDA算术 / 65536|原Torch算术 / 4096|
|V NN|full-layer，65536|full-layer，65536|
|K mean logit缩放|除sqrt(128)|乘128**−0.5；保原操作顺序|
|预算合法N|256..2304，32对齐|256..1280，实际整数N，不补尾组|
|持续原生附加状态|按实际owner，无另加固定delta|实际一个int64 mRoPE delta，8 B，仅计一次|

autocast与TF32关闭。M1/M2的K zero-row规则与V的zero-row规则不同，不能以一个方便的统一分支替代原实现。下文用Q16表示实际Half转换，H表示固定归一化128维WHT；理想H的范数恒等式不意味着可以改变有限精度算术顺序。

## 2. K/V编码：必须保留的数值边界

### K：中心、方向与两次Half gain

逐layer/KV-head，在FP32按真实N求mean，只存Half：

`mu_K = Q16(mean_i K_i)`；`Z_i = H(float(K_i)−float(mu_K))`；`r_i=||Z_i||_2`。

G4_16书是16个4D Half向量，32个块各用4bit索引。令每块输入来自`Z_i/max(r_i/sqrt(128),1e−20)`；按FP32表达式`||p||²+||c||²−2pᵀc`选argmin，保持原同值规则与模型NN chunk。串接模板T_i后，

`a_Ki = Q16(float(Q16(r_i/max(||T_i||,1e−20))) * f_K)`，

`L_Ki^0 = Q16(T_i * float(a_Ki))`。

f_K不乘mu_K；不能合并两次Half或提前把factor放进赋码输入。K沿原NN对零行赋码，不套用V的index0覆盖。

选中此K单元时只存一个depth0符号stage：

`e_i = Z_i−float(L_Ki^0)`；`alpha_i=Q16(mean_c |e_ic|)`；

`L_Ki^1=Q16(float(L_Ki^0)+float(alpha_i)*sign_plus(e_i))`。

sign_plus在0取正，128个符号为四个int32。K residual目标为native中心化Z，不再次乘f_K。未选单元直接读L^0。

### V：原Lloyd统计只用于构造一次仿射target

逐layer/head/channel，对全部真实N原生V值做三轮二质心Lloyd：初始阈值(min+max)/2、严格`>`分类；每轮计算类均值，空类以另一类均值替代；前两轮更新中点阈值。保存中间Half端点`m=Q16(m0)`、`s=Q16(m1−m0)`，令FP32 `c=m+s/2`。

当前row-V的target为

`X_i = g*float(V_i)+(1−g)*c+u*g*s`，

`mu_V=Q16(mean_i X_i)`；`y_i=X_i−float(mu_V)`；`r_Vi=||y_i||_2`。

c/s是该输入视觉前缀重新计算的逐通道量，g/u是逐layer/head离线标量；不能简写为模型级固定a_V V+b_V。portable assets loader直接将`value_head_factors`读为g、`value_center_offsets`读为canonical u，M1/M2的u语义相同。profile中M1 divide/M2 multiply指K mean-logit缩放，不是V offset映射。对`H(y_i)/max(r_Vi/sqrt(128),1e−20)`作相同G4_16/full-layer NN赋码；V零范数行强制index0与零gain。保存

`a_Vi=Q16(r_Vi/max(||T_Vi||,1e−20))`，`L_Vi^0=Q16(T_Vi*float(a_Vi))`。

r_V来自变换前y的norm，不能因理想WHT正交便替换为另一有限精度reduction。X、Lloyd端点及旧binary payload是编码临时量，不是返回owner或第二次读端仿射。

V residual目标明确为native V：

`V_hat_i^d=float(mu_V)+H(float(L_Vi^d))`；

`R_i=H(float(V_i)−V_hat_i^d)`；`alpha_i=Q16(mean_c |R_ic|)`；

`L_Vi^(d+1)=Q16(float(L_Vi^d)+float(alpha_i)*sign_plus(R_i))`。

当前只用选中head的depth0一次更新。逆H、加mean后没有额外Half；local乘gain及每次residual相加有Half。改变base、g/u或mean后，选中V残差必须重新对最终base编码；不能仅切一个读端flag或复制旧sign/alpha。

### 真实packed读取

按原绝对positions与query position作共同causal mask。视觉logit为

`z_i = Q16(H(q))ᵀ L_Ki / sqrt(D) + qᵀmu_K / sqrt(D)`，

其中mean缩放保持profile的divide/multiply差别；文本支路用原native FP16 KV。视觉、文本参加同一个online softmax。令其FP32未归一化权重为p，矩阵乘权重w=Q16(p)，分母累计FP32 p；视觉分子与文本分子分别累计，再计算

`o = [H(sum_visual w_i L_Vi) + (sum_visual w_i)*float(mu_V) + sum_text w_j V_j] / denom`，最后输出Half。

实际kernel保持原online rescale、block与Half边界；不能把visual Half权重质量换成FP32 mass或token数，也不能把“先逆H再求和”的实数恒等式当逐位等价。读取时不持续materialize完整dense视觉KV。

## 3. 数值资产与完整费用

当前只部署一个K/V及所有层共享的16×4 Half书，共128 B。原书来自标准Gaussian先验：固定seed20261116，65536训练4D向量、16384验证向量、40次拟合迭代；不读模型图像/问题。精确推理直接使用导出的常量值，不重新随机拟合近似书。G4_256是旧f0训练状态的2048 B书，不作为当前C额外GPU部署书收费或隐式保存。

令`E=2LHDN`，s为实际选中的axis/layer/KV-head depth0单元数。完整唯一tensor storage为：

|字段|字节|
|---|---:|
|两轴1bit/elem G4索引|2LH(D/8)N|
|两轴逐行Half gain|4LHN|
|两轴图像专属Half通道mean|4LHD|
|s个符号＋Half alpha stage|(D/8+2)Ns|
|原int64视觉位置map|8N|
|int32[L,2,H,2] lookup容量|16LH|
|f_K/g/u三张FP32表|12LH|
|完整2LH项uint16 priority|4LH|
|共享书、policy、format|128＋5＋4|

因此

`B_codec=[2LH(D/8+2)+8]N + (D/8+2)Ns + 4LHD+32LH+137`，

`B_complete=B_codec+B_native_actual`；`b_actual=8B_complete/E`。

当前M1恢复为`(4040+18s)N+61065`，M2另计实际原生8 B delta。图像mean与lookup不是跨图全局常量；只有真实兼容模型/assets/device且同backing storage的registry才可跨owner去重。单owner全额收费。图中mean bit是观测均值，不是每图硬cap；本费用也不是进程allocated/reserved峰值。

### C-reference中档的逐N合法stage程序

完整rank P必须是2LH个stage0单元的唯一全排列，不能借空槽、重复stage、改逻辑N或新增ghost token。

M1：

1. `r=floor((1670N+65408)/(18N))`，取原P[:r]。
2. 旧donor codec cap为`B_R=(3816+18r)N+89737`。
3. `t=max(0,ceil((224N−28672)/(18N)))`，只从P[43:r]里的V项按原顺序尾部退t槽，保留全部K与原前43项。
4. 用实际selected重算B_codec，必须<=cap；若合法V donor不足直接拒绝，不静默改保护项。

M2使用自身P与真实N。设`g_N=ceil(N/32)`、`tail=32g_N−N`，沿同r：

`B_R=(2024+18r)N+57344g_N+89737`，

`t=max(0,ceil((224N−28672−1792*tail)/(18N)))`。

同样仅退自身保护43之后的V；codec cap再加实际native8 B得到完整cap。M1保护43的K/V数为23/20，M2为16/27，不可交叉硬套。65536/4096赋码chunk、原N尾组成本及两个不同rank ID编码不因统一API消失。

包另有显式整数cap的prefix选择：扣native实际费用后，以floor((cap−base)/stage_price)取完整rank合法前缀，且不超过2LH。它用于显式cap/形状合同，不等于上面两个兼容中档选择程序，更未验证为新模型最优分配。旧low43/high额外点完整定义直接沿METHOD_ROUND16_FINAL_v7 §5，不自动作为最终profile。

## 4. f0：两模型共有目标、各自来源与实际训练状态

三表log k_gain、log v_gain、v_offset均FP32、零初始化，导出`f_K=exp(k_g)`、`g=exp(v_g)`、`u=v_o`，当前各[28,4]共336参数。模型权重冻结，原生teacher最多8 greedy token（含实际stop、遇stop提前终止）。学生在压缩前缀下重算问题suffix，并沿固定teacher历史TF；不是固定teacher query的局部回归。

`loss=mean_token KL(p_teacher || p_student) + .01[mean(k_g²)+mean(v_g²)+mean(v_o²)]`。

Adam lr0.003，固定400次更新、一步一个case按原序循环。反向将objective乘128后再逐参数gradient除128；packed前向与dense STE导数分工，并检查STE不改变实际packed前向。每步后log gains夹至[−.7,.7]，offset夹至[−.35,.35]。离散NN/索引不作精确可导优化。

|项|M1|M2|
|---|---|---|
|原f0来源|DocVQA官方validation32图，83个单问case，同图可多问|自身32来源/问：Info16、Text8、Doc8|
|来源/问题规则|当时排除legacy1000的UCSF父文档；固定source/page哈希选32来源各一页，按numeric qid取至多前3问成为83case|固定R14 own32清单，按本模型实际source manifest与声明排除链；不能用M1参数代替|
|seed与schedule|1212；step%83，case循环并非每图等权|原native seed14；step%32|
|拟合codec状态|Gaussian G4_256 K2＋channel-Lloyd binary V，无选中残差|自身fitted K2/V1 base0，无已拟合rank残差|
|GT|KL不读GT|KL不读GT|
|当前C部署继承|原三表不变，迁移至G4_16/row-V|自身原三表不变，迁移至G4_16/row-V|

训练旧V时，原Half metadata的fold是`s'=Q16(s*exp(v_g))`、`m'=Q16(c+(u−.5)*float(s'))`，保留该Half顺序；当前row-V则按第2节FP32 X构造。不能把相同参数表称为已在当前C row-V直接重拟合。

M1来源隔离只相对于当时排除集，后来fixed500有已披露曝光；本方法不能声称全项目/预训练未见。部署可用纯数值资产精确复现；重新执行校准须单独冻结合法输入清单，不带测试GT拟合或用旧文件名假造独立性。

## 5. Ranking：M1与M2的完整程序不是同一估计器

### M1：teacher梯度初排，再作有限GT条件交换

**初排与proposal。** 取原f0来源子集16图/16首问，Full自生成至多8 token作为固定目标，不读GT。原native prefix KV作为autograd leaves，沿固定答案做一次pooled answer-CE backward；以128缩放并还原gradient。对axis/layer/head，令G为native坐标梯度、e0/e1为原K2/channel-V base与一次native sign修复的离线字典重建误差（不等于当前生产reader的完整输出损伤）：

`w_case=(1/N)sum_(i,c) G_ic²`，`DeltaD_case=(||e0||²−||e1||²)/(ND)`，

`S = mean_case(w_case) * mean_case(DeltaD_case)`。

使用“均值之积”，不换成逐case乘积均值；K/V梯度保持共同CE尺度、不分别归一化。按S降序，再按axis K先V、layer/head升序定初始完整224项rank。已核该初排与实际K1 fixed43 incumbent的完整selected_units顺序一致；当前部署rank还经过下面的GT交换，不能只写这个proxy就说重现最终P。

**有限交换。** 用原8来源14问（Doc4源8问、Text4源6问），以每域source ID的固定SHA顺序取前4，每源按问题身份顺序最多2问。Text十票按原EvalAI normalization取plurality；normalized文字平票按字典序，取首个匹配原raw答案放到第一个参考；保留全部原十票，不改官方评测。Doc取固定第一参考。GT tokenize后加入一个EOS，长度必须<=32，超限报错而不是按模型表现重选答案。

在原G4_16/channel-V、43 active stages状态下，从所有case共同active单元按S升序取8个removal、共同inactive按S降序取8个addition，配成端点互不重叠的8对。固定分为4个连续batch，每批2对；不在后续重新计算proposal gradient。

逐批在**当前**packed student下评估合法joint swap的GT-TF NLL改善，question均值→source均值→Doc/Text等权宏均值。每批最多接受1个严格正改善、按改善降序和pair ID固定tie顺序的swap，并交换完整rank中的两个位置，随后重算student供下一批。最终P保存全部224项，不只保存43项。并采集的Full self≤4-token目标是诊断，不用它替换GT选择目标。这是离线有限策略选择，不是部署时query调度或当前C全预算的全局最优证书。

### M2：自身压缩状态下的单轴W_O功能损伤排序

先完成第4节本模型f0，再用同32输入字节及其第一参考答案，构建自身fitted K2/V1 base0学生。实际body绑定`identity_f0=False/own_f0=True`；不能依据旧identity版本或文件头概述替代该绑定。

每来源执行问题suffix一次，再TF输入第一参考前至多2个token。对suffix最后query与每个TF步最后query，在各层同时取与该KV-head对应的7个query heads，保留完整可见视觉＋原生text softmax。对每个axis/head比较d=0基础与d=1一次native sign修复：

- K误差参考用native K＋base V；候选仅改变K，V保持base。
- V误差参考用base K＋native V；候选仅改变V，K保持base。
- 每个局部head-group输出按原Half落地，差值经实际W_O对应列FP32投影，成本`C_d=||W_(O,h)(o_d−o_ref_axis)||²`；softmax为FP32。

先在该source的1+TF_token_count个事件均值，再32source均值（按16/8/8来源混合，不改成三域等权）。每单元benefit=C0−C1，按benefit降序、K先V、layer/head升序生成完整224项depth0顺序，负benefit不擅自裁零。原生成模型权重不更新；此rank读GT，不能称label-free。

该过程是单轴、固定状态局部功能代理，不以joint FP16 K/V输出作共同reference，也不证明多个head损伤可加或预算全局最优。原K2/V1拟合状态与当前row-V C部署状态的差别需保留。

## 6. 自包含数值依赖、迁移规范与当前边界

普通推理包只需G4_16数值书、三张f0表、完整rank、policy/format及profile；图像相关字段由encode产生。包内M1/M2数值JSON只导出精确Half/FP32值，不含case ID、问题/答案、steps_log、旧机器路径或旧通过报告。原历史config/失败/源码guard留在reference harness，不是普通encode/attend的读入或import前提。

包的历史trainer尚未实现为一个通用可调用`calibrate`函数；上面的recipe来源于实际训练/选择源码，不把说明或预装资产写成“包已从零重训通过”。已有inference数值复现是真实GPU结果，不因此扩大到重新安装环境或重新校准的复现范围。

新profile至少显式给L/H_KV/H_query/D、GQA group、dtype、原生位置适配与必要状态、NN/WHT算术、预算程序和校准recipe。校准三表形状须[L,H_KV]，rank是2LH_KV唯一全排列；W_O按实际矩形及query-head分组取列，不硬编码方阵或group7。先冻结来源和recipe，再做本模型f0与rank，不能直接套旧43保护表或旧head ID。M2式功能rank可按这些shape推广为明确候选流程，其新模型有效性仍要实测。

现包D128为唯一已实现WHT/reader维度。36层/8KV/32query的shape_profile使用合成资产，只验证布局/价格接口，三表可为864标量、两轴单元576；它不是R19第三模型校准、BF16 native接口或任务质量。M3 BF16/mRoPE/多图等真实适配属于后续任务，不在此称已通过。

## 7. 最终方法继承关系

Root最终选择C_final_VID_C_mid_v1：仅中档，活动V目标改为native identity，原K、fK、ranking、stage覆盖、完整格式及896B兼容槽计费不变。本文原C-reference公式用于追溯校准与历史参照，不能把原V仿射部署算式当最终VID活动定义。最终算法以METHOD.zh.md及METHOD_IDENTITY.json为准；VID自己的真实GPU自包含复现见REPRODUCTION_VID.zh.md。

K仍继承joint336代理校准；没有执行仅112参数重训或免校准训练。候选独立确认与最终语义桥接的实际结果见主报告和对应表，不把单项均值相加，不将固定格式identity直接省成896B。历史low/high、fixed500及系统结果保留C-reference身份。

## 源码与资产定位（仓库内相对名，无私人样本）

- 完整兼容方法：`METHOD_ROUND16_FINAL_v7.zh.md`；推理实现：`trajkv_portable_v1/{math,codec,attention,profiles,budget,assets}.py`，包内`CALIBRATION_RECIPES.md`。
- M1 f0：`calibrate_direction_metadata.py`；梯度初排：`calibrate_gradient_rank_round5.py`；GT交换：`round7_exchange_key.py`、`round7_exchange_policy.py`；Text校准target：`round7_calibration_targets.py`。
- M2 f0：`round15_m2_fit_f0_v3.py`；实际own-fitted ranking：`round15_m2_fitted_calibration_v3.py`。身份以其运行绑定和冻结manifest为准，不用其它identity版本代替。
- 数值-only asset文件SHA：M1 `cfa4e8e84920bf38816ac24fb6181f68b8b7a80106e8adbb180b636df1731592`；M2 `a5afc0b241ec087d0c5135ecff5f886054afd75c9eeabd16507fcdd14104e83f`。完整26member包manifest为`ab4690480856fe731c671d81cf88c25a65a5cbe6f0ef7ad06fd57ab720ca4df0`。

源码/数值包与逐题原始记录未因本文存在而自动公开；发布范围沿已授权轻量交付记录。本文不新增实验或统计。
