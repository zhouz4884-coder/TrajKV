# Round15：方法与评测协议v2（含C成本与M2-128扩样）

本文件说明实际研究问题、候选表示和计量口径；最终方法选择与结果另见阶段报告。它不提供逐题原始记录，也不代表未完成的实验已经取得结果。

## 模型与任务

研究设置为图像先编码、问题后到的单轮 VQA。压缩对象为完整视觉前缀 KV；主干权重和文本 KV 保持 FP16。M1 为 InternVL3-8B，M2 为 Qwen2.5-VL-7B-Instruct，均固定模型版本并执行真实模型前向和自由生成。

M1 沿用冻结的四域各500题：InfoVQA、DocVQA、TextVQA、ChartQA。视觉处理为 max_patches=8，seed0，greedy，最多生成64 token，统一追加单词或短语回答要求。探索使用固定子集；选型后补齐同一500题集合，不能把已观察的 benchmark 重新称为独立盲确认。M2扩样采用Info128、Text128，保留其原生mRoPE与处理协议；此前32题pilot单列为历史子范围，两模型不合并为一个主分数。

Info/Doc 使用冻结的 Qwen-VL vendor ANLS 合同（raw-length 分母、ge0.5）；当前可用锁未取得 RRC 官方服务器评分代码，不将 vendor 合同称为该服务器实现。Text 使用 MMF 十答案评分；Chart 使用 Pix2Struct 5% relaxed accuracy。所有候选与历史参照用同一当前评分器、原始参考答案及精确题目身份重新评分。历史 R7 旧评分结果不混入当前主表。

## 原 R 与完整存储预算

M1有28层、4个KV head、head维128。每图原始完整视觉 K/V 元素数为28672N，有效 bit 定义为8倍完整唯一 owner storage 字节除以该元素数。

R 使用冻结的 K1/V1 表示、f0、224岗位排序，保护原43个残差岗位。一个槽对应一个层×KV-head×K/V×残差级在全部N位置上的表示，每个视觉token付128个sign bit与一个FP16幅度，共18N字节。其槽数与完整字节为

\[
S(N)=\lfloor(1670N+65408)/(18N)\rfloor,\qquad B_R=(3816+18S)N+89737.
\]

预算纳入索引、均值、增益、码本、lookup、位置及格式等实际独占/共享 storage；共享 backing 只计一次。编码临时量必须释放，不能在压缩 owner 中暗存 native 视觉 KV。完整 owner 字节、CUDA 分配/保留峰值及模型/文本/workspace 是不同计量，不将视觉压缩比写成整机显存压缩比。

## V 表示三臂及数值控制

A 为旧 channel-Lloyd V 加共同 donor；B 为中心化、行级增益的 G4_16 向量编码，使用 I 坐标；C 为相同族的 WHT H 坐标。全部保持 R 的实际 K 字段、K 残差与校准值。B/C重用已有K1码本。

对新表示，先按原三轮Lloyd得到Half端点字段m/S，令c=float(m)+0.5float(S)，以冻结head增益g和中心偏移u在FP32构造一次 X=gVnative+(1−g)c+ugfloat(S)。A保留原实际折叠字段 Sf=Half(float(S)g)、mf=Half(c+(u−1/2)float(Sf))。该有限精度路径与重新编码X的路径用I/Lloyd控制比较，不能直接假定位级相同。

B/C保存μ=Half(mean_token X)，计算y=X−float(μ)、共同源范数r；在I/H帧内按r/√128归一化，用FP32距离和固定argmin tie-break选择四维码字，拼成D128模板t，保存Half行增益r/||t||。I/H共享源r和增益规则，数值增益可以不同。零r另行返回零局部表示。旧V校准不会再次作用于新gain或K字段。

忽略有限精度、对非零范数向量，范数匹配重建满足

\[
\|y-a tR^T\|^2=2r^2(1-\cos(yR,t)),\quad a=r/\|t\|.
\]

换帧改变固定分块码本在原空间的可选方向集合。C−B检验这一族内的坐标效应；B/C−A同时改变中心、增益、码本和物理解码，应作为表示整包比较。

新残差从当前实际物理解码结果到 native V 的误差重新编码，不以X作残差目标。局部base和每一级残差遵守预定Half点；逆R和加μ之后不再对每个token额外Half。A只删除donor槽，保留其余原实际V字段。I/Lloyd(X)按新数值路径重编码，作为数值影响控制。

新V元数据相对旧字段净增224N−28672字节。由原43以外的V岗位按冻结顺序退款

\[
m=\max(0,\lceil(224N-28672)/(18N)\rceil),\quad
B_A=B_R-18mN,\quad B_{B/C}=B_A+224N-28672.
\]

因此三臂服从同一R cap，但A更便宜，不能称三臂严格等字节。256至2304全部65个32对齐档均验证合法donor及完整容量；实际N不得通过添加视觉token来凑整。

reader对视觉numerator逆R并按视觉质量补均值，文本保持原帧，最终除共同softmax分母。分块在线更新时，Z使用FP32 p，V dot与视觉mass都使用同一Half(p)，并同步rescale已有累积量。无有效元素的块单独处理。对照reference明确这些有限精度规则，不能用理想实数等式冒充位级等价。

## 层精度交换

FullMixed在后14层使用K2，其余K1；ell11仅在后11层使用K2。二者保持所有原始视觉位置并重编码实际残差，在同一逐N R cap内付费。旧V条件下完整字节为

\[
B(\ell,r)=(3816+64\ell+18r)N+91829.
\]

按cap求最大合法r，并保护原43岗位；不是在固定残差数下免费增加基础精度。均值、f0、原始排序和V底座保持冻结，因而这是基础索引精度与残差覆盖的预算交换对照。

## M2 与机制诊断

M2 identity-f0、own-fitted32题pilot与128题扩样分开命名。自有32来源拟合336个head级参数，并在拟合后收集C01；实际拟合状态是K2/V1，K1/V1 low/Rmid/C继承同一f0。128池为每域旧32加冻结500顺序中前96个合法新来源，逐ID、来源簇和图像SHA排除与cal32的交集。M2原始非32对齐N按真实尾字报价，原生mRoPE共同字段8字节收费；这不是M2四域500验证。详细扩样合同见后文。

有限CE诊断使用32校准来源、18个评估臂（2个基线与16个干预）；统计完整参考答案token的来源等权CE和margin，不含EOS。K目标为Half(H(Knative−RmeanHalf))，query仍经Half(qH)，因此是条件参考目标而非完整native oracle。随机方向先匹配逐层、逐KV-head范数，再报告Half后实际位移。教师强制case、技术forward及自由任务回答分列。

## 选型、500题与区间

V探索先比较A/B/C与R及I控制，再将B/C扩至Info256、Text256。C优先规则为：两域均不低于R−1pp，且等域平均相对R增益为正；C不通过才考虑通过规则的B。这是预定研发规则，不是显著性检验。

ell11的Info128接近high后，另冻结Info256/Text128挑战。仅当两域均不低于R−1pp，且对选定V在同Info256、Text128上等域平均高至少0.5pp时，才允许ell取代V；不按题数混成384题总体均值。最终只晋级一个统一方法，主500结果不反过来用于改它的参数。

所有质量比较保持相同ID、视觉输入身份、位置、模板和压缩边界，报告来源簇配对bootstrap区间、升/降/同分及完整预算。若V晋级，Info/Text均为256选型+244补齐，共新增1488题；若ell晋级，Info为256+244，Text为128+372，共新增1616题。上述新增数均已包含Doc/Chart各500，选型与补齐角色分开说明。域间和模型间不合并出一个未经定义的主指标。

## 实际代价与交付

实现清理版先过真实GPU payload、owner、位置和固定历史logits等价检查；受控固定历史计时与自由生成质量计时分开。固定历史计时不包含HF processor/stopping loop，不能直接当成原生自由生成吞吐。

同图Q=1/2/4/8生命周期给FP16复用、压缩缓存相同复用权，并另列FP16重算。每问重置文本；native EOS历史用于条件回放计时，不是多轮对话或新增质量题。记录冷/热、encode、read、suffix/decode、wall及显存，KIVI行注明实际分组和窗口。C另开相同有限精度与输入下的受控窗口，5方法160事件；六方法EOS_Q为192测量组加6warm、720测量请求。精确复用此前64条/293 token的native EOS历史，新增EOS教师为0。C的work_total/ttft_work由真实同步片段相加，审计间隙排除；实际外层调用另记，不能混称。C有4段encode同步边界，其余方法1段；quality插桩与受控work均保留各自口径。

两张3090执行真实端到端实验，模型、数据和新缓存位于项目数据盘。公开交付限定为方法、协议、聚合结果、资源表和研究判断；大型原始记录留在服务器，阶段结束核实留存metadata，不宣称已公开逐题原始重放材料。


## M2-128同预算对照与逐N实账

M2为Qwen/Qwen2.5-VL-7B-Instruct，revision cc594898137f460bfe9f0759e9844b3ce807cfb5，原生像素范围200704–1003520；seed14、greedy、num_beams1、repetition_penalty1.05、最多64 token。旧47文件FP16/Low/High协议及旧192回答不改，新96来源每域拆成3个32来源epoch，各自取得实际Info32+Text32的native64身份绑定。聚合逐epoch核对原输入/GT与绑定，再精确拼成128，避免用32题SHA冒充128题身份。

五方法为FP16、FittedLow、FittedHigh、FittedRmid、TrueC。共1280个目标回答，其中旧192复用、新1088；参考、技术、计时和重复对照不加入任务回答。四个压缩方法共享已冻结f0/C01；FP16为相同输入/生成协议下的原生参照。C与Rmid使用相同K码字/均值/增益及对应head的K残差数值。V退款允许紧凑pool的lookup索引重排，但K实际解码必须逐值相同。

设V_N=57344 ceil(N/32)，完整owner包含共同mRoPE字段：

- FP16：57344N+8。
- FittedLow：(2024+18×43)N+V_N+89733+8。
- FittedHigh：(3816+18r)N+V_N+91657+8，r在0–224内取能装入floor(57344N×9/80)的最大整数；该High定义允许短N下槽数小于43。
- FittedRmid：(2024+18S(N))N+V_N+89737+8。
- TrueC：B_Rmid−18mN+ΔV，其中ΔV=224N−28672−1792(32ceil(N/32)−N)+δ，m=max(0,ceil(ΔV/(18N)))。δ为显式额外格式storage字节，当前实现δ=0。只退自己原43之外的V槽，不复制M1的43岗位或对齐N假设。

生产55文件与严格技术验收57文件分开固定。完整GPU准入保留独立Torch局部head检查（max_abs0.02、RMS0.003），整模型参考明确使用与packed相同的Half(qH)、逐级Half、Half(p)、tl.exp和在线累加顺序。整模型预定门限为max_abs0.125、RMS0.025、KL1e−4。参考实现修正及旧失败证据另存，不更改生产编码或事后放宽阈值。

## C局部读取补充

受控整模型固定32步与EOS_Q之外，另补一个实际N256来源、层0/27、suffix与decode1的局部测量。4种格式使用同一个FP16捕获的query、精确文本、位置及strides，16case各做strict/raw两条路径，1warm+3measure，另记首次调用。总计160局部attention调用、3次原生捕获forward，0任务回答、0新HF教师。

局部raw路径仍包含Python reader、state绑定、WHT/bias和CUDA stream interval，不是纯kernel时间；不能由单来源/两层推断全部500题或端到端吞吐。GPU suffix/decode相位拆分没有测量的字段留空，host拆分注明包含dispatch/sync。
