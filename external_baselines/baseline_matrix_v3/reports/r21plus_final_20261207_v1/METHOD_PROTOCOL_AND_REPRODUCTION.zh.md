# Round21：方法身份、评测协议与复现范围

本文说明冻结方法和本轮新增配置如何编码、评测、核价与复核，不汇总动态完成数。质量、效应和资源数值分别以对应的完整精度结果表为准；局部张量诊断、自由生成质量和系统服务测量承担不同的证明责任。实验范围与恢复说明见[配套台账](EXPERIMENT_SCOPE_AND_RECOVERY.zh.md)。

## 1. 冻结方法与三个原生profile

CoreKV的标准配置是 `C_final_VID_C_mid_v1`，旧执行臂名为 `C_V_Identity`，方法冻结SHA256为 `d29b1d5e058e51431c0f906a28a42630fb89cdef9b450f48c66f1fc3067e86ee`。本轮不修改标准mid，也不把历史C-reference、affine C或旧low/high结果改名为当前方法。low/high、结构控制、再投资和CoreKV-AltCal均另有明确身份。

| 项目 | M1 | M2 | M3 |
|---|---|---|---|
| 模型 | InternVL3-8B | Qwen2.5-VL-7B | Qwen3-VL-4B-Instruct |
| 原生模型与文本KV | FP16 | FP16 | BF16 |
| 层数／KV-head／query-head／head维度 | 28／4／28／128 | 28／4／28／128 | 36／8／32／128 |
| 每KV-head对应query heads | 7 | 7 | 4 |
| 图像处理合同 | 原生8-patch | 200704–1003520 pixels | 65536–16777216 pixels，patch16/merge2 |
| 联合校准标量／完整残差顺序 | 336／224 | 336／224 | 864／576 |
| 必要额外原生状态 | 无独立delta | int64 mRoPE delta，8 B | int64 mRoPE delta，8 B |

三个profile保留原processor、完整问题后缀、位置、因果mask、原生文本KV与停止语义。M3还保留原生三轴位置、mRoPE和DeepStack；其K/V从原生BF16直接进入声明的FP32编码计算，不能先把整份原生张量降为Half。相同方法概念不意味着三模型可以共享校准参数、排序或运行精度。

编码发生在当前问题尚不可见的图像前缀上。编码输入为原生视觉KV、完整视觉位置、固定profile和离线数值资产；测试问题、答案及未来query不参与部署赋码、残差覆盖或码率选择。多问协议复用不可变视觉前缀，每问重置私有文本历史。

部署使用共享G4_16 Half码本，16个四维码字共128 B。每轴128维行的32个四维块各存4bit索引，并保存行幅度与共享中心。K在减去中心后进行归一化WHT和赋码；离线正因子fK只作用于中心化分量，保留normHalf→factorHalf的两次舍入。最终活动V目标为native identity；V逐行gain、中心和残差仍保留。

每个残差单元是axis×layer×KV-head的depth0，覆盖全部真实视觉行，每行128个sign bit加一个Half幅度，即18N B。改变中心、gain或覆盖集合后，对最终base重新编码受影响残差。读取将视觉中心项与局部重建、精确文本共同纳入原online softmax，保持各profile的Half/BF16边界和归约次序。不得用实数恒等式推导机器输出逐位不变。

## 2. 校准、排序和资产

原生teacher与压缩学生代理分开：teacher提供自生成目标；G4_256 K2/channel-V1是离线学生代理，不是部署隐藏码本。模型权重冻结，完整联合变量为K gain、V gain和V offset三张表，执行400更新；部署V identity仍继承该联合流程得到的fK，没有改成仅112／288个K参数重训。

| profile | 因子拟合与排序合同 |
|---|---|
| M1 | Doc32父源、83个case；原生teacher至多8 token。完整336参数拟合后，以16来源梯度初排，再进行原有限GT条件交换：Doc4源8问、Text4源6问，形成224项顺序。 |
| M2 | own32来源：Info16/Text8/Doc8；原生teacher至多8 token，完整336参数拟合。自身已拟合学生重新执行suffix，第一参考答案至多前2个token作TF，按单轴C0−C1的实际WO投影误差生成224项顺序。 |
| M3 | own native-BF16 32来源：16/8/8；完整864参数、400更新，独立576项顺序。排序保留BF16 head-output和实际2560×4096 WO、GQA4映射，参考TF至多2 token。 |

因子KL拟合不读GT；M1有限交换和M2/M3排序按离线合同读GT。负排序收益不裁零，原tie、来源内归并和source均值规则保留。M2排序的“至多2 tokenizer tokens”以冻结数值程序为准；早期复现整理文字中的“24”是说明笔误，本次更正未改变程序或实验。

标准部署资产的SHA256如下。资产包含明确profile、Half书、FP32三表、完整顺序和父来源承诺；未活动的V gain/offset兼容表仍收费，M1/M2各896 B、M3为2304 B。

| profile | 标准资产SHA256 |
|---|---|
| M1 | `cfa4e8e84920bf38816ac24fb6181f68b8b7a80106e8adbb180b636df1731592` |
| M2 | `a5afc0b241ec087d0c5135ecff5f886054afd75c9eeabd16507fcdd14104e83f` |
| M3 | `4b3a8d8c4b626aec185f55388ed1aacd89110f2d09c0f8f9fa11166a17faaa2e` |

实际部署书的Half数值SHA为 `6c3d65d504fb16c40c789a89f7bef491df49f7f9de4171fc264ddd9a259613cc`，三模型一致。E1的G4_256 matched诊断书与离线校准书、部署书分别标识，不能将容量诊断称为新的生产2-bit编码器。

CoreKV-AltCal从预先冻结的另一批隔离来源完整重走原配方，保留336／400／224及原生协议。M1包含全部角色的union为36父源/图像，M2为32；两模型各Doc128/GQA128的同题A精确复用。它不覆盖主资产，也不把一次来源替换解释为任意分布不敏感或免校准。已测pipeline wall分别为M1 745.7465 s、M2 639.8586 s；这是管线wall，不是active-kernel GPU秒。

执行身份中的108／109等数字是源码文件图大小，不是训练来源数。M1的109文件行政修复变体与M2原108文件链分别核验；原模型与数值配方不因执行图变化而改名或缩减。

历史完整校准＋排序的统一GPUh、wall和峰值未记录者保留 `null`。M3已知585.1369879068807 s只是一次fit段计时，排除初始模型/码本/优化器setup，不能代替完整离线成本。M3已完成自身teacher32、joint864/400和rank576；未新增M3 AltCal。详细实际成本及计时边界由资源表单列，不由wall推算或补造GPUh。

## 3. 完整费用与码率身份

费用按实际唯一backing storage跨层去重，包含索引、两轴中心、行gain、残差、位置、lookup、码本、三张兼容表、完整顺序、policy/format及必要原生状态。令E=2LhDN，b=8B/E；N是真实视觉长度，不是padding后的长度。

| profile | 完整视觉owner字节B与mid规则 |
|---|---|
| M1 | B=(4040+18s)N+61065；自身排序、原43保护单元、合法V尾部退款，保留实际孔洞集合。 |
| M2 | 上式另加8 B；使用自身顺序及ceil(N/32)尾组退款，不套M1轴配额。 |
| M3 | B=(10376+18s)N+156809+8；完整cap=floor(1.55E/8)，自身576项合法前缀，protected=0。 |

M1/M2新low保留原43项，实际BPE随N与固定开销变化，不强制1.30。high从真实mid集合沿原P补合法残差，cap=max(Bmid,floor(1.80E/8))；不能把带孔mid替换为P前缀。核查low⊆mid⊆high、公共base及共同sign/alpha字段；无法新增如实记录。合法质量点不强制单调，也不根据测试分数改分配。

KVzip在对应源的真实CoreKV完整cap内，沿原完整image-only score顺序取最大合法整数配置。只有逐源绝对差≤1024 B且相对差≤0.1%同时成立，才称byte-matched；否则near-cap。保留signed ΔB、ΔBPE与余量，禁止padding、删源或超cap。四域CoreKV三档与仅Info/Doc的KVzip三档分开统计；不把两域端点接入四域宏。

逐题平均BPE为mean(8B/E)，pooled BPE为8sum(B)/sum(E)。去重parent均值只有在同一原生前缀及其费用相等的证据成立时报告；同图本身不证明前缀相同。单前缀完整费用、可共享固定常量、池边际、精确文本/history、workspace和进程峰值另账。CommVQ的标称2-bit payload、完整常量费用与共享池边际也不能互换。

## 4. 生成、评分和统计

主表四域为InfoVQA、TextVQA、DocVQA、ChartQA，每格固定500个问题/前缀执行。500不是500个独立父源，Doc等可同父多题。P0主表采用M1九方法、M2八方法、M3五个共同核心方法，共88格；只有M2 Comm成本准入并实际完成后才增加到92格。共同核心为Native、KIVI g32/R32、KIVI g128/R0、KVzip和CoreKV；扩展方法资格逐模型声明，不补造M3结果。

四域保持原greedy EOS、共同64-token上限与完整问题后缀；M1 repetition penalty为1.0，M2为1.05，M3沿原native调用。所有空输出和长度上限命中记录保留，由原指标评分，不按结果筛题。Info/Doc沿冻结vendor ANLS，TextVQA沿原十标注共识，ChartQA沿原relaxed correctness及百分比/零值处理。输入、原输出、ID/source、N/owner和程序/资产全部锁定后，CPU才读原参考；格式投影不能改答案或增加解析捷径。

GQA仅采用既定社区评分。R20原多问为256图×4问，每问重置文本历史；AltCal的GQA128从原冻结来源按非质量规则取每源首问，保留原官方alias/图像/问题身份和gold。Doc128也精确切自原冻结面板；两者不能用全Doc500或GQA1024的均值冒充同题A。

新M2 Calib四格使用明确的source-first合法JIT配置变体；原量化定义、packed格式及准入阈值保留，启动策略区别于历史autotuned格。合法配置选择发生在任务质量读取前，不以GT挑preset。逐格保留运行profile，不声称原autotuned端到端路径或全部500条输出逐位相同。Calib/Comm/TQ的reference-quality读端结果不自动成为packed serving速度。

质量统计使用20,000次来源簇配对bootstrap，固定seed20261205。每次共同抽来源连通簇，簇内保留全部题和方法，以sum(score)/sum(question)求域内ratio，再对声明的域等权。域区间端点不能相加。跨域按域限定parent及实际同图关系连接；模型分别比较，共享图像不增加独立n。固定阈值native−1.5/−2/−3 pp只在全部合法已测点中寻找最低实际费用，保留被支配点，无插值保证。

固定格式控制的原Info/Text检验族与新Doc/Chart族分开。BCD的B−A/C−A/D−A按每模型Holm3，再投资两项按每模型Holm2，沿原20,000次来源簇配对signflip及(1+extreme)/20001。交互D−C−B+A和U−A为描述性CI。家族采用时点如实披露；部分数据生成/评分后、读取效应前采用的锁不改写成全部采集前预注册。跨零不证明等价或非劣。

E1固定原生q、V、text、mask、GQA映射，K-only几何/score诊断与任务质量分开。共同64来源、三模型形成192组合，337目标×三模型的统计已闭合；head/层/block不是独立样本。全模型共享来源draw，保留原单位而不乘100。实际reader观测限λ1 refined、output-verified instrumented source-clone logits；base仅相应ideal/typed参照。已有ideal FP64/FP32的48 series、9216个source值也已导出，但没有新增目标CI。oracle公共shift只验证恒等式，不是部署恢复。

## 5. 可执行入口与实际复现边界

下表给出冻结执行环境中的入口身份和输入角色，作为方法复核索引；本轮新增公开交付为文档和聚合材料，不因此宣称新发布全部实现、配置或私有重放数据。

| 阶段 | M1/M2 | M3 |
|---|---|---|
| calibrate/rank | M1原direction-metadata、gradient-rank与有限GT交换程序；M2 own-f0 fit与fitted功能排序链 | own native teacher capture、864参数fit、rank576和numeric export链 |
| encode | `trajkv_portable_vid_v1.codec.encode`，显式profile/asset、native KV/positions，mid用budget=None | `round20_m3_codec_v1.encode`，显式own BF16资产及完整cap |
| read | `VisualOwner.attend`，原HybridVisualCache/native protocol | 原M3 owner/attention/cache/runtime，独立BF16物理参照 |
| rate | `prepare_mid/encode_rate`，实际mid与完整价账 | 本轮仅冻结mid |
| evaluate | 原R19/R20 native生成；R21各新增producer独立schema与官方score入口 | 原M3 native-BF16生成及对应score入口 |

复现必须先锁模型revision/完整参数精度、processor和原生文件身份，再绑定asset、来源、预算及程序图；先原dtype/shape/packed读端和首源整模型准入，再执行冻结正式面板。参考算术与生产算术若不一致，应先定位并登记修复，不能松门或把synthetic controls当质量准入。

已实际完成的M1/M2 clean证据是：各2个既有Info/Text来源、独立干净目录与隔离进程，在同一已安装软件环境中对冻结VID参考核验完整owner/费用、首词表SHA、EOS以及每源32步固定历史。child各2次EOS、64次固定前向均exact，旧研究模块/禁根访问尝试为0。27成员VID包与冻结manifest逐字节一致；这支持小量隔离推理复现，不是新安装、强制冷JIT、重校准或正式500逐位证明。汇总closure为本机派生报告，不能说成另一份远端历史执行产物。

M3已有自身BF16 teacher/fit/rank/export和四域首源完整模型门；未见同等级clean-directory child证据，不把M1/M2复现外推给它，也不因此追加M3 cold实验。历史离线缺失成本仍为null。

R20泛化与服务直接继承固定发布 `30973cb675e31817db08b0cd429091c6ae160206`，并已复核其身份、分母和费用边界：[方法与校准](https://github.com/zhouz4884-coder/TrajKV/blob/30973cb675e31817db08b0cd429091c6ae160206/external_baselines/baseline_matrix_v3/reports/round20_final_20261205_v1/CFINAL_METHOD_AND_CALIBRATION_THREE_MODELS_v1.zh.md)、[原评测合同](https://github.com/zhouz4884-coder/TrajKV/blob/30973cb675e31817db08b0cd429091c6ae160206/external_baselines/baseline_matrix_v3/reports/round20_final_20261205_v1/EVALUATION_PROTOCOL.zh.md)。GQA1024、Doc606、MathVista1000/972簇、MuirBench多图及EOS扩展均沿各自冻结视图，不计为R21新回答。

R20服务仅为M1、本地进程内、12个bank/3072事件、768 MiB持久池＋256 MiB活动预算。all256包含Q1，postfill192仅排除实测Q1；Q1冷指空前缀池。模型加载/共享表初始化/固定历史预热在计时外，miss图像处理、prefill、编码和真实EOS在wall内。三seed是重复运行描述，不是更多独立来源；run-P95不是pooled P95，ANLS-credit/s不是SLO-goodput。新质量reference读端和排程耗时都不改写成这组服务测速。

原问答、参考答案、预测、逐题分数/token/logits、源码配置大包、权重和原始张量继续留项目数据盘。本次聚合与来源承诺可复核，不等于公开逐题原始重放。
