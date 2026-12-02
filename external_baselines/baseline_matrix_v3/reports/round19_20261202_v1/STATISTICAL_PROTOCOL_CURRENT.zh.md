# Round19 当前评测与统计合同

2026-12-03。本文整理已冻结协议和实际数值实现，不重新评分、重采样或选择种子。两模型已按原规则完成独立确认并冻结最终中档VID；结果见NI_AND_DOC.csv，本文不重复列结果。

## 模型、输入及指标

M1为InternVL3-8B，M2为Qwen2.5-VL-7B。保留原完整FP16模型、原生processor与位置、问题未知的不可变视觉前缀、逐问独立文本状态及真实HF greedy EOS64。M1使用原8-patch上限；M2使用原200704–1003520 pixels、beams1和repetition penalty1.05。

InfoVQA与DocVQA采用冻结matrix来源绑定ANLS，TextVQA采用MMF十参考评分。所有方法在同题合同下使用相同评分；公开表以百分数或pp显示，统计在[0,1]标度进行。评分器不向推理或编码暴露参考答案。

GQA采用lmms-eval固定commit `096b24900e109fb52916e4c7f12ae41dc3913dc0` 的社区exact match：预测先作边界strip；两侧NumPy lower并删除ASCII `string.punctuation`；参考答案不额外strip，不转换数字词、冠词、内部空白或语义答案。保留本项目原来源、模板和EOS64输出，未重现上游完整testdev与生成管线。该统一离线迁移新增模型回答0条。具体合同和实际外部表见`EXTERNAL_PROTOCOL.zh.md`。

## 来源配对与开发统计

Info/Text开发面板由每域128扩为256个父来源，每源一问。原128和新增后128构成每域256，不增加为384；两模型共享来源，不合并为双倍独立n。每模型各域按同题方法形成来源效应；两域各占宏差0.5权重。层、head、token、重复视图和模型不增加独立来源数。

重采样20,000次，在域内有放回抽父来源，保持同源所有问题和配对方法。域名及父来源按原实现排序。主配对函数的固定字符串为`Round18-source-paired-bootstrap-v1-20261201`：

`seed(label)=int(sha256((SEED+'\0'+label).encode()).hexdigest()[:16],16)`。

主配对label为`model+'\0effect'`，M1/M2分别为14866876271139610641和6415051944314749403；同模型同面板共用重采样索引，不逐比较挑seed。单方法描述质量区间按`int(sha256(('R19-quality\0'+model+'\0'+task).encode()).hexdigest()[:16],16)`确定seed；不能用单方法区间代替同题差的配对区间。

原M1固定格式家族为A1…A9分别对A0，以及V交互`(A0−A5)−(A6−A7)`，共10项Holm、alpha0.05。M2为独立标记的模型复测，不扩大M1 n。V四格在每个来源内先形成差中差，不用四个独立区间相减，也不把组件收益相加。新增后选择的候选语义描述比较不伪称新增预注册主家族；仅区间排除0不自动等于Holm通过。

VID对VBothOff、VID对Basic的既有回答复用保留选择后描述性身份；这不覆盖最终VID底座上两模型各自冻结的三项Holm家族，共六个比较。六项桥接的实际效应、区间和调整结果见FINAL_CONTEXT_PAIRED.csv，不与原10项开发家族混算。

GQA主三问为256图×3问，Doc多问为202父来源×3问；Q4是相同GQA图的第四问。现有GQA机制/支持/Q4区间采用来源配对描述性bootstrap：比较key为原阶段、模型、左/右方法；将key作紧凑ASCII JSON，以其SHA前8字节大端整数加2026120219、再模`2^63−1`产生固定seed。GQA单方法质量key为`('community_quality',phase,model,arm)`。这与Info/Text主配对seed分别保留；外部Doc/GQA等域宏差继续沿对应冻结外部聚合实现。模型与重复问不增加独立来源，社区评分没有重拟旧预测器，不将其它指标下的推断移入当前主张。

## 独立确认的冻结合同

唯一候选为C_V_Identity，对照为C-reference；两模型采用同一官方train来源集合，Info/Text每域512父来源、每源一问。只在预锁终点读取质量，不按中途分数扩样、换候选或组合。已知来源、校准/ranking及已观察评测排除链不等于基础模型预训练未见或全历史穷尽。

效应一律为候选减C。原NI规则为：宏点差≥−0.5pp，宏单侧95%下界>−1pp；每域点差≥−1pp且每域单侧95%下界>−2pp。所有质量guard同时通过，采用交并解释；开发双侧区间跨零不能替代NI。

原20,000次配对数值函数、seed及退化点bootstrap的有界fallback保持不变；函数alpha0.10返回的下端点对应单侧95%下界，单侧alpha为0.05。最终接纳保持已声明的方法身份和实际复杂度收益，不据统计通过重写算法定义。

原允许端点为每域256/384/512。实际事前选择512；近似规划可能功效不足应如实披露，不作为额外运行硬门，不事后扩大。Doc202×3属于已观察来源的安全guard，原阈值为点差≥−1pp且单侧95%下界>−2pp，不称新的独立来源确认。

## 费用与公开追溯

报告实际N、原K/V覆盖、完整唯一owner字节及实际bit/元素；均值不当逐题硬cap。同cap与同实际字节分别说明。推理新回答、历史复用、技术EOS、固定历史前向、teacher/TF和CPU统计视图分账；失败或退休计数未知时保留未知。

本文派生自原统计协议、实际种子绑定、当前社区评分协议、唯一候选冻结及冻结NI数学实现；只替换当前适用的协议表述，不改变Info/Text/Doc评分、原Holm家族、来源单位或任何效应界。精确来源SHA列于下表；公开content_ref由实际发布记录绑定。

|派生来源|原始SHA256|
|---|---|
|STATISTICAL_PROTOCOL.zh.md|`a39526984a75e28da830891874b9fe4d6be5e825b831fd3a9658b98d4503cd8d`|
|STATISTICAL_IMPLEMENTATION_BINDING_v1.zh.md|`bfb9c2ed2aac525da00a6c13aeb90b3e8c7fccd82916e87baba6ac4982162479`|
|BASELINE_PROTOCOL_DIFFERENCES_v3.zh.md|`d4c520288cbdfefe40e55f58669158e92267601e9c1111f2370e8d9c3b14f717`|
|CFINAL_CANDIDATE_FREEZE_v1.json|`6f15390e186f8c0d35d2734d24dd44d3920a514394476bcfe77396fb10ada12d`|
|round19_confirmation_ni_v1.py|`8c44eb3046fe8c3d2bf955c2e4b22ccff60ef0eb11d4d9df8e5733edd85e8d9a`|
|round19_gqa_community_rescore_v3.py|`75aeb2ddd9695c5ff9afd11dfed9ee9d5e11df3a9517cd6260c3b0502bfc4a73`|
