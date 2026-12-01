# Round17 方法、执行与资源协议

研究开始标识：2026-12-01；实际结果封口：2026-12-02。本文定义本阶段的实际比较、计费与指标；主表、全部预定扩展、W4和正式batch均已闭合，聚合结果见 REPORT_FINAL.zh.md 与同目录CSV。历史质量点、条件步骤和自然EOS回答分别列示。

## 1. 研究对象与冻结边界

本阶段研究冻结C-mid视觉前缀KV表示的执行成本与复用收益，不继续修改其码本、校准参数、残差覆盖、静态N预算或高档方法。单个图像先形成与问题无关的视觉前缀；不同原始问题分别建立独立的文本请求状态。问题及生成文本的KV保持FP16，请求结束后释放，不把先前答案写入下一请求的历史。

主模型M1为InternVL3-8B，完整FP16权重，共7,944,373,760个参数；语言KV为28层、4个KV heads、每head 128维，query为28 heads。原生图像处理、最多8个patches、原始视觉token身份、post-RoPE K、position IDs及模板保持原合同。实际视觉长度由原生处理器给出，不通过填充或任意裁剪制造输入长度。

C-mid仍采用冻结的几何表示：K和V在各自固定的中心化/帧变换后，以逐token行增益和G4_16四维矢量码本表示基码，并在冻结的layer×head×axis覆盖上叠加符号残差。4维块的16码字索引占4 bit，即基码payload为1 bit/元素；完整存储还包括增益、中心、位置、残差幅度、lookup及固定常量。固定WHT和所有Half重建边界不变。上述组成是原冻结方法，本轮没有重新训练或新增压缩算法。

C在历史四域各500题的质量点属于此前冻结证据，本轮不将这些输出计为新推理。质量相近的描述性比较带沿用“同域绝对差不超过1个百分点”，保留全部满足条件的冻结点；它不是统计等价或非劣效证明。服务池另报本轮真实EOS输出的质量。

## 2. C-mid的逐N静态预算与完整前缀

对M1合法视觉长度网格，令N为实际视觉token数。每个符号残差级的代价为18N字节：128个符号bit加一个FP16幅度，即每token 18字节。令

\[
r_R(N)=\left\lfloor\frac{1670N+65408}{18N}\right\rfloor,\qquad
d(N)=\max\left(0,\left\lceil\frac{224N-28672}{18N}\right\rceil\right),\qquad
r_C(N)=r_R(N)-d(N).
\]

覆盖来自冻结优先序：原受保护的43级保持，退款只取原允许的V残差级，K覆盖不变。完整视觉owner的静态字节为

\[
B_{\rm vis,C}(N)=(4040+18r_C(N))N+61065.
\]

其中4040N包含K/V基码、逐token增益和一份原始视觉位置；常数61065包含两轴中心、实际lookup及1929字节固定registry。原R上限为

\[
B_{R,\rm cap}(N)=(3816+18r_R(N))N+89737.
\]

这是一条随N离散变化的合法编码规则，不是每个请求在线搜索位宽，也不是固定平均bit的硬上限。质量—存储图的视觉有效位宽定义为

\[
b_{\rm vis}=\frac{8B_{\rm vis}}{2\times28\times4\times N\times128}.
\]

服务计费进一步包含非视觉前缀的精确K/V及其位置。当前M1受控模板中边界为P=N+4；4个非视觉前缀token的FP16 K/V与各层text-position表共230,272字节。因此，下表是静态公式值，实际运行仍逐图核对真实storage，而非以公式替代计费。

| N | r_R | 退款级数d | C残差级数r_C | C完整视觉owner / B | C独立完整prefix / B | C入池增量，不重复registry / B | FP16完整prefix / B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 106 | 7 | 99 | 1,551,497 | 1,781,769 | 1,779,840 | 14,913,568 |
| 768 | 97 | 11 | 86 | 4,352,649 | 4,582,921 | 4,580,992 | 44,281,888 |
| 1280 | 95 | 12 | 83 | 7,144,585 | 7,374,857 | 7,372,928 | 73,650,208 |
| 1792 | 94 | 12 | 82 | 9,945,737 | 10,176,009 | 10,174,080 | 103,018,528 |
| 2304 | 94 | 12 | 82 | 12,769,929 | 13,000,201 | 12,998,272 | 132,386,848 |

FP16完整前缀包含原生K/V、视觉位置及共享的原生行位置，公式为57344P+8P+8N。C的1929字节registry只有在执行器确实共享同一storage时全池计一次；每图均值、payload、增益和lookup不跨图共享。历史视觉bit/元素、独立完整prefix字节和全池实际增量是三个口径，不能相互替换。M2使用自己的冻结格式与账本，不套用本表。

## 3. 四个主服务方法及执行身份

| 方法 | 持久表示与读取 | 冷路径与请求状态 |
|---|---|---|
| FP16 / F2 | 原生FP16视觉/非视觉前缀，原HF SDPA | 纯suffix准备；原DynamicCache请求fork初始引用不可变前缀，append后产生真实私有完整history。新增history实际计费，不强加大静态复制槽。 |
| C-fast | 冻结C-mid；DirectShared v2编码；Prepared v3；B1使用原serial reference reader | Direct直接形成最终码流，省去被丢弃的中间表示；请求只有独立的精确文本槽。源前缀不可写，reader临时量计入活动区。 |
| KIVI g32/R32 | 冻结source-example K2/V2、group32、R32；K沿token组作per-channel量化，V沿通道组作per-token量化；原真实packed Triton浮点核 | 保留元数据和prefill尾部策略。Prepared host外壳移除重复位置回传及不必要text复制，数值核不变；文本仍FP16。 |
| KVzip C-middle | 原连续视觉embedding重放评分、全局稀疏选择、原FP32稀疏attention算术 | 冷评分使用下述合法临时CPU工作集；请求内可将已选K/V预转FP32一次，展开字节及构建/关闭均计费。 |

KIVI与KVzip是既有方法在同一视觉前缀任务中的已核验适配，不代表作者原完整滚动KV系统或最优服务引擎的上限。四个主方法使用同一模型、问题、原生图像处理和文本精度；不是只按名义bit对照。

### KVzip合法冷路径

原KVzip重放流程同时保留原native源与增长到约2P的replay KV。原生视觉计算与方法编码必须分窗：先按原hook捕获连续merged embeddings和native前缀，再把native、captured embeddings、输入及位置显式记入活动源，之后测方法窗口。不能把包含共同视觉prefill的整流水线峰直接判作codec超额；方法专有的重放KV、embedding和额外重构计算也不能移入共同神经工作区。

正式路径仅采用一个经过有界验证的运行时修复：临时把原native数据移至CPU并释放其GPU引用；使用实际安装HF 5.12.0的`DynamicCache(offloading=True)`管理重放KV回迁；计算仍在GPU，chunk256、原QK/softmax、score和选择不变；最后逐层取回原数据，交原adapter编码并构造原Hybrid层，不同时重留一份全GPU native。

各方法统一允许1GiB临时CPU额度。该额度约束方法存活的CPU张量storage及每次调用相对其起点的RSS增量，不是“整个进程RAM≤1GiB”。全程RSS基线、峰值、结束值及allocator驻留另列，不能每问重置RSS后宣称进程全程额外RSS受同一上限约束。CPU工作集在返回时无存活KV张量或encoded-prefix影子，不能跨请求恢复命中；它与Host扩展中的8GiB持久CPU backing完全不同。D2H/H2D、同步、CPU计费检查和回迁时间均进入真实冷请求墙时。

诊断保留原28层score的只读hash与owner逐字段/indices bitwise比较。正式production wrapper只把该诊断hash赋值替为None，其值原本仅进入返回元数据；恢复这一行可重建完整原encode AST。正式计时不进行GPU score内容hash，其余重放、运输、预算、RSS、DMA及关闭逻辑保持不变。

## 4. 数值与生命周期准入

原位置、模板、IDs、causal mask、FP16边界和完整词表logits均纳入真实模型门。Prepared路径检查两张真实图各四个原问题、完整32步、A→B→A重绑定、不可变prefix及完成事件后的storage释放；自然生成另用原HF `generate`和EOS逐token对照。真实外部tensor别名必须使关闭失败并继续收费、保留lease。

真实batch的主要数值参考保持同B、同输入、同浮点执行形状：FP16使用原HF DynamicCache/SDPA；C使用原Hybrid append与原owner.attend分row读取，但整模型投影和MLP仍一次接收真实B维。B1继续要求原串行完整32步精确；跨B的GEMM形状差异作为辅助误差、argmax和EOS信息保留，不通过放宽C的容差来取得准入。

已发现并保留的执行失败包括：旧KVzip关闭实现调用`locals()`，在实际CPython 3.10缓存frame locals中自持最后一个storage，触发弱别名拒绝。新关闭实现独立收集弱引用，不改变reader，也不删除真实外部alias拒绝；实际3.10无模型控制已复现并通过。旧失败不是数值成功记录，也没有被覆盖。

## 5. 三类资源合同必须分表

| 合同 | 资源边界 | 可报告的结论 |
|---|---|---|
| GPU驻留前缀缓存主场景 | 总1GiB，固定持久768MiB＋全部活动合计256MiB；统一临时CPU额度如上 | 实际LRU、miss重算与EOS请求效率。不能向单一方法借用另一分区。 |
| 独立真实batch控制 | 全批prefix＋私有KV＋请求及执行临时量，总1GiB；另报主服务768/256资格 | 同B速度及相同总额下最大已测准入B的包络。这里的B不自动成为主服务调度器的合法并发B。 |
| 唯一额外同B8控制 | FP16/C共同2GiB KV/request；仍核24GB全进程显存 | 区分逻辑1GiB额度不准入与硬件OOM。不得回填为1GiB结果，不扩B16或另搜预算。 |

计费基于实际`untyped_storage().nbytes()`的device/地址唯一集合：同一storage的不同view、dtype别名和真实共享registry只计一次；shape变小但底层storage未释放时仍按完整容量收费。编码提交前的native源、私有text/history、保留的idle槽、解包/packed staging与reader暂存均收费。源前缀完成并合法入池后才能转持久，不能提前改账掩盖编码峰。

当前主路径未使用CUDA Graph，Graph private pool计0；不能写成Graph加速。若保留Graph pool，必须以实际reserved容量覆盖其活动storages，不得重复扣费或只计可见tensor。模型权重和共同神经prefill算子工作区另列；方法新增scorer/codec工作区属于方法成本。每段观察还保留全进程allocated/reserved最大值与OOM，跨reset取最大，不能把KV逻辑额度当整张卡显存。

编码/生成窗口使用当时固定非活动分配作为参照计算活动allocator上界；上界与storage账共同检查。含共同神经激活的整进程峰不是纯codec scratch。所有实际副本、关闭等待、删除与重新分配均进入对应冷/暖生命周期。

## 6. 主W64服务：请求、缓存与计时

输入为冻结DocVQA 64图×4个不同原问题，仅输入内容进入推理。JPEG字节共同驻留RAM。GPU驻留前缀缓存主场景不提供跨请求CPU encoded-prefix backing，也没有答案缓存；已明示的临时CPU冷评分工作集仍允许。缓存键包含图像内容、模型revision、处理器/模板与codec身份。每问绑定独立文本状态，释放后不可污染同图的后续问题。

每条trace从空池开始：先64次fill（每图首问），再128次service，共192个真实请求事件。uniform均匀选图；hot_migration按预定输入顺序形成两个不相交热点集合，两个时期切换，80%从热点取样并包含预定短burst。后续问题在同图剩余三问中按冻结规则轮转。trace和seed在结果之前固定，不由预测、分数或命中结果选择。

主计划为四方法×两trace×五个seed块，共40条完整运行、7,680个请求事件。相同trace/seed方法配对、同卡顺序轮换；受控计时窗口核对GPU独占，另一卡不安排重CPU/I/O污染任务。模型加载、编译及预热单列；预热后清空所有prefix和活动槽，正式trace重新空池。计时不包含网络服务框架或模型加载。

miss从RAM原图重新准备原生前缀并编码；完成后经真实byte-bounded LRU提交，必要时驱逐已完成且无lease的条目。hit直接使用不可变prefix。F2 append产生的私有完整history、C/KIVI精确text槽、KVzip的选中FP32活动view均计入活动区，不能用实现额外复制处罚FP16。

请求墙时包括lookup/miss、处理/编码、bind、suffix准备、真实HF生成和安全释放。TTFT为请求起点至streamer收到第一个新生成token的CPU时钟；初始prompt不算生成token，EOS计入实际输出长度。完整trace、fill和post-fill分别保留不间断墙时，不能用逐请求延迟之和代替吞吐分母。

对任一阶段S，令n为真实事件数，s_i∈[0,1]为冻结主评分器ANLS，e_i∈{0,1}为规范化exact，L_i为包含EOS的实际生成token数，T_S为该阶段不间断墙时：

\[
\mathrm{req/s}=n/T_S,\quad
\mathrm{ANLS\%}=100\sum_i s_i/n,\quad
\mathrm{ANLS\ credit/s}=\sum_i s_i/T_S,
\]

\[
\mathrm{exact/s}=\sum_i e_i/T_S,\qquad
\mathrm{generated\ token/s}=\sum_i L_i/T_S.
\]

评分使用冻结matrix主合同，不混旧R7 ANLS口径。重复请求是实际负载事件，不是新的独立题；另报unique question数及“每题各事件均值再平均”，不取最佳重复。服务侧`(request_wall−TTFT)/(L_i−1)`包含清理尾部，只作为请求tail/剩余token描述，不冒称纯模型TPOT。受控decode实验的TPOT另用其规定边界。

报告hit/miss、驱逐、native重算、codec调用、实际长度、失败数、质量、请求效率及资源峰。统计单位为整条匹配运行块，五块区间属小样本描述；不把耦合请求逐题bootstrap成独立证据。没有开放到达流量、排队服务和预设绝对SLO，本文不声称开放系统容量或SLO goodput。

## 7. 独立资源控制与batch

纯编码60次、prepared 300窗口、候选120窗口和最终服务是不同实验，不能把各自的C时间拼成同一条端到端结果。

| 已闭实验 | 工作量与已证事实 | 明确不代表什么 |
|---|---|---|
| 纯编码60次 | 六个真实M1来源×两编码器×五次。CPerf三工作段均值347.79ms，DirectShared一工作段284.71ms，约18%下降；paired payload保持。 | 0模型forward/0任务回答；不含cache bridge、视觉prefill或服务，不是18%端到端加速。 |
| prepared资源300窗口 | 五路径×cold/warm×六来源×五次，固定共同32步。该run的warm C0/C1为1938.14/1551.60ms，条件首步139.31/54.89ms。F1 warm反比F0慢，因此后续采用F2。 | 同一quiet编码下隔离运行时；其C1时间不能与另一run的C1合并，也不是自然EOS/LRU吞吐。 |
| 候选120窗口 | 六来源×F2/C1/H-frame cold/hot×五次。lifecycle均值分别1228.46/1570.37/1591.10/1548.71ms。 | H-hot预展开构建在窗口外另列，活动内存照计；约1.4%的窗口优势不能当普通packed命中收益。F2仍更快。 |
| 长度180窗口 | F2/C-fast×六来源×32/128/256共同历史×五次；0新回答。32步reply-ready均值1230.87/1591.82ms；256步9802.69/12547.00ms。 | C在这些单请求控制中没有普遍速度优势；这些是共同teacher历史，不是自然长回答或CoT质量。 |

真实batch取冻结的八张不同Doc图，N=1792、边界1796、suffix长度22，B1/2/4/8为嵌套前缀；按几何和原ID确定，不看答案。整模型确实一次接收B维，投影/MLP共享batch GEMM。C逐row原reader与临时packed-head活动视图分开标执行身份；后者把4B个KV heads、28B个query heads送入既有reference核，残差索引按row偏移，不新建码流或新Triton核。额外拼装、复制、lookup、关闭和所有活动字节都收费。

native采用一份预组装batch prefix，释放原逐row重复副本，再以原DynamicCache alias/append；不得人为保留双份前缀制造C容量优势。冷构建和暖decode分报。相同B的速度与相同额度下最大已测B的吞吐包络分表。native B8的prefix与私有history必要完整状态已超过1GiB，因此在该逻辑额度下不准入；这不是24GB硬件OOM。另设共同2GiB的同B8控制，不掩盖这个区别。

固定32/128/256步控制只计条件输出步骤；一次suffix forward及随后输入相同历史的模型调用均真实执行，即使历史经过EOS也继续完成控制长度。它们不增加自然任务回答数，不作为真实EOS token/s或开放服务吞吐。

## 8. 成本模型、预定扩展与M2

成本解释按实际hit/miss及N、输出长度建立，基本关系为

\[
T_j=(1-h_j)M_j+h_jH_j,
\]

异构trace按请求特征逐项求和，不以“容量/工作集”代替实际命中率。固定特征为截距、N/1024、训练输出长度；hit/miss模型使用原OLS规则。未来输出长度取训练集中按方法/问题slot的均值，不读取heldout或扩展输出。

日程先完成四方法×两trace×前三seed的24条主运行；fit只取其中FP16/C的12块。必须在读取后两seed的heldout输出前冻结模型与预测SHA：包括主W64后两seed的两trace×两方法8块，以及原定W128/Host/512MiB场景。之后validation只读冻结预测并核训练来源SHA，不refit、不修改冻结预测文件。成本工具依赖修复不改变特征、OLS或预定场景。

| 预定扩展 | 输入/资源与作用 | 结果位置 |
|---|---|---|
| W128_GPU | 同数据集128图×4问（较W64另增64图及其问题），128fill＋128service；FP16/C，两trace×三seed；仍768/256。检验工作集压力。 | 见最终报告与对应CSV。 |
| W64_HOST | FP16/C，固定8GiB inclusive CPU backing，hot_migration三块；GPU/CPU副本分别收费，D2H/H2D进墙时，每问GPU集合须为CPU集合子集；本范围要求零CPU驱逐，否则失败。 | 见最终报告与对应CSV。 |
| W64_HALF_CAP | FP16/C，共同持久256MiB＋活动256MiB，总512MiB；固定一个uniform seed，不再寻找第二个有利容量。 | 见最终报告与对应CSV。 |
| M2小复测 | 既有Qwen2.5-VL-7B原路径、原专属资产/位置语义的小规模fresh/reuse32及真实EOS复测。 | 见最终报告与对应CSV。 |

Host backing不是临时CPU scorer额度，二者不能相加为GPU容量。原始图片或GPU旧prefix的隐藏引用不得成为Host优势；固定全局registry别名仍在GPU持久区收费。M2不代表M1 Direct/Prepared fast-port已完成，也不重跑四域500、启动第三模型或外推M1速度。

## 9. 最终结果与证据身份

四方法五块主服务、扩展、W4、batch、M2及完整计数见 REPORT_FINAL.zh.md、MAIN_SERVICE_RESULTS.csv、EXTENSION_RESULTS.csv、W4_RESULTS.csv、BATCH_RESOURCE_RESULTS.csv、M2_REUSE24_RESULTS.csv 和 EVIDENCE_COUNTS.json。来源哈希见 EVIDENCE_IDENTITIES.json。结果的来源运行与CPU派生表不重复计数。

本包提供方法、协议与聚合证据。逐题问题、参考答案、回复、token/logits、私有张量、原图及权重留在项目数据服务器；公开材料不提供逐题原始重放。固定内容引用为 release tag `round17-20261201-summary-v1`；发布核验另记录其实际commit，精确ZIP字节SHA与Git LF正文SHA分别列在交付manifest和独立回读收据中。
