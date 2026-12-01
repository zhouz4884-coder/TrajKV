# Round17 最终研究报告：冻结视觉前缀压缩的执行成本与复用边界

研究开始标识为2026-12-01，全部本轮结果于2026-12-02封口。本阶段对冻结C-mid表示做执行优化和资源核算，比较真实自然EOS服务、受控条件步骤和物理容量。主结果来自InternVL3-8B的四方法40条完整运行、7,680个真实请求事件；20条预定扩展另有4,608个事件。W4诊断为12条运行、144个事件，M2修复复测为24个事件。这些事件含重复请求，不能相加为独立问题或独立来源数量。所有早期失败和pilot单列，完整实际started范围以 EVIDENCE_COUNTS.json 为准。

## 结论与解释

C在主W64 uniform全程得到FP16的1.180倍请求速率，五匹配块的描述性95%区间为[1.167, 1.198]，ANLS低0.588个百分点。hot_migration全程为0.823倍、ANLS低0.267个百分点。填充后C分别达到2.720倍和1.447倍，说明更高命中能够抵消单次读取成本；冷fill约0.58倍的速率又能抵消这一收益。因而本阶段支持条件化复用收益，不支持全面提速。

W128、8GiB Host backing和半容量的全程C/FP16速率均小于1。相同B的正式batch控制也全部由FP16更快；压缩只把1GiB总额度下最大已测试可行B从4提高到8，仍未获得更高的条件步骤吞吐包络。物理容量收益和执行速度收益必须分别评价。

冻结成本模型对8个heldout块墙时MAPE为1.412%，最大2.669%，并准确预测全部8个命中数；20个预定扩展也全部命中预测准确。但Host墙时MAPE达到C 12.197%、FP16 15.540%，显示容量/命中解释不能消除运输、冷构建和绝对成本建模误差。模型没有refit。

## 方法与评测对象

M1为InternVL3-8B，7,944,373,760个FP16参数，28层、4 KV heads、128维/head，query为28 heads；原图处理最多8 patches。C-mid的码本、WHT、Half重建边界、rank、校准和逐N静态残差预算保持冻结。C-fast通过DirectShared直接形成最终码流，Prepared路径减少重复准备和复制；它没有新增压缩算法。文本KV保持FP16，问题间不复用答案或文本历史。

对照为原HF DynamicCache/SDPA的FP16 F2、KIVI K2/V2 group32/R32原packed Triton算术，以及合法query-blind视觉KVzip C-middle。KIVI/KVzip为相同视觉前缀任务的适配；它们保留各自数值核心，同时按真实元数据、位置、临时视图和生命周期计费。这里的速度不代表作者原完整服务引擎的上限。完整方法与静态字节公式见 METHOD_AND_EVALUATION.zh.md。

单次GPU计时运行使用一张NVIDIA RTX 3090（24GiB），两张卡按冻结任务分配推进；同卡方法顺序轮换，受控窗口核对独占。主数据是此前已观察的DocVQA 64图，每图4个不同原问题，不能称为独立新benchmark。每条轨迹从空池开始，64次fill后128次service；uniform均匀访问，hot_migration按预定输入规则切换两个热点。四方法×两轨迹×五seed为40条，同trace/seed配对、同卡方法顺序轮换。先运行前三seed的24条，用其中FP16/C的12块fit；在后两seed结果前冻结8个heldout与20个扩展预测。W128增加另64个来源/问题，因此W64与W128的差异不能全归因于压力。

一次请求包括查找、miss时原生视觉prefill与编码、绑定、suffix准备、真实HF生成和安全释放。墙时吞吐分母是整阶段不间断时间，不是逐请求延迟之和。ANLS credit/s为ANLS分数之和除以同一墙时；实际生成长度含EOS。TTFT从请求起点到streamer首个新token。服务剩余token尾部指标含清理，不能称纯模型TPOT；固定teacher32/128/256的条件步骤另列。没有开放到达流量、排队或绝对SLO，本报告不声称SLO goodput。

## 四方法主服务结果

以下为五整条匹配块的算术均值。速率比先逐块计算再平均，因此不要求严格等于两列平均req/s之比。各方法自然输出长度不同，质量与实际长度同时保留。五块描述区间不构成逐题独立确认；完整fill/postfill/all、TTFT、尾部、长度与重复题均值见 MAIN_SERVICE_RESULTS.csv，120个阶段块见 MAIN_SERVICE_BLOCKS.csv。

| 轨迹 | 方法 | req/s | ANLS% | ANLS credit/s | 相对FP16速率 | ANLS差/pp | 命中率 |
|---|---|---|---|---|---|---|---|
| uniform | FP16 | 1.212 | 92.09 | 1.116 | 1.000 | 0.00 | 8.1% |
| uniform | C | 1.431 | 91.50 | 1.309 | 1.180 | -0.59 | 66.7% |
| uniform | KIVI | 1.364 | 85.86 | 1.171 | 1.125 | -6.22 | 38.6% |
| uniform | KVzip | 0.701 | 86.26 | 0.605 | 0.579 | -5.83 | 66.7% |
| hot_migration | FP16 | 1.740 | 91.90 | 1.599 | 1.000 | 0.00 | 46.1% |
| hot_migration | C | 1.431 | 91.63 | 1.311 | 0.823 | -0.27 | 66.7% |
| hot_migration | KIVI | 1.772 | 85.42 | 1.515 | 1.019 | -6.48 | 59.2% |
| hot_migration | KVzip | 0.695 | 86.07 | 0.598 | 0.400 | -5.83 | 66.7% |

![主服务质量、速率与资源](SERVICE_MAIN.svg)

KIVI在uniform全程的1.125倍速率伴随−6.222 pp ANLS，hot全程1.019倍伴随−6.478 pp；KVzip两轨迹全程分别仅0.579倍和0.400倍，并各有约5.8 pp质量差。不能只按bit或请求速率排序。C的全程ANLS差小于1 pp是本固定来源负载的描述，不是统计非劣效结论；质量加权速率保留了实际分数代价。

## 资源合同和物理存储

主服务固定持久768MiB、全部活动合计256MiB，总1GiB。按真实untyped storage的device/地址唯一集合收费；源、元数据、私有history、staging和reader临时量均计入对应边界。模型权重和共同神经算子工作区另列，全进程显存远大于1GiB。未使用CUDA Graph。

| 方法 | 持久owned峰/MiB | 活动owned峰/MiB | 总owned峰/MiB | 进程allocated/GiB | 进程reserved/GiB |
|---|---|---|---|---|---|
| FP16 | 743.74 | 146.96 | 890.70 | 16.035 | 16.213 |
| C | 631.75 | 146.96 | 736.40 | 15.779 | 15.979 |
| KIVI | 764.77 | 146.96 | 911.73 | 16.021 | 16.129 |
| KVzip | 631.84 | 162.74 | 748.77 | 15.793 | 17.254 |

前三个峰是每方法10个来源run的独立最大值，不能相加成某一时刻的总峰；这些数据由CPU投影原生产者存储快照，没有再测GPU。有限缓存中C保留更多图像，池峰不会按单前缀压缩比同比下降。RESOURCE_MAIN.csv保留字节。

KVzip冷路径另统一允许1GiB临时CPU工作集，计算仍在GPU；D2H/H2D、同步和回迁进入冷墙时。额度约束存活CPU张量storage与单次调用RSS增量，不是整个进程总RAM≤1GiB，也不是GPU-only全管线。临时工作集关闭后不留跨请求encoded-prefix。它与Host扩展的8GiB持久inclusive backing不同。

## 预定扩展与冻结成本预测

W128为128fill＋128service，两轨迹×三seed×FP16/C，共12条；Host为W64 hot三seed×两法6条；半容量为256MiB持久＋256MiB活动的一个uniform seed×两法2条。Host固定8GiB inclusive backing，每请求GPU keys为CPU keys子集且CPU驱逐数为0；本结果不泛化到任意overflow或CPU驱逐策略。

| 场景 | 轨迹 | 阶段 | 块 | C/FP16速率 | C−FP16 ANLS/pp | ANLS credit/s比 |
|---|---|---|---|---|---|---|
| W128_GPU | hot_migration | all | 3 | 0.643 | -1.40 | 0.633 |
| W128_GPU | hot_migration | postfill | 3 | 0.917 | -2.33 | 0.895 |
| W128_GPU | uniform | all | 3 | 0.702 | -1.34 | 0.692 |
| W128_GPU | uniform | postfill | 3 | 0.969 | -2.21 | 0.947 |
| W64_HALF_CAP | uniform | all | 1 | 0.728 | -1.19 | 0.719 |
| W64_HALF_CAP | uniform | postfill | 1 | 0.828 | 0.48 | 0.832 |
| W64_HOST | hot_migration | all | 3 | 0.740 | -1.02 | 0.732 |
| W64_HOST | hot_migration | postfill | 3 | 1.229 | 0.73 | 1.239 |

扩展全程都没有C速率收益，Host仅postfill为1.229倍。完整fill数据和质量信用速率在 EXTENSION_RESULTS.csv。成本模型使用实际hit/miss、N与训练输出长度特征，未来长度取训练方法/slot均值；heldout/扩展输出只作结果。冻结预测SHA为`965e0849294ec3a5f459a7638ab56cadd4136b2d3ec05a3b20e03f827c1ac91a`。

| 场景 | 方法 | 运行块 | 墙时MAPE/% | 最大绝对误差/% | 命中预测全准 |
|---|---|---|---|---|---|
| W64_heldout8 | FP16_and_C | 8 | 1.41 | 2.67 | True |
| W128_GPU | C | 6 | 9.32 | 10.45 | True |
| W128_GPU | FP16 | 6 | 3.23 | 4.15 | True |
| W64_HALF_CAP | C | 1 | 0.74 | 0.74 | True |
| W64_HALF_CAP | FP16 | 1 | 0.89 | 0.89 | True |
| W64_HOST | C | 3 | 12.20 | 14.24 | True |
| W64_HOST | FP16 | 3 | 15.54 | 19.36 | True |

## 正式batch：容量与相同B速度

八张冻结的不同Doc图，N=1792、prefix边界1796、suffix22；真实模型一次接收B维，投影/MLP共享batch GEMM。嵌套B为1/2/4/8，每法、cold/warm各五次，共90个测量窗口。native使用单份组装前缀再DynamicCache alias/append；C的批量临时packed-head视图、拼装、复制、lookup和关闭均计费。主表时间为model-ready wall；post-interval审计和安全关闭另列。冷输入已在RAM，模型加载与磁盘JPEG读取不在计时内。

| 总额度 | 方法 | B | cold/ms | warm/ms | warm条件step/s | 768/256分区 |
|---|---|---|---|---|---|---|
| total-1GiB | C | 1 | 2909.1 | 1713.5 | 18.68 | 通过 |
| total-1GiB | C | 2 | 4223.7 | 1933.2 | 33.11 | 通过 |
| total-1GiB | C | 4 | 6900.2 | 2336.5 | 54.78 | 通过 |
| total-1GiB | C | 8 | 12475.4 | 3197.1 | 80.07 | 通过 |
| total-1GiB | FP16 | 1 | 1868.8 | 1212.5 | 26.39 | 通过 |
| total-1GiB | FP16 | 2 | 2486.9 | 1217.4 | 52.57 | 通过 |
| total-1GiB | FP16 | 4 | 3755.1 | 1213.4 | 105.51 | 不通过 |
| total-2GiB-B8-only | C | 8 | 12374.2 | 3242.8 | 78.94 | 通过 |
| total-2GiB-B8-only | FP16 | 8 | 6686.7 | 1553.7 | 164.77 | 不通过 |

固定32条件输出步的step/s不等于自然EOS token/s。相同B的C/FP16暖墙时比为B1 1.413、B2 1.588、B4 1.926；共同2GiB下B8为2.087。比值大于1表示C更慢。1GiB的最大已测试可行B包络是FP16 B4的105.51 step/s，对C B8的80.07 step/s；容量增加没有转换为更高吞吐。

1GiB下native B8的冻结DynamicCache ABI所需prefix＋最低私有append为1,672,165,376 B，超过合同，记为typed skip，没有执行该测量；这不是CUDA硬件OOM，也不证明所有native引擎都不可行。2GiB同B8已实测两法，不能回填1GiB。B8只是此网格的最大已测试值。总1GiB的FP16 B4仍未通过主服务768/256分区，不能直接把独立batch资格写成主调度器合法并发。

## 机制、长度与低压力控制

纯编码60次中，CPerf三工作段均值347.79ms，DirectShared单工作段284.71ms，约18%下降；paired payload保持。该实验没有模型forward和任务答案，不含视觉prefill/cache bridge，不能写为18%端到端提速。

prepared300窗口把编码和运行时分开，warm C0/C1分别1938.14/1551.60ms，条件首步139.31/54.89ms；F1比F0慢促使正式对照采用更强F2。候选120窗口的F2/C1/H-cold/H-hot lifecycle均值1228.46/1570.37/1591.10/1548.71ms；H-hot预展开构建另列且活动内存计费，其约1.4%窗口优势不能归给普通packed命中。

长度180窗口为六真实图×两法×32/128/256共同历史×五次，另36预热；32步reply-ready均值F2/C为1230.87/1591.82ms，256步为9802.69/12547.00ms。共同teacher历史即使越过EOS也继续，0新任务答案。36个逐来源资源分组是同一180窗口的投影，不再加为新实验。CONDITIONAL_WORK_SCOPE.csv区分这些口径；CONDITIONAL_RESULTS.csv给出编码、prepared、候选和长度控制的原聚合读数。长度控制的TPOT_ms严格按条件首步后的31/127/255步计时尾部除步数，排除reply-ready后的审计/安全关闭；它与服务请求含清理的尾部指标分开。

![运行时机制控制](MECHANISM_ABLATION.svg)

![共同历史长度控制](LENGTH_SCALING.svg)

W4是全部可驻留的低压力控制，四法×三块共144个事件，包含早已完成首块48与尾部新增96；不是192事件主服务。三整块仅描述范围。

| 方法 | 全程相对FP16速率 | 三块范围 | ANLS% | ANLS差/pp |
|---|---|---|---|---|
| FP16 | 1.000 | 1.000–1.000 | 96.16 | 0.00 |
| C | 0.644 | 0.636–0.657 | 99.44 | 3.28 |
| KIVI | 0.874 | 0.863–0.893 | 96.67 | 0.51 |
| KVzip | 0.336 | 0.329–0.341 | 95.24 | -0.93 |

低压力下C全程0.644倍再次显示压缩读路径有实际成本；质量差不作为独立小样本优势。原始首块和新增两块都有保留。

## 第二模型与历史质量参照

Qwen2.5-VL-7B使用原专属表示和位置语义，小复测四来源、两法各12个真实EOS事件，共24个。全程FP16为1.576 req/s、90.05% ANLS，C为0.612 req/s、83.33% ANLS；该带审计的小诊断没有调成M1 fast-port，不代表跨模型速度确认。旧失败已返回13个事件，保留并单列，不并入这24个成功事件。M2_REUSE24_RESULTS.csv给出fill/postfill、质量、长度和计时读数。

HISTORICAL_REFERENCE.csv仅重列此前冻结四域各500题质量点中，与C同域绝对质量差≤1 pp的所有满足点。它们来自Round16，0个新增Round17回答。这个带是描述性筛选，不是等价/非劣效；旧质量点不能替代本轮自然EOS服务质量，视觉有效bit也不等于文本、全部owner或服务池总字节。

## 执行失败、计数与证据边界

最终started元数据范围为155个研究job：147成功、3个失败部分运行、1个关闭但未通过数值门、4个缺最终元数据。可确认新增回答事件下界为13,333（成功13,320＋失败M2返回13）；其中正式主表/扩展/W4/M2成功范围12,456，另864为成功的诊断、pilot或等价门事件，均未混入主表。不同调用计数列有不同未知覆盖，不能相减推断失败率；缺字段保留UNKNOWN。后续元数据审计和发布变换为0新推理，并未递归扩增研究job范围。

主40、扩展20、W4_12的72个服务记录文件已仅按server元数据核为存在、可读，合计29,357,933 B；M2两个方法子目录记录另有元数据回执。未为发布重传或重哈希大型原证据。

原KVzip关闭实现的`locals()`在CPython 3.10中自持storage并触发弱别名拒绝；新关闭实现独立收集弱引用，保留真实外部alias拒绝和租约计费。旧失败未覆盖。第一Host因遗漏已通过Host_roundtrip门的绑定，在模型加载前停止；只对六个Host配置增加门binding并使用新job/output，数值参数、原12个W128、两个半容量配置和冻结预测不变。

Host失败的零加载/forward/回答只由精确source/job/config/launch/log tuple、AST顺序、traceback与原输出目录缺席共同推导，receipt为`dd253eac3b5268a384e83486a30befebb7e67ace80c38c6c0657553fa8b44274`。不能将其它缺输出运行一律填0。原始baseline v1已经load但forward部分未知，保持UNKNOWN。旧HF20的计数器错误仅按精确source-bound wrapper normalization修复；原零字段保留。所有成功、失败部分返回、未知和CPU复用视图详见 EVIDENCE_COUNTS.json，不把条件步骤、inner-language calls或CPU source_model_counts再加为回答。

本包只公开文档、聚合CSV/JSON和静态聚合SVG。大型运行记录、逐题问题/参考答案/回复、token/logits、私有张量、原图及权重仍在项目数据服务器；留存核验仅读取目录/可读/大小等元数据。公开哈希绑定版本，不能替代未公开原始记录的逐题重放。

## 研究结论与下一步

已证实的贡献是：在冻结方法上形成可核算的Direct/Prepared执行路径；完成四方法真实EOS缓存服务；把持久存储、全部活动、临时CPU和全进程显存分开；以同B、共同2GiB和低压力控制定位收益边界。主W64 uniform收益可由提高命中和冷开销摊销解释，热点、W128、Host全程和batch负结果限定了适用范围。

截至本报告封口，Round18已开始实际开发准入与QA工作，继续检验来源独立的质量与机制假设，包括真实前向结构/observer、匹配成本控制与冻结预测后的确认。Round18结果独立于本报告，不并入R17统计，本文不填入其未运行结果。不得根据R17的条件收益作全面部署或论文接收保证。R17发布完成也不代表连续R17→R18总目标结束。
