# 聚合文件与单位

所有方法均为本项目统一视觉协议下的配置。数据不包含逐题标识或原始模型回复。

## 质量与存储

- settings.csv 每行给出一种配置在一种面板和费用口径下的完整宏分、BPE、可摊销字节和达到两个容差的抽样次数。Native 为原生参照。primary 为开发已观察主面板。known_overlap_removed 为共用已知排除集合后的敏感性分析。
- fixed.csv 先固定三个代表档 Mid、Mid、High，再与表中参照直接配对。difference 为 CoreKV 减参照，单位是宏分点。saved_pct 为 100 × (1 − CoreKV BPE / 参照 BPE)，在抽样中重新计算两侧费用。对驱逐的预算匹配对象是 Mid，因此第三个模型上 High 的比较属于跨预算对照。
- envelope.csv 在 cap 行按实际 BPE 不超过 target 时的最高宏分选取双方配置，point 为两侧宏分差。在 tolerance 行按与 Native 的最大分差 target 筛选后各取最低费用，point 为节省百分比。各侧 selection 列为 20,000 次重选的计数，含 no eligible point。n_valid 为两侧均有资格的次数，positive 为其中差值严格为正的次数。both_missing 为两侧均无合格点的次数。不可比较的格为空。
- followup.csv 使用投影口径。cap 只限制 CoreKV，外部配置从相应集合中按最高观测宏分选择。unrestricted 包括该骨干的全部已测外部点。grouped_scalar 包括两档 KIVI。TaSQ_and_available_CommVQ 只包括 TaSQ 及该模型已测的 CommVQ，不能泛指所有 VQ。gap 和 savings 每轮重新选两侧，fixed_pair 固定原样本选出的两个配置。dominates_draws 为重选后 CoreKV 费用严格更低且宏分严格更高的抽样次数。
- point 是主样本或共同过滤后的统计量，lo 和 hi 为各自有效抽样的 2.5% 和 97.5% 分位。抽样中出现分数并列时，CoreKV 依 Low、Mid、High 顺序选择，外部依 KIVI g32/R32、g128/R0、KVzip、TaSQ、CommVQ、带中心 TurboQuant、CalibQuant 1b 和 2b、NSNQuant 1b 和 2b 的顺序取第一个可用配置。

## 交叉码本

- assignment_fit.csv 每行对应一套拟合的 K 码本。初始和最终指标为拟合样本每个四维块的平均平方距离之和，最终值使用最后一次分配及更新后存为 FP16 的中心。哈希用于识别数值资产。
- assignment_summary.csv 和 assignment_domains.csv 按骨干汇总或分任务。mode 表示原始键或先去中心，book 表示码本训练分布。collision 是概率，base 与 refined 为基础和精化后的相对位置失真。KL 单位为 nat。KL_full 是联合散度，KL_Bern 是视觉总权重的伯努利散度，mass_weighted_conditional_KL 为按原生视觉总权重加权的条件散度，KL_conditional 为未加权值。
- assignment_effects.csv 的 own_fit 让两种赋码方法各用自己拟合的码本。gaussian、raw_fit、center_fit 分别让双方共同使用同一套合成、原始键拟合或偏差拟合码本。oracle_gap 为原始键的加权条件 KL 减去中心化键的联合 KL。positive、ties、negative 按来源均值计数。其余指标对比为两种编码在相同指标下的直接差值，方向均为原始键减中心化键。reduction_pct 以原始键的最优共同平移后 KL 为分母。
- resources.json 记录两折实际经过时间和 PyTorch 峰值分配。两折并行运行，不能把时间之和当作墙钟时间。峰值分配不代表整卡进程占用。

- assignment_fit_change.csv 为配对后续分析。固定赋码对象，将合成码本换成用相应分布拟合的码本。matched_minus_gaussian 是绝对变化，reduction_pct 是按合成码本均值计算的百分比降幅，负值表示该指标变大。
