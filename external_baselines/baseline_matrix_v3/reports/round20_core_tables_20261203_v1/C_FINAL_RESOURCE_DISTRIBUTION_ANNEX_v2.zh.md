# C-final 四域：完整 owner 和名义码率分布补充

本附表对已完成的两模型×四域×500问做资源列小聚合，使用与主v1完全相同的8个实际结果，共4,000条C-final预测。主v1的分数、区间和80点对照表保持不变；没有新增GPU回答、GT重读或统计检验。

C 的实际 owner 来自原GPU完成证明中的 `complete.resources`，先按各原bank的输入/selected-ID证明恢复真实问题ID，再精确并成原500。匹配KVzip只读取已锁定scored视图的资源列。没有重新打开原大型GPU answers/records流，也没有回拉逐题资源行。

## 实际范围

| 模型 | 数据域 | 最小owner B | 最大owner B | 实际bpe范围 | bpe>1.55的问题数/500 | C−KVzip费用差范围 B |
|---|---|---:|---:|---:|---:|---:|
| M1 | infovqa | 1,551,497 | 12,769,929 | 1.546458–1.690998 | 230 | 17–425 |
| M1 | textvqa | 4,352,649 | 9,945,737 | 1.548570–1.581337 | 90 | 113–425 |
| M1 | docvqa | 4,352,649 | 12,769,929 | 1.546458–1.581337 | 20 | 17–425 |
| M1 | chartqa | 1,551,497 | 12,769,929 | 1.546458–1.690998 | 47 | 17–425 |
| M2 | infovqa | 1,667,033 | 7,145,425 | 1.557398–1.722711 | 500 | 1–513 |
| M2 | textvqa | 2,393,997 | 7,079,273 | 1.557750–1.649824 | 500 | 3–507 |
| M2 | docvqa | 1,976,623 | 7,144,593 | 1.557398–1.696963 | 500 | 9–513 |
| M2 | chartqa | 1,607,553 | 7,145,425 | 1.557739–1.725138 | 500 | 9–513 |

**1.55 是 C-mid 的名义工作点，不是本合同逐题硬cap。** 上表仅统计真实码率落在名义值两侧的分布；编码准入和质量判据不由该计数决定。完整费用含位置、中心/gain、残差及计入合同的常量/兼容字段，随实际视觉长度N变化。阈值比较使用整数式 `8×ownerB×100 > 155×28672×N`，不受小数四舍五入影响。

所有八格都与既有v5公开mean owner、mean/min/max bpe回核一致；逐题匹配KVzip继续满足相同N和完整费用差`[0,520)`B。这里的最大owner是单个视觉前缀完整收费，不是CUDA allocator峰值、模型总显存或真实服务并发容量。

- [C_FINAL_RESOURCE_DISTRIBUTION_ANNEX_v2.csv](C_FINAL_RESOURCE_DISTRIBUTION_ANNEX_v2.csv)：8格完整精度资源分布，含mean/pooled bpe和等于/低于名义值的计数。
- [C_FINAL_RESOURCE_DISTRIBUTION_ANNEX_SOURCES_v2.json](C_FINAL_RESOURCE_DISTRIBUTION_ANNEX_SOURCES_v2.json)：实际CPU结果与主v1相同来源的SHA证明。

原producer的phase通过原v5评分器在打开answers前的同一metadata门核验；没有额外要求原producer的phase必须是baseline，也没有借用C-reference资源。8192上限补充保持单独范围，不混入这份原64-token四域附表。
