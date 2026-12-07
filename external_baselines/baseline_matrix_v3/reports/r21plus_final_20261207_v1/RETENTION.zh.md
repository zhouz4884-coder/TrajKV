# 最终服务器留存核验

本轮按明确的文件承诺与writer协议，在项目数据盘核验P0复用、新A/B/C、既有D、数值诊断及已知失败/停止的operator材料。不是全盘备份，也不是公开原始逐题重放。

| 项 | 实际结果 |
|---|---:|
| 主观察文件数 | 28,836 |
| 有界读取并鲜核SHA的metadata | 599 |
| 仅stat与open/read0的opaque文件 | 28,237 |
| 文件/声明校验失败 | 0 |
| 未解析writer ABI | 0 |
| 原始大小未记录、继续保持null | 281 |
| 本次显式追加并逐条确认覆盖的entry | 182 |

查询自身的launch回执、日志及观察文件在进程终结后另作三份closing检查，未在构造请求时把未来文件当已存在。原先的future叙述保留为历史；D已闭合，旧g1 Chart未启动等待器由同一500题的合法g0运行接替，没有删源或重复生成。

opaque文件没有为发布重新读取正文或重算SHA。原已记录的SHA/大小承诺保留；281个原大小未知项只证明当前存在、regular和可读取，不伪造历史大小一致。M2 Comm的原回答流没有记录answer_file_bytes，按原writer的SHA显式核存、大小继续null，不向原CP补字段。

完整55,213,969 B的观察JSON、逐题问答、token/logits、PT、原图、模型权重及逐层诊断均留服务器。本地/公开只保存这个小聚合与必要统计。原观察SHA为`aab2a50d35318d17205cbc8b578c4ad706b31613807541ca2ccd637525474fd8`，主查询没有遍历目录或读取opaque值。详细聚合见[RETENTION.json](RETENTION.json)。

这份结果证明声明范围的metadata/readability留存，不将其提升为所有大文件内容已重新bit级重放。GitHub正文、精确ZIP及历史保留由后续独立发布核验负责。
