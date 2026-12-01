# Round17：方法、聚合结果与研究结论

研究开始标识2026-12-01，实际结果封口2026-12-02。本目录是本阶段的轻量文档交付。

- [最终中文报告](REPORT_FINAL.zh.md)：结论、所有负结果、主表/扩展、资源、batch、失败边界及下一步。
- [方法与评测协议](METHOD_AND_EVALUATION.zh.md)：冻结表示、真实storage计费、生命周期和指标。
- 主表：[聚合24行](MAIN_SERVICE_RESULTS.csv)、[五匹配块120行](MAIN_SERVICE_BLOCKS.csv)、[资源4行](RESOURCE_MAIN.csv)。
- [全部预定扩展](EXTENSION_RESULTS.csv)、[冻结成本验证](COST_VALIDATION.csv)、[低压力W4](W4_RESULTS.csv)、[正式batch](BATCH_RESOURCE_RESULTS.csv)、[M2小复测](M2_REUSE24_RESULTS.csv)。
- [条件步骤范围](CONDITIONAL_WORK_SCOPE.csv)、[条件控制聚合读数](CONDITIONAL_RESULTS.csv)、[历史质量参照](HISTORICAL_REFERENCE.csv)、[完整计数与UNKNOWN](EVIDENCE_COUNTS.json)、[证据身份](EVIDENCE_IDENTITIES.json)。

CSV的数值单元格空白表示该项没有相应测量或不适用；不当作零。主表速率比按整条匹配块计算，区间仅描述五块波动，不把重复请求当独立任务。batch为32条件输出步，不能与自然EOS吞吐合并。历史质量点复用Round16，新增回答为0。

本包没有逐题原始记录、问题/答案/回复、实现代码、配置、token/logits、私有张量、原图、权重、私聊或机器连接信息。原证据保留在项目数据服务器；不宣称公开完成逐题原始重放。旧提交与release增量保留。

固定内容引用：`tag:round17-20261201-summary-v1`。DELIVERY_MANIFEST.json分别记录ZIP成员的精确字节SHA256与Git LF正文SHA256；tag经独立回读验证指向实际新commit。R18仍为持续研究，本文只封口R17。
