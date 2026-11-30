# Round16 当前进度：C 三档四域与剩余执行计划

这是进行中的 Round16 中期发布，不是整轮完成报告。C 已冻结；后续按既有范围补齐外部对照、第二模型、补充验证与系统测量。未完成项不计为已有成果。

- [当前结果与研究判断](REPORT_PROGRESS.zh.md)：三档四域、外部 Info500 和已完成消融。
- [三档四域结果表](C_THREE_RATE_FOUR_DOMAIN.csv)：统一评分，区分本轮新回答与历史复用。
- [完整视觉缓存存储表](VISUAL_STORAGE.csv)：实际均值与最大值，不用名义位宽替代真实费用。
- [外部 Info500 与对手选择](EXTERNAL_INFO500_AND_SELECTION.zh.md)：质量、单前缀和共享池费用分开。
- [按视觉长度的静态预算表](STATIC_BUDGET_BY_N.csv)：CPU整数报价核对，不是逐长度GPU实测。
- [方法与评测协议](METHOD_AND_EVALUATION.zh.md)：C 的组成、预算含义和比较范围。
- [Round16 剩余执行计划](ROUND16_REMAINING_PLAN.zh.md)：任务、作用、依赖和估时。
- [本轮计数截止](COUNT_SNAPSHOT.json)：只计已经核定的事件；在跑任务不按计划填数。

公开包仅包含文档和聚合统计。逐题问题、参考答案、模型回复、token/logits、大张量和运行记录继续保留在项目数据服务器；本包不宣称已公开逐题原始重放。已有提交和发布保留。

你可以据此起草 Round17。Round17 尚未启动，具体方案待草稿与 DS、Gemini 的讨论收敛后再定。
