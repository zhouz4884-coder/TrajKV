# TrajKV Round15：结果与方法索引

2026-11-29研究范围完成，6752次真实任务回答。公开交付为轻量报告与聚合表，大型原始记录保留服务器。

**主要结果：** InternVL3-8B上C以约1.55bit平均完整视觉owner，在四域各500题获得Info73.68532、Doc91.81293、Text79.62、Chart90.40；点分数均高于R7 high，字节少约14%。Qwen2.5-VL-7B各128题的同预算C−Rmid为−0.15501/+0.54688pp，未见稳定净收益。C尚未展示相对公平FP16前缀复用的速度优势。

- [完整结论、方法取舍与下一步](REPORT_ROUND15_FINAL_v1.zh.md)
- [67行质量表](QUALITY_AGGREGATES_v1.csv)与[67行持久资源表](RESOURCE_AGGREGATES_v1.csv)
- [M1四域500详情](REPORT_ROUND15_M1_C_FIXED500_v1.zh.md)
- [M2同预算128配对详情](REPORT_ROUND15_M2_EXPANDED128_v3.zh.md)
- [C受控代价与局部read](PERFORMANCE_ROUND15_C_v5_v3.zh.md)
- [方法与评测协议](PROTOCOL_ROUND15_v2.zh.md)
- [历史基线实际实现条件](ROUND15_HISTORICAL_BASELINE_LEGEND_v1.zh.md)
- [CE方向诊断](REPORT_ROUND15_CE_DIRECTION_DIAGNOSTIC_v2.zh.md)
- [去重计数与服务器留存](ROUND15_COUNTS_AGGREGATE_v1.json)

质量按各域冻结合同分别报告；Info/Doc为Qwen-VL vendor ANLS，不冒称RRC服务器实现。已观察的固定500与选型部分不称独立盲确认。不同KIVI分组/窗口、适配参考实现和未测字段均保留实际身份；空格不填零。

性能表中的work为同步工作片段和，outer为实际外层调用；两者都按文档中的准备输入、固定历史与计时边界解释。视觉owner字节不等于整体CUDA峰值。

本阶段原始逐题数据未在公开包内，故公开完成的范围是文档与聚合结果，不是逐题原始重放。Git按LF规范化正文，发布文档包保留所选原字节；两类SHA分别核验。
