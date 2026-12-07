# CoreKV V10 R21.1+：结果与证据包

本包以冻结的 `C_final_VID_C_mid_v1` 为标准mid，新增A/B/C共7,328次真实端到端正式回答，并完成官方评分与原统计。P0的25,120次正式回答及D的2,000次既有结果合法复用，不重复生成。没有新增模型、数据集、拟合网格、残差深度搜索、服务重构或论文绘图。

- [本轮方法、结果与判断](REPORT.zh.md)
- [精确新旧回答账](COUNTS.json)
- [主表宏与新增码率点](RESULTS.csv)、[完整费用与缺测计时](RESOURCES.csv)
- [A：M3四域码率与联合区间](A_M3__RATE_REPORT.zh.md)
- [B：M3三项固定格式归因](B__REPORT_B_M3.zh.md)
- [C：两个2.10预算配置的完整结果](C__REPORT_C.zh.md)、[八源真实packed诊断](C_MECHANISM__REPORT_v2.zh.md)
- [D：三模型92格主表](D__RESULTS.zh.md)
- [SharedGain诊断](SHAREDGAIN__DIAGNOSTIC_REPORT.zh.md)
- [零新增推理的历史、科学与协议证据索引](APPENDIX__APPENDIX_EVIDENCE_INDEX.zh.md)

质量宏是Info/Text/Doc/Chart四域官方指标的等权平均，不是混合正确率；pooled BPE是总完整visual-owner字节除以总K/V元素的物理比率。完整单前缀owner、模型共享常量、图库边际成本和进程峰值显存分别陈述。字节单位B；容量使用GiB时明确为2^30 B。

P0原30份文档保留原名称、原字节和当时的条件状态。本轮A、D分别补充M3新码率点和已完成的M2对照，不回写旧快照。旧C-reference与最终VID不混称；标准mid不被新高预算点替换。部分新Markdown仅将相对链接改成包内扁平文件名，正文数值与公式不变；C机制v2另明确了两种Drel聚合定义。

大型逐题记录、token/logits、PT、原图和模型权重留服务器。本包只公开方法、协议、聚合与统计，不宣称公开完成逐题原始重放。ZIP精确字节与Git按LF规范化后的正文SHA分别核对；实际固定content_ref由最终release记录。
