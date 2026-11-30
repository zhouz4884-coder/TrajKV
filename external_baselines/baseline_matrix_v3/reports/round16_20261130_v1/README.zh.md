# Round16：冻结 C 的算法与评测交付

Round16修订范围内的模型实验、评分、统计、实际计数与原始证据留存已闭合。本包是该阶段的方法与聚合结果交付；GPU实验结束于2026年12月1日04:19（香港时间）。

本阶段围绕同一 C 方法建立质量—视觉存储证据。M1为InternVL3-8B，M2为Qwen2.5-VL-7B。固定比较使用InfoVQA、TextVQA、DocVQA、ChartQA各500题；另有冻结后的独立来源Doc400。受控速度、全模型峰值显存、多问与实际缓存池按阶段修订移入Round17。

## 阅读顺序

1. [研究报告](REPORT_ROUND16_FINAL.zh.md)：本轮新增工作、主表、研究判断和下一步。
2. [算法与评测合同](METHOD_AND_EVALUATION.zh.md)：真实编码/读端、Half边界、校准来源、模型与生成设置。
3. [M1完整质量与存储表](M1_QUALITY_STORAGE.csv)、[既有配对表](M1_CURRENT_PAIRED.csv)及[来源说明](M1_TABLE_PROVENANCE.zh.md)：包含历史已完成配置、三档C、选定外部四域和Info附录，缺格不补造。
4. [存储与外部比较](STORAGE_AND_COMPARISON.zh.md)：完整owner、共享常量、实际位数和方法迁移身份。
5. [M2质量与存储](M2_QUALITY_STORAGE.csv)、[M2配对](M2_PAIRED.csv)：同模型FP16、C与真实同预算外部对照。
6. [Doc400质量与存储](DOC400_QUALITY_STORAGE.csv)、[Doc400配对](DOC400_PAIRED.csv)：与fixed500分开报告的来源隔离补充。
7. [来源敏感性说明](SOURCE_SENSITIVITY.zh.md)、[18组均值](SOURCE_SENSITIVITY_QUALITY.csv)、[16组配对](SOURCE_SENSITIVITY_PAIRED.csv)：原500不变，仅对既有预测筛选。
8. [逐N静态预算](STATIC_BUDGET_BY_N.csv)：M1三档的CPU整数核价，非逐长度GPU质量测试。
9. [阶段计数与留存](COUNTS_AND_RETENTION.json)、[证据索引](EVIDENCE_INDEX.json)及[限制与下一阶段](LIMITS_AND_NEXT_PHASE.zh.md)。

## 如何理解结果

C-mid是统一主参照；C-low43/mid/high是同一格式的预设预算点，不能按域拼接最好结果。bit是完整视觉持久storage折算，非只计payload、固定逐题上限或全模型显存。CommVQ共享decoder等固定项同时报告单前缀和实际共享口径；质量reader包含临时重建时，不据此排名服务速度。

fixed500已在历史开发中被观察过；校准曝光与固定身份筛选单独披露。M2使用自己的校准，非M1参数零样本复用。统计区间未作全局多重校正，跨零不证明等价。历史原区间与本轮新计算区间在CSV中分开标注。

公开包仅含方法、协议、聚合质量、资源、结论和下一步。逐题问题/答案/模型回复、token/logits、大张量、模型权重和图像继续保留在项目数据服务器。本包不提供或宣称公开逐题原始重放；实现代码和配置不属于本次新增发布范围。

正式包的固定引用为`tag:round16-20261130-summary-v1`；tag沿用阶段起始日期，报告记录实际完成日期。包内精确字节SHA与Git按LF规范化后的正文SHA分别记录，换行不同不视为实验结果变化。此前中期提交、tag和release保留，最终结论及阶段范围以本包为准。
