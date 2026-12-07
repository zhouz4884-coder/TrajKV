# R21.1+：零新增推理附录证据索引

以下是本阶段对已完成实验的CPU聚合与正式原文核验。它们不增加模型回答、改变标准mid、重选来源或改写原统计家族；新A/B/C与D的阶段完成状态由各自实际报告负责。

| 计划所需证据 | 本次实际完成 | 聚合入口与责任边界 |
|---|---|---|
| E1同64关联来源的真实差中差 | 21个自然λ=1对比×3模型＝63统计对象，324行分域/宏/pooled统计；原20,000共享来源权重SHA精确复现 | [结果](APPENDIX__E1_PAIRED_DID_RESULTS.zh.md)、[全精度](APPENDIX__E1_PAIRED_DID_FULL_PRECISION.json)。不能将两个边际CI相减，不伪造实际reader的未观测base臂。 |
| 原排序单位间/单位内差异与源切分稳定性 | M2/M3原32来源的成本矩阵和整个原排名精确复现；尺度标准化方差及16/16条件源切分bootstrap | [结果](APPENDIX__ORIGINAL_RANK_SOURCE_RESULTS.zh.md)、[全精度](APPENDIX__ORIGINAL_RANK_SOURCE_FULL_PRECISION.json)。不是新独立来源泛化，M1异种排序不混成同一C0−C1目标。 |
| R21.8四角与R21.6均匀coverage | 原六个配对宏CI精确复现，完整绝对Info/Text与两域宏CI补齐；原配对/交互与Holm保留 | [完整分数与区间](APPENDIX__ABCDU_COMPLETE_SCORE_INTERVALS.zh.md)、[全精度](APPENDIX__ABCDU_ABSOLUTE_AND_PAIRED_FULL_PRECISION.json)。四域的既有扩域另见[R21原归因表](FOUR_DOMAIN_COMPONENT_ATTRIBUTION.zh.md)。 |
| AltCal分域/宏及实际成本 | 已闭合512条替代校准回答与同题A；各模型Doc/GQA两域及直接联合宏均完整导出 | [质量](APPENDIX__ALTCAL_DOC_GQA_RESULTS.zh.md)、[全精度](APPENDIX__ALTCAL_DOC_GQA_FULL_PRECISION.json)、[实际计时](RESOURCE_AND_CALIBRATION_COST.zh.md)。不称四域宏，不以跨零作等价。 |
| 最新完整主表与合法码率端点 | 原88格/19比较保留；D后当前92格/20比较与完整费用另立身份 | [D当前主表](D__RESULTS.zh.md)；[原P0四域码率表](FOUR_DOMAIN_RATE_FRONTIER_P0_v1.zh.md)及[Info/Doc近预算端点](INFO_DOC_RATE_AND_MATCHED_COMPARISON.zh.md)仍为原合法快照；本阶段新增A点不能冒充原P0。 |
| 正式近邻与公平性 | GSRQ、NSNQuant、PatternKV、CalibQuant原文核验及版本/投稿身份区别 | [方法区别](APPENDIX__NEIGHBOR_METHODS_AND_FAIRNESS.zh.md)、[参考来源](APPENDIX__NEIGHBOR_REFERENCES_VERIFIED.json)、[实际编码/生成/评分/reader合同](APPENDIX__BASELINE_ENCODING_AND_EVALUATION_CONTRACTS.zh.md)。不把已知方向、归一化、残差或WHT写成首次。 |
| 各baseline真实字段、保护和rounding | 10个原实际owner例子覆盖7个非Core压缩配置；全部charged leaf→组件→完整owner零余差；另复用最终Core四个格式例子 | [完整账本](APPENDIX__BASELINE_COMPLETE_FIELD_ACCOUNTING.zh.md)、[全精度](APPENDIX__BASELINE_COMPLETE_ACTUAL_FIELD_EXAMPLES.json)、[Core](APPENDIX__CORE_FINAL_FIELDS_AND_REPRODUCTION.zh.md)。不是92格逐字段fresh GPU重测；原正式500全owner闭合责任保留。 |
| R19 Basic/Cartesian/VID非劣 | 最终VID−自身拟合Basic直接配对、历史C-reference Cartesian社区GQA与原独立NI精确复用 | [历史身份与范围](APPENDIX__HISTORICAL_REUSE_AND_PROTOCOL_BOUNDARIES.zh.md)。旧Cref不改名，旧NI不是Core−KVzip外部独立确认。 |
| R20最终VID服务/Q1–Q4及资源 | 原3,072真实事件、48个累计Q点、24个all/postfill视图和12组资源原样复用 | [计时可用性](APPENDIX__SERVICE_TIMING_AND_RESOURCE_AVAILABILITY.zh.md)。独立prefill/encode/decode时长未记录，保持null；不从TTFT相减造计时，不新跑系统。 |
| 可执行复现、精确资产与缺失成本 | 三原生profile的校准/encode/read/evaluate入口、Half书、asset/rank/环境SHA与既有clean边界 | [入口与字段](APPENDIX__CORE_FINAL_FIELDS_AND_REPRODUCTION.zh.md)、[完整原合同](METHOD_PROTOCOL_AND_REPRODUCTION.zh.md)。历史未记录完整GPUh为null，新A/C自身准入不由旧合同替代。 |
| 可选E来源审计 | 原R19面板与后续AltCal注册角色的CPU增量交集已核：M1无交集，M2有3个父源/原图交集 | [复用裁定](APPENDIX__R19_NI_INCREMENTAL_REUSE_DECISION.zh.md)。不授予新GPU准入、不删源改称盲测、不否定原R19当时NI身份。 |

配套CSV/JSON保留完整精度、原单位、来源承诺与实际元数据SHA。最初四个外部字段例子的子集投影仍保留，最终完整版本为10例账本，两者不增加实验数。所有未记录项与明确可选E/F/G不以0代替；没有因此启动新独立面板、交互臂或服务任务。

逐题问答、参考答案、预测、token/logits、张量、模型权重及大记录继续留在数据盘。公开材料只包含方法、协议、聚合、字段和统计，不宣称公开原始逐题重放。本文是附录整理交付索引，不是整轮A/B/C已完成或GitHub已同步的证明。
