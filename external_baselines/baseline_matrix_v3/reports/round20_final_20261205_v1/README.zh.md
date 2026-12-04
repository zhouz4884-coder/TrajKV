# Round20：冻结C-final的完整结果

当前方法为 `C_final_VID_C_mid_v1`（VID，中档），冻结SHA256 `d29b1d5e058e51431c0f906a28a42630fb89cdef9b450f48c66f1fc3067e86ee`。旧C-ref、R7及其low/high保留历史身份。

建议从[最终四表](ROUND20_FINAL_FOUR_TABLES_v1.zh.md)和[研究报告](REPORT_ROUND20_FINAL.zh.md)开始，再读[三模型方法、校准和预算](CFINAL_METHOD_AND_CALIBRATION_THREE_MODELS_v1.zh.md)。

| 内容 | 本轮实际范围 |
|---|---|
| 四域质量 | M1 InternVL3-8B、M2 Qwen2.5-VL-7B、M3 Qwen3-VL-4B；Info/Text/Doc/Chart各500题。M3原生BF16 |
| 通用任务 | M1/M2各MathVista1000和MuirBench800，四方法 |
| 同图多问 | M1/M2各GQA256图×4问、Doc202来源×3问，五方法 |
| 机制控制 | M3额外Info128/Text128；256新控制回答＋256精确VID复用 |
| 实际服务 | M1 Doc64×4问×四方法×三seed＝3072请求，768 MiB持久＋256 MiB活动 |
| 长回答 | 两模型全1000题8192敏感性，明确自然EOS和删失，主表保持1024 |

新增正式质量回答27,680条，服务3,072次；技术、校准、失败、长回答扩展和历史复用另列。[计数清单](ROUND20_COUNTS.json)不把这些角色混成一个总数。

主表的格式为“分数×100／实际平均视觉bit/元素”。C-final的中档不是每题严格相同bit上限；完整owner、共享池边际、活动状态和进程峰值分开。Comm的共享固定费用与边际格式费用见[共享费用说明](TABLE4_SHARED_COST_CONTRACT_ADDENDUM_v1.zh.md)。未测格和NOT_PLANNED按冻结合同保留。

C在相近费用KVzip对照上取得多个领域及多问收益；M3 Chart仍低于较高费用KIVI，Muir区间跨0。服务全程吞吐约1.43×FP16，热阶段约2.78×，同时有质量、冷Q1 TTFT和TPOT代价。详细协议见[评测合同](EVALUATION_PROTOCOL.zh.md)。

此目录仅含轻量方法说明、报告和聚合表。原始逐题问题、参考答案、模型回复、token/logits、图像、权重和私有张量不随包发布。服务器留存范围及元数据核验见[留存说明](RETENTION_AND_EXECUTION.zh.md)。精确文档包字节SHA、Git LF正文身份、固定content_ref及成员清单以发布清单和release说明为准，不宣称公开逐题原始重放。

[下一步](NEXT_STEPS.zh.md)聚焦既有证据的论文组织，本轮不自动启动新的模型、数据集、压缩算法或系统研发。
