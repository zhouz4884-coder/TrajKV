# Round20 进度 checkpoint：两模型四域 C-final 与已有外部参照

本 checkpoint 完成的子范围是 M1（InternVL3-8B FP16）与 M2（Qwen2.5-VL-7B FP16）各四域、每域原固定500问的 C-final 迁移、聚合对照表及完整视觉 owner 资源分布。它是进度发布；Round20 仍为 active，其他已授权实验继续推进，整个 Round20 研究与交付均未由此宣称完成。

两模型共有 **2,976 条新 GPU 自由回答＋1,024 条实际历史 VID 回答复用＝4,000 条 C-final 预测**，形成8个实际 C-final 单元。对照表保留80个合法质量点、20个原历史缺格和24个实际同题配对；未测格留空，未知原 seed 不补造。所有新 C 行唯一指向 `C_final_VID_C_mid_v1`，父方法冻结 SHA256 为 `d29b1d5e058e51431c0f906a28a42630fb89cdef9b450f48c66f1fc3067e86ee`，不把 C-reference、旧低/高档、R7、R 或 P_best 的结果改名。

- [完整对照与质量解释](R16_STYLE_PLUS_CFINAL_REPORT_v1.zh.md)
- [M1 长表](R16_STYLE_PLUS_CFINAL_M1_v1.csv)、[M2 长表](R16_STYLE_PLUS_CFINAL_M2_v1.csv)、[四域宽表](R16_STYLE_PLUS_CFINAL_WIDE_v1.csv)
- [24个实际配对](R16_STYLE_PLUS_CFINAL_PAIRED_v1.csv)、[聚合来源身份](R16_STYLE_PLUS_CFINAL_SOURCES_v1.json)、[原构建QA](R16_STYLE_PLUS_CFINAL_BUILD_QA_v1.json)
- [完整owner与码率分布](C_FINAL_RESOURCE_DISTRIBUTION_ANNEX_v2.zh.md)、[8格资源CSV](C_FINAL_RESOURCE_DISTRIBUTION_ANNEX_v2.csv)、[资源来源](C_FINAL_RESOURCE_DISTRIBUTION_ANNEX_SOURCES_v2.json)、[资源原构建QA](C_FINAL_RESOURCE_DISTRIBUTION_ANNEX_BUILD_QA_v2.json)
- [已发布冻结方法](https://github.com/zhouz4884-coder/TrajKV/blob/a9758800c9309e84f8d97e1765e205a0235ceb73/external_baselines/baseline_matrix_v3/reports/round19_20261202_v1/METHOD.zh.md)与[父阶段报告](https://github.com/zhouz4884-coder/TrajKV/blob/a9758800c9309e84f8d97e1765e205a0235ceb73/external_baselines/baseline_matrix_v3/reports/round19_20261202_v1/REPORT.zh.md)
- [公开正文身份清单](DELIVERY_MANIFEST.json)

四域沿用 EOS 最多64 token 的原合同，Info/Doc 为冻结 ANLS，Text 为 MMF 十票 accuracy，Chart 为 Pix2Struct relaxed accuracy。旧参照区间与当前20,000次区间分别标明；配对统计是实际同题来源簇结果，未以减均值伪造新配对。四域点均值不附宏置信区间。

资源附表说明名义1.55工作点和实际逐题bpe分布；1.55不是本合同的逐题硬cap。完整视觉 owner 费用包含规定的全部字段，既不等于 payload，也不等于整模型显存、allocator峰值或真实服务并发容量。质量与字节不能代替速度实测。

本 checkpoint 不包含 M3、MathVista、MuirBench、新 GQA 结果或服务结果，也不混入 EOS-first@8192 敏感性视图；这些范围由后续实际闭环材料另报。这里不从计划数或技术准入推导正式性能。

本包只含轻量聚合文档，不包含实现代码、运行配置、逐题问答/模型回复/差异、token/logits、私有张量、原图、权重、私聊或机器连接信息。大型原始材料留在项目数据服务器；本 checkpoint 不声称公开了逐题原始重放。

原 SOURCES/BUILD_QA 内嵌的 artifact SHA 保留原始构建文档字节身份；报告导出时修正历史公开链接，其导出正文 SHA 可能不同。请以 `DELIVERY_MANIFEST.json` 中分别列出的 `source_sha256`、`public_sha256` 与 `git_lf` 为准；Git按文本LF规范化，ZIP成员保留导出精确字节，二者差异不代表指标变化。固定 content_ref 使用本 checkpoint 的 tag，发布者须验证该 tag 指向实际交付 commit，独立远端回执另记不可变 commit content_ref。
