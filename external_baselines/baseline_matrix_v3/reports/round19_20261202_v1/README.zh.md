# Round19：最终中档方法、设计归因与独立确认

本轮冻结的方法为 **C_final_VID_C_mid_v1**，原始实验臂为`C_V_Identity`。它保留全部视觉位置、K表示、静态ranking、原残差覆盖与完整owner格式，在V侧使用原生目标重新编码，移除活动V仿射。K仍继承原联合336参数代理校准；896B兼容槽仍计费，不宣称免校准、112参数重训或省去这些存储。

验证范围为 **M1 InternVL3-8B、M2 Qwen2.5-VL-7B**，采用完整原FP16模型、真实packed读取、原生位置及EOS64。两模型的独立Info/Text确认均通过原NI规则，最终VID底座上的六项桥接比较通过其完整Holm家族；准确结果、区间、范围与限制见主报告和对应表。方法简化不是宣称所有域都提升，也不把组件差值相加解释全部优势。

## 阅读导航

|文件|内容|
|---|---|
|[REPORT.zh.md](REPORT.zh.md)|本轮新增工作、实际结果、结论与限制|
|[METHOD.zh.md](METHOD.zh.md)、[METHOD_IDENTITY.json](METHOD_IDENTITY.json)|最终方法数学、数值身份及冻结范围|
|[DESIGN_PRINCIPLES.zh.md](DESIGN_PRINCIPLES.zh.md)|由控制支撑的设计原则与适用边界|
|[EVIDENCE_MATRIX.zh.md](EVIDENCE_MATRIX.zh.md)、[FINAL_CONTEXT_PAIRED.csv](FINAL_CONTEXT_PAIRED.csv)|原C-reference证据及最终VID底座的直接桥接，分别保持身份|
|[VALUE_INTERACTION.csv](VALUE_INTERACTION.csv)|原C-reference四角开发面板的V仿射×V残差交互；不是最终方法的独立NI|
|[COST_RECOVERY_ALTERNATIVES.csv](COST_RECOVERY_ALTERNATIVES.csv)|原C-reference两种真实费用回收替代：实际owner、质量与同cap配对统计|
|[NI_AND_DOC.csv](NI_AND_DOC.csv)|独立确认与已观察Doc安全guard，区别来源角色|
|[CALIBRATION_RECIPE.zh.md](CALIBRATION_RECIPE.zh.md)|原校准、ranking、完整费用及最终方法继承关系|
|[STATISTICAL_PROTOCOL_CURRENT.zh.md](STATISTICAL_PROTOCOL_CURRENT.zh.md)|当前指标、来源配对、种子、家族与原NI界|
|[EXTERNAL_PROTOCOL.zh.md](EXTERNAL_PROTOCOL.zh.md)、[EXTERNAL_QUALITY_STORAGE.csv](EXTERNAL_QUALITY_STORAGE.csv)、[EXTERNAL_PAIRED.csv](EXTERNAL_PAIRED.csv)|现有外部方法适配差异、实际质量—存储工作点及配对不确定性|
|[GQA_COMMUNITY_CONTEXT.zh.md](GQA_COMMUNITY_CONTEXT.zh.md)、[GQA_COMMUNITY_QUALITY.csv](GQA_COMMUNITY_QUALITY.csv)、[GQA_COMMUNITY_PAIRED.csv](GQA_COMMUNITY_PAIRED.csv)|社区GQA主三问、第四问及完整机制控制，含未支持强主张的结果|
|[BASIC_REFERENCE_SPEC.zh.md](BASIC_REFERENCE_SPEC.zh.md)、[FIELD_STORAGE_SCALING.csv](FIELD_STORAGE_SCALING.csv)|合理简单参考的原规范与完整字段费用通式；公式不作新实测|
|[RECENT_COMPETITORS_PREPARATION.zh.md](RECENT_COMPETITORS_PREPARATION.zh.md)|MixKV/OSCAR等主来源和接入条件的静态储备；未纳入本轮或已冻结Round20 GPU矩阵|
|[REPRODUCTION_CREF.zh.md](REPRODUCTION_CREF.zh.md)、[REPRODUCTION_VID.zh.md](REPRODUCTION_VID.zh.md)|两个profile各自的新oracle与干净独立进程真实GPU匹配|
|[COUNTS.json](COUNTS.json)、[RETENTION.zh.md](RETENTION.zh.md)|正式、技术、复用、失败/退休计数及服务器证据留存|
|[NEXT_STEPS.zh.md](NEXT_STEPS.zh.md)|已准备的Round20范围及仍需适配、准入和执行的部分|

## 必须保持的方法和评测身份

**本次最终冻结只覆盖C-mid。** 历史C-low/C-high、既有四域fixed500及R17系统结果继续属于C-reference，不能改名为VID的新主表或服务结果。当前外部及社区GQA表里的C-reference也保留原标签；真正已生成的VID结果可在逐项合同一致时复用，其余迁移由下一阶段完成。

完整码率包含payload、行gain、图像中心、残差、lookup、位置、码本及参数等实际storage，随真实N与离散槽数变化。平均bit不是逐例硬cap；同cap与同实际字节分别标明。KIVI两档比C使用更多实际字节，不能把它们当等bit胜负；FP16逻辑视觉区域费用与独立压缩owner分配也有不同范围。

GQA只使用固定社区exact-match合同；Info/Text/Doc沿原冻结指标。开发128/256、最终来源确认、Doc旧源guard、科学oracle控制、技术fixed32与真实自由回答分别标记。两模型共享来源、同图多问和重复视图不增加独立来源数。早期Basic规范是原方法合同，当前完成状态与任务结果以本轮报告和证据矩阵为准。

## 公开范围与复现边界

公开材料只包含方法、协议、模型/数据范围、小型聚合结果与资源表、结论、留存身份及下一步。没有实现源码、运行配置、私聊、原图/权重、逐题问题/答案/模型回复、tokens/logits/PT或连接信息。自包含小实现包的本地/服务器交付不等于已经公开代码；不宣称可从公开包逐题重放全部原始结果。

干净复现指相同已安装环境中的新隔离进程，验证原生位置、真实字段/别名/费用、完整词表、固定历史与EOS；不等于新环境安装、从零重做校准或速度收益。GitHub实际commit/tree、小归档成员SHA与历史保留，由最终发布核验记录确认，本页不提前声明上传成功。
