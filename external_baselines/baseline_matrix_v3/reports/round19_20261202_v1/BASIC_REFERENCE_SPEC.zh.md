# Matched Basic v2：沿D打包、无N补齐与自身校准

2026-12-02。此文替代MATCHED_BASIC_HISTORY_AND_SPEC.zh.md中关于Basic物理索引布局、尾word与价格的准备提案；原文保留，不覆盖历史。历史结论不变：旧普通双Lloyd基础存在，但未找到当前C完整合同下的统一Matched Basic结果。本轮仅使用这一个Basic整体参考。本文保留原冻结规范；当前执行状态与质量结果见REPORT.zh.md及EVIDENCE_MATRIX.zh.md。

## 1. 分组与打包是两个独立轴

Basic_Lloyd1_KV_AllChannel仍对每layer/head/channel的真实N个视觉值做三轮Lloyd，K/V都采用普通两质心，无WHT、方向书、行norm或行gain。

Lloyd分组沿N；最终1bit assignments转成每token沿D128打包，每行四个int32。任意真实N均可精确保存，所以不需要沿N补word或加入ghost token。每个axis/layer/head的payload为16N B，两个轴112个head共3584N B。原v1的ceil(N/32) payload公式仅为已退役规划，不作为当前Basic费用。

新实现为baseline_matrix_v3/code/round19_basic_codec_v1.py和round19_basic_attention_v1.py。原CPU与42case CUDA组件准入不等于任务质量结果；完整模型、自身400步训练及任务结果以本轮主报告为准。

## 2. 本身的校准语义

三张[28,4]参数分别为log_gK、log_gV、u；初始值全0，对应gain1/offset0，不读取或复制C的f0数值。所有参数最多336个，主干权重冻结。

设原Lloyd Half字段为m、s，float解释的c=m+s/2。K整值缩放的实际字段是

`sK' = Half(float(sK) * gK)`；`mK' = Half(float(mK) * gK)`。

V沿当前Basic已冻结fold_metadata表达式：

`sV' = Half(float(sV) * gV)`；
`mV' = Half(gV*mV + (1-gV)*cV + u*gV*sV)`。

这里最终minimum的内部表达采用原字段的FP32乘加再落Half，不擅自替换为其它历史fold的舍入顺序。校准surrogate直接调用同一fold_metadata，真实生产前向也调用它；保留独立Half边界。残差每次相对于当前实际基底重编码，K/V都以原生目标为准，不能校准后沿用身份factor时的残差码。

同样校准机会指同模型原校准来源、原native teacher最多8token、400步Adam(lr0.003)、0.01参数L2、相同允许参数量。它不是同数值f0，也不是只执行400次forward而没有backward。

## 3. 当前完整费用

N为真实逻辑视觉token数，s为实际depth0 axis/layer/head槽数。报价按实际张量：

|字段|字节|
|---|---:|
|双轴1bit row-packed索引|3584N|
|双轴每channel Half scale/minimum|114688|
|一份原视觉位置图|8N|
|s个native sign＋Half alpha槽|18sN|
|int32[28,2,4] lookup|896|
|336个FP32自有校准参数|1344|
|原224项uint16全序|448|
|policy＋format|5＋4|

因此M1为`B_Basic=(3592+18s)N+117385`；M2在此基础上另计原生共同mRoPE字段8B。与同s的M1 C参考式比较，净差为`448N−56320`，对当前N≥256为正。相同N下理论最多可用这些差额再购买整stage：N256/1280/1792分别12/22/23个；真正新增个数还依赖C已选槽、原rank剩余合法head、cap及整数取整。

当前codec实际先保留C已有的具体stage集合，再从完整原ranking中跳过已选项追加，按同一真实C cap取可负担数量；不是把不一定等于C当前覆盖的rank前缀误当原C集合。K/V stage数、added stages、实际bytes及slack都由真实owner核验。

## 4. 校准来源与从零复现准备

M1原samples是TrajKV/configs/a2/next_cal32_independent_questions.json，137385B，SHA b615cd5eff5a4fc3d039a3db98f5f76e2eaec8e9c8020942885096691af36a48：实际83个case、32个image_id。原producer为code/a2/calibrate_direction_metadata.py，原config为metadata_followup_v1_s0_all_kv.json。旧schema有content/remote_images/hashes/questions，需保留其原prompt构造，不直接套普通开发输入的question字段；GT不进入f0。

M2原calibration32_inputs.jsonl在matrix/results/round14/calibration_sources_v2/，SHA e11e5ebdf492f2b37e99da9c3a66ce6336831f8d0d262bf2a38c228a74d37096；同目录CALIBRATION_SOURCE_MANIFEST_v2.json SHA d0c435f2c1dfdb5c88bc581606cac71dd3c71c6f6c0ab1de46120a30f5967a38。原config M2_OWN_F0_FIT32_v3.json SHA134092dc…绑定32来源（Info16/Text8/Doc8），原producer为round15_m2_fit_f0_v3.py。

Basic校准保留完整模型真实packed前向，dense local surrogate只提供导数；保留新question/teacher-history文本KV的梯度，冻结inference cache的detach规则不作修改。参数与residual需每步一致；独立记录teacher生成、真实suffix forward、backward、所有层packed输出恒等检查及最终新factors身份。实际执行与结果以新run收据为准。
