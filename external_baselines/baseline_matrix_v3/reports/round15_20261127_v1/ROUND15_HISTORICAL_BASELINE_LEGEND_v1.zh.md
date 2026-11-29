# Round15 历史参照的实际方法合同

本表说明四域500题比较中复用的历史配置。51项是“方法标签×数据域”的已测结果，共16个不同标签，并非51个独立算法。Info、Doc、Text、Chart分别有11、13、15、12项。每项均对应同域原有500题及来源簇；本轮在服务器上用冻结评分合同重新计分，不新增这些历史方法的推理。

下列reader、作用范围及多数参数来自保留证据中的实际 `method_contract`；P_best的selector与码本参数另由冻结配置及其匹配的selector源码核对。表中的实现点不能替代原论文完整方法的复现结论。所有合同的信息条件均为 `query_unknown`。未测的“标签×域”组合留空，不用相近配置改名补齐。

|历史标签|已测500题数据域|实际方法ID或定义|关键参数与reader|合同作用范围|
|---|---|---|---|---|
|FP16|Info、Doc、Text、Chart|`F_native_split`|原生FP16分割前缀参照|原生参照|
|R7low|Info、Doc、Text、Chart|`TrajKV_R7_K1_gtcond43_v2`|冻结K1、43残差槽分支|visual|
|R7high|Info、Doc、Text、Chart|`TrajKV_R7_K2_cond_v2`|冻结K2高预算分支|visual|
|R|Info、Doc|`TrajKV_R12_R_G8matched`|冻结同cap R；逐N残差预算|visual|
|matrix:K2_R0|Doc、Text、Chart|`KIVI_style_K2V2_g128_R0`|bits=2，group_size=128，residual_length=0；`triton_packed`|visual|
|matrix:K4_R0|Text|`KIVI_style_K4V4_g128_R0`|bits=4，group_size=128，residual_length=0；`triton_packed`|visual|
|matrix:K2_g32R32|Info、Doc、Text、Chart|`KIVI_source_example_K2V2_g32_R32_visual`|bits=2，group_size=32，residual_length=32；`triton_packed`|visual|
|matrix:C1_bias32|Info、Doc、Text、Chart|`CalibQuant_visual_FP32Affine_Text32_v2_1bit`|`CalibQuantFP32AffineTextAdapter`，bits=1；`upstream_triton`|visual|
|matrix:C2_bias32|Info、Doc、Text、Chart|`CalibQuant_visual_FP32Affine_Text32_v2_2bit`|`CalibQuantFP32AffineTextAdapter`，bits=2；`upstream_triton`|visual|
|R13:CalibQuant_visual_FP32bias_1bit|Text|`CalibQuant_visual_FP32bias_1bit`|不同的 `CalibQuantFP32BiasAdapter`，bits=1；`upstream_triton`|visual|
|matrix:E_r0888|Doc、Text、Chart|`PyramidKV_visual_drop0p888_unknown`|compression_ratio=0.888，window_size=64，kernel_size=5，beta=20，num_layers=28|prefix|
|matrix:E_w8_drop0888|Info、Doc、Text、Chart|`PyramidKV_visual_W8_drop0p888_unknown`|compression_ratio=0.888，window_size=8，kernel_size=5，beta=20，num_layers=28|prefix|
|matrix:E_w8_drop091875|Info、Doc、Text、Chart|`PyramidKV_visual_W8_drop0p91875_unknown`|compression_ratio=0.91875，window_size=8，kernel_size=5，beta=20，num_layers=28|prefix|
|matrix:OT_Hmix12|Info、Doc、Text、Chart|`OT_Hmix12_OnlyTerp_MSE_QJL0_visual`|bits_regular=1，bits_outlier=2，mixed_precision=true；`torch_materialize_fp32_reference`|visual|
|matrix:OT_Hmix23|Info、Doc、Text、Chart|`OT_Hmix23_OnlyTerp_MSE_QJL0_visual`|bits_regular=2，bits_outlier=3，mixed_precision=true；`torch_materialize_fp32_reference`|visual|
|P_best|Text|`TrajKV_R13_Pbest_lowcap_v1`|冻结的单一image-only策略；importance_diversity selector，selector_seed=0，G4_256 key book|visual|

`K2_R0`是g128/R0技术锚点，不能写成g32/R0；它没有Info500结果。g32/R32是另一组有残留窗口的source-example配置。质量、物理字节与速度记录均须保留这个区别，不能用其中一组的速度支持另一组的质量行。最终质量—字节比较同时保留已测g128/R0与g32/R32，避免只选字节更大的参照。

`C1_bias32/C2_bias32`与单列的R13 `FP32bias_1bit`使用不同适配器，不能合并。PyramidKV的64与8窗口也分别保留；表中直接列出实际 `compression_ratio` 参数。OnlyTerp两点使用显式FP32 materialize参考reader，不能据其压缩owner字节推断packed读取速度或完整TurboQuant实现的性能。

P_best是在Text64开发结果后、对应500题输出前冻结的单一配置，不是按题选择的oracle。其500题仍来自已观察benchmark。历史R只有Info/Doc500；Round15新补齐的R Text/Chart500另列为新运行，不混入这51项历史结果。

历史结果保留原实际视觉owner收费，不用新格式公式改写；其质量运行计时也不替代本轮受控计时。每域评分与配对均使用同一原始输入/参考答案身份，缺失组合不产生质量均值。逐题材料、预测、参考答案、模型张量与原图留存服务器。

本表由51份合同元数据生成。47项合同位于直接proof字段，R Info/Doc、P_best及单列R13 CalibQuant的4项合同来自嵌套来源proof或分片；同一历史组内各分片合同一致。

|小型身份锚点|SHA-256|
|---|---|
|保留历史CONTROL_BANK500_v3|`1001295d6399574af939ebca754bb082a8bdf4c2924ec511deb23f28e9588301`|
|51项合同元数据v2|`99d180e68fc88ce30389f3387334da65c07fd9c52328e033cea963cd07077c95`|
|P_best冻结配置/selector参数身份核验|`d1e9647bfadb2cb2cf52a392792ce8c5a2f3c40b04012b09a11154be51f20b3b`|

合同元数据只含方法定义、标签、数据域和来源字段位置；没有逐题内容。本表与元数据不构成完整原始重放材料的公开交付。
