# 四域关键设计：固定格式归因

冻结CoreKV final VID mid作为同题参照。新增Doc/Chart每模型每域128问、三控制，共1,536次真实回答；Info/Text沿R19最终VID同题结果精确复用。每模型四域共512问，来源重复按原父源/图像连通簇处理，不能将模型、控制臂或重复比较数当独立n。

三项控制分别检验K中心化表示的既定AffineMatched组合、逐行gain与自身拟合共享gain的差异，以及K残差读出的贡献。费用与格式均保持同一实际完整owner，关读或保留字段不是省字节实验。真实删字段后的同cap再投资见[独立报告](REINVESTMENT_RESULTS.zh.md)。

## 四域等权宏：CoreKV减控制

| 模型 | 控制 | 差值pp | 来源簇95% CI pp |
|---|---|---:|---|
| M1 | K未中心化＋AffineMatched | +48.0783 | [+43.9440, +52.2638] |
| M1 | own-fitted SharedGain | +5.0249 | [+2.8931, +7.3023] |
| M1 | KResidualOff | +5.9838 | [+3.5665, +8.4778] |
| M2 | K未中心化＋AffineMatched | +69.9769 | [+66.1962, +73.6424] |
| M2 | own-fitted SharedGain | +6.5455 | [+4.2114, +8.9731] |
| M2 | KResidualOff | +3.4393 | [+1.5937, +5.3862] |

区间直接取原四域联合bootstrap结果，没有相加或平均域区间。这是四域描述性宏，没有新增p/Holm或非劣家族。固定格式K中心化控制包含原AffineMatched与因子作用域语义，不能把整个任务差值独归为纯角度误差；E1的固定q/V/text局部干预另行隔离表示机制。

## 新Doc/Chart主族：每模型三项宏检验

| 模型 | 控制 | CoreKV−控制pp | 原两侧signflip p | Holm3 p | 0.05拒绝 |
|---|---|---:|---:|---:|---|
| M1 | K未中心化＋AffineMatched | +51.9776 | 0.00005000 | 0.00014999 | True |
| M1 | own-fitted SharedGain | +4.9422 | 0.00084996 | 0.00084996 | True |
| M1 | KResidualOff | +5.0456 | 0.00019999 | 0.00039998 | True |
| M2 | K未中心化＋AffineMatched | +78.5792 | 0.00005000 | 0.00014999 | True |
| M2 | own-fitted SharedGain | +6.9974 | 0.00014999 | 0.00029999 | True |
| M2 | KResidualOff | +2.7768 | 0.05774711 | 0.05774711 | False |

新族沿预定20,000次signflip/Holm3；旧Info/Text每模型三项主族完整保留，未合并成新四域检验。M2新Doc/Chart的KResidualOff Holm p约0.05775，按0.05不拒绝，不能借其它范围的正区间代替这个判决。旧Info/Text18行、Doc/Chart逐域与两域宏18行、四域六行及新族六行全部保留于[完整聚合数据](FOUR_DOMAIN_COMPONENT_ATTRIBUTION.json)，包括相反的域方向与跨零区间。

## 可支撑的设计结论

K中心化表示在这套最终方法与费用合同下具有很大的任务贡献；数学解释来自共享分量占用离散分辨率及实际相对logit/mass损伤，不能只凭任务消融断言唯一机制。逐行gain与K残差应按真实替代及数据范围判断，保留显著性、域差异和费用边界；逐行gain更贵是否值得，由同cap再投资实验补充回答。

本导出只复制已完成统计、反转明确的差值方向并统一显示精度，不新增bootstrap、推理、评分或候选。JSON保留原完整浮点和CSV字符串；科学对象均与实际聚合逐字段相同。原问答、预测、逐题分数和张量继续留服务器。
