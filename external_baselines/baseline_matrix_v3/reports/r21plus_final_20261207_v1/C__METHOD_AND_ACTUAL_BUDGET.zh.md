# C：2.10 BPE容量与精化覆盖交换的实际定义

标准mid仍为`C_final_VID_C_mid_v1`，冻结SHA256 `d29b1d5e058e51431c0f906a28a42630fb89cdef9b450f48c66f1fc3067e86ee`；C的两支高预算profile不替换它。模型仍为M1 InternVL3-8B和M2 Qwen2.5-VL-7B，完整原生模型/文本KV均FP16，28层、4 KV-head、D128。每域原固定面板128题，两支共2,048条新正式回答；同题mid共1,024条历史精确评分复用，未生成新mid回答。

## 同cap的两种投资

令E=2LhDN，逐源完整cap精确为`floor(21E/80)`，即`floor(2.10E/8)`。N为原生真实视觉长度，不padding、不删源；包括native mRoPE的M2额外8 B。

| 配置 | 基础码流 | 预算内动作 |
|---|---|---|
| R-2.1 | K/V均G4_16；每128维行每轴32个4bit索引，即16 B | 原冻结独立排序，保留合法43保护，买入cap内最多depth0单级残差；每单元18N B |
| K256-2.1 | 仅K换生产G4_256，每行32个真实uint8索引，即32 B；V保留G4_16 | 每视觉元素平均增加0.5 BPE的K基础索引，并支付完整额外2048 B生产书及format额外4 B；余款按同一冻结排序购买单级残差 |

共享书不是只付2048−128 B：原G4_16仍用于V；K256另存完整2048 B，两个真实book与lookup/参数/位置和完整owner均计费。既有fK、V identity、数据、位置和评分保持；K的nearest索引、norm-match gain及受影响native-target残差合法重编码，保留normHalf→fK→Half两次边界。V基础表示保留，但选中V残差覆盖会随余款变化。

两支使用**同一个逐题cap**，不是逐题相同实际字节。整数槽余量、固定表和实际N导致费用不同，完整数据保留signed byte/BPE差，禁止虚拟padding补成等费。2,048条结果均未超cap；每条再加一个合法单级单元都将超cap。逐域真实N、K/V覆盖和剩余整数预算见[C费用与覆盖](C__C_BUDGET_AND_COVERAGE.csv)。

## 数值书和读端身份

生产G4_256文件SHA256为`9d3ad3683cf6888c30f3c8ba9c6dd0d4dbcf40106a34567d578479245e7309ae`，其精确Half数值SHA为`b50a125fd8015a7e735f18f06671aa0ce0e57f995969a66fd026bdd197b1b29e`；部署G4_16 Half数值SHA为`6c3d65d504fb16c40c789a89f7bef491df49f7f9de4171fc264ddd9a259613cc`。不将E1诊断书或离线代理书冒充这里的生产书。

两本书不是嵌套码字集合，码字几何也变了。K256与R还交换了K和V精化覆盖。因此这个实际预算比较回答“全位置更大K基础码与更多局部残差覆盖如何取舍”，**不是纯cardinality的单变量因果实验**，也不保证逐源重建误差或任务质量随字典增大单调。

正式运行前已完成原生源、独立重建、真实8bit块索引、全层packed reader、storage union和逐题cap技术准入；当前本目录只投影已有CPU正式评分和预算闭合，不执行新模型、训练、统计或GPU。完整生产程序图和书SHA保留于原聚合JSON。全模型速度/服务吞吐不是本实验的测量对象。

## 生成与统计合同

四域各128共享来源面板，greedy EOS、64-token cap、完整问题后缀及原native位置/mask不变。Info/Doc沿冻结ANLS，Text沿十标注共识，Chart沿relaxed评分，原输出不重写。两模型原始parser记录一并公开，未定义的parse failure数保持null，不补成0。

区间沿原20,000次、seed20261205的共同parent/image来源簇bootstrap；每模型512簇，四域等权宏直接在每个共同draw中计算。全部区间是预定描述性95%区间，不新增p值、多重检验、等价或非劣结论。跨模型同图不增加独立n。固定500早已观察过，未来即使扩到它也不能改称新的盲测确认。
