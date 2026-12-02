# 理论口径与历史证据连接

本文给出读取损伤与覆盖分解的数学条件，并说明历史实验能够支撑的范围。精确恒等式、局部近似和真实答案证据分别处理；这些关系不推出最优 bit，不保证某个码本或分配规则必然提高任务分数。

## 1. 完整注意力的质量与内部竞争

固定一个 query head、原生文本 logits 和其余状态。视觉参考 logits 为 $z$，候选为 $z+\delta$；视觉条件分布为 $\alpha,\alpha'$，视觉总注意力质量为 $m,m'$。文本条件分布不变时，完整分布满足

$$
D_{KL}(P\Vert P')=D_{Ber}(m\Vert m')+mD_{KL}(\alpha\Vert\alpha'),
$$
$$
D_{KL}(\alpha\Vert\alpha')=\log\mathbb E_{\alpha}e^{\delta}-\mathbb E_{\alpha}\delta.
$$

共同偏移 $\delta+c$ 不改变视觉内部项，却会在未 anchor 时改变视觉相对文本的 mass，不能一般称为无害温度。令 $L=\log\mathbb E_\alpha e^\delta$，将候选视觉 logits 减去 L 后视觉分区函数恢复，故 $m'=m$，完整 KL 为内部 KL 的 m 倍。共同偏移在此构造下被消去，是 null 的定义。

## 2. F 是何种近似

令 $f(s)=\log\mathbb E_\alpha e^{s\delta}$、$\alpha_s\propto\alpha e^{s\delta}$。由于 $f''(s)=\operatorname{Var}_{\alpha_s}(\delta)$，

$$
D_{KL}(\alpha\Vert\alpha')=\int_0^1(1-s)\operatorname{Var}_{\alpha_s}(\delta)\,ds.
$$

在同一支持上所有 $\delta_i$ 有限，令 $R=\max\delta-\min\delta$、$v=\operatorname{Var}_\alpha(\delta)$，则

$$
v\frac{e^{-R}-1+R}{R^2}\le D_{KL}(\alpha\Vert\alpha')\le v\frac{e^R-1-R}{R^2}.
$$

推导利用 $e^{-sR}\le\alpha_{s,i}/\alpha_i\le e^{sR}$ 和方差的最小平方偏差表达。两系数在 $R\to0$ 时趋于1/2；$R=0$ 时方差与内部 KL 均为零。因此冻结特征 $F=mv$ 是 anchor 后完整 KL 二阶项的两倍，不是任意扰动下的精确 KL。逐 head 的范围界不能用平均 R 替代。

剪枝若把原正概率位置置为零，正向 KL 可为无穷，有限范围界不再适用；删掉这些位置再归一不是原完整分布的 KL。同元素 SSE 没有固定实际 query 投影后的加权方差，较小 F 也不保证后续词表 argmax 或答案改善。本轮 F 对 E 的冻结预测比较，是对指定任务损伤联系的经验检验，不能由恒等式替代；其平方损失改善单位为 score²。

上述状态是固定的实际 Half query、K/V 和文本经指定 Double 桥接的诊断状态。桥接恒等式不自动成为生产 Half reader 的位级等价保证。局部干预之后的模型状态按自由生成变化，后续 query 不再固定。

## 3. 有限三问的 G、R 与绝对覆盖

固定图像、层/KV-head 组、整数 k 和问题到来前的支持 $S_0$。令 $C_q(S)$ 为条件视觉覆盖，$A(q)=\max_{|S|=k}C_q(S)$。对于明确的未来问题分布，定义

$$
G_\infty=\mathbb E A(q)-\max_S\mathbb E C_q(S),\quad
R_\infty=\max_S\mathbb E C_q(S)-\mathbb E C_q(S_0).
$$

用 m 个问题得到 $\widehat G_m=\overline A-\max_S\overline C(S)$、$\widehat R_m=\max_S\overline C(S)-\overline C(S_0)$。它们非负，其和为逐问题同 k oracle 相对实际支持的平均覆盖 regret。另设 $U=1-\overline A$，则绝对缺口

$$
D=1-\overline C(S_0)=U+\widehat G_m+\widehat R_m.
$$

即使均匀注意力使 G、R 都为零，有限 k 仍可令 U 很大，故不能把 G+R 称作总缺失。conditional coverage 与 joint 视觉 mass 是不同量，必须分别标注。attention 支持并非语义证据定理，attention oracle 也不是任务正确率上界。

如果样本均值对该问题分布无偏，且 $S_0$ 事前固定，最大值的凸性给出

$$
\mathbb E\widehat G_m\le G_\infty,\qquad
\mathbb E\widehat R_m\ge R_\infty.
$$

有限问题的共享支持选择会产生覆盖乐观性。若新问题与支持选择独立且同分布，训练问题最优支持 $\widehat S_m$ 满足

$$
\mathbb E[\overline C(\widehat S_m)-C_{new}(\widehat S_m)]\ge0.
$$

这些是有抽样前提的期望关系，不能把三个固定 benchmark 问题上的小 G、大 R 外推成总体未知问题代价很小或所有损伤都来自 selector。输入哈希和第四问未参与选择不证明自然问题 IID；无放回有限池须声明其总体。单图训练—heldout 差可以为负。

## 4. 历史资产连接到什么，不能连接到什么

| 历史资产 | 已有事实与条件 | 对本轮的限定 |
|---|---|---|
| R2 方向×范数四臂 | V 固定 FP16、K 材料化时，真方向臂85.05、真范数臂66.49；范数相对双量化仍有15.46pp，且存在交互 | 支持区分方向与范数，不支持“范数无用”、解释比例或最终 packed C 的完整归因 |
| R4 V-only 确认 | 固定 K，128份新文档501问，V-only 87.729927 对86.005822，差+1.724106pp，原区间[0.544414,3.133033]pp、Holm p=0.0381596 | 旧编码、来源与评分合同；不加到最终 C 分数上，不当作当前 V-affine 控制的独立证据 |
| R15 表示与共同 donor 控制 | 共享 K/V Gaussian G4_16、行 gain/通道中心、相对原生 V 的合法残差及原容量约束 | 共同变化字段不能拆成单一原因；Cartesian 同费控制同时改变 K/V 共享书 |
| R16 最终 C 与费用合同 | 冻结 C-mid 及模型各自 f0/ranking、实际 N 预算和质量—存储前沿 | 任务竞争力不等于机制已被证明；本轮不改其码本、校准或档位 |

历史正文身份依次为 R2 `a9735b02…`、R4 证据汇总 `fc6a3089…`、R15 `53e01fb8…`、R16 `c430e034…`。它们是已存在的材料来源，不是新增推理或重放收据；本轮不重新传输其逐题记录。

当前 M1 V-affine identity 只关闭 $g,u$ 仿射，保留其余表示和费用，不能叫“删除 V 方向”。正式格式审计显示 C 相对该控制的 GQA 严格正确数差与大小写桶反向差在边际上抵消；这既不能证明对应逐题全因格式，也不足以将净严格差称为视觉事实恢复。Gaussian 与 Cartesian 的全源宏差区间跨零，不支持联合码本必要性。

## 5. 经验解释与数学解释的分界

正式 G 的整体增量预测收益和指定 native 局部干预任务效应未获主检验支持。F 相对 E 的受限预测结果说明查询加权损伤与本合同下的任务差存在更有用的联系，不能升级为普遍语义定律。原生 query 下更低的局部 V/output MSE 也出现任务点分更低的控制，说明局部距离、覆盖和自由答案要分别验证。

本轮使用真实紧凑支持、合法码流与完整费用控制这些联系，同时保留负效应、区间跨零、格式混杂和有限问题条件。teacher/native query、oracle、Double 桥接和捕获状态都是科研信息，不是编码未知问题时可免费使用的部署能力。

数学原文身份为 `122f630b…`，独立静态核验为 `507ed01b…` 对应的既有数学 peer 记录；精确版本指针列于交付收据。这里没有新增理论假说、统计指标或下一轮实验。
