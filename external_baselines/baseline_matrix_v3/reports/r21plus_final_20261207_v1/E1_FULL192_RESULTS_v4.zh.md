# Round21：全192来源E1局部表示与读端诊断

原全192来源、337目标×三模型的linked-source统计已实际通过。本页报告真实聚合值，未新增估计、区间、目标或自由生成；不代表Round21其它工作或发布已经完成。完整1011条scalar结果、四域、四域等权宏及适用的pooled区间全部保留于[干净JSON](FULL_PRECISION_E1_STATISTICS.json)和[长格式CSV](ALL_SCALAR_TARGETS_AND_CI.csv)。CSV含6066行：每个scalar的四域、宏及pooled位置均保留；原pooled为null的位置以空数值和`statistic_present=False`保留，未补0。正文显示六位有效数字，数据文件保留原精度。

## 范围与统计口径

M1=InternVL3-8B、M2=Qwen2.5-VL-7B，原生FP16；M3=Qwen3-VL-4B，原生BF16及own校准profile。三模型使用同64个预冻结父来源/图像问题面板，四域各16；形成192个模型—来源组合，独立抽样单位为64个父源/图像连通簇。λ、reader、capacity、residual覆盖各192，缺失/undefined台账为空。固定原生q、可见位置、text与native V的K-only误差诊断，与自由生成任务质量分开。读端验证使用实际压缩V输出作门，但本页KL仍是固定V的K-only score诊断。

全部原CI为20,000次、seed20261205的联动来源簇bootstrap，三模型共享每次源权重，保留跨域/模型协方差；不是对头、层、块或192组合独立重采样。它们是描述性边际95%区间，不是同时覆盖、NI、额外p检验或校准资产训练不确定性。正文若未注明，均为四域等权source-mean宏；全域SSE pooled另标。数值未乘100，KL用自然对数。

## 自然λ1：共享能量与位置误差

| 模型 | native rho [95% CI] |
|---|---|
| M1 | 0.539058 [0.535889, 0.542344] |
| M2 | 0.571464 [0.568949, 0.574081] |
| M3 | 0.515915 [0.511562, 0.520485] |

rho以原生坐标精确均值计算`N||mu||²/sum||k_i||²`，不由存储meanHalf替代。下表raw是原Raw-K+AffineMatched，centered是冻结final VID；比较费用/selected集合按原producer匹配。Drel按去掉公共误差均值后的位置SSE除原生去均值能量计算。

| 模型 | stage | raw Drel | centered Drel | raw−centered [95% CI] |
|---|---|---|---|---|
| M1 | base | 2.55877 | 0.401956 | 2.15682 [2.14187, 2.17285] |
| M1 | refined | 2.34266 | 0.282838 | 2.05982 [2.04577, 2.07479] |
| M2 | base | 4.63142 | 0.400593 | 4.23082 [4.17604, 4.28682] |
| M2 | refined | 4.46983 | 0.304967 | 4.16486 [4.10972, 4.22139] |
| M3 | base | 0.818378 | 0.378777 | 0.439601 [0.433899, 0.445548] |
| M3 | refined | 0.694 | 0.301683 | 0.392317 [0.387012, 0.397822] |

三模型base与refined的raw−centered差区间均高于0。上述几何使用实际local Half与H64 inverse；M3原生读cast另账，其refined差为0.392324 [0.387018, 0.397828]。这是一组实际局部误差差异，不是任务恢复量或跨模型统一损伤幅度。

## 自然λ1：真实refined读端的joint KL分解

| 模型 | 分解项 | raw | centered | raw−centered [95% CI] |
|---|---|---|---|---|
| M1 | Bernoulli modality mass | 4.77271 | 0.0118293 | 4.76088 [4.24996, 5.28242] |
| M1 | mV × conditional KL | 0.288318 | 0.0820973 | 0.20622 [0.200204, 0.21199] |
| M2 | Bernoulli modality mass | 4.65419 | 0.00977641 | 4.64441 [4.39884, 4.89187] |
| M2 | mV × conditional KL | 0.184292 | 0.0732259 | 0.111066 [0.106475, 0.115567] |
| M3 | Bernoulli modality mass | 0.2923 | 0.0269239 | 0.265376 [0.257092, 0.274037] |
| M3 | mV × conditional KL | 0.144948 | 0.0846545 | 0.0602934 [0.0583282, 0.0624143] |

两项差的宏区间均高于0；第二项是逐query先匹配相乘的`mV*KL(pi||pi_hat)`再聚合，不能用两个汇总均值相乘，也不能用未加权`KL_conditional`替代。GQA query组先回到所属KV-head，再按合法head/层归并到来源。

这里的实际观测范围仅λ1 refined：output-verified instrumented source-clone的masked logits，对matched native-K score-operation reference；不是native SDPA内部或原地生产logits捕获。base的KL仅保留独立ideal/typed operation reference，不能升格为base读端观测。oracle公共shift只验证分解恒等式，不是部署修复或新方法。

## λ干预：理想定义与实际舍入边界

| λ | M1 base raw−centered Drel [95% CI] | M2 | M3 |
|---|---|---|---|
| 0 | 3.50209e-09 [-3.50225e-08, 4.41123e-08] | 6.31387e-09 [-4.5455e-08, 5.89364e-08] | 3.38491e-08 [-8.84728e-08, 1.56136e-07] |
| 1 | 2.15682 [2.14187, 2.17285] | 4.23082 [4.17604, 4.28682] | 0.439601 [0.433899, 0.445548] |
| 2 | 5.09301 [4.96873, 5.21926] | 9.54944 [9.27765, 9.8269] | 1.32921 [1.31353, 1.34569] |
| 4 | 10.8042 [10.1099, 11.5078] | 19.3173 [18.4365, 20.23] | 3.44905 [3.41171, 3.48829] |

在这四个预定实际点，λ0的差区间均跨0，λ1/2/4的差依次变大；这不建立连续λ单调定理，也不表示centered完整K/attention不变。实际非1输入为`cast_native_dtype(lambda*mu64+delta64)`后真实重编码；λ1直接复用原生输入，不重cast。所有base/refined、readcast及pooled目标仍完整保留。

原producer还定义固定零均值delta的ideal FP64/FP32 λ面板，但它没有独立的337 target，本次获准的聚合文件没有该面板target CI。本报告不补造其数值/CI，不把实际Half/BF16路径改名为理想面板。理想约束、实际源cast、local舍入和读cast必须分别解释；λ≠1没有新增自由生成。

## 既有理想FP64/FP32 λ面板：无新增CI的实际描述值

原有48个series的9,216个source值已从闭合sufficient-statistics按registry物理行号连接导出，三模型每域均16来源，无缺行/None。没有读取单位张量或重算reference，没有增加337 targets、CI或检验。公开文件`IDEAL_LAMBDA_EXISTING_DESCRIPTIVE_POINTS.json`保留576个逐域点、144个四域等权宏点及完整覆盖；原source值和reduction计数留服务器。

下表为原有理想FP64 base面板的四域等权source-mean Drel，固定精确mean/delta、原book与规则。FP32面板的全部点也保留在JSON，仍不称实际Half/BF16编码或refined读端观测。

| 模型 | λ | ideal FP64 raw Drel | ideal FP64 centered Drel |
|---|---:|---:|---:|
| M1 | 0.0 | 0.401955283 | 0.401955283 |
| M1 | 1.0 | 2.558873165 | 0.401955283 |
| M1 | 2.0 | 5.499161621 | 0.401955283 |
| M1 | 4.0 | 11.223011135 | 0.401955283 |
| M2 | 0.0 | 0.400590594 | 0.400590594 |
| M2 | 1.0 | 4.631816719 | 0.400590594 |
| M2 | 2.0 | 9.946699652 | 0.400590594 |
| M2 | 4.0 | 19.699507960 | 0.400590594 |
| M3 | 0.0 | 0.378777236 | 0.378777236 |
| M3 | 1.0 | 0.818383081 | 0.378777236 |
| M3 | 2.0 | 1.708018872 | 0.378777236 |
| M3 | 4.0 | 3.828093408 | 0.378777236 |

这些已算参考点显示：λ0时两者相同；在固定delta的理想定义下，centered base的相对误差近乎不变，而raw在预定四点中增大。它们不构成连续λ单调定理，尤其不表示完整K、跨模态attention mass或自由答案不变。理想FP32、原生输入cast、local Half/实际读BF16差异继续分别保留。原337的实际路径CI与本无CI描述点不混合。

## G4_16与G4_256：同容量内raw/centered差中差

以下DiD固定为`(raw256−centered256)−(raw16−centered16)`。容量支路仅λ1、fK=1、base、无residual、固定q/V/text；256书为冻结的matched诊断书，不是生产2-bit codec。

| 模型 | 算术/重建路径 | Drel DiD [95% CI] | KL_Bern DiD [95% CI] | mV×conditional DiD [95% CI] |
|---|---|---|---|---|
| M1 | ideal_fp64 / ideal KL | -0.753094 [-0.763537, -0.743302] | -3.35496 [-3.76728, -2.95187] | -0.114754 [-0.120103, -0.109366] |
| M1 | typed_fp32 / physical Drel / typed KL | -0.7532 [-0.763639, -0.743413] | -3.35513 [-3.76755, -2.95174] | -0.114779 [-0.120137, -0.109387] |
| M2 | ideal_fp64 / ideal KL | -2.27613 [-2.3367, -2.21519] | -4.17169 [-4.45145, -3.88945] | -0.0651839 [-0.068908, -0.0613666] |
| M2 | typed_fp32 / physical Drel / typed KL | -2.27615 [-2.33674, -2.21521] | -4.17081 [-4.45087, -3.88872] | -0.0651538 [-0.0688639, -0.0613449] |
| M3 | ideal_fp64 / ideal KL | -0.233804 [-0.237242, -0.2306] | -0.125356 [-0.134734, -0.116008] | -0.0135698 [-0.0154488, -0.0116424] |
| M3 | typed_fp32 / physical Drel / typed KL | -0.233804 [-0.237241, -0.230599] | -0.125314 [-0.134689, -0.115941] | -0.0135604 [-0.0154322, -0.0116375] |

全部预定容量DiD的三模型四域等权宏区间均在0以下：该容量控制中raw−centered差在256书下较小。不能据此推断各点质量或误差随容量单调，也不能将跨容量碰撞率直接当同尺度失真。逐域并非全部区间排除0：例如M1 Chart未加权`KL_conditional`的ideal及两种typed参照DiD区间跨0；全部域、frame及pooled结果在数据中保留。typed operation reference仍不称生产读端KL。

## 自然λ1：充分证书的覆盖有限

下表读取原`lambda1_certificate_minimum_{block_row_coverage|whole_row_coverage}`，estimator均为`paired_source_mean`，四域等权宏。`minimum`是既定两种距离上界的逐点较小值；strict条件只在相应4D块方向落入共同均值方向winner的Voronoi充分区间时给出赋码证书。block覆盖统计token×4D块比例；whole-row覆盖要求同一token全部32块同时满足。它们不是解释掉的误差比例，也不是任务成功率。

| 模型 | strict block-row覆盖比例 [95% CI] | strict whole-row覆盖比例 [95% CI] |
|---|---|---|
| M1 | 0.05065972 [0.05045657, 0.05086780] | 0.00101353 [0.00097823, 0.00104953] |
| M2 | 0.07165283 [0.07120749, 0.07209987] | 0.00160462 [0.00136479, 0.00185638] |
| M3 | 0.03573713 [0.03542695, 0.03606563] | 0.01550785 [0.01516816, 0.01585170] |

自然点block覆盖约为5.07% / 7.17% / 3.57%，whole-row更低，为0.10% / 0.16% / 1.55%。因此这组充分证书保守，只覆盖有限的自然位置，不能作为全部实测碰撞、Drel或任务损伤的充分解释。没有理想赋码违例支持的是已覆盖条件内的数值一致性，不能用它或actual/ideal索引接近替代“覆盖充分”。证书限base理想赋码参考，实际Half/BF16边界和refined结果另账。其余λ、其他bound与posthoc控制仍全部保留，不因覆盖低而删表。

## Sign refinement：理想比例、实际舍入与是否部署

下表为**全域SSE pooled**的after/before比例，数值为点估计；每项原CI完整见JSON/CSV。列间重建frame分别标明，不将它们当作同一个source-mean估计量。selected与unselected始终分组，不因反事实改善而改selected集合。

| 模型 | 轴 | 组 | ideal rotated | actual Half rotated | native physical | native readcast | 实际deployed readcast |
|---|---|---|---|---|---|---|---|
| M1 | k | selected | 0.328026 | 0.328026 | 0.328026 | 0.328026 | 0.328026 |
| M1 | k | unselected | 0.32976 | 0.32976 | 0.32976 | 0.32976 | 1 |
| M1 | v | selected | 0.333197 | 0.333197 | 0.333197 | 0.333197 | 0.333197 |
| M1 | v | unselected | 0.333135 | 0.333135 | 0.333135 | 0.333135 | 1 |
| M2 | k | selected | 0.326305 | 0.326306 | 0.326306 | 0.326306 | 0.326306 |
| M2 | k | unselected | 0.332163 | 0.332163 | 0.332163 | 0.332163 | 1 |
| M2 | v | selected | 0.333117 | 0.333117 | 0.333117 | 0.333117 | 0.333117 |
| M2 | v | unselected | 0.333185 | 0.333185 | 0.333185 | 0.333185 | 1 |
| M3 | k | selected | 0.329256 | 0.329256 | 0.329256 | 0.329261 | 0.329261 |
| M3 | k | unselected | 0.335141 | 0.335141 | 0.335141 | 0.335147 | 1 |
| M3 | v | selected | 0.333218 | 0.333218 | 0.333218 | 0.333224 | 0.333224 |
| M3 | v | unselected | 0.333029 | 0.33303 | 0.33303 | 0.333035 | 1 |

理想逐行恒等式为`1-||e||1²/(128||e||2²)`；Half列含原alpha/refined舍入，native列再计真实物理重建及读cast。selected核实际sign/alpha/decoded字段；unselected的after是counterfactual，实际deployed仍base、比例为1。M3的readcast差另行保留，不能将原native张量整体降为Half。source-mean逐行比例与跨源SSE pooled不互换。历史0.3632、约1/3或高斯1−2/π参照都不是全codec下界。

## 128B书与几何fLS对原fK

三模型实际128B Half部署书数值SHA完全一致：`6c3d65d504fb16c40c789a89f7bef491df49f7f9de4171fc264ddd9a259613cc`。原16书与部署书逐模型匹配，唯一256 matched诊断书SHA和三模型原资产SHA保留在JSON；未公开拟合参数逐坐标。

| 模型 | 固定layer/KV-head坐标数 | Pearson [95% CI] | Spearman [95% CI] | source-mean continuous fLS [95% CI] |
|---|---|---|---|---|
| M1 | 112 | 0.127432 [0.118881, 0.135757] | 0.0174514 [0.0041935, 0.0387305] | 0.810859 [0.810837, 0.810881] |
| M2 | 112 | 0.0387648 [0.0150988, 0.0620282] | 0.032921 [-0.000410018, 0.0564544] | 0.811005 [0.81097, 0.811041] |
| M3 | 288 | -0.109408 [-0.111186, -0.107589] | -0.142157 [-0.154442, -0.130784] | 0.813708 [0.81368, 0.813737] |

M1为弱正相关，M2接近零的弱正相关，M3为负相关；M2 Spearman区间跨0，不把三者统一写成无相关。fLS以实际FP32 centered WHT为目标、`u=Half(template*实际pre-factor normHalf)`，与原teacher-KL fitted fK不是同一目标；不是双Half管线最优解或免校准证明。固定坐标的源均值先按域等权，再关联fK；CI条件于现有拟合资产，不重采head或训练资产。source-mean斜率、各域pooled能量比均值及全源pooled能量比另保留。原fLS×FP64分母roundtrip重建pool分子的边界与误差界也保留。

## 数据保留与结论范围

原数值检查通过计数为15,548,416，capacity检查为12,533,760；原异常flag原样保留，未报告非分离ideal assignment违例。所有337目标、全部三模型/四域/宏/适用pooled及CI未按方向删减。clean JSON仅剥除input job、源码锁、恢复内部细节和`fixed_head_means`中的逐坐标拟合值；没有单位/source-level明细、问答、任务逐题分数或张量。原始科学证据继续由项目盘留存，公开聚合不等于公开原始重放。

这组预冻结来源支持：自然共享能量存在；同费用Raw-K+AffineMatched与centered final VID在局部Drel和两项refined读端KL上有明确差异；容量改变其差异；sign实际舍入与部署身份可区分；几何斜率不等同于已拟合teacher因子。它们不单独证明任务质量提升、端到端恢复、任意分布泛化或全codec最优性。主表/固定格式归因/再投资承担各自独立的任务质量责任，不由本页局部诊断替代；不另命名预设机制，不开发新预测器或算法。

数据来源：Root已实际闭合的聚合artifact `E1_FULL192_LINKED_STATISTICS_ACTUAL_v2`；原文件2,151,006B，SHA256 `99d312d1cf8f868565e175f1a1d9b63770787860d2d9299c1cad8845942dec4e`。本文仅导出/舍入显示原聚合值，未读单位、PT、QA或其它私有结果，未重算CI、调用GPU或生成图。JSON中的GPU_calls/model_loads=0仅指原CPU统计消费者，不将上游技术前向或资产成本记为0。

补充版本说明：本v2仅把原337结果中已存在的弱证书覆盖明确写入报告；没有改JSON/CSV、目标、源数据、CI或数值程序。v1原件保留。理想λ既有source-mean面板已按原值完整导出，口径另列，不新增CI。
