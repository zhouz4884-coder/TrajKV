# 三模型中心化证据：仅最终VID的AffineMatched控制

**三模型在各自已测Info128/Text128、同格式/同完整费用、理想仿射匹配的双臂对照中，均支持中心化K编码的设计原则。** 这支持“补回理想共享仿射项仍不足以替代当前中心化表示”；不表示三模型都复现44pp，也不隔离纯方向损伤、全部共同量化误差或可相加解释比例。

## 合法对照与原统计

统一差值为中心化VID减`K_NoCenter_AffineMatched`，单位pp。域内每来源一问；下列区间和次数均复制原结果，未重新评分或bootstrap。Info/Text为原冻结ANLS/MMF十票指标。

|模型/native dtype|范围|n题/父来源|VID−AffineMatched pp [原95% CI]|原重采样|
|---|---|---:|---:|---:|
|InternVL3-8B / FP16|Info128|128/128|+49.6079 [40.8240, 58.2275]|20000|
|InternVL3-8B / FP16|Text128|128/128|+38.7500 [30.4688, 47.1094]|20000|
|InternVL3-8B / FP16|Info/Text等域宏|256/256|+44.1789 [38.1957, 50.1894]|20000|
|Qwen2.5-VL-7B / FP16|Info128|128/128|+70.7178 [62.9520, 78.0977]|20000|
|Qwen2.5-VL-7B / FP16|Text128|128/128|+52.0312 [43.5156, 60.5469]|20000|
|Qwen2.5-VL-7B / FP16|Info/Text等域宏|256/256|+61.3745 [55.6864, 66.9466]|20000|
|Qwen3-VL-4B-Instruct / BF16|Info128|128/128|+25.7322 [18.1006, 33.5121]|20000|
|Qwen3-VL-4B-Instruct / BF16|Text128|128/128|+11.3281 [5.9375, 17.1094]|20000|
|Qwen3-VL-4B-Instruct / BF16|Info/Text等域宏|256/256|未报告，留空|—|

M1的+44.1789pp是R19两域等权宏差，M2对应宏差是+61.3745pp。M3原PUBLIC_ATTRIBUTION仅给两域差值，不含宏差/宏CI，本矩阵保留空白。六个域内配对区间均在0以上；R19另外有每模型三项最终控制的宏Holm家族（本控制两模型原Holm p均0.0001499925），M3仅报告描述性分域ratio CI且没有p/NI/Holm判决，不能称同一联合显著性检验。

## 控制身份和实际协议差

|条件|M1/M2：R19最终VID上下文|M3：R20原生BF16控制|
|---|---|---|
|合法reference|`C_F_reference`已对真实`C_V_Identity`做字段/alias/费用及首词表/EOS零干预exact；不是旧Cref分数改名|`C_final`原始完整bank的同源回答exact复用256；控制新推256，技术4另计|
|理想仿射匹配|raw K赋码，原norm-Half再fK-Half；原Half中心槽改存`Half((1−fK)×mu_Half)`|同一规则按own L36/Hkv8/nativeBF16直接FP32移植，未把源整体降Half|
|f0/coverage/费用|原own joint336校准和排序/slot不变；原格式/完整owner费用相同，合法K native-target残差重编码|own864校准与576排序/逐N显式cap不变；相同真实N/完整owner，全部选中K残差合法重编码|
|V上下文|每个final-context单元都从native独立重建V及其残差，去活动V仿射；fresh Cref只作临时构造入口|已是native-V C-final底座，V code/gain/mean及V残差字节保持不变|
|来源与生成|固定开发Info128＋Text128；原FP16/EOS64；M1原8patch，M2原200704–1003520 pixels|各原fixed500的首128序号，非独立确认；nativeBF16/EOS64，65536–16777216 pixels|
|统计|域内父来源配对20k；两域等权宏20k；各模型原3项宏Holm家族|原图SHA/recorded-parent连通簇，实际256单题组件、无跨域组件；分域question-weighted ratio20k，无宏推断|

矩阵仅纳入真正`VID/F_reference − F_K_NoCenter_AffineMatched`，排除普通`K_NoCenter`、旧Cref活动V仿射上下文及其它gain/残差控制。两臂保持的是同一理想仿射作用域、原f0与coverage；实际离散赋码、逐行幅度、Half误差和重编码残差仍共同改变。因此可据这些实验解释中心化表示整体的任务价值，不能把大幅下降全部归为单一方向因素。

**Info128不是Info500。** M3控制只比较同一128题的两臂，不用其Info500主表均分作对照；也不把三模型或重复方法视为新增独立来源。本次未重新核跨模型逐ID完全相同，不构造跨模型池化CI、平均效应或效应大小排名。Doc/Chart没有本项同控制结果，保持未测，不补GPU。

## 可复核来源与文件边界

- [证据CSV](THREE_MODEL_K_CENTERING_EVIDENCE_v1.csv)保留9行（6个域内结果、2个R19原宏结果、1个M3宏空格），包含原次数、统计家族、费用/affine/V上下文及来源SHA。CSV SHA256：`4a094916f5c74777d79c5989229e4bf6494cfee7d99d250769609d0b1049dbf4`。
- R19 [FINAL_CONTEXT_PAIRED.csv](https://github.com/zhouz4884-coder/TrajKV/blob/a9758800c9309e84f8d97e1765e205a0235ceb73/external_baselines/baseline_matrix_v3/reports/round19_20261202_v1/FINAL_CONTEXT_PAIRED.csv)，本机正文SHA `e063f827a82faed833558955ad21e72f3c5f7182a2750e2e71e4f9b1b8828d04`；M1原aggregate SHA `69d273ae8ba885254a3cb16e5d935aeb7d8dcdf5c3316df19d886654102b17fa`，M2为`22d3ffd0cd852a09b0babf9391ea67e62b1e80b520e1a5264543df8ceb1ca3c1`。
- R19 [DESIGN_PRINCIPLES](https://github.com/zhouz4884-coder/TrajKV/blob/a9758800c9309e84f8d97e1765e205a0235ceb73/external_baselines/baseline_matrix_v3/reports/round19_20261202_v1/DESIGN_PRINCIPLES.zh.md) SHA `ac81f915310b44fc41cecf5c9aa7aeb01e85c18376c7aa5c0f908430d7c7ae31`；[当前统计协议](https://github.com/zhouz4884-coder/TrajKV/blob/a9758800c9309e84f8d97e1765e205a0235ceb73/external_baselines/baseline_matrix_v3/reports/round19_20261202_v1/STATISTICAL_PROTOCOL_CURRENT.zh.md) SHA `80c6a9da2c39bcf7201c1c315ff11bc8c8f8bbdad30a62005892610db4dfd5d7`。
- M3实际小complete SHA `0ffc33d68d6551782d58059fe9bd336527fbfbee504a0675fb47f0710b8ba2db`，PUBLIC_ATTRIBUTION SHA `6379189c0039bcd1f4a1977160abbb093d7cde3602189eca785895dfd49bd5f1`（17,661 B）；原返回256 new＋256 exact reuse＝512方法事件，技术4单列。没有拉取原始QA/GT/token/tensor。

必要控制源码只读核对：
- `code/round19_final_context_v1.py` SHA `a491965bf3c9084879b90d5f13dde330023341725b6edd476e8b42fe8ea309a8`。
- `code/round19_final_context_gate_check_v1.py` SHA `a2503c1d7dd5e6b7df2657536697add9d56e0ef7bb4e2e54839b215bbcd19fda`。
- `code/round19_affine_matched_v1.py` SHA `16f60b65b2622bfc635da7264e8d4e2979e52ee42186b14c254f885087bed67a`。
- `code/round20_task_m3_nocenter_v1.py` SHA `edb1a2972dc4ba74ec931fb041bfd59a3ecdf385856f378d796c25e5bb68a9b3`。
- `code/round20_task_m3_nocenter_score_v1.py` SHA `f77c8edc60cebb5c605ea11c57f2d337a2afa1b4b9c08fa123486bbbd51c9354`。

本次只新建本MD及CSV，原R19全套文档与当前v2主表逐文件SHA保持不变；零网络/SSH/凭据/GPU/GT访问、零新增实验或bootstrap。
