# 既有证据复用及协议边界

本批全部来自原正式聚合，无新增推理。P0的88格/19比较保留为原快照，D完成后的当前主表另为92格/20比较；不把二者混写。

## 简单整体参考与方法提炼

[R19最终VID直接配对](APPENDIX__HISTORICAL_FINAL_VID_CONTEXT_PAIRED.csv) 已有自身拟合Matched Basic的直接对比：最终VID−Basic两域宏为M1 +12.186365pp [7.560134,16.946993]，M2 +8.771920pp [4.919381,12.794630]。Basic有自身336参数/400步校准、全视觉位置、普通双轴channel-Lloyd标量表示和同cap合法退款再投；实际费用略低，故不是逐字节相等控制。该整体差不能归为单一码本组件。

[历史Cartesian](APPENDIX__HISTORICAL_CARTESIAN_GQA_COMMUNITY.csv) 保留C-reference身份。GQA采用已统一的社区评测：主三问M1/M2的C-reference−Cartesian分别−0.260417pp、−0.130208pp，区间均跨0。它既不证明联合码本必要，也不证明两者等价；不将历史C-reference改名为最终VID，不把不同评分版本的旧宏数带入新表。Doc606若需与其合成新的两域宏区间，须按同源记录重新联合聚合，不能拼接边际区间。

## 独立VID确认的正确用途

[原NI与Doc guard](APPENDIX__HISTORICAL_VID_NI_AND_DOC_GUARD.csv) 的独立部分为official-train Info512＋Text512，两模型共享1024父源；比较最终VID与C-reference。原宏及各域guards均通过，支持既定容忍范围内的质量保持，不等于显著提分或精确等价。Doc202×3是先前观察来源的安全guard，另行保留。

它不是CoreKV−KVzip的独立竞争力确认，也不是尚未审计当前AltCal/排序/选择后的新盲测。计划E只先做当前来源CPU排除核查；不能用失去隔离资格的Doc400替换这一身份，不能通过过滤污染源重命名原面板为新盲测。

## 最终VID服务证据

[Q1–Q4](APPENDIX__R20_VID_SERVICE_Q_CURVES.csv)、[all/postfill](APPENDIX__R20_VID_SERVICE_PHASES.csv) 与 [资源单位](APPENDIX__R20_VID_SERVICE_PREFIX_RESOURCES.csv) 复用R20最终VID的12个实际bank，共3072方法事件（4法×64图×4问×3seed）。48个累计Q点和24个phase行是同一轨迹的视图，不增加独立来源或新事件。

场景为1GiB总前缀预算中的768MiB持久池＋256MiB活动工作区。JPEG预先在RAM、模型加载和固定history预热在trace外；miss的图像处理、prefill、编码和真实EOS执行在原wall内。all256含冷Q1，postfill192仅去掉实测Q1。原生FP16通常只驻留7前缀，VID可驻留64；原Q3是VID相对FP16的首个已观测累计成本交点，不能外推未测Q。

吞吐、ANLS-credit/s、输出长度、TTFT、含tail/release的TPOT、命中、重算与allocator/RSS保持原边界。质量加权产出不是SLO-goodput，三run的P95摘要不是pooled请求P95，进程峰值不是owner字节。共享图库费用和密度推算也不冒充最大可驻留容量。原未记录的更细prefill/encode/decode时间仅在合法trace确有该字段时再导出，不从其它计时相减补造。

[复用清单](APPENDIX__EXISTING_EVIDENCE_REUSE_INVENTORY.json) 保留每份原聚合SHA和适用范围。各模型完整历史GPU小时未记录者仍为空；R19干净child复现是当时已安装环境下的数值重现，不代表从零安装、重训或新profile自动获准。R17旧C系统结果不迁移为最终VID。
