本表保留原B；MiB=2^20 B、GiB=2^30 B。单prefix、共享pool与格式边际是三个不同费用口径。

# 共享费用合同补充：单prefix、共享池与边际单位

R16已有真实技术检查验证CommVQ b2的跨prefix共享身份，原来源明确给出单prefix和共享池费用。该既有格式合同继续用于比较；尚未测的是相应服务行为，不能把格式边际费用写成未知。本补充引用冻结资产，不重新实现或测量CommVQ。

|方法/已验证合同|完整单prefix B|已验证共享身份下的持久视觉owner pool B|边际/渐进单位|
|---|---|---|---|
|M1 CommVQ b2历史固定decoder|7456N+67,924,224|7456ΣN+67,924,224|扣固定decoder后的7456N；2.080357 bit/KV元素|
|M1 C-final当前DirectShared|[4040+18r(N)]N+59,136+1,929|Σ{[4040+18r(N_j)]N_j+59,136}+1,929|每新增prefix保留其r(N)、真实N及59,136 B专属mean/lookup；固定1,929 B只共享一次|

M1每图K/V元素总数为28,672N。CommVQ b2的67,924,224 B固定decoder已经核实共享，不能把某域独立prefix平均约81 MB的费用作为共享池每新增图像的费用。原文的2.080357 bit/元素是已声明格式边际口径，不是新服务测量。

C-final的59,136 B=57,344 B图像相关K/V centers＋1,792 B该prefix选择lookup，不能并入共享表。固定1,929 B为book128＋rank448＋f0三表1,344＋policy5＋format4。当前新C-final真实B1/2/4/8 probe和DirectShared实际registry保持该共享身份；单prefix完整费用仍包含其份额。r(N)按[字段账本](TABLE4_CFINAL_FIELD_LEDGER_v1.zh.md)的最终VID规则逐N计算，不用旧C-reference的质量或服务速度替代C-final。

上述三种费用单位分别回答一个prefix多少钱、明确共享storage后pool总收费如何、固定表摊销后增加一个prefix的格式代价；它们都不同于真实LRU驻留、命中、驱逐、重算、吞吐或全进程峰值。原Comm两prefix技术门不扩称64prefix容量或服务速度实测。C-final新batch的max-tested B=8同样保持其原1GiB prefix/request合同，不转成服务768/256分区结论。

表内pool只计完整视觉owner，不含exact text、私有request KV或神经workspace；当前batch的持久prefix/request union仍按其独立账本计费。

M2实际probe v1 snapshot保留旧M1 wrapper SHA `150807d5a64475089ec47ac817efab4c1b836a97590d8a23a1722e325393a22a` 的历史source-map条目，但其`codec_mode=portable_selected_VID`、`direct=None`，从未调用M1 DirectShared分支。后续M1 wrapper修复为SHA `cb1da5db9f129cbab204b969f07bff444a7144418b195f49a675fcc381b0ffcb`；M2实际使用的portable budget/codec/math/owner/profile SHA均保持原样。本补充保留这项实际版本差异，不抹平source-map，也不重跑M2。

M2/M3当前portable字段分类与逐prefix收费保持原账本，本补充不创建新的共享实现或推断其新pool价格。原codec、batch和字段v1文件保持字节不变。

依据是冻结的[STORAGE_AND_COMPARISON](https://github.com/zhouz4884-coder/TrajKV/blob/a9758800c9309e84f8d97e1765e205a0235ceb73/external_baselines/baseline_matrix_v3/reports/round16_20261130_v1/STORAGE_AND_COMPARISON.zh.md)“本轮外部方法的单图和共享费用”及[M1_TABLE_PROVENANCE](https://github.com/zhouz4884-coder/TrajKV/blob/a9758800c9309e84f8d97e1765e205a0235ceb73/external_baselines/baseline_matrix_v3/reports/round16_20261130_v1/M1_TABLE_PROVENANCE.zh.md)“区间、方法与存储”；精确SHA和当前C-final registry证据登记在私有补充来源中，本公开副本不附SOURCE/QA JSON。
