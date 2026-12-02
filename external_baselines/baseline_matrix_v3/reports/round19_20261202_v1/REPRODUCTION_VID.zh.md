# 最终VID：真实 GPU 自包含复现

状态：**本profile的数值与依赖复现已通过；Root已接受其为C_final_VID_C_mid_v1**。2026-12-03。M1 为 InternVL3-8B，M2 为 Qwen2.5-VL-7B。唯一候选 `C_V_Identity` 的冻结 SHA 为 `6f15390e186f8c0d35d2734d24dd44d3920a514394476bcfe77396fb10ada12d`。

## 实际执行

先分别用原研究实现为 VID 生成新的参考 parent oracle，使用既定开发 Info/Text 各1来源，不复用 C-reference 的参考输出。输入与 oracle 分离：输入含图像身份与原问题，不含答案或预期 tokens；oracle 在 child 实际推理后才打开，不传给编码器。

选中方法包 `trajkv_portable_vid_v1` 有 **27个成员、180,278B**，逐项固定 SHA。它包含原生模型/缓存接口、活动算法及数字资产，不读取旧研究源码、配置、报告或结果来构造压缩前缀。两 child 在**相同已安装软件环境的新隔离进程**中使用 `python -I -B` 从干净目录启动；本次实际按 **M2→M1，在物理GPU1顺序运行**，未打断 GPU0 的正式确认。所有缓存和输出仍使用数据盘。

采用完整原FP16模型与既定原生位置、图像处理及HF贪心EOS64合同。M1 seed0/8 patches；M2 seed14/200704–1003520 pixels及原生repetition penalty1.05。fixed32每来源包含32次真实前向，后31步输入按0/1/2循环，是技术回放，不是自由回答。

## 实际结果

|检查量|M1|M2|
|---|---:|---:|
|parent来源 / EOS回答|2 / 2|2 / 2|
|干净child来源 / EOS回答|2 / 2|2 / 2|
|child fixed-history前向|64|64|
|child顶层前向尝试 / 返回|74 / 74|75 / 75|
|child实际视觉N|1280、1792|1241、999|
|完整视觉owner字节|7,144,585；9,945,737|6,951,105；5,661,467|
|实际包模块数|18|17|
|被拒绝访问的旧根目录数|21|21|
|旧import / 禁根访问尝试|0 / 0|0 / 0|

两模型对全部来源均通过原始字段与别名承诺、完整owner费用、首步**完整词表**logits SHA、每来源完整32步词表SHA序列、真实EOS token序列的精确比较。原生位置与不可变前缀一并保留；M2的实际int64 mRoPE delta独立核验并计8B。每个child的 complete 与独立 PROCESS_GUARD 都已实际PASS；包内导入均来自干净根，旧依赖导入与禁根访问为0。

parent与child使用同一组技术来源；两个模型也不增加独立来源数。四个进程合计 **8次技术EOS回答、256次fixed-history前向**，与正式质量回答分开记账。

## 身份证据

包manifest SHA：`f6f44907738771e1194248fd960cd40f4d02a950f67eb4e05961e54a3d9c60d2`。

|实际文件|M1 SHA256|M2 SHA256|
|---|---|---|
|parent complete|`de88f7dcc3ca7d5dcac09907a2c9765e36e6484e7eee3f4966f053af8b6518f2`|`e2b2091de8bb57d89edfa51e4cdfcececc93968fb4ad89727379fa641ca15683`|
|输入manifest|`8e6d1db8a89561feb225c17cf3e01b4d9816ca9941f7daebb2199fe1582f8351`|`a5ab18b4743987021786cf681ab4136a35b95176bb2af48edc996f3bb2f9663f`|
|新VID oracle|`ccf96e4c8af249ab80b13af6de7d591bc5f18918ef809192dd591246286bf3e4`|`13ae404092b1ecea1105cb439d05d10f268d9cd8303dfca0919e46d029677223`|
|child complete|`d16df77329f7687e2dcfd6518986e9362366545cf612e419d02e5facf3b811d8`|`fd83b41eef141ec922c042bba913187e19e7b9361001525ee53c7c469b4f355e`|
|PROCESS_GUARD|`3b6814b6e39e4ede07349daf15fd5827557230390e00588cb451ebd14d72644e`|`fd6c7d157f3541739d7bbaa10f0357a0dd5a3ed76fd4041fd285af531c9c3585`|

安全聚合投影 SHA：`32faf5659fafec1da2591e26fa95546f20538415b968447743f9132ab2166292`。本机另对两份实际 PROCESS_GUARD 原文件 SHA 与该投影交叉核对，并静态复核27成员的字节与SHA；这些本地核对不是新增GPU实验。

本结果支持 VID 在当前软件环境中脱离旧研究文件依赖精确复现。它没有验证新Python环境安装、从零重做校准、独立来源任务质量、速度或峰值显存。没有受控速度数据，故不把省去通常V-Lloyd计算直接称为加速。大记录、原图、tokens、logits、字段张量与机器路径不随本报告发布。

原 `REPRODUCTION_CREF.zh.md` 继续完整保留，其对象仍为 C-reference。本次是新候选自己的 fresh oracle 与干净包证据，不覆盖或改名旧报告。最终接受、正式NI与最终语义桥接以METHOD_IDENTITY.json、REPORT.zh.md及对应结果表为准；本报告只记录这一次profile自身的技术复现。
