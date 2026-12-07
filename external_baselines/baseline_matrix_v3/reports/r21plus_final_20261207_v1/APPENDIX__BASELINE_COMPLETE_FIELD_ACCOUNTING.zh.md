# 外部主表方法：完整实际字段例子

零新增推理。共10份已执行owner的CPU字段投影，覆盖7个非Core压缩配置。原97MB/79MB两条流只在服务器按原SHA鲜核字节，首行词法选择资源元数据；没有解码问答/答案/token，没有拉回原流。其余来源也是已绑定原producer的实际首源资源。

| 模型 | 配置 | 真N | base / native retained K/V，B | native尾，B | residual sign，B | scales / centers / gains，B | 位置含delta，B | lookup / fixed，B | 其它metadata，B | 完整owner，B | BPE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M2 | KIVI_g128_R0 | 1241 | 8,576,512 | 2,551,808 | 0 | 1,072,064 | 287,920 | 0 / 0 | 0 | 12,488,304 | 2.807784 |
| M3 | KIVI_g128_R0 | 1056 | 19,169,280 | 2,359,296 | 0 | 2,396,160 | 312,584 | 0 / 0 | 0 | 24,237,320 | 2.490452 |
| M2 | CalibQuant2 | 1241 | 8,895,488 | 0 | 0 | 114,688 | 9,936 | 448 / 0 | 0 | 9,020,560 | 2.028120 |
| M2 | CenteredK_TQ34 | 1241 | 12,231,296 | 0 | 2,223,872 | 3,393,152 | 287,920 | 0 / 82,368 | 28,672 | 18,247,280 | 4.102592 |
| M1 | KIVI_g128_R0 | 1280 | 9,175,040 | 0 | 0 | 1,146,880 | 296,960 | 0 / 0 | 0 | 10,618,880 | 2.314732 |
| M1 | CommVQ_b2 | 1280 | 9,103,360 | 0 | 0 | 143,360 | 296,960 | 0 / 67,924,224 | 0 | 77,467,904 | 16.886663 |
| M1 | CenteredK_TQ34 | 1280 | 12,615,680 | 0 | 2,293,760 | 3,497,984 | 296,960 | 0 / 82,368 | 28,672 | 18,815,424 | 4.101437 |
| M2 | KVzip_nearcap_mid | 1241 | 6,833,664 | 0 | 0 | 0 | 116,712 | 0 / 0 | 560 | 6,950,936 | 1.562800 |
| M2 | KIVI_g32_R32 | 1241 | 8,691,200 | 1,634,304 | 0 | 4,345,600 | 287,920 | 0 / 0 | 0 | 14,959,024 | 3.363283 |
| M2 | CalibQuant1 | 1241 | 4,447,744 | 0 | 0 | 114,688 | 9,936 | 224 / 0 | 0 | 4,572,592 | 1.028070 |

每行可加费用精确等于原完整视觉owner，余差均0；text_kv/text_positions在原完整prefix总价内另列，未混入视觉owner。这里是具体N的例子，不是四域均值，不由此替代原正式500题逐源费用闭合。M1/M2首源不同N按各自真实值保留，不以一个模型的长度代替另一个模型。完整leaf、原metadata/首行SHA、计数及尾部检查见[JSON](APPENDIX__BASELINE_COMPLETE_ACTUAL_FIELD_EXAMPLES.json)，可加字段见[CSV](APPENDIX__BASELINE_COMPLETE_ACTUAL_FIELD_EXAMPLES.csv)。

KIVI R0的M1 N1280恰无K尾，而M2 N1241仍有89行K尾；g32/R32在N1241保留25行K尾及32行V尾。真实窗口和K余数均收费，不能以R0标签设native尾为0。g32的source_compat CPU源银行是原合法记录复用，不称新GPU。

Calib1/2在同N1241分别含224/448 B实际LUT；同样保留114,688 B实际scale/zero和9,936 B位置/native状态。TQ34三组FP32 norm与完整共享表均收费，QJL sign是实际残差payload。Comm-b2的M1固定存留组为67,924,224 B，M2固定decoder另见[D费用](D__RESULTS.zh.md)，为67,924,591 B，两者差367 B不能混扣。

KVzip N1241实际保留13,347个原生pair，每pair为256 B K＋256 B V＋8 B原位置；全局原位置9,928 B、head-offset560 B、native delta8 B另计。整数pair余量不是虚拟padding。完整owner6,950,936 B由实际字段闭合；没有根据名义1.55bit补字节。

字段表中的0仅表示原完整leaf账本不存在该分配或明确记录为0的allocation；未记录的运行时间、池共享或进程峰值仍为空，不能据本表推0。[编码与评测合同](APPENDIX__BASELINE_ENCODING_AND_EVALUATION_CONTRACTS.zh.md)列出保护窗口、赋码轴、评分、生成上限和实际reader区别。[Core字段](APPENDIX__CORE_FINAL_FIELDS_AND_REPRODUCTION.zh.md)另有最终VID的18项格式投影及原owner闭合。
