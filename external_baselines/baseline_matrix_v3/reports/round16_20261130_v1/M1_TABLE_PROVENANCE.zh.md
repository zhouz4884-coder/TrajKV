# M1 公开长表的来源与解释口径

本次只复制本地已存在的小型聚合与库存中的确定值，没有读原始逐题记录、问题、GT、预测或token，没有SSH、模型/GPU调用、新自由回答、评分或bootstrap重算。两CSV以UTF-8/LF保存，保留源数值的浮点精度；缺失字段为空，不以0、推导值或聊天中的报告值补齐。

## 行数与去重

`M1_QUALITY_STORAGE.csv` 共 **83行**：51个canonical历史单元＋12个C三档单元＋12个选定外部单元＋2个R的Text/Chart闭合补充单元＋5个Info附录点＋1个有实际小摘要与完整哈希的KIVI g128/R0 Info延伸。历史库存另外4个C行不重复加入，由curve的C-mid四行代表。所有外部安全摘要中的C/FP16/R7参照质量行不再次加入。R7 low/high与R是不同方法，不相互替代。唯一键是method×dataset，同时保留真实source_group。

`M1_CURRENT_PAIRED.csv` 只保留上述小来源已经算出的当前配对，方向完全沿用source中的candidate−reference，不翻转、不借用标准误，不生成任何新比较。它包含curve对四个冻结参照、选中外部对三个参照，以及已有Info附录配对（含TaSQ b10−b8）。具体行数见下文。当前CSV是canonical500表，与另行发布的Doc482/Text499固定身份敏感性表分开。

不能把长表行数×500、或source的new-row标签累加为本阶段unique新回答：同一原预测可以出现在历史、curve或external控制视图中。每行`new_inference_in_this_assembly=0`只说明本次文档组装没有推理；原阶段事件计数沿独立计数账本。

## 区间、方法与存储

- 51历史与R的2个Round15补充行保留原区间：2000次、seed20261127。它们是已闭合canonical parent/current-metric bank复用，不是本轮重新读取旧raw。
- curve12和当前external使用既有10000次、seed20261130来源簇bootstrap结果。C-mid生成来自历史，但curve中的区间来自当前parent重采样；不能把生成复用与区间复用混成一件事。当前配对表也全部是已有10000次结果。
- CI均未作多重比较调整；跨零不证明等价或非劣。原500是已观察开发池，external族此前按完整Info500选择；三域是冻结选择后的补齐，不包装成历史盲选。
- source_group为精确来源行身份；method_identity对历史使用原contract ID，对当前C标注冻结身份及rate，对三选外部使用已绑定方法ID；Info附录身份是明确命名的视觉迁移描述，不能视为作者原文全流程复现。
- bytes/bit是完整单视觉前缀unique tensor storage，含实际常量与元数据；不是CUDA allocator allocated/reserved、模型权重、exact text或进程峰值。`actual_bits_mean`是逐题有效bit的均值，不能从mean bytes的比值替代。`element_weighted_complete_bits`只复制已有源值，未重算。
- Comm b2共享池公式为7456ΣN+67,924,224 B，b1为3984ΣN+34,894,080 B；固定decoder不对每张图重复计费。C图像专属mean/lookup共59136 B不能全当共享表；1929 B固定表只有真实storage别名时才能去重。两prefix技术门不是64prefix容量、速度、峰值或goodput实测。
- high不是全面质量升级：Info损失与Doc改善均保留，C-mid统一主参照。high新增20–50个V stage0 heads而mid/high K相同；真实CUDA新增head基底字节一致性及域间差异机制仍未确认。

## 缺失、隔离与附录

TQ23_raw/TQ34_raw的Info结果均标`QUARANTINED_APPLICABILITY_FAILURE`：原始视觉迁移广泛退化，不用这些失效点支持C战胜正常强baseline。centered-K TQ34是另外明确计费的适配身份。Comm1、TaSQ8/10仅作已有Info附录，未补其它域。

TQ34原安全摘录只保留均值、mean bytes/bits和配对CI等字段；其单方法CI、max bytes/bits及其它未导出字段保留为空，未根据公式补算。TaSQ的小型聚合正文可精确引用，但未在这份摘录保留原server summary SHA；canonical hash列留空，单列本地聚合的精确SHA，二者不能混称。

KIVI g128/R0 Info500在旧库存生成时只有未pin报告值；本次owner补充实际小型official-safe摘要，canonical parent SHA为`015c67834b5daf55579a3db628e4a8197601b81043cbfbc531592c57db299794`，才加入该格及已有配对。它由128历史复用＋372已计入旧counter的R16新生成组成，不计成fresh500，也不在本次再增加计数。该点完整bit为2.314732，费用高于C-mid，不能称与C同预算；它与KIVI g32/R32的已测四域行分开。

历史方法当前未测/本地未绑定的域如下；不以其它N、pilot、旧split或不同方法代替：

- matrix:K4_R0：infovqa, docvqa, chartqa。
- matrix:E_r0888：infovqa。
- R13:CalibQuant_visual_FP32bias_1bit：infovqa, docvqa, chartqa。
- P_best：infovqa, docvqa, chartqa。

## 小型来源身份

CSV逐行保留source_key、source_group、source_pointer、小型extract SHA以及可用的原canonical summary SHA。下表只公开逻辑名与哈希，不公开服务器、连接或私有逐题路径。相同来源的小型本地摘要SHA与原server summary SHA是不同字节对象。

| source_key | 小型来源逻辑名 | 小型来源 SHA256 | 原 canonical summary SHA256 |
|---|---|---|---|
| HIST51 | `HISTORICAL_M1_CANONICAL_TABLE_INVENTORY_v1.json` | `dad864ecb80ed3af3ed7ac7f666557ff5f9c2d1a26eac0df0901ac085175dada` | `9b7140d4cf42f100f101153dccc2a4e90c974f1b11119c19e3237c2f300564fa` |
| C_CURVE12 | `C_CURVE_OFFICIAL_AGGREGATE.json` | `fdf458e8e697dade578081c4294857877f716c11345a7e0418ef2cd01bd9508e` | 逐行区分：low/mid `c18c74ab4319a091255bbb01d64438db0c1bd816d0f3e07ce0389359b6435c16`；high `f8b01b45dcc304c7a52c71771cf58c7c70e98023cee6cbe121edafd9d85d053f` |
| EXT_01 | `Comm_b2_Info500_vector_inventory_v3_aggregate.json` | `c69647d870c0476bc2fe1bc8af1d869565eda35bcc16afeac7189458f626f716` | `1660b1ae67c816935d15a38b4ede34d0caa30a3ee84155994ef5980394309349` |
| EXT_02 | `Comm_b2_Text500_OFFICIAL_SAFE_owner_v3.json` | `75cc3f30979d96b1a0d0ac7b86a1bcc3efe1dea8d1a99fdf0da21f56b2a8ab37` | `d96d3e7dffc7166b9d6ef9a9fdead61be7aebee58b1d4ec212a3fcaeb189eb76` |
| EXT_03 | `OWNER_v4_CommDoc500_OFFICIAL_SAFE_v3.json` | `ebef8ffa26da81088b62db58b06f8be3e674b028904414d0b39343e8272d8a3c` | `3b154fa74747bdd3a0c0435d5ef09fd3008b38a1504e47e37c647fad8d708425` |
| EXT_04 | `OWNER_v4_CommChart500_OFFICIAL_SAFE_v3.json` | `faa588bbd214cf98410f36fed16a9963f2c7c326bbc9b7c0794ee53adfba7399` | `15c08097ba6c3e3f01bc4fca6d6b8ef7252cc5f84d62c1d38c0f74d498323f7a` |
| EXT_05 | `centered34_Info500_ACTUAL_SCORE_allowlist_owner_v3.json` | `652c518fd68bc3704e74e22534fefb275933dafef6173b4b831629ee5e1e37cf` | `f54f235a0f5de992f40f7b4d0f3209c648fa268a556beff2510ff5132e99b96a` |
| EXT_06 | `OWNER_v4_CenteredText500_OFFICIAL_SAFE_v3.json` | `4209d9c696a021644d65197f3428d826019048c3ba92dfa91797b585029c394f` | `2c6505e13d62863596eb9ce302c6be3026c5a707260551b22fa65302b53086fc` |
| EXT_07 | `v3_8_3_CenteredDoc500_owner_v4_OFFICIAL_SAFE.json` | `b1477ce861bf7b81f604cf237853d791d0a0790d5f736017e39290941eedf297` | `22d1de0481f3f86799c6112dc4894fdad920f50b57593ee5f06f2c23e46b8c6b` |
| EXT_08 | `v3_8_3_CenteredChart500_owner_v4_OFFICIAL_SAFE.json` | `427c66c8fd1572bac74d3507f5ef1db4d090da55a21818387417e81bb0f25cd7` | `c7e88ac4ada8903d33441b862aacb45a25b13fcbf6734710cc1919039ad5d9bb` |
| EXT_09 | `KVzip_Cmiddle_Info500_derived_v1_aggregate.json` | `b68bdafdd06e1d8ad640c077ee88c326507eece0762bdaa2a84cb3dd3b69bd97` | `d6b1bca1ae2a66a3db13df2381ab77fcedcd6497fe976a42eeb0804b901243a6` |
| EXT_10 | `OWNER_v4_KVzipText500_OFFICIAL_SAFE_v3.json` | `14a947b86e2664453960195c8188736a3058da07e8161ed4880fbd52865ab3d7` | `57e05ec6775cfaebb440bb42f63b33efd12c50a3d77917b3bc2d2d369d38b179` |
| EXT_11 | `v3_8_3_KVzipDoc500_owner_v4_OFFICIAL_SAFE.json` | `302843164c5006c478f7a070a45d615fb264fad6c7ceebbc8ba94bdacd62044e` | `5e8d1db2c29c5b9da3a9a0dc2a2bae5de5a9c3eff5dd2abc03cab97660eccad3` |
| EXT_12 | `v3_8_3_KVzipChart500_owner_v4_OFFICIAL_SAFE.json` | `a8dbd8e8bfd85713753a5c8bfe70a7a04092d065efcdd49af9078df10e595a4f` | `8f287627a0dbcb668137433e91cba2cc66924f957f113f4791c498e4650e2481` |
| EXT_13 | `Comm_b1_Info500_vector_inventory_v2_aggregate.json` | `e30e3515970513d59f37f43a8641c0f9663308518b1ed53f3ec6b39b55d2c881` | `6aab37e9c8f6e1d9660a1150a23ccc92b36415e8c0ff82a43bf15f1af3f5c49f` |
| EXT_14 | `TaSQ_b8b10_actual500_aggregate_v1.json` | `ef2eadfe11c48ab6a0374ae05142e4e6b7f87f881339c1a2bada9bd21450ac78` | 未保留；留空 |
| EXT_15 | `TQ23_raw_Info500_derived_v1_aggregate.json` | `be9adcf825db90590ec9e17527adf22b9dce14d4c625c479ec1edbe32ccde0ca` | `4f266b34fcce50c3beccadeb8fba7175c54a51abd25846e491735aa04a6ddab7` |
| EXT_16 | `TQ34_raw_Info500_SCORE_allowlist_owner_v3.json` | `f57fddda7e047f900b08a76818974c2836316adaa04bf567938dd534991fff0c` | `374bb5153be3b3eac570b45eb77462bfc69dc352dacb7e71fc70ec61dd3592ee` |
| EXT_17 | `OWNER_v4_EXISTING_KIVI_INFO500_OFFICIAL_SAFE_v3.json` | `87073c3ebccd3ab8ecb16cf46b22c106062f621d8ed2b9823e3fe31a02e4d9bf` | `015c67834b5daf55579a3db628e4a8197601b81043cbfbc531592c57db299794` |

已组装质量块计数：{'HISTORICAL51': 51, 'ROUND15_R_COMPLETION2': 2, 'C_CURVE12': 12, 'SELECTED_EXTERNAL12': 12, 'INFO_APPENDIX5': 5, 'ROUND16_KIVI_INFO_EXTENSION1': 1}。已有配对共 **87行**。未增加或替换任何冻结数值/参数/原记录。原始证据仍留服务器，本表不构成公开逐题原始重放。
