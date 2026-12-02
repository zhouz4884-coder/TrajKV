# Round19：统一社区 GQA 主评分与实际资源口径 v3

状态：服务器实际 CPU 重评分已完成；这是当前论文材料的 GQA 评分合同；本轮总结见REPORT.zh.md。历史冻结记录保留。本文件不再使用旧评分数值；旧六 panel 工作图和 v2 协议不进入新论文输出。

## 1. 固定的社区实现

采用 [lmms-eval 的 GQA 配置](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/096b24900e109fb52916e4c7f12ae41dc3913dc0/lmms_eval/tasks/gqa/gqa.yaml)及同一提交的 `exact_match_hf_evaluate`，commit 为 `096b24900e109fb52916e4c7f12ae41dc3913dc0`。所有方法使用相同规则：

- 仅对原始预测执行边界 `strip()`；参考答案不额外 strip。
- 对预测和参考答案执行 NumPy lower，并删除全部 ASCII `string.punctuation`。
- `ignore_case=true`、`ignore_punctuation=true`、`ignore_numbers=false`、`regexes_to_ignore=None`。
- 不增加冠词删除、数字词转换、内部空白合并、Unicode casefold 或语义答案抽取。

这迁移了社区评分函数及预测边界提取，保留本项目原样本、模板、不可变视觉前缀、逐问文本重置及真实 EOS 输出。它不是对 lmms-eval 原 testdev 数据划分和完整生成管线的重新复现；原项目最多 64 token 的回答也没有重新生成。DocVQA 每个事件仍采用原冻结 ANLS，已逐事件验证完全一致。

## 2. 样本、模型与回答复用

M1 为 InternVL3-8B，M2 为 Qwen2.5-VL-7B。主三问面板为 GQA 256 图 × 3 问及 DocVQA 202 父来源 × 3 问。问题独立重置文本历史，同一来源复用同一不可变视觉前缀。

原 formal 的主三问、causal、support 和同图 Q4 两模型全部重评分：12,576 个 GQA 方法回答、28 组、20 个原比较。另纳入两个模型的 KIVI g32/R32 与 g128/R0 已生成 GQA 回答 3,072 个，合计 15,648 个唯一既有事件。五方法 external overlay 复用的原 FP16/C/KVzip 回答不重复计为新推理。此次 CPU 任务新增模型回答为 0。

Q4 保持原来源的第 4 问角色，不增加独立图像数。Cartesian 和 V-identity 控制、causal 与 support oracle 仅用于设计与机制分析，不冒充部署方法。

## 3. 物理资源合同

压缩方法报告实际完整视觉 owner：包含 payload、码本、参数、残差、索引、位置及已有复制字段。M2 的真实视觉长度与相关公共字段保留原计费；不以名义 bit 或公式替代实测字节。

- CSV 中 `source_mean_complete_bits_per_element` 是先逐父来源计算 bit/元素，再对来源平均；`pooled_complete_bits_per_element` 是总字节除以总元素，二者分别保留。
- C-reference 与 KVzip 是近似同预算工作点，逐格实际字节仍不同，使用真实值。
- KIVI 两档与 C 不是等 bit 比较。它们形成质量—存储工作点对照，不能把不同码率直接解释为同预算算法胜负。
- FP16 费用对应 native cache 中不重叠的逻辑视觉区域及原公共字段，不是单独分配的视觉 owner。若作图，不把它与独立压缩 owner 的横轴费用混为一谈；它可作质量参照。
- 本表不报告完整模型峰值显存或运行速度；这些由对应系统实测材料承担。

## 4. 实际主三问质量—存储工作点

下表质量为百分数，括号内为逐来源平均完整 bit/元素；完整来源级 95% 区间和 pooled bit/元素见配套 CSV。单个方法的区间不能代替同题方法差的配对区间。

| 模型／任务 | FP16 质量 | C-reference | KVzip | KIVI g32/R32 | KIVI g128/R0 |
|---|---:|---:|---:|---:|---:|
| M1 DocVQA | 98.250 | 96.654 (1.5489) | 92.557 (1.5488) | 97.240 (3.1822) | 95.148 (2.3147) |
| M1 GQA | 70.313 | 70.443 (1.5589) | 69.141 (1.5588) | 70.182 (3.2309) | 70.182 (2.3147) |
| M2 DocVQA | 96.949 | 97.004 (1.5644) | 93.691 (1.5644) | 97.669 (3.3524) | 96.777 (2.8241) |
| M2 GQA | 68.359 | 67.578 (1.7016) | 65.495 (1.7013) | 67.448 (4.1487) | 68.359 (2.7978) |

同题 Doc/GQA 各占一半的宏差 C−KVzip：M1 **+2.699pp [1.295, 4.174]**，M2 **+2.698pp [1.168, 4.251]**。C 相对 KIVI 的宏差为：

| 模型 | C−g32/R32，pp [95% CI] | C−g128/R0，pp [95% CI] |
|---|---:|---:|
| M1 | −0.163 [−1.070, 0.760] | +0.883 [−0.252, 2.034] |
| M2 | −0.268 [−1.273, 0.717] | −0.277 [−1.318, 0.738] |

C 用更少实际存储取得相近的观测质量，但这些跨零区间不构成统计等价或预定非劣结论。尤其 DocVQA 上 g32/R32 的观测质量更高，必须与其更高存储同时展示。

## 5. 统计与论文使用边界

主三问先在父来源内平均，再对来源配对。现有 20,000 次 bootstrap、固定种子规则和等域宏平均从原数值实现复用，未重新选择种子、样本或方法。机制及 Q4 的区间为来源级描述性 percentile 区间；点区间或跨零均不证明等价。


质量与存储小型聚合按 `(model_id, dataset, arm)` 严格一一连接，共 20 格；来源数与已有 KIVI 平均字节均交叉核对。没有读取服务器逐题文本、参考答案、token 或张量，没有生成新图或新增统计检验。

## 6. 当前论文材料入口与证据

- `EXTERNAL_QUALITY_STORAGE.csv`：20 格主评分、原区间及实际资源；SHA `770b93fc6fcef56ba6de518c511e994249904e137dc7ee502d5e3f8b6aff3c3f`。
- `EXTERNAL_PAIRED.csv`：两模型原外部宏比较完整表。
- `GQA_COMMUNITY_QUALITY.csv` 与 `GQA_COMMUNITY_PAIRED.csv`：28 组、20 比较完整表。
- `COMMUNITY_QUALITY_STORAGE_JOIN_RECEIPT_v1.json`：精确输入 SHA、连接和资源范围核验。
- 实际 community complete：`b6335d5d5f9a393cb726b45d7bca585427eb9af0c56dba09caa96d2d9d2e274b`；PUBLIC：`552e6f230c5b2fd0652b775c65d508b71238caa49f0af8361c1598de3319bae1`。
- 实际资源 projection complete：`0e26400eb5e403e2b928ef916253b6eb2c7fafca934cb1ef11fc0110382a89cd`。

大型与逐题原始证据继续留在项目服务器；本文不宣称已公开逐题重放，也不宣称已完成本轮 GitHub 交付。
