# CoreKV 当前标准 mid：逐字段费用与复现入口

本文复用已发布的最终 VID 证据，新增模型回答为 0。标准身份仍为 `C_final_VID_C_mid_v1`，冻结 SHA256 为 `d29b1d5e058e51431c0f906a28a42630fb89cdef9b450f48c66f1fc3067e86ee`；不将历史 C-reference 或本轮 low/high、2.10 BPE profile 改名为标准 mid。

## 实际字段合同

令 L 为层数、H 为 KV-head 数、D=128、N 为真实视觉长度、r 为最终 depth0 轴×层×头残差单元数。逐层 view 和跨轴共享 storage 按实际别名只收费一次。

| 持久字段 | 两轴合计字节 | 角色 |
|---|---:|---|
| G4_16 基码索引 | 32LHN | 图像相关 |
| K/V 中心 | 4LHD | 图像相关 |
| K/V 行 gain | 4LHN | 图像相关 |
| 残差 sign / Half alpha | 16rN / 2rN | 图像及覆盖相关 |
| 原位置 / lookup | 8N / 16LH | 位置及选择相关 |
| 共享 Half 码本 / rank | 128 / 4LH | 固定数值身份 |
| f0 三张 FP32 表 | 12LH | 固定校准兼容字段 |
| policy / format | 5 / 4 | 固定格式 |
| 独立 native mRoPE delta | M1=0，M2/M3=8 | 原生状态 |

总价 `B=(36LH+8+18r)N+4LHD+32LH+137+e`。这里实际行 gain 的占比约为 `16/(128×b)`：b=1.55 时约 8.1%，不是把两轴重复计入后的 16–20%。完整单前缀仍包含未活动 V 仿射兼容槽；不能因 V identity 将其账面记为 0。

[四个 N 的完整字段例子](APPENDIX__CORE_FINAL_VERIFIED_FORMAT_FIELD_EXAMPLES.csv)保留原 CSV 精确字节：18 个可加项之和分别为 9,945,737 / 7,117,665 / 52,942,697 / 53,696,781 B，均与原 GPU 技术探针完整 owner 零差额。这是已经验证的格式公式投影，不是本轮 fresh GPU 逐字段测量，也不是四域均值。N、r、固定表和实际副本均进入费用，不能只按 payload bit 推算完整 BPE。

固定数值组 `G=16LH+137`（M1/M2=1929 B，M3=4745 B）不包含 lookup。M1 既有 DirectShared executor 实际共享这 1929 B；M2/M3 当前 portable encode 逐前缀 clone，完整单前缀逐份收费，不能只因数值相同自动宣称共享。CommVQ 的完整 decoder F 和池边际另见 [D 对照](D__RESULTS.zh.md)，不与 Core 完整费用混为名义 bit 对比。

## 可执行复现索引

| 阶段 | 冻结入口及责任 |
|---|---|
| 校准与排序 | M1 Doc32/83 case、joint336/400、16 来源梯度初排及有限 GT 交换；M2 own32（16/8/8）、joint336/400、原压缩学生 C0−C1 排序；M3 own native BF1632、joint864/400、自身576项排序。来源、拟合和排序程序不跨模型混用。 |
| encode | M1/M2 `trajkv_portable_vid_v1.codec.encode`；M3 `round20_m3_codec_v1.encode`。显式 native KV/position、profile、资产和完整 cap。 |
| read | 原 `VisualOwner.attend`、HybridVisualCache，以及 M3 自身 BF16 owner/attention/cache/runtime。独立参照与实际 reader 分开验收。 |
| evaluate | 原生完整问题后缀、EOS、greedy 及固定四域 64-token cap；官方来源绑定的 CPU scorer。不得把 reference-quality 读端质量结论转写为服务速度。 |

精确三模型资产 SHA、共享 Half 书 SHA、模型 revision、环境与程序图、校准来源承诺、Half/BF16 边界、费用及原 clean 复现边界，直接复用[完整方法与复现合同](METHOD_PROTOCOL_AND_REPRODUCTION.zh.md)。该文中的旧 P0=88格/19比较是当时合法快照；本阶段 D 已闭合后的 92格/20比较见 [D 最新统计](D__RESULTS.zh.md)。该文原“M3仅mid”限定也不覆盖本阶段 A 的新增合法 low/high；新增 profile 必须由 A/C 自己的实际准入及资产 SHA 证明。

历史完整校准＋排序 GPUh 未统一记录者保持 `null`。M3 的 585.1369879068807 s 仅一次 fit 段，不替代完整成本；AltCal 的 pipeline wall 也不改名为 active-kernel GPU 秒。本轮只整理小型公开证据，不全量复现，不新测系统，不重新拟合。

来源：[R20 最终 VID 字段账本](https://github.com/zhouz4884-coder/TrajKV/blob/30973cb675e31817db08b0cd429091c6ae160206/external_baselines/baseline_matrix_v3/reports/round20_final_20261205_v1/TABLE4_CFINAL_FIELD_LEDGER_v1.zh.md)。精确输入字节与本次闭合检查见 [投影回执](APPENDIX__CORE_FINAL_FIELD_AND_REPRODUCTION_PROVENANCE.json)。
