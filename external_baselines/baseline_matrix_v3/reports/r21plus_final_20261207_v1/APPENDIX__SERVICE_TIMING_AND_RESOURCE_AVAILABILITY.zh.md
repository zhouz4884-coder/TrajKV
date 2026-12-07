# 最终 VID 服务：已记录计时与空缺字段

本附录只复用 R20 最终 VID 的3,072个真实EOS服务事件，未启动新GPU或系统实验。方法为 Native、KIVI、KVzip、CoreKV，四法各64图×4问×3次运行。Q1–Q4累计曲线与all/postfill是同一批事件的切片，不能重复计入新回答数。每次运行的独立前缀池初始为空，768 MiB持久预算与256 MiB活动预算合为1 GiB；进程/模型内存另计。

| 项目 | 原记录可复用内容 | 本次处理 |
|---|---|---|
| 服务wall | 完整trace、首轮fill和postfill，及真实请求wall | 原值复用，不改成kernel秒 |
| TTFT / TPOT | 真实EOS生成、首token时钟和输出长度；TPOT由原请求时间边界计算，含tail/release | 保持原分母、输出长度与边界；run-P95不是pooled P95 |
| 命中、驱逐、重算 | 每事件hit、prefill_performed、encode_performed、evicted及预算快照 | 原事件计数与资源表复用，布尔标记不是持续时间 |
| 独立prefill时长 | 原服务事件writer与本次复用聚合未记录独立时长 | `null`，不从TTFT或miss总wall反推 |
| 独立encode时长 | 同上，没有单独持久化的encode秒数 | `null`，不把离线编码探针填入真实服务trace |
| 独立decode时长 | 原持久记录为请求wall、TTFT及输出长度，不是单独decode段 | `null`，不以wall−TTFT命名为真实decode |
| GPU峰值 | 原CUDA allocator allocated/reserved和活动工作集监测；另有CPU RSS | 按记录范围复用，不当NVML整板/单owner峰值 |
| 吞吐 / 质量加权产出 | 原实际req/s、ANLS-credit/s、输出长度及失败记录 | 后者不是预设SLO-goodput，不追加SLO解释 |

原 `round17_service_pool_v6.run` 的服务循环写出请求wall、TTFT、输出序列及布尔prefill/encode标记；没有持久化完整逐token时钟。R20适配沿同一body，只调整最终VID身份、原生V和Q边界clock。不存在“把布尔标记乘平均耗时”即可得到合法分段计时的转换。当前没有采用额外同合同phase trace，因此以上三项明确为空；不为补表启动服务复测，也不使用R17历史C-reference测速替换最终VID。

模型/registry初始化、JPEG预装RAM及固定history预热在trace外；miss触发的图像处理、prefill、encode和真实EOS在wall内。因此已有trace可以证明容量压力下的总体收益、实测命中与重算变化；不能直接支持单独的编码加速比或纯解码kernel加速比。

实际数据入口：[Q累计曲线](APPENDIX__R20_VID_SERVICE_Q_CURVES.csv)、[all/postfill](APPENDIX__R20_VID_SERVICE_PHASES.csv)、[前缀与进程资源](APPENDIX__R20_VID_SERVICE_PREFIX_RESOURCES.csv)。完整服务事件仍留在服务器，本文不公开逐题回答、token或大trace，不宣称公开逐题重放。
