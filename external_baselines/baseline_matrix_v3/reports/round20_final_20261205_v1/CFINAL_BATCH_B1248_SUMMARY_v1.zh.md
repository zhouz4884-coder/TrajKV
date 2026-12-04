# Table4第9项：C-final原1GiB真实batch容量

**C-final在原固定{1,2,4,8}网格中的最大已测可行batch为B=8。** M1完整模型已实际通过四个B的32步完整词表/IDs/mask/positions同B严格一致性，B1另保留serial严格一致；C-final不是旧C-reference B8的改名。原FP16相同1GiB协议下合法历史复用为B1/2/4、最大已测可行B=4。

协议保持原8幅不同图、N_v=1792、prefix边界1796、问题suffix22、native教师共同forced32历史、声明append容量54及精确text-prefix容量4。15个nested owner检查覆盖全部8源，每owner616字段的值/shape/stride/dtype/alias组及单owner费用均与独立portable C-final精确相同，单owner为9,945,737 B。

## 实际物理预算

上限为 **1,073,741,824 B**。下表是实际storage union：持久prefix加未驻留request张量，按真实alias去重；不以单图费用乘B代替。

|B|持久prefix B|非驻留request B|实际union B|union MiB|构建阶段tensor-union峰值 B|
|---:|---:|---:|---:|---:|---:|
|1|10,176,009|7,010,612|17,186,621|16.390|130,082,937|
|2|20,350,089|33,865,368|54,215,457|51.704|140,257,017|
|4|40,698,249|67,715,936|108,414,185|103.392|160,605,177|
|8|81,394,569|135,417,072|216,811,641|206.768|201,301,497|

四个union及构建阶段tensor union均低于1GiB。B8实际union为216,811,641 B（206.768 MiB），其中head staging的79,435,776 B已在request账本中，不再另加。构建峰值和最终union属于不同阶段，不能相加或当成全进程allocator峰值。

## 对照与解释

原FP16 B8依据原生DynamicCache ABI的精确最低需求 **1,672,165,376 B** 超过1GiB而typed skip；它不是本轮实际B8成功记录，实际测量union留空。历史2GiB的B8结果不进入1GiB行。旧C-reference质量、速度及B8记录继续保留原身份。

该batch合同是独立的prefix/request 1GiB union，包含私有KV、请求张量和原head staging；它不等同于服务persistent768MiB＋active256MiB分区，尚未据此准入服务分区或服务并发。模型权重与全部神经算子workspace不纳入此union；完整生命周期allocated/reserved峰值仍未测。

实际751次模型forward包括15次prefix构建、480次原serial参考、128次同B参考和128次候选forced32执行。零自由生成、零正式QA及主服务事件。这一结果支持固定网格上的可行B=8，不提供EOS吞吐、受控batch加速或未测B的绝对容量上限。B>1的跨B serial完整词表差异仍作为辅助记录保留；验收依据是相同真实B的原算子严格exact，未放宽数值阈值。

本地CPU仅核对已有小complete、PUBLIC_METADATA、Root实际观察及费用账本，未启动实验或CI、未改源码、未访问SSH/GPU/网络。实际complete SHA256为`55d8432e3e339ee64948968b42e0a36a4eaf92d2c8e9dda72b13ebb2fdfcf907`；逐B整数费用、来源SHA和核验项见内部`CFINAL_BATCH_B1248_AGGREGATE_v1.json`。
