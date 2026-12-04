# Table4第2项：C-final完整字段费用账本

以下为固定encode、named_tensors storage-union及quote预算函数导出的**已验证格式公式投影**。四例组件总和精确等于已有GPU探针实际完整owner；本次没有重新读取或测量GPU逐字段张量。旧codec、batch及主表保持不变。

## 字段与收费

令L为层数、H为KV头数、D=128、N为真实视觉token数，r(N)为全层最终选中的轴/层/KV头depth0残差单元总数。费用按实际storage alias去重。

|字段|对应持久张量|完整B|跨prefix分类|
|---|---|---:|---|
|K/V base codes|k_code、v_code，各uint8行16B|各16LHN，合32LHN|图像相关|
|K/V centers|k_mean、v_min，各Half[1,H,1,128]|各2LHD，合4LHD|图像相关|
|K/V row gain|k_gain、v_scale，各Half行标量|各2LHN，合4LHN|图像相关|
|残差sign codes|int32[r_layer,N,4]|16rN|图像/选择相关|
|残差alpha|Half[r_layer,N]|2rN|图像/选择相关|
|原位置|int64[N]，跨层同一storage|8N|原位置相关|
|完整lookup|int32[L,2,H,2]，层view别名一次|16LH|N/选择相关，不属固定registry|
|通用K/V book|Half[16,4]，K/V及层别名去重|128|固定数值资产|
|完整rank|2LH个uint16 ID，按uint8存字节|4LH|固定profile/ranking|
|f0三表|K gain、V gain、V offset各FP32[L,H]|各4LH，合12LH|固定校准/兼容资产|
|policy/format|原struct<Bf和uint8[4]|5+4|固定profile|
|native delta|codec外实际int64[1]|M1=0，M2/M3=8|原生prefix状态|

固定数值组 `G=128+4LH+12LH+5+4=16LH+137`，不含lookup。M1/M2为1929 B，M3为4745 B。V-identity仍保留未激活的V gain/offset槽，M1/M2各896 B、M3为2304 B，不按未使用而记0。

完整单prefix费用：

`F(N)=(36LH+8+18r(N))N +4LHD+32LH+137+e`。

M1：`F=(4040+18r)N+61065`；M2：`F=(4040+18r)N+61065+8`；M3：`F=(10376+18r)N+156809+8`。

## r(N)与原预算规则

- M1：`R=floor((1670N+65408)/(18N))`，`d=max(0,ceil((224N−28672)/(18N)))`，`r=R−d`。
- M2：同一R，`t=32ceil(N/32)−N`，`d=max(0,ceil((224N−28672−1792t)/(18N)))`，`r=R−d`。
- M3：`C=floor(155×73728N/800)`，`B0=10376N+156809`，`r=min(576,floor((C−8−B0)/(18N)))`；限原合法profile且r非负。

M1/M2沿原排序、前43保护及合法V donor去除，R是迁移前slot数，r是退款后实际残差数。M3沿自身576单元排序前缀及原完整cap。原单图profile检查范围为M1 256–2304且32对齐、M2 256–1280、M3 64–16384。本轮多图接口已准入M1总N_v≤20736、M2总N_v≤11520，原预算和排序不变，不新增搜索；这些是已准入边界，不代表每个值或边界均已被任务实际测到。实际N分布见Muir报告。

## 四个实际N的数字例子

|组件B|M1 N1792，r82|M2 N1271，r84|M3 N3710，r214|M3 N3763，r214|
|---|---:|---:|---:|---:|
|K/V base codes|6,422,528|4,555,264|34,191,360|34,679,808|
|K/V centers|57,344|57,344|147,456|147,456|
|K/V row gain|802,816|569,408|4,273,920|4,334,976|
|残差sign codes|2,351,104|1,708,224|12,703,040|12,884,512|
|残差alpha|293,888|213,528|1,587,880|1,610,564|
|原位置|14,336|10,168|29,680|30,104|
|lookup|1,792|1,792|4,608|4,608|
|book|128|128|128|128|
|完整rank|448|448|1,152|1,152|
|f0三表|1,344|1,344|3,456|3,456|
|policy＋format|9|9|9|9|
|native额外|0|8|8|8|
|总和＝实际完整owner|9,945,737|7,117,665|52,942,697|53,696,781|
|与实际差额|0|0|0|0|

M1例R=94、V退款12，r=82（CPU原rank为K49/V33）；M2例R=95、尾t=9、V退款11，r=84（K37/V47）。M3两个例由原完整cap得到r=214，费用计数不依赖未读取的逐轴rank顺序。四例分别闭合9,945,737 /7,117,665 /52,942,697 /53,696,781 B。

## 共享分类与证据边界

M1 native-V DirectShared已有实际每device/executor共享registry，正好是G=1929 B；fast16已实际核验616字段、alias和单owner费用与portable精确相同。单prefix完整费用仍包含这1929 B。lookup、位置、codes/centers/gains及残差不属于该固定registry。

M2/M3的book/rank/f0/policy/format属于固定数值身份，但当前portable encode逐prefix构造/clone这些storage，完整费用仍逐prefix收取。这里不新增共享实现、自动摊薄或CommVQ共享marginal推算。K/V book与各层lookup/位置别名的prefix内部去重已包含在公式中。

M2用实际portable探针owner及其绑定的clean准入身份；M3用实际nativeBF16 full16、own-export资产身份和完整codec探针，保留BF16源→FP32编码→原Half持久字段。字段金额称格式投影，不改称本轮fresh逐字段GPU测量。

- [四例字段CSV](TABLE4_CFINAL_FIELD_LEDGER_EXAMPLES_v1.csv)：18个可加组件、实际owner及零差额；G另列为不可再相加的小计。
- 公式、字段映射与来源：源码SHA、实际owner/准入、r计算和共享分类。

本次零模型加载、GPU/SSH/网络、实际tensor拉取和GT读取，未改冻结源码、codec、batch或公开主表。
