# Round21：完整替代校准资源与历史资产成本

本报告披露已实际完成的两模型完整配方AltCal资源，不新增训练或推理。标准CoreKV final VID mid资产保持冻结；新AltCal另立身份。完整原始小聚合中的全部metrics、attempts/returns计数、来源/问题数、source SHA和reference locks保留在[数据JSON](RESOURCE_AND_CALIBRATION_COST.json)，没有把未记录字段补成0。这里只发布聚合、相对接口与SHA，不含问答、逐题分数、张量或机器连接信息。

## 两模型完整AltCal管线

| 模型 | 全角色父源/图像union | 全角色问题union | factor来源/问题 | 联合拟合标量/更新 | 排序单元 | 完整pipeline wall（s） |
|---|---:|---:|---:|---:|---:|---:|
| M1 InternVL3-8B，FP16 | 36 / 36 | 89 | 32 / 83 | 336 / 400 | 224 | 745.7464841611218 |
| M2 Qwen2.5-VL-7B，FP16 | 32 / 32 | 32 | 32 / 32 | 336 / 400 | 224 | 639.8586443590466 |

M1另用gradient16源/16问，Doc交换4源/8问、Text交换4源/6问；这些角色互有重叠，不能相加作独立n。M2 rank在同32源上完成own-fitted排序。336是三张联合参数表，当前活动K因子112；不能把拟合成本写成只拟合112个。M1保留原梯度初排及有限GT交换，M2保留自身C0−C1排序，两者不是相同的排序估计器。

wall为实际单次全管线计时，含其设置、组件子进程和导出；不是独占GPU基准、active-kernel GPUh或费用报价。两套配方与数据角色不同，不据此宣称某模型校准更快。这些计时不包含后续合计512条正式AltCal回答及评分；512答及同题原A的配对质量已经独立闭合。原fit summary的`formal_quality_admitted=false`只描述该拟合阶段，不是当前质量实验仍未完成。

M1采用`M1_LEGACY_PATHS_4TUPLE_ADMIN_FIX_v2`执行变体，由`code/round21_altcal_worker_v2.py`恢复原四路径正确解包，原数值组件/336参数/400步/224排序保持；M2保留108叶源码依赖图，M1为109叶，这不是数据来源数。旧失败证据保留，不用修复后的计时覆盖失败记录或主资产历史成本。

## 组件计时、allocator峰值与GT访问

| 组件 | wrapper process wall（s） | component wall（s） | 默认流event span（s） | peak allocated（GiB） | peak reserved（GiB） | references_read |
|---|---:|---:|---:|---:|---:|---|
| M1_f0 | 314.107042 | 307.339976 | 304.877344 | 17.469323 | 17.695312 | 否 |
| M1_gradient | 124.037175 | 122.585132 | 120.159094 | 16.073960 | 16.398438 | 否 |
| M1_targets | 0.450616 | 0.202272 | null | null | null | 是 |
| M1_exchange | 306.823091 | 304.878316 | 302.845094 | 15.305630 | 15.363281 | 是 |
| M2_f0 | 401.155550 | 398.748834 | 395.009937 | 17.083993 | 17.181641 | 否 |
| M2_technical | 89.295923 | 86.967187 | 82.699820 | 15.724346 | 15.966797 | 否 |
| M2_rank | 149.032796 | 147.641949 | 145.159156 | 15.729351 | 15.994141 | 是 |

process wall是父进程包住子进程的实际时间；component wall是组件内部从模型/程序设置前到数值执行及结果校验的时间，末次event同步和receipt写出在其后。event span含launch/idle gap，不是活跃kernel秒。峰值为各组件重置后的**本进程CUDA allocator**峰值，非NVML整板/进程物理峰值；不同组件峰值不能相加。JSON保留精确bytes，表中GiB仅作显示。`M1_targets`是CPU引用目标构建，GPU_calls=0；它未记录的CUDA event/peak和telemetry保持null。其它组件的GPU_calls原值为null，不能解释成没有GPU调用。

M1排序没有一个独立包住全部排序的单一计时段，因此其统一rank wall留null，直接列gradient、targets、exchange各实测时间。M2单独rank的component wall为147.64194882893935秒，wrapper为149.0327960390132秒。所有完整离线GPUh、active-kernel GPUh和NVML峰值均无相应记录，留null，不用wall除3600替代。

## teacher、TF和GT的实际计数

- M1 factor：83次native teacher prefix、407次teacher suffix/decode、400次student TF、83次final diagnostic TF；模型forward共973次，backward与Adam step各400次。M1 gradient为115次粗粒度native/TF forward与16次backward，不读GT；该粗粒度角色不能拆成更多未记录子类。
- M1 targets读取6个Text目标问题；Doc/Text交换合计14个GT问题，exchange模型forward共1,199次。targets的telemetry原为null；exchange的1,199是原合并角色`gradient_or_exchange_native_and_TF`计数，不能重命名为1,199条GT或独立来源。
- M2 factor：173次记录的native teacher prefix、400次student TF，模型forward共573次，backward/Adam step各400次；173是实际调用事件，不是173张图。M2 technical另有6次forward。
- M2 rank：32次native prefix、32次student suffix、59次reference TF，合计123次forward；该阶段读取离线GT。factor两模型均不读GT。以上是原hook记录的attempts/returns，完整双边计数均在JSON中；teacher实际生成token总数未单独记录，保留null，不能由suffix调用数换算。

## 冻结标准资产与M3 own资料

| 历史标准profile | own来源 | 联合拟合标量 / 活动fK | 更新 / 排序单元 | 已核计时片段（s） | 完整offline wall / GPUh / 峰值 |
|---|---:|---:|---:|---:|---|
| M1 final VID FP16 | 依原分角色来源合同 | 336 / 112 | 400 / 224 | null | null / null / null |
| M2 final VID FP16 | 32 | 336 / 112 | 400 / 224 | null | null / null / null |
| M3 final VID own BF16 | 32 | 864 / 288 | 400 / 576 | fit：585.1369879068807 | null / null / null |

M3原own teacher记录32源/123 tokens；fit有400 forward与400 backward、1,537 loss positions和14,400层级身份核对；rank有32次prefix恢复、32次suffix、56次GT TF及3,168次物理检查。原BF16资产、teacher/fit/rank/export CP均在JSON锁SHA，不能借M1/M2资产替代。M3的585.1369879068807秒从model/book/optimizer设置后开始，含400循环及其后导出/写log；不含初始模型加载、teacher和ranking，不能写成全流程成本。历史未记录的全流程wall/GPUh/peak继续null；本轮新AltCal计时不回填为标准主资产历史实测。

## 原小聚合身份

- M1：`results/round21/altcal/M1_FULL_ORIGINAL_RECIPE_ADMINFIX_v4_g1/PUBLIC_CALIBRATION_SUMMARY.json`，18,561 B，SHA256 `d457863e6dda1fa844611351fe495c1f6d08b32a953bf4782fc2aae74e38d36c`。
- M2：`results/round21/altcal/M2_FULL_ORIGINAL_RECIPE_NEW_SOURCE_v3_g1/PUBLIC_CALIBRATION_SUMMARY.json`，17,560 B，SHA256 `ed86af977376888df4400e7f3f8ecdb206ce5fac369246c48da5cae4a39b2cd7`。

两个小聚合均由Root取回并按FETCH_RECEIPT核SHA/bytes；本报告另对obs197/163完整fit complete的pipeline、来源union、336/400/224与registry SHA逐项一致核验，并连接全部7个原receipt SHA及wrapper计时。JSON原样保存两份小聚合全部统计和源码SHA图；公开JSON是新容器，其字节SHA不与原小聚合混同。大记录仍由服务器项目盘留存，本报告不宣称公开逐题重放。
