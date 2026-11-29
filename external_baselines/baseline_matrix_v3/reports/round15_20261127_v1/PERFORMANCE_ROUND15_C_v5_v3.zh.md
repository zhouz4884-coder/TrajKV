# Round15：C 的受控执行代价与同图生命周期

本报告记录 M1 InternVL3-8B 上新完成的 C 数值验收、固定32步受控窗口及六方法 EOS 生命周期。C 的任务质量来自单列 VQA 评测；本报告中的条件回放不计新增质量回答。旧 v4 结果保留为历史参考，受控/EOS数字来自新v5窗口，局部读出另列v3微基准。

## 执行与数值验收

C 使用已完成四域500的冻结 C 参数/格式，未更改旧 C500 源码或配置。新执行器复用实际 R 编码，再执行原 C 的 donor、f0、row-VQ 和 native-V 残差转换；真实编码、cache 构造、reader binding 与模型回放都计入工作区间。来源哈希、实际N定价准备、R provenance/finite-owner 审计与最终审计置于计时区间外。仅移除两处不参与编码输出的 SSE 报告计算，原 bank 验证条件、owner 类和 reader 的 mask/位置/dtype 等 guards 保留。

在受控与 EOS 两套8图的并集16来源上，冻结执行器与新执行器通过实际 CUDA payload、owner/alias、完整32步词表 logits 和逐层位置精确比较；另对8个 EOS 来源验证 C 前缀 fork 与独立重建缓存的实际历史读出一致，持久 payload 不变。技术验收保留额外 native cache 的行为不用于部署字节或显存结论。

## 时间量与计数

`work_total` 与 `ttft_work` 是实际同步工作区间之和，剔除审计/哈希/报告空隙；不是不间断的用户端 wall/TTFT。`outer_invocation_wall` 是同一原型调用中实际测得、含审计等工作的外层时间，仍不含模型加载、输入磁盘读取及完整服务请求链。外层减工作量也不被解释为某项审计的净开销。

固定32步由8个冻结 InfoVQA 来源、每来源每方法1次 warmup+3次测量组成：5方法共160事件，其中40 warmup、120测量；每方法24次测量。共同32-token历史构造有256个技术 forward，测量与warmup条件forward分别3840与1280。

EOS 使用另一套冻结的8图、每图8个不同真实问题，精确复用旧 v4 的64条 native greedy-EOS 历史，共293 token，长度2–11、平均4.578125，均因EOS停止。新 EOS teacher生成数为0。六方法×Q1/2/4/8×8来源产生192测量组和720请求，另有6 warmup组/请求；实际条件forward为3342+18。全部canonical质量回答计数为0。

C gate 的512个原生固定历史构造forward、1024个OLD/NEW全32步forward及80个EOS fork forward，和新 EOS 窗口内重复运行的 KIVI 8来源/80 forward，分别属于技术验收；不重复计作64条原生teacher。

## 固定32步窗口

下表为24次测量的平均毫秒。C 编码由 R base、C transform、reader binding、cache bridge 四个实际同步段构成，其他编码为一个同步段；这一计时边界差异随比值披露。CUDA stream interval 包含流时间线上的调度空隙，不称GPU纯kernel活动时间。

|方法|编码 host ms|完整条件模型回放 host ms|work_total ms|outer调用 ms|ttft_work ms|
|---|---:|---:|---:|---:|---:|
|FP16|0.024|1208.525|1776.867|1778.598|609.126|
|R7high|125.875|1835.693|2526.481|2559.603|752.060|
|FullMixed|134.818|2369.501|3065.419|3103.608|773.652|
|KIVI b2/g32/R32|51.952|1503.662|2120.650|2124.040|668.032|
|C：H帧行VQ|361.573|1847.147|2770.553|2871.080|984.844|

C 的 work_total 为 FP16 的1.5592×、R7high 的1.0966×、KIVI 的1.3065×，相对 FullMixed 为0.9038×。C 的完整条件回放比 FullMixed 短，但编码代价更高；它没有取得相对 FP16/R7high/KIVI 的总工作量优势。

|方法|派生 suffix至首token host ms|派生首token后条件tail host ms|160窗口内独立attention owner-read|GPU suffix/decode拆分|
|---|---:|---:|---|---|
|FP16|40.784|1167.741|未单独测量|未单独测量|
|R7high|61.272|1774.421|未单独测量|未单独测量|
|FullMixed|77.734|2291.767|未单独测量|未单独测量|
|KIVI b2/g32/R32|51.044|1452.618|未单独测量|未单独测量|
|C：H帧行VQ|61.438|1785.709|未单独测量|未单独测量|

派生 host 两列来自实际时间戳/区间，包含 context dispatch 和同步；不是 isolated attention kernel 或纯 GPU decode 计时。原160窗口的CSV不混填另一个微基准的数值；下面另列新的单来源局部read。GPU suffix/decode拆分仍为空，不用完整decoder/model回放冒充局部read。

## 六方法 EOS 生命周期与公平复用

FP16前缀复用和四个压缩方法都共享只读图像前缀，每问新建cache容器并重置文本；FP16每问重算也使用相同RAM JPEG。每个Q组只在第一问支付一次setup。原生EOS/惩罚/generation context用于构造旧历史；新计时为共同历史上的真实条件模型回放，不含HF processor/stopping-loop开销，不是自由HF生成吞吐或多轮对话。

下表是每个同图Q组的平均 work_total 毫秒；各格8来源、一次测量，不从旧 v4 复制对照时间。

|方法|Q1|Q2|Q4|Q8|
|---|---:|---:|---:|---:|
|FP16每问重算|736.622|1437.292|2802.960|5673.038|
|FP16前缀复用|739.867|1051.966|1611.219|2852.683|
|R7high复用|960.661|1545.709|2127.331|3896.044|
|FullMixed复用|1058.162|1525.488|2402.800|4281.630|
|KIVI g32/R32复用|831.233|1598.953|1994.882|4155.380|
|C复用|1194.149|1927.472|2353.688|4250.294|

|Q|C work ms|C outer组调用 ms|C/FP16复用 work|C/FP16复用 outer|C快于FP16复用来源数|
|---:|---:|---:|---:|---:|---:|
|1|1194.149|1362.866|1.6140×|1.5118×|0/8|
|2|1927.472|2107.170|1.8323×|1.7301×|0/8|
|4|2353.688|2552.258|1.4608×|1.4347×|0/8|
|8|4250.294|4484.892|1.4899×|1.4818×|0/8|

在Q1/2/4/8，C的平均work和outer均慢于公平FP16复用，且各Q均为0/8来源work更快。仅与每问重算相比，C在已测Q4首次出现较低平均work/outer：Q4为7/8来源work更快，Q8为6/8；不外推网格外的盈亏点，也不把复用本身的收益称为codec独有收益。

C相对FullMixed在Q4/Q8的work均值略低，但outer均值略高；未形成一致的原型外层延迟优势。所有来源配对均值、比值及胜负数见CSV；这些是固定来源上的描述性观测，不是显著性、普遍等价或SLO证明。

## 单来源局部 owner-read 补测

这一个新微基准沿用冻结的 InfoVQA 来源和N=256、层0/27。一次native FP16前缀、suffix与条件decode调用捕获共同Q、精确文本KV和原始位置，克隆后供R、R7high、FullMixed、C四种owner使用；suffix的nq=25/nt=29，decode1为nq=1/nt=30。四种格式由同一套native隐藏状态和文本历史驱动。

16个case×2路径产生32个计时行：每路径一次first probe、一次warmup和三次测量，共160次局部attention调用，其中96次测量。capture只有3个模型forward，新增HF teacher和canonical质量回答均为0。各case严格包装/raw输出逐位相同，重复输出一致，输入和owner payload不变，四种格式的共同输入及stride均核验一致。

strict是保留guards的实际owner.attend；raw仅在相同不可变参数的严格调用成功后用于诊断，未安装到serving模型。raw仍含state绑定/清理、Python reader、q的WHT/bias等工作；CUDA stream interval也可能包含host调度空隙，二者都不是纯attention kernel活动时间。

下表均为三样本均值，单位**微秒**。完整mean/median/min/max与first probe/cache活动另见新CSV；first probe不保证独立冷cache，不参与下面的稳态均值。

|phase|layer|格式|strict host μs|strict stream μs|raw host μs|raw stream μs|
|---|---:|---|---:|---:|---:|---:|
|suffix|0|R|846.309|841.973|398.077|394.869|
|suffix|0|R7high|773.512|769.813|393.671|389.995|
|suffix|0|FullMixed|1323.015|1319.051|393.231|389.568|
|suffix|0|C|1329.874|1324.363|396.841|393.280|
|suffix|27|R|745.944|743.403|392.508|389.291|
|suffix|27|R7high|746.797|743.563|390.434|386.763|
|suffix|27|FullMixed|1373.195|1369.515|395.971|392.203|
|suffix|27|C|761.491|758.453|402.821|399.765|
|decode1|0|R|752.944|749.493|384.247|380.661|
|decode1|0|R7high|747.407|744.021|381.577|378.315|
|decode1|0|FullMixed|1328.661|1325.280|393.941|390.517|
|decode1|0|C|865.806|862.144|844.592|842.091|
|decode1|27|R|740.047|736.341|385.237|381.568|
|decode1|27|R7high|738.867|735.509|491.599|487.328|
|decode1|27|FullMixed|1338.935|1335.136|527.847|522.101|
|decode1|27|C|754.701|751.659|393.010|390.176|

C的decode1/layer0 raw host三样本范围为403.877–1679.761 μs，中位数450.138 μs，均值844.592 μs；该格的波动保留在数据中。

局部结果覆盖一个N和两个层，且格式按固定顺序运行、每格仅三样本；不据此推断一般kernel优势，不把strict−raw解释为guard的净开销，也不将两层乘以28或32来合成整模型成本。它补齐局部read的实际测量范围，不能改变上文已实测的160事件或198组工作/outer结论。

## 持久化、峰值与结论

|格式|受控视觉KV/owner均值 bytes|EOS全部持久前缀唯一storage均值 bytes（Q8）|
|---|---:|---:|
|FP16|78905344|79145728|
|R7high|8864645|9105925|
|FullMixed|7687797|7929077|
|KIVI b2/g32/R32|15859456|16100736|
|C：H帧行VQ|7681033|7922313|

FP16视觉行按native缓存视觉K/V区域计费；压缩行含真实codec元数据/常量/位置owner。全持久前缀列由实际唯一storage去重，另含精确文本和外部位置buffer。编码临时量、live request、persistent owner和进程CUDA峰值分别报告。

受控窗口各方法最大allocated为16,399,521,792 bytes，reserved为16,519,266,304 bytes；EOS窗口最大allocated为16,399,521,792 bytes，reserved为16,571,695,104 bytes。C的持久owner节省未转化为本次最大进程峰值下降。各组只reset峰值统计，不清空allocator cache；C峰值还可能包含区间外审计临时量，不能称为最低serving workspace。

这组证据支持C的持久化节省与实际质量—存储工作点，不支持相对公平FP16复用的Q≤8平均速度优势。质量、受控工作、原型outer和局部算子成本保持区分；局部C attention-read已在上述单来源、两层微基准中补测，其数值不扩展为整模型或全500成本。模型/域泛化与M2结论不由本M1性能窗口替代。

## 可复核范围

服务器CPU核对原始完成SHA、160/198 PASS覆盖、全部已发布聚合字段、共同source/history/repeat配对、分段守恒、encode别名不重复、setup只支付一次、独立文本重置和native前缀释放。只取回方法或方法×Q、计数与hash元数据，未拉回逐请求records/groups、teacher/native历史、问题或回复。原始证据留在项目服务器，本交付不声称公开完成逐题原始重放。

配套：ROUND15_C_CONTROLLED_RESOURCES_v1.csv、ROUND15_C_CONTROLLED_COMPARISONS_v1.csv、ROUND15_C_EOS_RESOURCES_v1.csv、ROUND15_C_EOS_COMPARISONS_v1.csv、ROUND15_C_PERFORMANCE_COUNTS_v1.json；局部补测见ROUND15_C_LOCAL_READ_RESOURCES_v1.csv、ROUND15_C_LOCAL_READ_COMPARISONS_v1.csv、ROUND15_C_LOCAL_READ_COUNTS_v1.json。
