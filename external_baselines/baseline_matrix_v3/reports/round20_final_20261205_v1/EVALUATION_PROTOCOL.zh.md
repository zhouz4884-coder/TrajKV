# Round20评测合同

部署方法固定为C-final (VID)中档；图像前缀先形成，当前测试问题和未来query不进入部署编码、残差覆盖或码率决策。离线校准与排序的GT角色、不同模型recipe及已观察来源池在[方法定义](CFINAL_METHOD_AND_CALIBRATION_THREE_MODELS_v1.zh.md)中单列。文本KV保持模型原生FP16或BF16。

四域每域固定500题，旧合法模型输出以相同ID、图像、问题和source/raw承诺复用并统一评分；C-ref结果不改名为VID。GQA采用社区评分，256图×4问；Doc多问保留202来源×3问，不拼接另一个系统来源池凑1024。每问独立复位文本历史，复用同一不可变视觉前缀。

MathVista为official testmini1000，按预定Final/boxed/direct规则抽取并用作者归一化，主比较共同max_new_tokens1024、greedy自由EOS，不用收费judge。8192扩展只由原触顶且未EOS的条件选取，首vocab、原token前缀、图像、stop合同和物理费用逐臂核验；自然EOS原记录合法复用。8192处未EOS如实删失，主表分数保持原1024。

MuirBench保留800题、400 counterpart pairs、300 connected source clusters及全部2–9原图和顺序。所有图像构成问题未知的前缀，这与官方interleaved提示布局不同；共同64-token上限、MC解析，INVALID计0，未采用随机fallback。结果按本视觉适配合同解释，不冒称原leaderboard提示复现。

质量置信区间沿完整来源簇或connected source cluster重采样20,000次，簇内保留全部题和方法；每次以sum(score)/sum(question)计算问题加权ratio，不平均不同大小簇。跨0不证明非劣效或等价。两个模型共享图像池时不虚增独立来源数；固定500和部分研究池曾参与研发观察。服务三seed范围仅作重复运行描述。

费用以实际唯一backing storage核定，包含索引、中心、gain、残差、位置、lookup、码本、校准兼容表和格式开销。报告B、MiB=2^20 B、GiB=2^30 B；单prefix owner、共享固定与边际、精确非视觉prefix、活动history/workspace、进程phase峰分别计价。KVzip按相同N匹配C完整cap，存在整数余量；KIVI保留原分组/保护窗口，报告真实完整费用。Comm的格式边际不等同于服务实测。

服务为本地进程内固定请求轨迹，JPEG已在RAM；模型加载、共享表初始化和固定历史预热位于计时外，冷Q1表示空前缀池。miss的图像处理、神经prefill、编码与真实greedy-EOS执行计入wall。768 MiB持久＋256 MiB活动共1 GiB。all包括Q1–Q4，postfill仅排除实际Q1；run-P95不称pooled P95，ANLS-credit/s不称SLO-goodput。batch B1/2/4/8为相同真实B的强制32步数值/union容量准入，B8是最大已测值，不是EOS吞吐或绝对容量。
