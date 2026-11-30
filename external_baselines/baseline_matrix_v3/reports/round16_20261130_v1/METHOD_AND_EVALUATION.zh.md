# Round16 冻结 C：算法、校准与评测协议

本文件定义图像先编码、问题后到达条件下的冻结 C 方法。C 将完整视觉前缀的 K/V 编为四维乘积码、逐行 Half gain、逐通道 Half mean 和按固定优先序分配的符号残差；当前问题到达后，直接读取 packed 视觉表示，与 FP16 文本 KV 共同完成原生生成。**C-mid 是统一主参照；low43、mid、high 是同一基底编码格式、码本与参数的三个预设覆盖预算，不按域拼接最优点。**

本文只确定算法、来源及比较合同，不宣告 Round16 所有质量单元、统计或交付已经完成。Round16 收尾包括 M1 三档四域、冻结外部对手、M2 四域和参数冻结后的 Doc400，以及各自评分、报告与轻量交付核验。受控速度、全模型峰值显存、多问复用、真实缓存池与 goodput 移至 Round17；质量运行中的 instrumented wall time 或 allocator 观察不替代这些测量。

## 1. 身份、输入和符号

主方法冻结文件 `C_FINAL_FREEZE_v3.json` 的 SHA256 为 `e67c0a03ff85828983d7ec85668a2242d014c88acfdf9773e9079edc661aedda`。中档 candidate 的 canonical SHA256 为 `bda92ff90d5eac94bfa81a2cc666b26ef9539c222018e8b6a34aa4ff31a80329`，字段为 `v_mode=norm`、`v_identity=false`、K/V 均使用原 G4_16 书、`rate=mid`。这里的 `norm` 是范数匹配的行 gain，既不包含 LS/整包选择，也不执行坐标下降。B1、替换码本、新 K、重拟合和 LOG gain 等独立探索不属于本 C 定义。

| 符号或名称 | 本文含义 |
|---|---|
| \(N\) | 真实视觉 token 数；不为凑预算增添 token |
| \(K_i,V_i\in\mathbb R^{128}\) | 一层一个 KV head 的第 \(i\) 个原生 FP16 视觉向量；K 已遵守该模型的原生位置变换 |
| \(H\) | 固定、归一化的 128 维 Walsh–Hadamard 变换（WHT）；理想实数下 \(H^{-1}=H\) |
| \(Q_{16}(x)\) | 将实际计算结果转换成 IEEE FP16（Half），而非理想实数恒等操作 |
| \(C_4\in\mathrm{Half}^{16\times4}\) | 冻结 G4_16 书；K/V 在当前 C 中别名到同一 128 B storage |
| stage | 一个指定 axis/layer/KV-head 的一段 128 维符号残差；当前 ranking 的224项全部只有 depth0 |
| owner | 返回后持续拥有的实际 GPU storage；跨层别名去重后计费 |

图像前缀截至最后一个原生视觉 token。图像编码只读取此边界前的原生 KV、视觉位置和声明的离线参数，不读取当前测试问题、GT、当前问题 query 或未来轮次。问题到达后，使用完整原始 suffix、原生生成准备逻辑、mask、GQA 和位置；所有非视觉文本 KV 保持 FP16。物理压缩长度不代替原始逻辑位置或完整因果历史。离线校准可使用校准问题及 teacher 轨迹，须按下文来源单独披露。

## 2. K 基底与 K 残差

M1 每层、每 KV head 先在 FP32 中计算原生 K 的 token 均值，并只存其 Half 结果：

\[
\mu_K=Q_{16}\!\left(N^{-1}\sum_i K_i\right),\qquad
Z_i=H\bigl(\operatorname{float}(K_i)-\operatorname{float}(\mu_K)\bigr).
\]

令 \(r_i=\|Z_i\|_2\)，将 \(Z_i/\max(r_i/\sqrt{128},10^{-20})\) 划成32个四维块。每块按实际 FP32 距离表达式 \(\|p\|^2+\|c\|^2-2p^Tc\) 选书中最近码字，`argmin` 处理同值；将32个四位索引两两打包为16 B。所选码字串接为模板 \(T_i\in\mathbb R^{128}\)。存储 gain 保留两个独立 Half 边界：

\[
a_{K,i}=Q_{16}\!\left(\operatorname{float}\!\left[Q_{16}\!\left(
\frac{r_i}{\max(\|T_i\|_2,10^{-20})}\right)\right]f_K\right),\qquad
L_{K,i}^{(0)}=Q_{16}\!\left(T_i\operatorname{float}(a_{K,i})\right).
\]

\(f_K>0\) 是本层/head 的继承参数。实际资产的 `key_gain_mode=centered`：它只折入行 gain，**不乘 K mean**。把两个 Half 转换合并为一次、把 factor 放到赋码前或再次缩放残差，都会改变方法。norm 匹配也不等于给定模板的最小 SSE gain，更不是全局最优赋码。

若冻结分配选中此 K head，误差在原生中心化 WHT 单位中计算：

\[
e_{K,i}=Z_i-\operatorname{float}(L_{K,i}^{(0)}),\quad
\alpha_{K,i}=Q_{16}\bigl(128^{-1}\|e_{K,i}\|_1\bigr),\quad
L_{K,i}^{(1)}=Q_{16}\bigl(\operatorname{float}(L_{K,i}^{(0)})+
\operatorname{float}(\alpha_{K,i})\operatorname{sign}_{+}(e_{K,i})\bigr).
\]

其中 `sign+` 对零取正号，128个符号打包为4个 int32（16 B），每行另存2 B Half alpha。未选中时保留 \(L_K^{(0)}\)。K residual 逼近原生 \(Z\)，不是再次乘 factor 后的目标。mid/high 的现有 K 字段与所选 K residual 值沿已准入父 C 保留；low43 只保留其保护前缀中的 K stages。

## 3. V 的 f0、行码与原生目标残差

### 3.1 先由原生 V 得到旧 Lloyd 统计

对每个 layer/head/channel，将全部 \(N\) 个原生 V 值作为一个组。初始二分阈值为该通道最小值与最大值的中点，三次计算两类均值；前两次再用两均值中点重新分类，比较为严格 `>`，空类使用另一类均值。最后分别存算术端点 \(m=Q_{16}(m_0)\) 和 \(s=Q_{16}(m_1-m_0)\)。这些是旧通道 Lloyd 的真实 Half 端点；\(c=\operatorname{float}(m)+\tfrac12\operatorname{float}(s)\) 不等于通道算术均值。

### 3.2 f0 只应用一次，再编码行方向

用本层/head 的冻结标量 \(g>0,u\)，在 FP32 中构造

\[
X_i=g\operatorname{float}(V_i)+(1-g)c+ug\operatorname{float}(s),\quad
\mu_V=Q_{16}\!\left(N^{-1}\sum_i X_i\right),\quad
y_i=X_i-\operatorname{float}(\mu_V),\quad r_i=\|y_i\|_2.
\]

这里 \(c,s\) 是逐通道向量，\(g,u\) 是逐 head 标量。对 \(H(y_i)/\max(r_i/\sqrt{128},10^{-20})\) 做与 K 相同的32块 G4_16 最近码字赋码，串接为 \(T_{V,i}\)，存储

\[
a_{V,i}=Q_{16}\!\left(\frac{r_i}{\max(\|T_{V,i}\|_2,10^{-20})}\right),\qquad
L_{V,i}^{(0)}=Q_{16}\bigl(T_{V,i}\operatorname{float}(a_{V,i})\bigr).
\]

零范数行固定使用零索引与零 gain。每 token/head 的 V 索引为16 B、gain 为2 B；每 head 的128维 mean 为256 B。Lloyd 端点、原生 V、\(X,y,r\) 均为编码临时量，不随 owner 持续保留。编码前的 \(X\) 仿射校准不在读端再做一次。

### 3.3 符号残差面向 native V

V 基底围绕校准 \(X\) 编码，而 V residual 明确面向原生 V。真实逐行物理解码与残差更新是

\[
\widehat V_i^{(d)}=\operatorname{float}(\mu_V)+H\bigl(\operatorname{float}(L_{V,i}^{(d)})\bigr),
\quad R_i=H\bigl(\operatorname{float}(V_i)-\widehat V_i^{(d)}\bigr),
\]
\[
\alpha_{V,i}=Q_{16}\bigl(128^{-1}\|R_i\|_1\bigr),\quad
L_{V,i}^{(d+1)}=Q_{16}\bigl(\operatorname{float}(L_{V,i}^{(d)})+
\operatorname{float}(\alpha_{V,i})\operatorname{sign}_{+}(R_i)\bigr).
\]

当前 C 的覆盖只有 depth0，选中 head 更新一次；未选中 head 不存 residual。代码中的物理解码在逆 WHT 和加 mean 后没有额外 Half 转换；本地码字乘 gain 与每次 residual 相加则有 Half 转换。理想实数下 sign 更新可降低固定基底的欧氏误差，但实际 Half 更新没有 high 对 mid 的逐行回退，且任务分数不由 native SSE 单调决定。不能将此机制写成任务正确率保证、校准 \(X\) 误差保证或全局最优解。

## 4. packed 注意力与文本通道

实际 reader 从 packed 索引加载书、gain 与选中 residual，在局部 WHT 坐标中复现上面的 Half 乘法/加法，不持续物化完整 native/dense 视觉 K/V。视觉 logit 为

\[
\ell_i=\frac{Q_{16}(H(q))^T L_{K,i}}{\sqrt{128}}
+\frac{\operatorname{float}(q)^T\operatorname{float}(\mu_K)}{\sqrt{128}},
\]

文本分支直接使用原生 FP16 \(q,K_{text},V_{text}\)，原绝对位置决定共同 causal mask。视觉块先于文本块进入同一个 online softmax 归一化过程，分开累计局部 V 分子与文本分子。

具体地，每块的 FP32 非归一化权重为 \(p\)，进入矩阵乘法前转成 \(w=Q_{16}(p)\)。reader 按同一 online rescale 累计视觉分子 \(A_V=\sum w_iL_{V,i}\)、文本分子 \(A_T=\sum w_jV_{text,j}\) 与**视觉 Half 权重质量** \(M_V=\sum w_i\)，分母用 FP32 \(p\) 累计。最终先对 \(A_V\) 做 FP32 逆 WHT，再计算

\[
o=\frac{H(A_V)+M_V\operatorname{float}(\mu_V)+A_T}{\max(D,10^{-30})},
\]

并将结果写入 Half 输出。\(M_V\) 不能用视觉 token 数、FP32 softmax 质量或文本质量替换。此表述是实际有限精度操作的定义；理想实数中“先逐 token 逆变换再求和”的恒等式不代表两条有限精度执行路径逐位相同。M1 的 GQA 为28 query heads/4 KV heads；M2 同样保留其原生 GQA、mRoPE 与输入准备合同。

## 5. 三档分配与完整字节预算

M1 使用28层、4 KV heads、D=128。codec 的32对齐合法核价域为 \(N=256,288,\ldots,2304\)；正式 M1 原生长度由每 tile 256个视觉 token 与实际 tile 数决定（含实际 thumbnail），不通过 padding 凑预算。令 \(s\) 为实际选中 stage 总数：

\[
E=2\times28\times4\times128N=28672N,\quad
B_C(N,s)=(4040+18s)N+61065,\quad b_C=\frac{8B_C}{E}.
\]

FP16 视觉 KV 参照为 \(2E=57344N\) B。费用按**实际唯一 storage 容量**核对；同 cap、同 coverage、同实际 bytes 是不同合同。这里的 bytes 是所列唯一张量 `tensor.untyped_storage().nbytes()` 去重之和，不是 CUDA allocator 的 allocated/reserved 总量，也不是整个模型进程的峰值显存。

| 完整 owner 字段 | 字节 |
|---|---:|
| K/V 四位索引，两轴×112 heads×16 B/行 | \(3584N\) |
| K/V Half 行 gain，两轴×112 heads×2 B/行 | \(448N\) |
| 一个共用视觉位置图 | \(8N\) |
| 选中 stage 的符号16 B＋Half alpha 2 B/行 | \(18sN\) |
| 图像专属 K/V mean | 57344 |
| 图像/覆盖专属 residual lookup（含别名视图） | 1792 |
| 书128＋ranking448＋policy5＋三个 FP32 参数表1344＋format4 | 1929 |

单视觉 owner 全额支付上述常量。mean 和 lookup 虽不随 \(N\) 线性增长，仍属于图像/分配专属字段，不能作为全局共享表扣除。只有真的指向同一 storage 的固定书、参数与格式表才可在多 owner 总账中去重；本文不将该理论计费规则充作已测真实缓存池。

令冻结224项优先序为 \(P\)，其中前43项为受保护前缀，其 canonical SHA256 为 `31a5f9ec3d6464139fe040138d045cb1b61872b171fd1f8566f575e7926fbf4a`。当前三档均使用原书，新增书/format 费用为0：

1. **low43：**取 \(P[:43]\)，固定 K23/V20；\(s=43\)。
2. **mid：**先求 \(r=\lfloor(1670N+65408)/(18N)\rfloor\)，旧 R 完整 cap 为 \((3816+18r)N+89737\)。换成 row-V 的净增量为 \(224N-28672\) B，退款 \(t=\max(0,\lceil(224N-28672)/(18N)\rceil)\) 个 stage。只从 \(P[43:r]\) 中末尾的 V 项退款，完整保留 K 与保护前缀；最终 \(s=r-t\)。
3. **high：**先按历史 high 格式求 \(h=\max(0,\lfloor(\lfloor32256N/5\rfloor-(5608N+91653))/(18N)\rfloor)\)，合法 cap 为 \(B_H=(5608+18h)N+91653\)。C 可用 stage 数 \(m=\lfloor(B_H-(4040N+61065))/(18N)\rfloor\)。保留 \(P[:r]\) 的全部 K，按 \(P\) 的 V 相对顺序取最多 \(m-\#K\) 个 V，最终按 \(P\) 排列。cap 的来源不表示实际 C 改用 K2；它仍使用 G4_16 的 K1 基底。

完整65个合法 \(N\) 的195行费用表已用独立纯整数路径与 production quote 核对。mid 的 K 数49–55、V数33–44；high 的 K 集合逐 \(N\) 与 mid 相同，V数64–83。high 相对 mid 新增20–50个 V head 的第一段 residual，既不是所有 head 全面升精度，也不是每个已有 head 加深。low43 与 mid/high 的 K 覆盖不同。

| \(N\) | 档位 | K/V stage 数 | 完整 B | 有效 bit/元素 |
|---:|---|---:|---:|---:|
| 256 | low43 / mid / high | 23/20；55/44；55/64 | 1293449；1551497；1643657 | 1.40975；1.69100；1.79144 |
| 1280 | low43 / mid / high | 23/20；49/34；49/81 | 6222985；7144585；8227465 | 1.35650；1.55740；1.79345 |
| 2304 | low43 / mid / high | 23/20；49/33；49/82 | 11152521；12769929；14802057 | 1.35059；1.54646；1.79255 |

这是静态报价示例，不是每个 \(N\) 都做过 GPU 测量。正式结果另报各域实际完整 bytes、逐题有效码率均值/最大值、超帽数和回退数。“约1.35/1.55/1.8”是工作点说明，不是统一每元素位宽或每图同一严格上限。阶段数在图像编码时由 \(N\) 和预设档位决定；没有当前 query/置信度触发的动态切档，也未证明现有码流可零拷贝截断为另一档。

## 6. 校准来源与实际训练合同

### 6.1 G4_16 常量书

原书由固定 seed `20261116` 的标准 Gaussian 先验拟合，65536个训练四维向量、16384个验证向量、40次迭代，导出16×4 Half 常量共128 B。它不使用模型、任务问题或图像数据；书的先验拟合与下面的模型相关 f0/ranking 校准是不同操作。

### 6.2 继承 f0：teacher 目标，基础权重冻结

当前 M1 f0 为112个 \(f_K\)、112个 \(g\)、112个 \(u\)，共336个编码器参数。其父资产来自原 `metadata_followup_v1_s0_all_kv.json`：32图、83个单问 case（32图内包含多问）、400步，模式 `compressed_question`，原生 teacher 最多8个 greedy token（遇 stop 提前停止），`labels_used=false`、`model_weights_frozen=true`。原模型参数 `requires_grad=false`，当前 C 未重新拟合这些数值。

原配置与 manifest 匹配的实际源码定义了：`torch.manual_seed(1212)`；三个零初始化的参数表 \(k_g,v_g,v_o\in\mathbb R^{28\times4}\)，导出 \(f_K=\exp k_g,g=\exp v_g,u=v_o\)；Adam、学习率0.003；按冻结 case 顺序以 `step % 83` 循环，一步一个 case，共400次更新。目标为 teacher 概率到 student 概率的 token 平均 KL：

\[
\mathcal L=\operatorname{mean}_{token}\sum_v p_T(v)(\log p_T(v)-\log p_S(v))
+0.01\,[\operatorname{mean}(k_g^2)+\operatorname{mean}(v_g^2)+\operatorname{mean}(v_o^2)].
\]

反向使用 dense attention 的 STE，前向用实际 packed reader，代码检查 surrogate 前向与 packed 前向相同；它不等于对离散索引精确求导。每步后 \(k_g,v_g\in[-0.7,0.7]\)、\(v_o\in[-0.35,0.35]\)。原校准使用 G4_256/K2 书与 channel-Lloyd V；后来 K2→G4_16 的三个数值表全部原样继承。不能把这些参数写成针对当前 row-V、high 档或新书重新拟合的结果，也不能因基础权重冻结称整个方法完全 training-free。

83个 case 的来源可追溯到官方 DocVQA validation 的32图分组：排除当时 legacy1000 的全部 UCSF 来源文档后，按 `SHA256('trajkv-next-docvqa-v1:'+source)` 排序取前32来源；每来源按相同带 page 域的哈希选一页，问题按 numeric questionId 排序最多6问；再从每页前3问展平得到83个单问 case。此分割没有使用模型结果选源，但当时的“来源隔离”只相对于其排除集合，不能外推为对后来的 fixed500 隔离。

### 6.3 继承 ranking：含 GT 的离线分配选择

当前 `policy_k1_cond.json` 与原 `exchange_key_cal8/gt/policy_conditional_batches.json` 身份相同。它包含完整224项 stage0 优先序，沿用 channel-Lloyd V、固定43-stage 条件下的旧选择结果；未为 C 的 row-V 或 high 覆盖重新校准。

其原 manifest 为 Doc4来源8问、Text4来源6问，共8来源14问。每域按独立 source ID 的 SHA256 排序取前4来源，每来源按问题身份顺序最多取2问。8个候选交换对由已冻结 gradient ranking 提出，分4批；每批使用当前 packed student 的**GT teacher-forced NLL**评估联合交换，最多接受1个有正改善的合法交换。问题平均→来源平均→域平均等权聚合。GT 目标含 EOS，最多32 token；并行收集的 Full self 目标最多4 token，是另一项诊断，不是本 policy 的主选择目标。原源码 seed 为1212。

候选 proposal 所依赖的更早 gradient16 使用旧83-case 映射中的16图/16问、Full 自生最多8 token 的 pooled CE backward，记录 `gold_answers_loaded=false`；其16张原图与16个 Doc 来源簇均为 f0_32 子集。该过程生成敏感度×失真的排序代理，不是新自由回答或当前 high 的边际任务收益测量。最终 policy 的8-source GT 选择与 f0 的 teacher-only 校准必须分开披露：**f0 的 `labels_used=false` 不适用于整个 C 的参数与分配来源。**

### 6.4 曝光、开发集与 Doc400

已审继承 f0 与 Doc500 重叠15张原图、18个 UCSF 来源簇、15个同域 question ID；f0 对其余三域的对应已核交集为0。ranking 的 Doc4来源按实际图像 SHA 与来源簇核实为 f0_32 子集，上游 gradient16 同样包含于 f0_32。ranking 的 Text4图/6case 对固定 Text500 另有**1张原图、1行、1个来源簇和1个同域 question ID**的直接交集，同题与同图同时重合；其对 Info/Doc/Chart500 的原图交集均为0。因此“其余三域0曝光”只适用于 f0，不能泛指整个 C。

就当前已追到的 M1 C 主方法链，来源包括 f0 的 Doc32图，以及另行参与 GT ranking 的 Text4图；Doc ranking4与 gradient16均已包含在 Doc32中，不能重复加图。case 数按各自校准用途分列，不把重叠用途直接相加为独立样本。Text4中2图不在旧 f0/query32 并集，旧“56图已知并集”仍只代表其原声明集合，不能改称方法或项目历史全部来源的穷尽并集。上述均为来源身份审计，不是分数变化的因果解释。

R16 query32（Doc8/Text16/Info8）和实际 bookfit24 与四域 fixed500 已审图像 SHA、来源簇、同域问题 ID 交集均为0；它们是独立探索资产，**不自动并入当前 C**。原 Doc500 保留500分母；排除已知校准来源簇得到的 Doc482 是固定子集离线附表，不改写原主表，也不与新 Doc400 合并。

Text499 是另一个仅从原 Text500 既有预测派生的敏感性附表：保留原顺序，排除与 policy Text4 原图 SHA 或同域 question ID 匹配的行；两条件的并集是同一行，故留499。各方法使用同一固定过滤，不重选主方法、不改写500主表，也不将500与499的差解释为曝光的因果效应。Doc482 沿已冻结 kept-ID 文件，SHA为 `2d519ad2e4eadb8173ec8e740d3b7ebed11ec09e4c5aff9d9732aeef8aa0f719`；Text499 单行私有排除身份文件 SHA为 `7cf3bd44457a12eb3e76ff970b6f779642c8c95a04fd44bbb567350c1501ccd2`，公开材料只提供规则、计数和哈希。

Doc400 从冻结官方 validation 元数据中排除原 Doc500 及声明的已知校准原图 SHA、来源簇和同域问题 ID，再按固定 seed `20261130` 稳定选择400个独立 UCSF 来源簇、400张不同原图、每簇一问。具体为每合法簇按 `original_split_row` 取首问，簇按 `SHA256(seed + NUL + 'docvqa' + NUL + cluster_id)` 排序取前400，跳过重复图像；先冻结身份，再复制独立 refs。最终方法和参数冻结后，使用独立输入角色、新角色数值门、同角色 native400 和实际输入字段绑定，再执行 FP16/C-mid/CommVQ-b2 的一次性补充比较；结果不用于重新选方法。它只说明声明来源之外的后续确认，历史 native 全量结果曾被观察，不能称全项目从未见过的盲测。

新增来源审计还以实际 Doc400 输入做服务器端投影：ranking Text4原图与400张原图的 SHA 交集为0；Doc ranking/gradient 来源已由 f0 子集关系覆盖，没有因此发现 Doc400 的新增来源缺口。

## 7. 两模型的生成与预算合同

| 项目 | M1 | M2 |
|---|---|---|
| 模型 | OpenGVLab/InternVL3-8B-hf | Qwen2.5-VL-7B |
| HF revision | `259a3b64a14623c0ec91a045cb43f7c5af5fa6af` | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| 权重与计算 | 原始完整 FP16、冻结 | 原始完整 FP16、冻结 |
| processor | 原生处理、max_patches=8 | 原生处理、min_pixels=200704、max_pixels=1003520 |
| 位置 | 原生视觉 token、原串行位置、原 RoPE | 原生 mRoPE、原视觉 token 和串行因果位置 |
| 自由生成 | greedy、seed0、最多64新 token | greedy、seed14、repetition_penalty=1.05、最多64新 token |

两模型均使用换行后缀 `Answer the question using a single word or phrase.`；问题未知的 prefix 条件不能通过改变后缀、视觉 token 数或解码策略替换。M1 当前冻结 tokenizer 的有效 `clean_up_tokenization_spaces=false`，与显式 False 的 CPU 控制一致；M2 沿本模型自己的冻结解码入口。

M2-C 使用自身拟合 f0、完整224项 ranking、原生位置和实际 \(N\)，不套用 M1 的拟合数值、保护前缀哈希或费用系数。其 V 共用同一算术定义，但从 M2 原生 V 和自身 Lloyd 统计计算 \(X\)。M2 的旧 channel-V 按 \(\lceil N/32\rceil\) 存储，row-V 改为实际 \(N\)；退款公式显式包含旧尾部位数，且完整 owner 另计原生 mRoPE 的8 B delta。正式费用来自 M2 的实际唯一 storage 与绑定 quote，不从 M1 的对齐公式推算；不得生成 ghost token 来凑对齐。

当前 M2 Doc/Chart 的真实主配置绑定同一组自身资产：f0 为 `36970a89beef1751492f514310923b7040ec64da7150f60b09e4cf58e52015c0`，rank 为 `d7528aceb1cdd8174e4dee46320bfa576dd7a5f7c23f32f2f8c7caf148c023b0`。f0 使用32来源（Info16/Text8/Doc8）、336参数、G4_256 fit 后由 G4_16 继承、原生 teacher next-token KL、packed 前向/dense STE；Adam lr0.003、正则0.01、400步、最多8 teacher token，模型原生 seed14，基础权重冻结、`labels_used=false`。真实记录有32次 teacher generation、123个 teacher token、400个拟合 TF suffix forward/400次 backward，均不是自由任务回答。

M2 ranking 则明确读取参考答案：32来源，取第一参考的前最多2个 tokenizer token 作固定 TF history；在自身拟合 K2/V1 base0 student 的最后一个 query 上，以完整可见视觉＋原生文本 attention，逐次改变一个 axis/head，比较经实际 \(W_O\) 投影的平方误差 \(C_0-C_1\)，较大者优先；并以 axis K先V后、layer/head升序处理同值。局部重放为 FP32 softmax、Half head 输出、FP32 \(W_O\)。其32 prefix＋32 suffix＋56 reference-TF forward、56 reference token和0 free answer，属于排序校准，不是任务质量。这个单轴局部代理不是联合全局最优证书。**M2 整体同样不能称 label-free。** 当前资产/receipt 身份来自实际主配置的小型 allowlist，不用旧 epoch 或计划值代替。跨模型结论仅覆盖实际闭合的单元，20题 fresh native 控制、历史兼容复用和新生成分别计数。

当前 M2 fit32 与 rank32 使用完全相同的输入字节，SHA为 `e11e5ebdf492f2b37e99da9c3a66ce6336831f8d0d262bf2a38c228a74d37096`，32张原图、32个同域来源簇、32个同域问题。按实际绑定配置引用的每域完整500题做服务器端身份比较，原图SHA、同域来源簇、同域question ID三种交集在四域均为0；Info/Text检查的是完整500输入，不仅是新跑372部分。该事实仅覆盖当前这套M2校准输入，不代表全部项目历史从未观察过测试。

两模型共享表示、packed 读写和按实际 owner 退款的预算结构；校准算法并不完全相同。M1 继承 teacher-KL f0、gradient 候选与 GT conditional 交换排序；M2 使用自身 teacher-KL f0 和 first-reference/last-query/W_O 的 C0−C1 排序。这是分别使用本模型数据、目标和参数的迁移评测，不是零样本套用 M1 参数或同一套排序拟合程序。

## 8. 评分、配对统计与证据等级

四域各使用冻结500题：InfoVQA、TextVQA、DocVQA、ChartQA。Info/Doc 用冻结 matrix_v3 ANLS；Text 用 MMF 十票评分；Chart 用绑定官方来源的任务指标。原生参照与压缩方法必须满足输入、后缀、processor、生成、位置、方法及评分身份兼容，历史 raw 必要时统一离线评分并保留旧报告。不得直接把旧 R7 分数混入新评分合同。

本轮新算及来源隔离派生的分域比较，先对同一输入取方法对的逐题分数差，再按来源簇有放回 bootstrap：10000次、seed `20261130`，报告差值与95%描述性区间。已闭合的 Round15 历史基准可直接复用其原500题均值和资源，新增推理为0；若引用原区间，保留原2000次、seed `20261127`及其来源说明，不将旧区间冒充本轮统一重采样。四域宏平均为四种主指标的等权汇总；宏区间在各域内分别按来源簇重采样，再以 Info/Text/Doc/Chart 固定域序等权平均。每一对方法使用本对实际差值，不能借用另一对标准误。改善/恶化/同分、raw/token 一致率分别报告；同分不等于同答案。区间未经多重比较调整，跨零不证明等价或非劣；正式非劣需另有事前 margin 与多重性合同。

固定500已用于开发观察，不包装为盲确认。mid 与 FP16 的兼容历史回答复用不计为本轮新回答；low/high 新运行与历史参照分开。缺失、失败和部分记录不得静默移出主分母；未运行单元留空。自由回答、teacher 生成、TF/固定历史重放、数值门、校准优化、CPU评分和重复 view 各自记账。

原 high 配置可能在某域好于 mid、另一域差于 mid，完整报告均保留。已有65个 \(N\) 的整数证明支持 high 保留 mid 全部覆盖及相同 K；它不证明所有真实 CUDA 新增 V head 的基底字节相同。新增 head 由 depth0→depth1 时会从 per-head NN 路径重建基底，而原 C 采用 full-layer NN；130个真实书/f0的 CPU 合成 case 未见 code/gain/local 差异，不能外推为真实 CUDA 特征的逐位证明。现有代码与 CPU 审计未发现漏 mean、重复 f0、错误 WHT 单位的明确 bug，但尚未将高档域间差异归因到某一机制。

外部对手分别声明原算法、视觉迁移、校准与 reader：CommVQ-b2、centered-K TurboQuant34 和问题未知的 KVzip-Cmiddle 为冻结比较点。centered-K 是独立适配身份，新增 mean 计费；原 TQ 异常失效点保留但不充作正常强对手胜负证据。CommVQ/centered-TQ 的当前质量参考路径可临时物化 dense KV，其 wall time 不代表优化服务速度。外部方法本身的 gate、同预算费用与来源合同逐项验证。

## 9. 可核查的轻量来源身份与公开范围

以下为逻辑文件名与 SHA256，不要求读者访问机器路径。源码哈希用于精确描述本次已审实现，不表示本阶段公开实现源码或完整运行配置。

| 工件或逻辑身份 | SHA256 |
|---|---|
| `round16_bank_v1.py` | `e20082b96383451b41423a49783b4ba8f7135be10c18a2c91dbacaff84235827` |
| `round16_attention_v1.py` | `cd5236d55dff8b7f110243e1bc26424c9b1023c8db9c84bf515f2b646086bc88` |
| `round16_v_codec_v1.py` | `4f723f37132091284dd81daca5d47963d29af055e3ba5eb9e7b40e79c3f6ab74` |
| 原 G4_16 书 | `af29f26ddcbdf4ac6f098c3df497d2d741f0e7909c13ecc090194446846c9589` |
| 继承 f0 | `8f47c56af5fe5e4da99bae05b83084173c5a55601c46c91130894075907e9cea` |
| K2 f0 父资产 | `d60fe4ffcf31e36306ed2c5a4069634627c83b3af2f0b86fdb5c37e456113671` |
| `policy_k1_cond.json` | `505dbbbc67d50023ec0f60fb31ab9a31b0a27212fe7c3e8a2e72de0307b3f38f` |
| 原 f0 配置 | `38f5f028968a674bed35755eda80dc4f8e75eac5e7c498bf491afe1cb9bfec68` |
| 原 f0 manifest | `06a529789b974fe58878da6c9e74b8e2af143762e86dc516c2fc7edc528ca417` |
| 原 `calibrate_direction_metadata.py` | `a10f401071c3124cd2fba24677883f157a04fa032449514bb4272b118ea105db` |
| 原83-case 来源映射 | `b615cd5eff5a4fc3d039a3db98f5f76e2eaec8e9c8020942885096691af36a48` |
| 原 ranking GT manifest | `3293e1a4496882921fc3498511da50c1c4ffa6f4657841b03eb304be0fc7b5e9` |
| 原 ranking GT summary | `4b7a7bd3930fb76a02c05e12c8edf2df5ba2161abac0d7791ace36113d30aa3c` |
| 上游 gradient16 manifest | `9d2fd7c1c153d8236aeba5f14bcfc23213bb34330622477ba6e238563e970392` |
| M2 当前真实主配置校准/排序 allowlist | `4434359968c97cf136888d65371c420580a802372601fda021e3c160a7bb01e0` |
| M2 当前 f0 fit receipt | `1705d228cf883b6472d58be01b8e5786d007b691bff93119ecc073476acf5885` |
| M2 当前 f0 fit manifest | `b784724dd81df2241c59eea388caa5b0e7406e3863d76e963b2d07a8eb6dfc32` |
| M2 当前 ranking receipt | `ed249d3f8d3c5e609f1ce2985614ee1f9ff1ae6c6273f713cd0a992d26e5fbf8` |
| M2 当前 ranking manifest | `8f20592554065a7efc255cf80f735029e0828e95cf7fc19bcb02991c99d4abd7` |
| M2 当前实际绑定 optimizer/seed 源码及配置核验 | `1a5608f6bab6e5e1b96565943464ca6cbf3c61349e75d788af6f55e4aa58e2af` |
| M2 own32与完整四域500身份隔离投影 | `49d69c3e4782d3fadfe8755b753f1851cb7c1b038e656c2432ada8ea4ccef9ac` |
| M1 ranking Text4 对固定500原图交集审计 | `a96bf35f3ac9491ca086e354a01e9a0d566236ba607a0a2dc3a76cedf58899ac` |
| M1 ranking Text4 对 Text500 同题/同图曝光审计 | `a0933b19846e8fb63b886149c2d6056b2f7277d56672c5310862f61df58fc8be` |
| M1 ranking Text4 对 Doc400 服务器端交集投影 | `4740fa666f14192e2f2d0715899af3c82778f5472e37ccb6dc1bd24b180bbac0` |
| `C_FEE_BY_N_STATIC.csv`（195行） | `6c4e1b73c8f62592fa331592d663abbfff99277f613935d00cb74906ab4de29c` |
| 继承 f0 来源审计 v2 summary | `58db51b5fe83589ffe03b024b2a8555b3d33ba448d2c2aa4226071bc494e2d9c` |
| Doc400 输入身份 | `7f57c6cca22769e9d480caacc4edc58063ae7b6dff516747d082b84be2a0cbb5` |
| Doc400 公开元数据 | `751e7b1ac3f7b9b3f970eb4dd61a20f9a61585fc63019aa793ba9e672cb89146` |
| 原 C−FP16 四域配对宏 summary | `e9495bd4e5c55a3f829e2766082990887ad638a7bfeaf064dfbd341cb17fca7a` |
| high 编码/预算 CPU 安全审计 | `146f5b64eb0cf0f1e0f3b9e410dd9d92ab921c25363f2823c48dc8a1a73e027c` |

公开交付以本轮工作、方法/评测协议、模型/数据范围、聚合质量/资源表、研究结论和下一步为主。逐题输入/参考/回复/差异、token/logits、私有张量和大型运行记录保留在项目服务器，原图、权重与认证或连接信息不公开。只以可读取目录、存在性和大小等元数据核实服务器留存；未发布 raw 时不声称公开逐题原始重放已经完成。精确文档包 bytes SHA 与 Git 的 LF 正文 SHA 分开记录，固定 content_ref，并核对实际远端 commit/tree 覆盖全部选定文档和既有历史保留。

## 10. 明确尚未知或待单独核验的项目

- 本文已追踪的 f0、gradient 和最终 policy 来源，不代表项目所有更早探索/开发观察的完整历史；其余历史曝光没有被自动证明不存在。
- 真实 CUDA 上 high 新增 V head 的基底是否与 mid 逐位相同，以及其逐 head native/X SSE，未由现有 CPU 控制证明；未留存字段不能事后从任务答案恢复。
- high 域间非单调的唯一原因、全局最优分配、逐题质量保证和部署收益均未建立。速度、受控峰值、多问与 pool goodput 属 Round17。

以上待核项不改变已冻结算法或已有结果；结果完成度、失败保留、真实计数及发布状态由独立最终报告和交付收据说明。

版本说明：v6保留v5，澄清M1合法核价域与实际tile长度、单问case与来源独立性的区别，并加入新完成的M2当前own32身份交集核验；算法、参数、原始结果与统计合同均未改变。

版本补充：v7保留v6，明确tensor storage与allocator/进程峰值的计费边界，并区分历史复用区间与本轮新算统计口径；无算法、参数或结果变化。


## M2正式闭合补充（2026-12-01）

M2严格统一评分摘要 `eced1609f53b6a9fd9d58ad2b09b3247c462b5303564a712c49c62dcb11a5ce9` 已闭合C与实际同预算KVzip各四域500，完整性错误为0。上述算法、参数与校准身份未变。M2当前C/KVzip采用seed14，兼容历史FP16保留seed0；均为声明的greedy协议，另有20题fresh native控制通过并单独计数。历史逐图pixel/embedding哈希仍有缺失，不将20题控制扩大为全部2000个历史前缀的位级复核。

M2的matched目标为逐题真实C owner，不是名义1.55 bit；实际四域2000题预算违规为0，剪枝整数取整slack最大513 B。C完整bit逐题均值随域约1.564–1.627，逐题最大值另列；不能将M1的长度对齐公式或均值直接套到M2。正式24格长表保留4个无完整结果的可选历史配置空格；必做四域参照全部闭合。该轮固定500已经用于历史开发观察，不称独立盲确认。
