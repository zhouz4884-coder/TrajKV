# Table4第8项：原Doc64三profile持久预算B(W)

原64来源的官方header/processor几何及当前C-final布局CPU报价已实际完成。W=64时，M1/M2/M3持久prefix预算分别为 **662,439,817 B（631.751840 MiB）**、**500,500,578 B（477.314547 MiB）**、**3,451,768,760 B（3291.863213 MiB）**。这是原图库与固定布局的报价投影，不是实际64图驻留或信息论minimum，也不推断服务收益。

所有方法列均指`C_final_VID_C_mid_v1`。M1/M2保持原FP16，M3为own-profile nativeBF16；没有套用旧C-reference位置或固定1.55均值。每profile的64个已声明prefix身份全部distinct；W依原冻结顺序取前W个，不按费用或结果选择有利集合。

## W64完整分账

单位均为B。视觉codec列不含单独列出的native descriptor；完整视觉owner＝两列之和。registry列是视觉codec内的小计，不能再次相加。

|profile|视觉codec union|native descriptor|初始非视觉K/V|初始非视觉positions|共享registry（已含）|持久预算合计|
|---|---:|---:|---:|---:|---:|---:|
|M1|647,702,409|0|14,680,064|57,344|1,929|662,439,817|
|M2|445,234,786|512|55,050,240|215,040|0|500,500,578|
|M3|3,413,945,784|512|37,748,736|73,728|0|3,451,768,760|

M1沿实际DirectShared registry将1929 B只计一次，图像相关mean与lookup保持每prefix收费；M2/M3当前portable不新增跨prefix共享。M2/M3每个真实native delta为8 B，64份各512 B，已在complete visual owner中收费一次。

初始非视觉项由真实native image-first前缀的T决定：K/V为`2L Hkv D T×2 B`，text_positions为`8LT B`，按每层独立storage收费。M1 T=4（每prefix229376＋896 B），M2原chat前导T=15（860160＋3360 B），M3 T=4（589824＋1152 B）。没有把positions错误当成全层共享一份。

## 几何与六个实际端点核验

|profile|64图N范围|r(N)范围|初始非视觉T|source0 / source63的实际N|
|---|---:|---:|---:|---:|
|M1|1792–2304|82–82|4|1792 / 1792|
|M2|1092–1271|83–87|15|1271 / 1271|
|M3|851–8964|206–216|4|3710 / 3763|

六个header/官方预处理端点均与原实际GPU codec probe两次重复的N和完整owner精确一致；prefix费用差额另对已有真实cache非视觉布局核验。r(N)来自真profile与原数值资产ranking；本地只在实际出现的37个N bin上复核费用，192个曲线格的组件与native8/registry去重整数闭合，逐步视觉费用增量与观测N/r直方图精确一致。

原图只读header与稳定stat，保留原冻结图像SHA作身份；没有再次全图字节SHA或新像素/embedding验证。官方chat_template/tokenizer只计算空题image-first前缀，不用问题或GT。三profile共192条私有prefix细目留服务器，没有拉取或公开。

## 曲线与来源

- 完整W1–64公开CSV（原始来源登记，本选集未随附该CSV）：原实际曲线精确字节复制，共3×64＝192行。
- 来源与定义、构建核验：保留实际v2 complete/正文/CSV SHA与费用作用域。

本次独立核验只读取已有34,250 B三份小结果；零新增模型加载、GPU、header实验、CI、源码修改或网络操作。v1元数据合并失败及旧source保留，v2仅修复重复N的合并，公式与输入不变。旧字段、codec及batch报告保持原字节。
