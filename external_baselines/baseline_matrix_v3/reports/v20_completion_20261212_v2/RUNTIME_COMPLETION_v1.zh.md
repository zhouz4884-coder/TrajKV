# 三模型匿名推理运行包：真实 GPU 验收完成

2026-12-12。对象为冻结 CoreKV final 的独立推理运行包。M1=InternVL3-8B，M2=Qwen2.5-VL-7B-Instruct，M3=Qwen3-VL-4B-Instruct。M1/M2 native FP16，M3 native BF16；每模型有自己的冻结 factors/ranking，共用128 B合成码本，标准三档未重新拟合或改选。

| 模型 | 固定真实输入 | Native/Low/Middle/High案例 | 固定历史步数/案例 | 同档原读端逐项对照 |
|---|---:|---:|---:|---|
| M1 | 2 | 8 | 32 | 全部精确一致 |
| M2 | 2 | 8 | 32 | 全部精确一致 |
| M3 | 2 | 8 | 32 | 全部精确一致 |

每模型使用预定的Info/Text真实输入，各新建原读端进程与安装包进程。共24个安装包案例、768次完整词表固定历史比较；原读端与安装包合计48次技术自由生成，全部实际结束于EOS。比较项为同输入、同档位的packed字段、storage alias、实际完整视觉owner bytes、首步完整logits、32步完整词表hash以及EOS token序列。压缩档位与未压缩Native之间不要求相等。它们是可移植性技术检查，没有产生新的benchmark质量分数。

三模型各使用完整原生权重；M1/M2参数数、原生精度和加载项检查通过，M3保持BF16及原生36层/8 KV-head结构。现有完整权重SHA凭证与当前必需文件metadata一致，小型模型/processor文件重新hash匹配；没有为交付再次重读整套权重。M3另有432次既定dense-fused算术参考检查，原atol=.003/rtol=.005不变，最大绝对差0。保留的SIMT-FP32诊断为419/432在原容差内，属于不同算术轨迹，未将其改成部署fused参考或放宽验收。

运行包在新的干净解包目录、新system-site-packages venv中离线无依赖安装，使用-I/-B新进程，安装后的35个Python文件、入口和三模型数值资产核验通过。完整观察了102条分发记录（100个规范化名称、99个外部活动依赖）的版本及元数据身份：Python3.10.20、Torch2.4.1+cu121、Transformers5.12.0、Triton3.0.0、NumPy1.26.4、Pillow12.2.0、CUDA12.1，实际RTX3090。该记录是已测试环境的完整依赖观察，不是全新OS重建证明。

最终封装只补入说明、依赖与验收元数据；全部数值Python和三模型冻结资产与GPU实际测试候选逐文件原字节一致。最终封装又通过一次新目录安装、35源文件/入口核验及三个模型的资产报价入口；M3短前缀的mandatory-base费用仍明确报告名义Low cap不可行。完整视觉owner费用不是压缩独占进程峰值；本轮不报告新吞吐、延迟或质量收益。

匿名推理包作为私有交付保存，公开GitHub仅发布方法、协议、小型汇总和封存哈希。权重、原图、逐题问答、EOS token值、logits及原oracle记录均不上传。必要的包装脚本错误在新版本修复，旧失败过程保留，冻结算法与数值容差不变。最终包及代码关系见 `ANONYMOUS_RUNTIME_SEAL_PUBLIC_v1.json`；技术费用见 `RUNTIME_TECHNICAL_CASES_v1.csv`。

依赖解析补充：system-site-packages与新venv各保留一套pip/setuptools分发记录。最终运行包完整保留102条观察，并按两实际GPUvenv的活动解析结果写99条外部pin；活动pip为23.0.1、setuptools为79.0.1。该元数据修正不改任何数值代码、资产、模型结果或GPU验收。最终封装在另一个新目录安装及三模型报价检查通过。
