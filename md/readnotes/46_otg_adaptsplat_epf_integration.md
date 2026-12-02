# OTG 和 AdaptSplat 如何接入 EPF3DGSS

2026-12-02。研究问题是，在同一个单目时序 Event-DVLT 上，方向性高频特征能否恢复源外观和边界，自适应亚像素定位能否在同样的高斯预算下保留更多表面细节。

## 参考代码和源码

| 方法 | 已下载的论文源码 | 官方代码快照 | 核对入口 |
|---|---|---|---|
| Off The Grid · CVPR 2026 | [arXiv v2 方法 LaTeX](../../refs/offthegrid.src/tex/sec/3_method.tex) | `/data/userwj/projects/epf-deps/OffTheGrid` · `1b295b384d1c0df6e57c281a6e06c86a7b24513f` | `src/models/gaussians_decoders/off_the_grid_decoder.py`、`src/utils/adaptive_density_utils.py` |
| AdaptSplat | [arXiv v3 LaTeX](../../refs/adaptsplat.src/tex/main.tex) | `/data/userwj/projects/epf-deps/AdaptSplat` · `39d903c5c78172848fb34176d06ff31af6fe49bc` | `model_adaptsplat_infer.py` 的 `FPA` 和 `SelfAttentionWithHFPE`、`dpt_head_adaptsplat.py` 的残差调制 |

OTG 对每个候选输出局部热图，用 softmax 和坐标期望求连续二维位置，再在这个位置双线性采样深度与描述子。它用灰度熵对 patch 分档，官方仓库提供训练入口。AdaptSplat 对浅层特征做 Haar DWT，取方向高频子带。官方推理代码在注意力中把高频加到 Q、K，并用高频门控放大 DPT 的浅层残差。README 的分阶段训练代码仍为待发布。两者在 RGB 上的结果、绝对候选数与训练超参需要按各自数据理解。 [OTG 论文](https://arxiv.org/abs/2512.15508v2) · [OTG 代码](https://github.com/OffTheGridGS/OffTheGrid) · [AdaptSplat 论文](https://arxiv.org/abs/2605.10239v3) · [AdaptSplat 代码](https://github.com/xmw666/AdaptSplat)

## 接到当前模型的三个位置

**先做 FPA 外观消融。** 当前 Gaussian head 把四个 DVLT 递推特征投影后，用多级双线性上采样融合，再把同一份 `dense` 特征送给颜色和其他高斯属性。第一组先用源事件体素的浅层卷积特征提取 Haar 的 LH、HL、HH 子带，保持方向信息，放在最后两级浅层残差上。将这条支路接到 `color_head` 的独立输入，低频亮度由原颜色分支保留。用可学习的近恒等门控开始训练，八叉树中心、尺度、旋转和不透明度保持原预测。这样可以直接检验边缘变清晰是否来自外观分支。 [当前解码器](../../voxel_gaussians.py) · [MVSEC 源灰度诊断](../nextplan/1203.md#表-50)

**再做 OTG 亚像素落点消融。** 固定已选中的八叉树叶和每窗高斯数，从每个叶已有的可见表面成员中，在源视图局部热图上学习连续坐标。按官方 DSNT 的方式取坐标期望，在连续位置采样深度与原描述子，再投回同一个三维坐标系。深度间断处先约束热图只在与叶深度一致的表面上归一化，避免前景和背景双线性混合。离散的叶分配只使用原点图，热图坐标通过采样和渲染反传。记录中心偏移及跨视图深度残差。落点收益确认后，再比较自适应分配，沿用原有的叶扩张层级和每窗预算，由高频证据、可见性与深度一致性共同排序。 [当前叶选择与置信度聚合](../../voxel_gaussians.py) · [OTG 官方解码器](https://github.com/OffTheGridGS/OffTheGrid/blob/main/src/models/gaussians_decoders/off_the_grid_decoder.py)

**深度和相对位姿单独做 FPA 对照。** 现有 Event-DVLT 仅用归一化事件体素提取 patch，再进行局部与全局递推。将第一个外观试验中验证过的浅层高频分支缩到 12×16 patch 网格，只对后段全局注意力的空间 token 加 Q、K 残差，特殊 token 的残差为零，V 沿用原值。Q、K 消融与外观组分开训练和评分。重点看有效深度边界、相对平移方向和跨窗 ATE，避免把渲染改善误判为深度或位姿改善。 [当前 Event-DVLT](../../event_dvlt.py) · [AdaptSplat 高频注意力实现](https://github.com/xmw666/AdaptSplat/blob/main/model_adaptsplat_infer.py)

事件密度要与运动、噪声分开。高活动区域需要有效事件时间支持和跨视图几何一致性。低活动的静态叶仍保留原覆盖。亚像素坐标来自连续预测和标定投影，原始事件传感器给出离散像素地址。当前事件体素是五个有符号时间 bin，极性可在同一 bin 内抵消。若后续要用正负极性独立频率特征，应从原始事件单独体素化，并作为第二个输入消融。 [当前体素化实现](../../event_dvlt.py)

其他阅读笔记可用于约束设计。StructSplat 的几何与纹理分流支持将第一版 FPA 放在颜色支路。ATSplat 的不确定性扩张可在第二阶段帮助选择叶分裂位置，前提是先区分真实可见细节和不可靠深度，避免给噪声加预算。TokenSplat 和 EcoSplat 分别作为跨视图去冗余、匹配基元预算的参考。流式缓存、长上下文和新骨干待以上消融完成后独立考察。 [StructSplat](45_structsplat_2026_09_12.md) · [ATSplat](38_atsplat_detailed_2026_08_22.md) · [TokenSplat 与 EcoSplat](42_ecosplat_tokensplat_lingbot_freeocc_streamsplat_2026_09_04.md)

## 等预算验证

| 组别 | 只改哪一处 | 要检验的结论 |
|---|---|---|
| 同预算续训对照 | 原 12k 权重、原头 | 排除额外训练造成的增益 |
| FPA 外观 | 分离的颜色支路，叶与几何属性固定 | 高频线索能否改善灰度纹理和边界 |
| OTG 落点 | 只改叶内候选的连续坐标，预算固定 | 更好的落点能否改善边界与外推 |
| FPA + OTG | 两条分别有效后组合 | 联合收益是否超过单独模块 |

各组用相同起点、窗口顺序、优化步数和渲染损失。先在 DSEC 27 窗与 EventScape 117 窗的固定验证集跑等预算预试，之后才看留出数据。记录真实和全零事件的 PSNR、SSIM、LPIPS，高斯数与显存、推理时间及边界区和整图的误差。可将渲染误差按源可见区域分组，另报尺度各向异性 (s_{\max}/s_{\min})，避免把更扁的高斯直接解释为更准确的几何。若联合组有效，再加独立的频域损失消融。训练输入可用对齐 APS 或 RGB 作标签，事件单独推理继续作为主协议。

几何 Q/K 支路有独立的对照组。用同一批 18 帧几何窗报告对齐和原尺度 AbsRel、δ1、点图、ATE 与 AUC，再用冻结 Gaussian head 验证 NVS。已有的 50 帧外推提升与 207 窗深度退化同时存在，需分别核对。 [当前宽基线结果](../nextplan/1203.md)

用户此前试过 OTG 和 AdaptSplat 并观察到提升。当前检出的笔记和运行记录可追溯方法与实现入口，尚缺这两组旧运行的 checkpoint、配置或逐窗评分，旧增益暂不写入新表。

当前已实现单级、只作用于颜色的首轮变体。五个有符号时间 bin 先经浅层卷积，取三个 Haar 高频子带，再通过中心化空间门控调制最后一级颜色输入。门控增益从零起步，零事件输入也不产生高频残差。两步实跑已核对冻结权重，仅更新原颜色头四个张量及新频率分支。正式试验用同一个 12k 权重、2,000 步、144 个固定验证窗，与已归档的同预算颜色续训作对照。 [实现](../../voxel_gaussians.py) · [运行入口](../../scripts/run_event_fpa_color.sh)

2026-12-02 进展。单级门控复算后无可辨别增益。后续两个变体独立运行。颜色残差组对 Haar 子带直接预测每个 2×2 块内的四个带符号残差，强制块内零均值，再注入颜色 logits。原颜色模型提供低频亮度，残差投影从零起步。落点组用已有有效点、置信度及每点可学习热图，在固定八叉树叶内对三维位置取归一化期望。它是对 OTG 定位思想的三维迁移，完整的 2D DSNT 与跨深度间断采样仍在后续计划。落点组保留原色采样坐标，冻结颜色和形状参数，仅训练新落点权重。 [FPA 结果](../nextplan/1203.md) · [落点运行入口](../../scripts/run_leaf_position.sh)
