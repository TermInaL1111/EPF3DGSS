# EPF3DGSS 接续目标

以 `8ed1172` 的交接为起点，面向 CCF A/B 投稿完成可复现的单目事件前馈 3DGS 研究与论文。当前优先改善画质，并验证收益能否跨场景重现。DSEC 和 EventScape 的混合 center-color 已完成，21 窗和 463 窗的 PSNR 分别为 17.7679 和 17.7246 dB。19–21 dB 是待验证目标。 [交接文档](1128deepseek.md) · [运行清单](../results/run_manifest.json)

## 当前优先级

先优化 EPF 自身的指标。沿用冻结事件 DVLT 和多尺度八叉树，优先做叶内颜色平均与基于跨视图可见性、局部事件支持的外观融合对照。DSEC 50 帧外推另做源位姿和深度尺度诊断，MVSEC 保留真实与全零事件对照。其他事件方法的复现与统一评测排在 EPF 改版后。 [汇报下一步计划](1128.md#三下一步计划)

## 已完成的配对实验

1. 以 `octree_pixel_mixed_12k` 为共同起点，用同一采样顺序和训练步数，对照仅目标灰度监督与额外的两个源视图灰度渲染监督。主推理协议为已知传感器内参、事件预测源位姿。源灰度只在训练期使用。对 DSEC 使用事件相机与灰度相机的已标定变换，分别以两个源时刻的灰度相机渲染监督。
2. 按 DSEC 留出序列、EventScape Town05、MVSEC 跨域分别报告 PSNR、SSIM、LPIPS-VGG、LPIPS-Alex、真实/全零差和定性图。报告 dB 差和方向一致的百分比。对长目标位移单独汇总。若源视图监督收益不足，再做训练期 RGB 教师外观蒸馏的配对实验。
3. 保留 Déjà-Events 与 REALM 的 DVLT 长程蒸馏和深度、点图、位姿评测。新视角比较使用 EvGGS 的共同目标、背景、窗口和相机条件，单列 EV3DS 原协议。IncEventGS 保留指标与文献对照。
4. 只用 GPU 0、1。记录训练时间与 4k、8k、12k 检查点，按 ETA 等待。核对产物后更新运行清单、日志、1128 汇报及 GitHub。

## Draftpaper_loop

沿用已初始化的本地项目和 0.43.2 CLI（源码 `4cf6b89`）。Draftpaper 消费实验仓库的逐窗结果、清单、图表和文献。主仓库继续维护可复现的训练与评测。

从项目根目录执行：

```bash
project="$PWD/draftpaper/event-only-pose-free-feed-forward-3d-ga_c40f620d"
cd refs/Draftpaper_loop_repo
.venv/bin/python -m draftpaper_cli.cli session-preflight --project "$project"
.venv/bin/python -m draftpaper_cli.cli verify-next-action --project "$project"
```

本地项目已同步中英文研究目标，围绕源视图监督、几何迁移和源相机控制组织证据。当前运行时检查通过，已将 12k 配对渲染表、三域同窗图、汇总 JSON 和 MVSEC 官方权重复评逐窗结果导入现有项目。Draftpaper 的结果清单现有 9 张图和 10 张表。证据绑定与文献合并已按作者确认应用。Draftpaper 以 19 dB 目标运行有效性评估，返回 `revise_required`。该项目缺少其方法阶段要求的运行清单，自动生成的证据上下文也高于结果段上限。仓库英文稿和 PDF 已包含三域结果表、渲染图及使用已确认 Draftpaper 书目生成的引文。 [研究目标](../paper/research_objective.json) · [英文稿](../paper/manuscript.md) · [Draftpaper_loop 上游](https://github.com/xiejhhhhhh/Draftpaper_loop)

已生成证据绑定预览，覆盖三域主协议和 MVSEC 标定位姿对照的 60 项渲染数值，DSEC、EventScape 和 MVSEC night1 的 80 项几何数值，以及 RGB 外观监督的 64 项渲染数值。Draftpaper 逐项核对了数值和来源。预览编号为 `binding-packet-967ab2447a484a538eca26439fc6d2cd`，位于本地项目的 `review/evidence_bindings/`，作者确认后已应用，回执为 `binding-receipt-29a0512832ea4177a5561ee3ad266162`。证据登记状态为 ready，204 条记录均已登记。

已将 REALM 与 Déjà View 的正式书目信息注册为方法来源。Draftpaper 的 `references/literature_merge_preview.json` 已按作者确认执行合并，保留 10 条现有记录并新增两条，书目共 12 条。 [书目文件](../paper/geometry_references.bib) · [REALM 原论文](https://arxiv.org/abs/2605.00271) · [Déjà View 原论文](https://arxiv.org/abs/2605.30215)

DSEC 和 EventScape 的同窗 EvGGS 对照已通过逐窗复算。Draftpaper 新表含两域和两个模型的四项指标，作者确认后应用回执 `binding-receipt-8122350b9c164d26ace8ab6ee8519d51`。此批完成后登记器有 220 条记录，两个回执均通过来源漂移检查。EA3D 的逐场景优化基线来自论文表 2，保留其原协议。 [汇报与渲染](1128.md#4-dsec-与-eventscape-的新视角外部基线) · [复算命令](evggs_baseline.md#dsec-与-eventscape-留出复评)

50 帧跨度的 DSEC 实验另登记 16 项指标，回执为 `binding-receipt-60a97dcc692143ac92aaa208ba1b16a1`。已检查 236 项绑定、3 份回执，来源漂移为 0。EA3D 经作者确认加入 Draftpaper 书目，共 13 条，书目验证通过。工作稿采用相同的 EA3D 引用键，保留 ICLR 正式会议字段。 [50 帧逐目标结果](../results/dsec_wide_nvs/comparison.json) · [工作稿](../paper/manuscript.pdf)

现有三个研究问题已补全双语图表定义。中文研究计划可由 Draftpaper 生成。作者确认研究计划后，工具才能接续它的正式方法和自动写作流程。该门控记录和工作稿的科研结果分别维护。

汇报表 18 的本地行已改用目标像素中心对齐后的短窗分数。Draftpaper 已批准的短窗回执对应初次归档。复评以单独的不可变文件保存修正前后数据，便于后续绑定。 [复评数据](../results/external_nvs/pixel_center_comparison.json)

## 源视图监督运行

GPU 0 运行仅目标帧组，GPU 1 运行源视图监督组。两组从 `octree_pixel_mixed_12k` 续训 12,000 步，AdamW 学习率为 0.0001，随机种子为 11。源事件对应第 `i` 和 `i+2` 帧，目标为第 `i+4` 帧。源视图组将两个源灰度重建的平均 L1 + SSIM 损失按 0.5 加到目标损失上。沿用 4,034 个 DSEC 和 EventScape 训练窗。各轮随机打乱后不放回采样，两个组使用相同顺序。

DSEC 与 EventScape 留出评测沿用 target-offset 4。MVSEC 沿用 EvGGS 的 72 个固定窗口，源为 `i,i+4`，目标为 `i+2`。它是不同目标间隔的跨域测试。主结果使用已知内参和预测源位姿，另留相同标定源相机的对照。两个组完成后，汇总脚本核验配对窗口、逐步样本顺序和源损失记录，并计算相对变化。 [训练和评测入口](../scripts/run_source_view_supervision.sh) · [配对汇总](../scripts/summarize_source_view_supervision.py)

正式评分完成后，自动从两组相同的 DSEC 和 EventScape 测试首窗导出对照，MVSEC 则使用航线 1 的固定中间窗。每行包含目标灰度、仅目标帧监督模型、源视图监督模型及后者的全零事件输入。MVSEC 导图沿用主评测的已知内参和预测源位姿。 [导图入口](../scripts/run_source_view_previews.sh)

MVSEC 完整评测输出源帧、目标帧索引和渲染内参。汇总逐窗核对 EvGGS 的两个源索引、目标索引及渲染内参，再计算双方都使用标定源位姿时的差值及相对百分比。校正图像以整数像素为中心，两个渲染器使用带半像素偏移的相机坐标，因此渲染矩阵主点为 (320, 240)，对应原图像索引 (319.5, 239.5)。记录 EvGGS 官方权重哈希。EPF 主协议的预测源位姿结果另表报告。

正式汇总同时保存逐场景配对差。EventScape 按 116 个 Town05 场景重采样，报告 95% 区间，保留逐窗加权的均值。DSEC 测试只有一条序列，MVSEC 只有三条航线，这两域的逐序列差作为描述性结果。 [汇总代码](../scripts/summarize_source_view_supervision.py)

从 GitHub 克隆后，可用 Python 3.10 直接复算数值，无需下载图像、事件或模型权重。

```bash
archive=results/source_view_supervision
python3 scripts/summarize_source_view_supervision.py "$archive" \
  "$archive/evggs_mvsec_aligned.json" /tmp/epf-source-view-comparison.json --archived
```

复算核对采样顺序、训练窗和测试窗、位移分组及 EvGGS 相机口径。检查点路径和权重哈希保存在服务器原始汇总和运行清单中。 [评测归档](../results/source_view_supervision) · [运行清单](../results/run_manifest.json)

## 评测口径核验

存档补齐 DSEC 与 EventScape 的相机验证清单。以序列核对训练、验证、测试三份清单，核验各组逐窗预测与目标索引。DSEC 测试保留 21/24 个可用相机窗口，EventScape 为 463/464。短跨度测试的帧区间在同序列内互不重叠。DSEC 50 帧测试的 84 个目标来自两条驾驶记录、21 个片段；同片段目标相关。三组配对续训共享种子 11，Town05 场景 bootstrap 区间描述该训练种子下的场景差异。 [复算脚本](../scripts/audit_nvs_protocol.py) · [审计产物](../results/nvs_protocol_audit.json)

## 训练期 RGB 教师外观蒸馏

如果源视图灰度监督的收益未在最终留出测试复现，在相同源视图监督配置上加教师损失。以同一初始权重、样本序和预算对比 `source` 与 `rgb_teacher`。同一源相机分别提供原色 RGB 帧和高斯灰度渲染。两者都缩放到 224×168，将灰度复制为三通道，再由冻结的 DVLT RGB 图像编码器提取 patch 特征。对两个源视图取平均余弦距离，试验权重为 0.1。DSEC 教师帧来自生成源灰度标签的已标定 RGB 相机。训练时只有高斯渲染路径接收梯度。评测仍只用事件、已知内参和预测源位姿。 [训练实现](../train_dsec_gaussians.py) · [启动脚本](../scripts/run_source_view_supervision.sh)
