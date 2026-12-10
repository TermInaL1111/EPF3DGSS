# 在 EPF3DGSS 中使用 Draftpaper-loop

本项目已接入 Draftpaper-loop 的本地 CLI。日常在 Codex 中用自然语言提出任务，由 Codex 调用 CLI 查看论文状态、追溯实验结果、核查参考文献和检查论断。论文工程位于 `draftpaper/event-only-pose-free-feed-forward-3d-ga_c40f620d`。

## 在 Codex 里直接用

把下面一段发给当前仓库的 Codex 任务，即可检查一项具体论文论断。

> 使用现有 EPF3DGSS 的 Draftpaper-loop 项目。核查「长基线源平移误差限制 DSEC 外推画质」这条 Results 论断。先找已登记的证据，再沿 JSON 定位复核基线、平移干预和外推目标数。把支撑数字、适用范围和可用于 Results 的一句话发到聊天。

实际核查得到两条证据。DSEC 的 21 个外推目标在固定头的条件下，从预测源位姿的 12.541 dB 提高到仅替换参考源平移的 14.354 dB。Results 可以报告这项 +1.813 dB 的同窗干预结果。 [表 23 原始汇总](../../results/nvs_geometry_controls/comparison.json)

| 场景 | 给 Codex 的指令示例 | 应看到什么 |
|---|---|---|
| 审查实验结论 | 用 Draftpaper 检查 H1 是否有同划分、同预算的无教师对照 | 指标来源、支持范围、缺的对照 |
| 查指标 | 在 Draftpaper 中列出 DSEC 207 窗冻结 RGB 教师的深度和位姿分数，链接原值 | 指标、单位、评测协议、源工件 |
| 核查参考文献 | 用 Draftpaper 检查 Déjà-Events、REALM 和 IncEventGS 的书目信息，并核对正文引用 | 引用版本、重复项、需要修订的位置 |
| 准备论文段落 | 基于已验证的同帧 TUM-VIE 轨迹写一段 Results，并列出每个数的来源 | 一段可编辑草稿及证据映射 |
| 登记新实验 | 复算新结果，生成 Draftpaper 证据预览，让我确认这批范围后登记 | 人工审核预览、登记回执及漂移检查 |

## 在终端查看项目

```bash
cd /home/userwj/EPF3DGSS/refs/Draftpaper_loop_repo
project=/home/userwj/EPF3DGSS/draftpaper/event-only-pose-free-feed-forward-3d-ga_c40f620d
.venv/bin/python -m draftpaper_cli.cli status --project "$project"
.venv/bin/python -m draftpaper_cli.cli inspect-evidence-bindings --project "$project"
```

`status` 返回当前论文阶段、计划状态和发布条件。`inspect-evidence-bindings` 返回登记数、回执、缺失项及证据注册表路径。注册表中的每条记录含有数值、单位、方法、数据划分、聚合方式、源文件哈希和对应回执。用回执里的 `source_locator` 可以定位源文件中的原值。报告里的表格以及逐窗数据可以沿链接直接核对。 [12.03 研究报告](1203.md)

截至 2026-12-02，已核验 **731 条结果记录、8 份登记回执**，未完成绑定和工件漂移均为 0。现阶段可用于编写和核对结果，论文仍处于研究计划阶段。 [Draftpaper-loop 中文手册](https://github.com/xiejhhhhhh/Draftpaper_loop/blob/main/README.zh-CN.md)

## 12 月 7 日待作者确认的证据

已登记的 731 条记录和 8 份回执仍可读取，回执与既有来源一致。当前研究计划存在 14 项尚待对账的外部工件，仍可制作研究证据预览。以下两项供本批核查，后续高斯头训练结果单独核验。

| 证据 | 可引用范围 |
|---|---|
| [DSEC 224／504 配对复算](../../results/monocular_geometry/deja_audit_1204/comparison.md) | 207 个同窗的原尺度深度、对齐深度、预测／标定内参点图及 ATE |
| [IncEventGS 六片段复算](../../results/inceventgs_local/benchmark_six_scenes_1203.json) · [严格留出](../../results/inceventgs_local/benchmark_sequence_holdout_1207.json) | 同事件和查询的直接／校正 NVS 与建图计时，DSEC 序列级留出只采用 Thun |

## 12 月 9 日独立批次

以下七批逐项复算后已生成预览，分别等待作者确认。验证结果保留验证划分标签。

| 批次 | 记录数 | 预览标识 |
|---|---:|---|
| [Town05 224／504 冻结几何](../../results/monocular_geometry/eventscape_504_1209/comparison.json) | 14 | `binding-packet-10cd13c3b91447af95eec6db6551b155` |
| [504 等高斯数对照](../../results/ray_heads_1208/equal_budget/validation.json) | 48 | `binding-packet-474485ac73d0459c8681b67cb71d3354` |
| [504 原生事件灰度细节头](../../results/ray_heads_1208/detail/validation.json) | 48 | `binding-packet-a883daff9f794f7bb4638641d7f48f86` |
| [Replica 五场景冻结 504 指标](../../results/replica_epf/ray_heads_504_1209/summary.json) | 27 | `binding-packet-7a177cc24f10495a9f185e30a9c92271` |
| [Replica 五场景共同轨迹 ATE](../../results/replica_epf/ray_heads_504_1209/common_ate.json) | 12 | `binding-packet-1dcb5fe8c5dc49d7a28b091595ab8713` |
| [504 边缘支持](../../results/ray_heads_1208/attribute_validation/edge_support.json) 与 [左事件灰度变化](../../results/ray_heads_1208/attribute_validation/event_contrast.json) | 26 | `binding-packet-4bc93a1fbe264893aec5a36b425cb059` |
| [504 粗体素跨视图／逐视图等容量验证](../../results/ray_research_504_1209/feedback/validation.json) | 72 | `binding-packet-da5aeb5905424801ba639b63c54c390f` |

## 12 月 10 日独立批次

| 批次 | 记录数 | 预览标识 |
|---|---:|---|
| [504 逐视图回注严格留出](../../results/ray_research_504_1209/spatial_control/holdout.json) | 80 | `binding-packet-83eabc53c20f4fd7a3ba3d3c9a866a1f` |
| [504 Zurich 层交换验证](../../results/ray_heads_1208/layer_swap/summary.json) | 64 | `binding-packet-ef6a44abc2294e54a542a831527856b9` |

逐视图批次绑定两域真实／全零短窗、两种均值和独立 Thun 外推。层交换批次绑定固定 Zurich 全窗与外推，不合并划分。

504 近层颜色与目标梯度监督的 20k 同预算对照已生成独立预览，共 80 条，标识为 `binding-packet-f0723bac7aa547bea55d6e3295187912`。每项已核验源 JSON 定位和值，适用范围为固定验证，不含严格留出。本批等待作者确认。 [验证数据](../../results/ray_front_color_1210/validation_tone.json)

### 查询策略及事件对比度监督

三批预览分别保留验证、严格留出及各自真实／全零事件指标，待作者逐批确认。

| 来源与划分 | 已核对记录数 | 预览标识 |
|---|---:|---|
| [queries · validation](../../results/ray_research_504_1209/queries/validation.json) | 120 | `binding-packet-9bde1d5e2ec14e37ba8df6d2027d8ac0` |
| [queries · holdout](../../results/ray_research_504_1209/queries/holdout.json) | 60 | `binding-packet-fc33aa04432148938dd54cbd201c1b54` |
| [contrast · validation](../../results/ray_research_504_1209/contrast/validation.json) | 72 | `binding-packet-4a1146eee8e242efbefe9ae12b53b425` |
