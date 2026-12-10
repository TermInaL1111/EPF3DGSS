# 训练与检查点记录

本文件记录 2026-11-28 这轮外观头/高斯头改版的全部训练运行。机器可读清单在
[results/run_manifest.json](../results/run_manifest.json) 和
[results/run_manifest.csv](../results/run_manifest.csv)，其中包含每个
`latest.pt` 的绝对路径与 SHA-256。

2026-12-09 在 GPU 0／1 并行完成 Replica 的 504 supervised／gray 零样本复评。两组各 5 场景、245 查询。核对 224 原评测的逐窗源帧、目标时刻、事件与参考轨迹哈希，归档直接／校正灰度、Alex／VGG LPIPS、Sim(3) ATE、权重及复算命令。 [运行归档](../results/replica_epf/ray_heads_504_1209/README.md)

## 固定条件

- 几何：冻结 `eventscape_realm_20k/geometry/latest.pt` 事件 DVLT；backbone、depth/ray decoder、event adapter 不训练。
- 相机：已知传感器内参 + 事件预测的相对源位姿。
- 目标：`target_offset=4`（源帧 i、i+2，目标 i+4）。
- 训练只更新 `gs_head.*`、`field_features.*`、`geometry_features.*`。
- EventScape-only 运行不包含 DSEC；混合运行包含 DSEC 训练序列 + EventScape，DSEC 测试序列 `thun_00_a` 留出。

## 运行清单

| run | head | 训练域 | steps | 状态 | DSEC PSNR / LPIPS | EventScape PSNR / LPIPS |
|---|---|---|---:|---|---:|---:|
| `octree_target4_12k` | octree | mixed | 12000 | finished | 17.79 / 0.634 | 17.78 / 0.641 |
| `vg2gt_target4_12k` | VG²GT fine voxel | mixed | 4600 | stopped（DSEC 几何崩） | 11.86 / 0.657 | 17.72 / 0.657 |
| `vg2gt_octree_target4_12k` | VG²GT octree hybrid | mixed | 12000 | finished | 15.44 / 0.640 | 17.66 / 0.655 |
| `octree_pixel_es_12k` | octree_pixel | EventScape | 12000 | finished | —（zero-shot 失败） | **18.20 / 0.563** |
| `octree_pixel_dsec_zeroshot` | octree_pixel | EventScape | 12000 | zero-shot | 7.44 / 0.685 | — |
| `octree_pixel_mixed_12k` | octree_pixel | mixed | 12000 | finished | **17.39 / 0.648** | 17.93 / 0.578 |
| `octree_pixel_center_es_12k` | octree_pixel_center | EventScape | 12000 | finished | — | 18.13 / 0.566 |
| `octree_pixel_center_mixed_12k` | octree_pixel_center | mixed | 12000 | finished | 17.77 / 0.635 | 17.73 / 0.639 |
| `octree_pixel_fine_es_12k` | octree_pixel_fine（2.5 cm） | EventScape | 4900 | stopped | — | — |
| `octree_pixel_es_40k` | octree_pixel | EventScape | 3900 | stopped（增益很小） | — | — |
| `octree_target8_eval` | octree | mixed | 12000 | target-8 评测 | 18.06（9 窗子集） | 17.68（336 窗子集） |

## 关键结论

- 相机协议修复：预测相机 12.04/9.35 → 已知内参 + 预测位姿 17.56/17.88。
- per-pixel colour 在 EventScape 上把 LPIPS-VGG 从 0.641 降到 0.563，PSNR 17.78→18.20；但 DSEC zero-shot 只有 7.44，颜色头域外失败。
- 混合训练把 DSEC 拉回 17.39，EventScape 17.93；DSEC 比 octree 低 0.40，EventScape LPIPS 更好。
- center-color（中心投影采样）12k 为 18.13，不如 leaf-average 18.20；不保留。
- fine 2.5 cm 叶子（442k 高斯）正在训练，是冲 19+ 的下一刀。
- VG²GT-style fine-voxel 在 DSEC 崩到 11.86；octree hybrid 15.44；self-splitting 在没有 volume rendering/多样性约束时拖坏几何。

## 检查点说明

- 每个训练目录下都有 `latest.pt`（约 4.3 MB）、`config.json`、`train.jsonl`、`val_*.json`；
  完成评测的运行还有 `val_test*.json` 和 `preview_test*.png`。
- `.pt` 被仓库 `.gitignore` 排除，不随 git 提交；它们保存在服务器的
  `/data/userwj/epf-runs/<run>/latest.pt`，SHA-256 见 `results/run_manifest.json`。
- 复现某个头需要同时有：本仓库对应 commit 的代码 + `eventscape_realm_20k/geometry/latest.pt` + 该 run 的 `latest.pt`。
- 评测命令统一为：`--head <head> --steps 0 --init-head <run>/latest.pt --known-source-intrinsics --target-offset 4`。

## 2026-12-01 同窗教师、几何诊断与历史复现

- DSEC 7 条序列、207 个 18 帧单目窗的冻结 RGB 教师与五组事件学生评测完成。共同深度支持与原归档一致。逐窗 JSON、教师权重哈希和 10 项指标汇总通过归档脚本核验。 [结果](../results/monocular_geometry/dsec_18frame_teacher_summary.json) · [归档校验](../scripts/archive_dsec_teacher.py)
- 固定仅可见性高斯头完成 DSEC 84 目标与 MVSEC 72 窗的源几何干预。冻结头 SHA-256 为 `3d0f2bb98996d133b87d72ab10612ee0f6f6734dd2bd3fe7d1c42ab7e7f4058c`。仓库侧复算汇总与运行产物逐字节一致。 [逐窗及渲染](../results/nvs_geometry_controls/) · [复算](../scripts/summarize_nvs_geometry_controls.py)
- TUM-VIE 五条 EPF 轨迹各 40 帧，报告 ATE 由相机中心独立复算。历史 IncEventGS 的两条 TUM-VIE 轨迹可配对到各自 39 帧。历史 Replica 的 office0、room2 保留原始 NVS 文件和可重算轨迹引用。已停止正在启动的重复 TUM-VIE 优化。 [EPF 轨迹](../results/tumvie/five_sequences/) · [历史复算](../results/inceventgs_local/archived_comparison.json)
- 本地 IncEventGS DSEC 和 EventScape 试跑使用上游 `28d070f5`。Marigold 社区脚本放入本地模型目录以跳过 Diffusers 版本查询，脚本 SHA-256 为 `7a84e24e7c1e0e67ac8a768ffc00b4708e1505e21dc82c8f25f94f0597382090`。EventScape 的首批事件数低于 Replica room0 配置的采样上限，改用上游合成数据默认的 2,000–60,000 个事件采样范围。 [入口](../scripts/run_inceventgs_local.sh)
- 作者确认后登记 Draftpaper 的 61 项 DSEC 教师/学生及 TUM-VIE desk2 指标，回执 `binding-receipt-5098a6a6e4614b35bf63ccc32f4141aa`。复核 433 条记录、5 条回执、未完成绑定 0、过期回执 0，工件漂移检查 clean。 [登记预览与回执](../results/monocular_geometry/draftpaper_december_receipt.json)
- 作者再次确认后登记 107 项固定高斯头和 TUM-VIE 39 帧同轨迹结果，回执 `binding-receipt-62beb06b02554d4ca7bda79b3cd93dfe`。累计 540 条记录、6 条回执，未完成绑定、过期回执和工件漂移均为 0。 [核验与回执](../results/nvs_geometry_controls/draftpaper_receipt.json) · [Draftpaper 使用](nextplan/Draftpaper使用.md)
- GPU 1 完成 Zurich 03a 单驱动的三臂米制平移和深度校准，使用 128 个训练配对及相同的 2,000 步批次。84 目标逐项复核后，幅度误差改善、整体 PSNR 下降。后续两组方向校准在 Zurich 01 的 72 个验证目标测试，最佳 PSNR 提高 0.173 dB。两个归档汇总独立复算一致。 [米制校准](../results/dsec_metric_readout/pilot/) · [方向校准](../results/dsec_metric_readout/direction_validation/)
- GPU 1 完成 TUM-VIE 五序列共 25 个目标的定性零样本渲染。跟踪时间戳、相机标定和权重哈希已核对。Replica 评测脚本已通过现有同格式事件片段联调，作者 Replica 原始 tar 下载后自动解包并排入 GPU 1。 [五序列图](../results/tumvie/cross_sequence_previews/montage.png) · [Replica 入口](../scripts/run_replica_epf.sh)
- 作者确认后登记表 26–27 的 70 项 DSEC 校准指标，含消融负结果。回执 `binding-receipt-a5bea4b910be4d999697f2a820d7d99e`。累计 610 条记录、7 条回执，未完成绑定、过期回执和工件漂移均为 0。 [核验与回执](../results/dsec_metric_readout/draftpaper_receipt.json)
- GPU 1 完成双端点、直接六帧、六帧重叠滑窗的位姿对照。Zurich 01 验证 18/18 窗，Zurich 03 开发 15/16 窗可配对。轨迹、耗时、失败记录、事件和权重清单可复算。 [位姿对照](../results/dsec_pose_chain/pose_chain.json) · [评测入口](../scripts/run_dsec_pose_chain.sh)
- DSEC 六帧位姿的固定高斯头比较完成，36 个查询均避开输入事件时刻。共享常速标尺时，拼接相对六帧直接提高 0.063 dB。 [逐目标](../results/dsec_pose_chain/nvs_validation.json)
- EventScape `Town05/sequence_0` 的四帧留出结果从原始浮点渲染独立复算通过。DSEC 全片试跑的 17 帧 ATE 为 0.1373 m。DSEC 14+4 运行因 EPF 的 NumPy 覆盖 IncEventGS 依赖而未通过初检，隔离环境后复核 13 个事件区间并恢复。 [EventScape 结果与复算数据](../results/inceventgs_local/eventscape_holdout14/) · [DSEC 全片轨迹](../results/inceventgs_local/dsec_thun_00_a_2_pilot_ate.json)

## 2026-12-02 官方 Replica

- 从作者数据评测全部五场景。图像、时间戳和轨迹文件计数一致，`room0` 各 1,978 条，其余各 998 条。49 个查询、49 个轨迹时刻每场景，与上游配置逐项核对。已有的 office0 和 room2 IncEventGS 轨迹复用并锁定原始文件哈希。EPF 使用 GPU 1 零样本前馈。 [每场景及汇总](../results/replica_epf/comparison.json) · [归档核验](../scripts/archive_replica_epf.py)
- Thun 严格留出重放六帧直接与拼接位姿。三窗、六目标，所有方案通过。共享训练标尺时，拼接比分配相同输入的直接六帧高 0.031 dB。 [逐窗轨迹与渲染](../results/dsec_pose_chain/strict_holdout/)
- IncEventGS 新增两个评分前固定片段。Zurich 01a 和 Town05/sequence_1 的前缀经上游加载器核对各含 13 个非空区间，分别为 12,623,120 和 194,922 个事件。运行排在 Thun 主评测结束之后，继续使用 GPU 0。 [扩展清单](../results/inceventgs_local/benchmark_cohort.json)
- 作者深度权重包已完整下载，Marigold 快照 `0f4e0021` 的 12 个模型和配置文件全部通过归档对象 ID 检验，与本地 IncEventGS 两域实验使用的缓存文件逐字节相同。 [文件大小和哈希](../results/inceventgs_local/author_depth/verified_sources.json) · [可复现提取入口](../scripts/prepare_inceventgs_marigold.py)
- 经作者确认登记 Replica 五场景、EventScape 同窗和 DSEC 六帧渲染的 121 项指标。累计 731 条记录、8 条回执，未完成绑定和工件漂移均为 0。 [登记回执](../results/inceventgs_local/december_benchmark_draftpaper_receipt.json)
- 五驱动 DSEC 以 768 个训练配对完成三臂各 2,000 步校准。84 个查询中，全局倍率相对原 EPF 提高 0.352 dB，Thun 严格留出提高 0.562 dB。已核对共同训练批次并独立复算。 [逐步日志与指标](../results/dsec_metric_readout/five_drives/)
- 在冻结 Event-DVLT 与高斯头条件下，三组边界深度训练联调通过，正式组各 2,000 步。训练只使用 EventScape Town01–03，Town05 验证及三域评估使用既定窗口，同时输出对齐和原尺度深度。 [训练及评测](../scripts/run_metric_boundary_ablation.sh)
- 备份冻结 Event-DVLT、12k 高斯头、五驱动读出和首轮深度头，重算 SHA-256。初次米制监督在 EventScape、DSEC 的原尺度深度改善，在 MVSEC 上误差增大。新增弱米制监督和弱米制加局部相对深度两组，各 2,000 步，共享样本、初始化与固定三域测试窗，并行占用 GPU 1 的两个训练槽。各组定时保存 1,000、2,000 步权重，自动评估后由同一脚本复算。 [并行入口](../scripts/run_metric_boundary_variant.sh) · [基准权重备份清单](../results/eventscape_metric_boundary/weights_backup.json)
- 以冻结 RGB 教师 token 损失为唯一训练变量的两臂对照排在深度并行批次之后。两臂共享 EventScape 训练标签和随机采样序列，联调成功后各训练 2,000 步并按 500 步保存检查点。自动输出 DSEC 207 窗、EventScape 948 窗、MVSEC 72 窗的几何比较。 [入口与配对检查](../scripts/run_matched_teacher_study.sh)
- 两臂几何通过检查后自动做冻结高斯头迁移，保留基础模型的尺度参数、几何及事件特征投影和渲染权重，复用三域真实及全零事件的固定画质队列。 [固定头迁移入口](../scripts/run_matched_teacher_renders.sh)
- 首轮米制权重 0.20 的三域结果已归档，深度窗 168/116/72，固定头渲染窗 21/463/72。与原基线的逐窗身份和分数一致性通过复核，汇总在归档目录独立复算一致。 [结果与预览](../results/eventscape_metric_boundary/global020/)
- Thun IncEventGS 优化已导出 13 个源位姿和 166,252 个高斯，耗时 2,360.19 s。旧的进程在训练后切换到评分时读到了修改中的 shell 内容而退出，保留已导出场景并排队只评分。 [共同评测入口](../scripts/run_inceventgs_pair.sh)
- Thun 和 EventScape 第二片段的 IncEventGS / EPF 评分完成，已从浮点渲染独立复算。Thun 的 IncEventGS 源 ATE 为 0.0195 m；EPF 的校正 PSNR 高 0.516 dB。 [当前三片段汇总](../results/inceventgs_local/benchmark_comparison.json)
- 有无 RGB 教师的 2,000 步对照完成，三域几何与冻结头渲染结果复算一致。按计划保存每 500 步权重，并复核两臂初始适配器指纹和逐步采样一致。两组并行边界实验在第 1,000 步写快照时因硬链接方向写反而退出，已保留初次权重并修正，使用原预算重新开始。 [两臂结果](../results/matched_depth_teacher/) · [并行入口](../scripts/run_metric_boundary_variant.sh)

## DSEC 两视图 50 帧跨度

- 在七条高斯头训练以外的 DSEC 序列生成 21 个不重叠片段。两段 LiDAR 驱车注册 6,241 帧 LiDAR 扫描。GPU 0 评测 EPF，GPU 1 评测 EvGGS。84 个已配对目标的逐视图分数、相机矩阵及哈希已归档。逐场景方法使用 EA3D 论文原表。 [结果](../results/dsec_wide_nvs/comparison.json) · [复现](../scripts/run_dsec_wide_nvs.sh)

## DSEC 与 EventScape 外部基线

- 使用 GPU 0、1 完成 EvGGS 官方权重零样本评测和 EPF 参考源位姿复评。核对 DSEC 21 窗与 EventScape 463 窗的序列、起始帧、两帧源输入和目标帧，归档逐窗指标、权重和测试清单摘要。 [运行汇总](../results/external_nvs/comparison.json) · [复现命令](evggs_baseline.md)

## 配对续训与评测

### 八叉树外观融合三组对照

- 三组从 `octree_pixel_mixed_12k/latest.pt` 开始，共用冻结的 EventScape Event-DVLT、内参和预测位姿协议、4,034 个训练窗、种子 11 与 12,000 步目标灰度监督。对照采用叶内平均。两组实验分别加入深度一致性可见性加权、可见性与局部事件支持加权。高斯叶分配使用相同代码和规则。
- 可见性权重通过将叶中心投影回源相机，检查投影范围、正深度及预测表面深度一致性得到。深度采用最近邻读取，颜色采用双线性读取。两组共用可见性融合比例，事件支持只改变可见源之间的相对颜色权重。合成检查覆盖半像素投影、遮挡、越界、零事件权重退化和颜色梯度。
- GPU 0 依次跑叶内平均和事件支持组，GPU 1 跑仅可见性组。每组保存 4k、8k、12k 检查点，训练阶段只评验证集。以 DSEC 和 EventScape 的最终验证 PSNR 增量等权选择一个实验组，与叶内平均一起做三域留出评测。DSEC 和 EventScape 留出 PSNR 都提升且 LPIPS-VGG 均未退步才推荐替换。19 dB 作为性能目标。
- 三域留出评测额外把外观分支的事件输入置零，逐窗检查深度、相对位姿及高斯中心保持一致。MVSEC 另报告标定源相机下的对照。第一次运行中断在约 2,000 步，保留了日志和中间权重。三组正式实验由独立服务从共同权重重新启动。 [运行入口](../scripts/run_visibility_experiment.sh) · [验证选型与评测汇总](../scripts/summarize_visibility_fusion.py)
- 11-29 正式轮次在 16:35 启动，叶内平均与仅可见性组并行（GPU 0 / GPU 1），事件支持组在叶内平均结束后接 GPU 0。三组均保存 4k、8k、12k 权重，训练期只评 144 个验证窗。全程只用 GPU 0、1，GPU 2、3 保持空闲。
- 已逐步比对 12,000 步的配对采样顺序，三组步号连续、序列与起始帧完全一致，且每 4,034 步一轮内窗口不重复、不越出训练清单。三组配置除 `head` 与 `out` 外逐字段相同，初始权重指向同一 `octree_pixel_mixed_12k/latest.pt`。 [逐窗验证、采样序列与配置](../results/visibility_fusion/)
- 检查点 SHA-256（均已从服务器原路径重算复核，与归档记录一致）：叶内平均 `0f9338129efa32e0…`（4k）、`19e4d64bcd5f6874…`（8k）、`28dfe117f3d2d07c…`（12k）；仅可见性 `540ac1877891da6e…`、`0619649764aaf108…`、`3d0f2bb98996d133…`；事件支持 `bc23cab03f0857a7…`、`dd2b21cb37d560ab…`、`09c4c4564daf5c2e…`。11 项哈希（含初始头 `f29be4472f61bc68…` 与冻结几何 `8e866eecf4466c15…`）全部核对通过。 [完整哈希](../results/visibility_fusion/checkpoint_hashes.json)
- 12,000 步验证 PSNR 为 18.1911（叶内平均）、18.1902（仅可见性）、18.1909（事件支持）。DSEC 与 EventScape 等权增量分别为 +0.003575 和 +0.003042 dB，选型文件 `selection.json` 于 18:47:09 写入，留出评测目录 18:52:09 才创建，选型严格先于评测。 [选型](../results/visibility_fusion/selection.json)
- 三域留出评测于 18:52 完成：DSEC 21 窗、EventScape 463 窗、MVSEC 72 窗，均为已知内参与预测源位姿。仅可见性相对叶内平均的 PSNR 差为 +0.0045、+0.0008、+0.0314 dB，两域 LPIPS-VGG 分别改善 0.0008 和 0.0004，满足采用规则，推荐 `visibility`。19 dB 未达到。 [对比汇总](../results/visibility_fusion/comparison.json)
- 归档器已用仓库内相机清单逐字节校验训练用清单，从归档重新执行选型与留出汇总，结果与线上 `selection.json`、`comparison.json` 完全一致；同窗渲染 `same_window_renders.png` 覆盖 DSEC、EventScape、MVSEC 的目标、叶内平均、可见性、全零事件与外观置零五列。 [归档目录](../results/visibility_fusion/same_window_renders.png)
- 外观置零的逐窗一致性：DSEC 21/21、EventScape 463/463、MVSEC 144/144（两组各 72 窗）的高斯数与旋转角完全相同；MVSEC 的源帧、目标帧和渲染内参在两组间逐窗一致。 [MVSEC 逐窗](../results/visibility_fusion/test_visibility/mvsec.json)
- Draftpaper 证据先由自动服务生成冻结预览，packet `49f65e4f…`，136 条绑定（验证 48、留出 88），源工件 `results/evidence/visibility_fusion.json` 与归档 `comparison.json` 逐字节一致，136 条源定位按 tolerance 0 复算通过。作者确认该哈希后应用，回执 `binding-receipt-99dc2f1e…`（回执 SHA-256 `91b1e083…`）；`inspect-evidence-bindings` 复核为 372 条记录、4 条回执、未完成 0、来源漂移 0，`detect-artifact-drift` clean，`release_eligible` 仍为 false。 [证据预览](../results/visibility_fusion/draftpaper_preview.json)

- RGB 外观监督组从写入配置到保存 12k 权重约 85 分钟，从保存权重到完成三域评测约 4 分钟，已保存 4k、8k、12k 权重。12k 权重的 SHA-256 为 `92843410bfea784c502a0d6afc617c7922c1a870bad1c0c751a8f6d25c00c415`。已从归档复算并核对所有 12,000 步的配对采样顺序。 [权重和评测清单](../results/run_manifest.json) · [配对结果](../results/source_view_supervision/rgb_teacher_comparison.json)


- RGB 教师组已保存 8,000 步权重，SHA-256 为 `370f6894fc41f9bdb3aabea85b93e5068d660f66bb3b84db50b9f4068074bf05`。8,068 步配对验证已归档。 [验证汇总](../results/source_view_supervision/rgb_teacher_validation_008068.json)

- RGB 教师组已保存 4,000 步权重，SHA-256 为 `80b4343d76a7d6a79012891b0df0e2696b2fbeb534ab27209d7bea0eed00bdf9`。4,034 步在同一批 144 窗上完成配对验证，已从归档复算。 [验证汇总](../results/source_view_supervision/rgb_teacher_validation_004034.json)

- 12k 配对续训已完成，两组均保留 4k、8k、12k 权重。训练启动到 12k 权重写入分别约 67 和 77 分钟。训练脚本改动导致首次 MVSEC 后处理退出，已从最终权重补跑。源监督在 DSEC、EventScape、MVSEC 的 PSNR 变化分别为 −0.046、+0.016、−0.446 dB，随后完成了 RGB 外观监督对照。 [权重、日志和评测清单](../results/run_manifest.json) · [配对汇总](../results/source_view_supervision/comparison.json)

- 两组各续训 12,000 步。GPU 0 仅监督目标视图，GPU 1 额外监督两个源视图。4,000 步权重已保存，4,034 步完成 144 个配对验证窗。仓库归档了两组初始与首轮验证的逐窗 JSON，已从归档重新生成汇总并逐字节比对。正式测试按每个数据集的目标位移分三组。 [验证结果](../results/source_view_supervision/validation_004034.json) · [产物路径与哈希](../results/source_view_supervision/validation_004034_artifacts.json) · [运行清单](../results/run_manifest.json)
- 已统一 MVSEC 的两个渲染器的投影位置。EvGGS 官方权重的 72 窗复评排在 GPU 0 完成续训之后。IncEventGS 保留文献与指标对照。 [评测协议](evggs_baseline.md)

## 代码与几何版本

- 代码 commit：`9d0e321`（per-pixel colour head、VG²GT-style 变体、run manifest）。
- 冻结几何：`/data/userwj/epf-runs/eventscape_realm_20k/geometry/latest.pt`
  - SHA-256：`8e866eecf4466c15eead4eb1a4b751270cf5c79dc826842bac34b61947e55de2`
  - 大小：`12196026` bytes
- 头部 `latest.pt` 的 SHA-256 见 `results/run_manifest.json`。

## weights/ 归档

已把 4 个关键 run 的最终头复制到 `weights/`，文件名可读，源文件与副本 SHA-256 一致：

| run | 归档文件 | 字节 |
|---|---|---:|
| `octree_target4_12k` | `weights/octree_target4_12k.pt` | 4,331,981 |
| `octree_pixel_es_12k` | `weights/octree_pixel_es_12k.pt` | 4,354,057 |
| `octree_pixel_mixed_12k` | `weights/octree_pixel_mixed_12k.pt` | 4,354,057 |
| `octree_pixel_center_es_12k` | `weights/octree_pixel_center_es_12k.pt` | 4,354,057 |

`results/run_manifest.json` 现在同时记录 `checkpoint`（服务器原路径）、
`checkpoint_sha256`、`archived_weights` 和 `archived_weights_sha256`。

注意：`.gitignore` 仍排除 `*.pt`，所以 `weights/` 是本地归档，不随 git 提交。
若需要版本化权重，需单独用 Git LFS / 对象存储 / release asset。

## 中间 checkpoint 留档

`train_dsec_gaussians.py` 新增：

- `--save-every N`：每 N 步额外保存 `step_XXXXXX.pt`；
- 训练结束时总会保存 `step_<final>.pt`。

旧运行没有这些中间权重；只有 `latest.pt`（最终）和 `val_*.json` 指标。

## 2026-12-02 渲染损失等预算消融

- `epf-photometric-after-depth` 已排队。待两个深度组及其归档退出后，先执行组合损失的一步显卡冒烟，再在 GPU 1 并行续训三组。GPU 0 维持 IncEventGS 队列。
- 初始权重已复制到 `/data/userwj/epf-runs/weight_backups/2026-12-02_photometric_sweep/` 并通过 SHA-256 校验。自动备份各组 1,000 和 2,000 步权重。验证选型落盘后，执行留出评测和汇总。
- 运行目录为 `/data/userwj/epf-runs/photometric_sweep/`。协议和验收条件见 [1203 研究记录](nextplan/1203.md)。

## 2026-12-02 尺度消融三域深度复算

- 已独立复算整体 0.20、整体 0.05、整体 0.05 + 局部 0.20 的深度结果，核对三个方案的训练顺序、几何权重、随机种子、步数及 DSEC 168、EventScape 116、MVSEC 72 个评测窗的一致性。
- 弱整体与局部方案的逐窗结果及训练配置已存入 `results/eventscape_metric_boundary/`。定量对照见 [1203 表 32a](nextplan/1203.md)。

## 2026-12-02 IncEventGS 四片段同窗基准完成

- Zurich 01a 的 12,623,120 个事件拟合与四目标评测完成。DSEC 和 EventScape 的锁定清单已全部覆盖，各 2 片段、8 查询。
- 保存 Zurich 的原始浮点渲染、逐查询值、上游配置、同窗图与独立复算日志。四条配置、事件哈希和查询帧清单通过验证。见 [表 30a–30b](nextplan/1203.md)。

## 2026-12-02 三域尺度和渲染损失消融完成

- 整体 0.20、整体 0.05、整体 0.05 + 局部 0.20 的三个固定头复评均完成。三域同窗复算、权重哈希与渲染对照位于 `results/eventscape_metric_boundary/`。
- GPU 1 完成三组各 2,000 步的渲染损失续训。验证选中 MSE，留出运行对照和 MSE。三个训练序列完全一致，输入和六个续训 checkpoint 的 SHA-256 校验均通过。独立归档重放与线上验证选型、留出汇总逐字节一致。
- 相对同预算对照，MSE 的 DSEC / EventScape / MVSEC PSNR 差依次为 +0.100 / +0.038 / −0.145 dB。相对续训前的 12k 参考，DSEC 和 MVSEC 退化。保留 12k 参考，19–21 dB 主协议目标未达。 [实验报告](nextplan/1203.md)

## 2026-12-02 深度损失的尺度梯度配对消融

- CPU 解析例验证相同前向损失下，旧版形状项对统一 log 深度偏移的梯度为 −0.5，中心参与求导时为 0。加 0.20 米制损失后，两者总梯度分别为 −0.3 与 +0.2。该验证用四像素构造，研究结果待真实数据评测。
- `epf-exact-depth-scale-weak` 与 `epf-exact-depth-scale-strong` 于北京时间 11:56 分别在 GPU 0、1 启动。米制权重 0.05 / 0.20 两组各 2,000 步，分别配对既有同权重对照。已备份的冻结 Event-DVLT 与 12k 高斯头复用，训练 1,000 / 2,000 步权重自动备份并校验。
- 每组先做 8 步冒烟，再按原顺序训练同样的 2,000 个 EventScape 窗，自动核验配置和事件窗。沿用三个域的深度及固定头新视角评测。预估北京时间 12:30–12:55 收取评测。 [运行入口](../scripts/run_exact_depth_scale_gradient.sh)
- 两组冒烟完成并已进入完整训练。新增结束触发归档 `epf-exact-depth-auto-archive`，在两组结束后核对同权重对照的样本、真值覆盖、权重备份，并独立复算三域逐窗指标。

## 2026-12-02 Replica 官方基线补齐

- 保留 office0 和 room2 的历史复现。补跑 office2、office3、room0，各使用官方配置和作者 Marigold；CPU 先核对拟合及查询时刻与 EPF 一致。预测轨迹与 EPF 各自完成评分，NVS 的两种相机条件分列。
- GPU 0 队列跑 office2、office3，GPU 1 队列跑 room0，接在同卡尺度梯度实验退出之后。工作目录为 `/data/userwj/epf-runs/inceventgs/replica_official/`。
- 计时覆盖加载、逐场景优化及上游渲染。CPU 自动复算同目标灰度的 PSNR、SSIM、LPIPS-VGG、LPIPS-Alex 与 Sim(3) ATE，保存逐帧渲染哈希。 [运行入口](../scripts/run_inceventgs_replica.sh) · [指标复算](../scripts/score_inceventgs_replica.py)
- 三个官方加载器检查完成。各场景有 50 个拟合时刻和 49 个查询，清单固定上游版本、权重、配置及 EPF 评测哈希，已归档到 `results/inceventgs_local/replica_official/`。

## 2026-12-02 归档同预算八叉树叶内分裂对照

- 复算 2026-11-28 的两条已完成运行，逐步核对 12,000 个训练窗、DSEC 21 个及 EventScape 463 个留出窗。单高斯头在所有窗口数量减半，DSEC / EventScape PSNR 分别提高 2.352 / 0.119 dB。
- 保存两组配置和逐窗结果、完整训练顺序、同窗图及权重 SHA-256。 [表 19a](nextplan/1203.md) · [复算入口](../scripts/summarize_octree_allocation.py)

## 2026-12-02 尺度梯度消融三域结果

- 两组训练及三域深度与固定头留出评测完成。2,000 步同权重对照、逐窗真值集合和 1k/2k 权重校验通过，结果由结束触发归档生成。
- 0.20 修正版的原尺度 AbsRel 在 DSEC、EventScape 分别较同权重对照降 11.3%、29.4%，在 MVSEC 升 45.7%。固定头下两种修正版都低于 DSEC 和 EventScape 的原 12k 参考，MVSEC 的最高 PSNR 仍低于全零事件。 [表 37–38](nextplan/1203.md) · [同窗与权重核验](../results/exact_depth_scale/)
- room0 首次优化在 gsplat 扩展编译阶段受共享缓存锁影响退出。保留 `attempt_shared_cuda_cache/`，按同配置在 GPU 1 的独立 CUDA 扩展缓存恢复。GPU 0 的 office2 已进入优化，继续使用现有进程。
- room0 独立 CUDA 缓存恢复后已进入官方优化，office2 继续运行。后台归档在两个 GPU 队列结束后校验全部预测与目标 JPEG、轨迹、逐查询指标和时间日志。 [归档复算入口](../scripts/archive_inceventgs_replica.py)

## 2026-12-02 主模型固定几何渲染诊断

- 复用原 12k 仅可见性高斯头及 Event-DVLT 备份。从 DSEC 21 和 EventScape 463 个固定留出窗中分别按顺序等距取 12 个，固定事件输入、源与目标相机、高斯中心和不透明度。
- 独立比较仅将半轴乘 0.5、仅替换投影处目标灰度、两者同时替换。目标灰度只用于诊断，单列结果。保存原始指标和两域同窗图。GPU 1 以独立 CUDA 扩展缓存执行短评测。 [入口](../scripts/run_render_attribute_controls.sh)

## 2026-12-02 IncEventGS 光度口径复核

- 对 DSEC 与 EventScape 的四个片段、八组方法渲染用 IncEventGS 发布的原版 PSNR 脚本复算。逐片段池化的校正 PSNR 与存档最大相差 0.000000064 dB，结果排序与逐目标均值相同。新增证据保留两种聚合口径。 [上游程序复算](../results/inceventgs_local/upstream_photometry_audit.json)

- 主模型固定几何诊断已完成。原 12k 渲染逐窗复核通过。减半高斯尺度使 DSEC / EventScape PSNR 下降 3.322 / 0.933 dB。目标颜色诊断提高 2.901 / 6.826 dB。两域各 12 窗，使用真值的两组分数仅归入诊断。 [表 39](nextplan/1203.md) · [归档与同窗图](../results/render_attribute_controls/)
- 已启动源颜色诊断，沿用完全相同的 24 个留出窗口，以参考源相机从源时刻灰度图采样，按投影深度过滤遮挡点。源灰度仍只用于诊断。原事件预测从备份权重重新计算，结果将独立归档。
- 源颜色同窗诊断复算完成。引入两帧真实源灰度和参考源相机，在 DSEC / EventScape 分别提高 3.075 / 6.697 dB。单列为参考输入诊断。
- E2VID 源外观试验已启动，GPU 1，复用相同源事件包和 24 个评测窗。用冻结官方权重、现有预测源位姿和传感器内参评估直接迁移和等权融合两组。 [表 40](nextplan/1203.md)
- E2VID 零样本试验已完成。归档独立复算与线上结果逐字节一致。等权融合在 DSEC / EventScape 分别下降 4.583 / 2.850 dB，原始灰度替换退化更大。归档两套观测输入及权重、重建强度文件哈希。 [表 41](nextplan/1203.md)
- E2VID 的亮度与细节对照完成，沿用 24 个诊断窗并逐字节重放汇总。颜色统计匹配仍比原 EPF 低 7.466 / 1.988 dB，高频残差仅提高 0.016 / 0.005 dB。两域保留原 12k 权重。 [表 42](nextplan/1203.md)

## 2026-12-02 Replica 首批本地分数

- office2 与 room0 已完成官方优化及 49 张查询图导出，分别耗时 8061.64 和 8397.82 秒。office2 的旧 Bash 进程在退出时因运行脚本更新返回失败，两场景已有完整渲染与最终轨迹，故直接恢复评分。
- 从上游实际导出的最终 BA 轨迹复算，参考时刻与 EPF 一致，坐标对齐最大差低于 0.25 μm。两场景的预测/真值 JPG、轨迹和逐帧评分均已核验入库，office3 继续。 [表 31a](nextplan/1203.md)
- 两场景的 IncEventGS 渲染通过上游原版灰度池化 PSNR 复算，分别为 21.057 和 23.903 dB。同目标图的参考像素逐值一致，已加入报告与 PPT。

## 2026-12-02 Replica 画质和位姿差距定位

- GPU 1 启动五场景源位姿与源灰度交叉干预，GPU 0 继续完成 IncEventGS office3。使用原 EPF 权重、每场景相同 49 个查询以及相同目标参考位姿。基线、参考源位姿、源灰度、两者同时对照，各列直接灰度与亮度校正。
- 自动归档逐帧重放原渲染，核对源事件、时间戳、参考轨迹、配置和权重哈希。 [归档与验证入口](../scripts/archive_replica_source_controls.py)

- Replica 五场景干预已复算，245 个查询原分数与存档的最大差小于 0.0001。真实源灰度让各场景校正 PSNR 提高 3.29–4.60 dB，仅换参考源位姿的绝对变化低于 0.026 dB。 [表 31b](nextplan/1203.md) · [五场景同窗归档](../results/replica_source_controls/)
- 同批 18 帧预测的联合对齐和顺序拼接已完成。五场景逐轨迹复算一致。联合对齐的均值 ATE 高于现有顺序拼接，保留原方法。 [表 31c](nextplan/1203.md) · [轨迹原始数据](../results/replica_pose_stitching/comparison.json)

## 2026-12-02 源灰度直接监督的颜色头训练

- GPU 1 已启动 2,000 步配对训练，对照只用目标渲染损失，第二组额外监督可见叶的源灰度。两臂从已校验的同一 12k 权重出发，冻结高斯几何与其余特征层。冒烟已逐张量确认只更新颜色 MLP 的四个张量。
- 训练留存 1,000 和 2,000 步权重，完成后核对逐训练窗、验证对照及权重哈希，再自动备份。验证门槛通过后才跑 DSEC、EventScape、MVSEC 与 Replica。GPU 0 同时完成 IncEventGS office3。 [实验协议](nextplan/1203.md) · [自动入口](../scripts/launch_color_only_training.py)

- 两组均完成 2,000 步和 144 窗验证。四个训练 checkpoint 与备份校验一致，且只更新颜色 MLP。源监督组没有同时超过原 12k 和同预算对照，选择保留初始权重，正式留出和 Replica 评测未启动。 [结果与原始窗口](../results/color_only_training/)

- 五场景短程位姿追加相对旋转、有符号平移、反向计数和 DVLT AUC@20°。240 个相邻帧对中，独立短窗已有 15 对平移反向，拼接后为 20 对。 [表 31d](nextplan/1203.md) · [逐对复算](../results/replica_pose_stitching/relative_pose.json)

## 2026-12-02 DSEC 平移方向监督对照

- CPU 上以冻结特征做五条路线留一验证。两臂各 2,000 步，共享采样顺序和初始化。核对归档输入的 SHA-256、逐对标签和回放结果。767 对参考相对运动的中位有符号方向误差为原始 5.28°、无符号监督 1.84°、有符号监督 1.84°，反向数为 20、0、0。该对照只验证行车域读出，不用于解释 Replica 轨迹的泛化。 [表 44](nextplan/1203.md) · [逐对复算](../results/dsec_metric_readout/signed_direction_crossval.json)

## 2026-12-02 Replica 平移轨迹与事件历史消融

- 从归档的五场景 49 时刻轨迹复算原 ATE，固定预测旋转，分别干预反向、方向、步长及后二者。场景均值由 8.499 cm 分别降为 8.027、4.775、6.970、0.905 cm。参考平移只用于定位误差。 [表 31e](nextplan/1203.md) · [逐时刻复算](../results/replica_pose_stitching/translation_controls.json)
- GPU 1 完成固定 24 窗的 0、3、7 个先前事件包对照，确认原头和权重备份一致。首次评分因重建缓存生成在评分输出目录，评分入口提前退出。缓存已移到独立目录并复用，三组评分完成。新旧短包的归一化灰度数组最大差 0.00049，逐窗评分在复算容差内。 [表 45](nextplan/1203.md) · [逐窗复算](../results/render_e2vid_history/)
- GPU 1 复跑 Replica 五场景的正序与倒序推理。正序 49 时刻 ATE 对上存档，两臂从已保存的 C2W 独立复算。方向融合降低反向计数，平均 ATE 从 8.499 升至 9.609 cm，保持正序基线。 [表 31f](nextplan/1203.md) · [复算轨迹](../results/replica_pose_stitching/view_order.json)

## 2026-12-02 运动覆盖检查与双向配对监督

- 核对 DSEC LiDAR、EventScape RGB-D 和 Replica 参考位姿。EventScape 四帧训练间隔里原生侧移和后退合计 4/2,096，Replica 为 219/240。GPU 1 提取 579 对正序与倒序的冻结特征，训练只用其中 272 个 DSEC/EventScape 帧对。
- CPU 以相同随机序列分别训练仅正序、双向配对、双向加循环三组，各 2,000 步，回放逐帧并校验三套权重备份。循环监督在 64 个 EventScape 验证对的倒序方向误差为 2.53°。三种训练方案在 Replica 的 ATE 都高于原 18 帧拼接，保留原方法。 [表 46](nextplan/1203.md) · [冻结特征与汇总](../results/bidirectional_motion/)

## 2026-12-02 MVSEC 真实侧移、后退和步长适配

- GPU 1 提取 indoor_flying4 的 128 对训练特征和其他三航线的 72 个固定测试窗。CPU 三组分别训练 2,000 步，核对训练与测试按航线隔离，复算逐对指标并校验读取权重。分别归档 DSEC + EventScape 循环、DSEC + MVSEC 循环与 DSEC + MVSEC 循环加米制步长三组权重哈希。 [表 47](nextplan/1203.md)
- GPU 1 以原 12k GS 权重复评相同 72 窗。原真实与原全零 PSNR 均在逐窗 0.002 dB 容差内重放。联合头使真实事件的源平移误差从 0.2368 m 降至 0.0725 m，PSNR 从 13.714 增至 13.747 dB。联合全零 15.080 dB。已核对目标帧、逐窗均值与检查点哈希，并归档 63 张预览图。 [表 48](nextplan/1203.md) · [逐窗与渲染](../results/mvsec_motion/)

## 2026-12-02 MVSEC 源 APS 诊断与外观适配

- GPU 1 在原 72 窗仅改变颜色，在预测或参考源投影位置采样源 APS，分别合成真实事件和全零场景。原分数、逐窗目标和汇总均已核对。真实事件 + 源 APS 的直接 PSNR 为 20.629 dB，较原真实事件提高 6.915 dB，较同样使用 APS 的全零场景提高 1.245 dB。按航线拟合的亮度校正另表归档。 [表 49](nextplan/1203.md) · [逐帧及同窗](../results/mvsec_source_appearance/)
- GPU 1 启动 MVSEC 两组各 1,000 步的颜色头训练。两组共享原 12k 初始化、同窗顺序和冻结几何。一组仅用目标重建，第二组追加权重 0.5 的可见叶 APS 源颜色监督。尾部 25% 的 flight4 窗用于内部验证，训练与验证之间额外隔离 18 帧。两组均完成后才评估另外三条航线的 72 窗。 [运行入口](../scripts/run_mvsec_color_adaptation.sh)
- 两组训练及 72 窗复评完成。独立重放每一步的训练顺序，核对 500 与 1,000 步备份、全部颜色梯度支持及冻结几何。原真实 PSNR 为 13.714 dB，两组适配为 16.847 和 16.891 dB，均超过各自的全零输入。九窗预览重放后归档。 [表 50](nextplan/1203.md) · [逐窗、排程与同窗渲染](../results/mvsec_color_adaptation/)

## 2026-12-02 Replica office3 收尾与几何双臂训练

- office3 已完成 9,145.94 秒逐场景优化及 49 个查询。三场景归档再次核对轨迹、目标像素、渲染哈希及逐帧汇总。office3 直接与亮度校正 PSNR 为 14.122 和 20.203 dB，同帧 ATE 为 0.246 cm。 [表 31a](nextplan/1203.md) · [逐帧与同目标](../results/inceventgs_local/replica_official/)
- GPU 0 和 GPU 1 分别从同一冻结解码器/20k 学生版本启动深度形状与深度形状加教师射线两组。两组同时间 RGB 教师均冻结，学生仅输入事件。两组通过四步冒烟并进入各 2,000 步正式训练，每 500 步保存检查点。 [启动脚本](../scripts/run_warm_geometry_refinement.sh)
- office3 从归档图像和轨迹独立重算，评分 JSON 与原版逐字节一致。已复核三场景各 49 个查询及 49 个轨迹时刻。
- 追加固定 50 帧跨度的 DSEC 评测，两组适配器均使用原冻结高斯头。在同一相机清单上报告 84 个目标及其插值、外推、严格留出分组和全零对照。该队列等待几何训练权重就绪。 [长基线评测](../scripts/evaluate_warm_geometry_wide.sh)
- MVSEC 颜色适配及 Replica 三场景重算后已生成 78 条 Draftpaper 证据预览，供后续人工审核。现有 731 条登记与 8 份回执均核验完整。 [预览生成入口](../scripts/prepare_mvsec_replica_evidence.py)
- 两组各 2,000 步已经完成，训练窗和递推步数逐步一致，四份中间检查点各已备份。固定 84 目标的 DSEC 50 帧评分与逐窗清单、权重及同窗图核对完成。真实事件 PSNR 由 14.382 提升至 14.852 / 14.864 dB，外推由 12.541 提升至 13.309 / 13.351 dB。三域完整几何与短跨度渲染仍在评测。 [表 51](nextplan/1203.md) · [宽基线归档](../results/warm_geometry_wide/)
- DSEC 207 窗几何已完成，逐窗核对帧、标注数及评分像素数。联合续训的 ATE 从 0.1723 m 降到 0.1624 m，对齐 AbsRel 从 0.1725 增至 0.1918。 [表 51a](nextplan/1203.md) · [逐窗](../results/warm_geometry_dsec_207.json)
- 下载 OTG v2 和 AdaptSplat v3 的 LaTeX，克隆官方仓库并固定代码版本。将高频颜色调制、固定预算的亚像素落点和深度/位姿的 Q/K 高频支路列为独立消融。 [源码定位与接入设计](readnotes/46_otg_adaptsplat_epf_integration.md)
- GPU 1 启动只调制颜色输入的首版 Haar FPA。两步实跑核对基线初始化和参数范围，只改原颜色头四个张量，并新增三个频率支路张量。正式训练与既有颜色续训共用 12k 权重、逐窗顺序、2,000 步及 144 个验证窗。 [运行入口](../scripts/run_event_fpa_color.sh) · [复算入口](../scripts/archive_event_fpa_color.py)
- 几何续训两组完成三域复评。207 / 948 / 72 个几何窗的深度支持计数一致，渲染组为 21 / 463 / 72 个同窗目标。联合组在 DSEC 短跨度 +0.224 dB，EventScape −0.050 dB，MVSEC −1.802 dB。已核验匹配窗口、八份权重快照和三域同窗图。 [表 52–53](nextplan/1203.md) · [完整归档](../results/warm_geometry_refinement/)
- 论文主 NVS 和新增方法选型优先采用 DSEC、EventScape。Replica 和 TUM-VIE 分别承担室内基线与真实位姿验证。MVSEC 已固定的跨域与适配结果保留在补充实验，注明 EvGGS 的源位姿条件。 [研究报告](nextplan/1203.md)
- Haar FPA 的 2,000 步训练与 144 窗验证已完成。训练顺序与颜色对照逐步一致，高斯数量逐窗一致，原几何和非颜色属性张量保持一致。DSEC / EventScape PSNR 增量为 +0.00010 / −0.00006 dB。两个训练快照已校验备份。 [表 54](nextplan/1203.md) · [结果](../results/event_fpa_color/)
- 准备两组各 2,000 步的独立改动。GPU 0 用固定的叶成员与置信度做可学习的三维位置期望，GPU 1 用块内零均值的 Haar 残差微调颜色。两组沿用相同 12k 初始头和固定的 144 个验证窗，并对照原颜色续训及未续训模型。 [落点运行入口](../scripts/run_leaf_position.sh) · [频率残差运行入口](../scripts/run_event_fpa_color.sh)
- 两组均完成 2,000 步及 144 窗验证。落点参数和两组各两份权重核验备份，训练样本顺序与对照逐步一致，逐窗高斯数量保持一致。落点相对原模型在 DSEC / EventScape 的 PSNR 变化为 −0.00004 / −0.00015 dB，Haar 残差相对颜色续训为 +0.00007 / −0.00004 dB。两组均在验证阶段停止选型。 [表 55](nextplan/1203.md) · [落点归档](../results/leaf_position/) · [残差归档](../results/event_frequency_residual/)
- GPU 1 在相同 84 个 DSEC 长基线查询完成位姿、深度、置信度和 DVLT 特征的输出替换。输入、对齐、头权重和尺度保持一致。基线和联合续训的逐查询 PSNR 重放误差均低于 0.00003 dB。单换深度提高 0.215 dB，已有位姿和深度时再换 DVLT 特征提高 0.242 dB，严格留出下降 0.083 dB。 [表 56](nextplan/1203.md) · [全部逐查询和同窗图](../results/warm_geometry_swap/) · [运行入口](../scripts/run_warm_geometry_swap.sh)

## 2026-12-03 权重插值验证与学术报告修订

- 使用 GPU 0、1 在原 Event-DVLT 与联合续训之间插值适配器，固定 12k 高斯头和尺度。对 144 个短验证窗与 72 个长查询复算。DSEC 长窗随插值提升，对齐深度同时退步。无候选满足预设规则，保留原 12k 主模型。 [表 57](nextplan/1203.md) · [分数、权重哈希与同窗图](../results/warm_geometry_interpolation/)
- 修改作者精简的 12.03 学术版 PPT。补充路线比较、假设、实验设计、合并的 NVS 三线表及建图计时。用原配置复跑两域最高 PSNR 留出查询，和归档的逐项分数差小于 0.00002。使用官方 DSEC 左事件单独推理 `interlaken_00_b` 第 685 帧，将 EPF 深度加入 Déjà-Events 图 4，并额外生成有真值的 Thun 深度对照。 [学术版 PPT](nextplan/1203_EPF3DGSS_academic.pptx) · [图与记录](../results/academic_1203/) · [彩色深度入口](../scripts/render_academic_depth.py)

## 2026-12-03 纯 DVLT 特征替换

- 在正式验证之前复算表 56 和 57，两个 JSON 与仓库归档逐字节一致。核对原 20k、12k 权重备份和联合续训 donor 的 SHA-256。配对替换只修改原高斯头所读的四级 DVLT 投影特征。逐窗检查源相机、深度、置信度、米制倍率与高斯数，并保存真实事件、全零事件和同窗渲染。
- 预先沿用表 57 的筛选规则。DSEC 27 和 EventScape 117 个短窗各自允许至多下降 0.02 dB，对齐 AbsRel 保持或改善。Zurich 72 个长查询要求至少增加 0.05 dB，18 个外推查询均值不得下降。通过后再评 DSEC 21 窗、EventScape 463 窗与 Thun 12 查询。冒烟只取验证窗。 [运行入口](../scripts/run_dvlt_feature_swap.sh)
- GPU 0 完成 DSEC、EventScape 短窗冒烟和 144 窗全量验证。GPU 1 完成 Zurich 四查询冒烟和 72 查询全量验证。正式评测分别耗时 117.1 s 和 38.9 s。归档独立复算逐字节一致，基线 PSNR 最大逐窗重放误差小于 0.00014 dB。纯替换真实事件在 DSEC 短窗、Zurich 长窗与外推分别提高 0.325、0.078、0.380 dB，EventScape 短窗下降 0.065 dB。预设筛选未通过，未运行本组留出。 [表 58 和等预算方案](nextplan/1203.md) · [归档](../results/dvlt_feature_swap/)
- 从四片段原始事件流、锁定清单、IncEventGS 检查点与标定重新核对 52 个事件区间、16 个共同查询和原始目标像素。直接灰度逐帧均值及官方校正程序的复算一致。现有 Replica 五场景、TUM-VIE 两条同轨迹 ATE 和定性 NVS 延续各自协议。 [配对输入与时间边界](../results/inceventgs_local/common_inputs_audit.json)
- 学术 PPT 加入表 58 的验证页，更新末页，已渲染复核。Draftpaper 为这轮验证另建 80 条证据预览 `binding-packet-e496080eb0af4971ad9a5156292b61af`，对应候选哈希 `4bf5d64ffddd201f42b66fc39cdd58bd777d789b8aaaf7840f09d5cc334f0afb`，待该批作者确认。登记状态仍为 731 条结果、8 份回执。

## 2026-12-03 OTG 和 AdaptSplat 等预算长训

- 复核论文接入笔记、现有 Git 历史和服务器训练目录。两组更早的用户试验观察到提升，当前目录内未定位到这两组对应的逐窗成绩和权重。本轮分别实现笔记中的二维连续定位和多级高频注入，用新固定协议完整评估。 [接入设计](readnotes/46_otg_adaptsplat_epf_integration.md)
- OTG 组在每个像素的 3×3 亚像素热图中取二维坐标期望，在该位置重采样深度、描述子与颜色，深度插值过滤跨表面邻居。亚像素点通过原标定反投影，用原八叉树成员和原叶数量聚合。AdaptSplat 组从五通道事件的浅层卷积提取有符号 Haar 子带，在 24×32、48×64 和最终栅格注入对应残差，作用于颜色与高斯属性。后段注意力 Q、K 的注入另设组。
- 原 20k/12k、4034 个混合训练窗，种子 11，学习率 1e−4，相同的灰度 L1/SSIM，每组 12,000 步，4k/8k/12k 检查点。两个实验组及对照均更新原颜色头，实验组各自增加一个模块。保留真实和全零事件，逐窗复核高斯数、全配对采样顺序与冻结权重。正式评分先用 144 个短窗和 Zurich 长窗。同预算颜色对照下，沿用表 57 的两域短窗容差和长窗／外推筛选，胜出后复核严格留出。 [训练入口](../scripts/run_gaussian_adapters.sh)
- 两个实验组在 GPU 0、1 各完成 24 步冒烟。初始化真实事件 PSNR 复现差低于 0.00003 dB，4 个源／目标指标窗的高斯数相同。OTG 热图的权重与偏置以及三处高频投影均有非零梯度，AdaptSplat 浅层卷积从第二步接收梯度。冒烟含初始化和前后两次验证耗时 28.1 / 27.8 s，正式 ETA 用前 100 个稳定更新估算。颜色续训对照在一个训练槽释放后运行。
- 正式 OTG 和 AdaptSplat 12k 已分别在 GPU 0、1 启动，训练服务为 `epf-1203-subpixel`、`epf-1203-multiscale`。根据首段 3.1–3.2 步/秒，估计 4k 在上海时间 20:18–20:22，两个实验组 12k 在 21:00–21:07；同预算对照接 GPU 1，约再需一小时。验证收尾按训练 ETA 调度，只有预先登记的门槛通过才进入留出。 [评分与筛选](../scripts/evaluate_gaussian_adapters.sh)
- IncEventGS 新增 Zurich 01b 与 Town05/sequence_105 独立片段，头 14 帧共同建图、后 4 帧共同查询。上游加载器分别核对 13 个非空事件区间，建图事件总数为 11,925,645 和 241,105。按预登记的输入预检规则，Town05/sequence_104 首批事件低于原初始化采样要求，改用下一个满足要求的序列。新片段已锁定权重与查询协议，排在当前适配器评测之后。 [独立清单](../results/inceventgs_local/independent_cohort_1203.json) · [运行入口](../scripts/run_inceventgs_independent.sh)

## 2026-12-03 相对深度与米制尺度解耦

- 两组由原 20k/12k 启动，冻结 DVLT、置信度解码、位姿读出、特征投影和高斯头。两组只读同一事件和冻结几何。形状组学习逐视图零均值 log 深度残差，监督在有效像素内中心化，保留原相对位姿。尺度组学习每窗一个 log 倍率，使用同窗米制 log 深度误差并按该倍率缩放深度和源平移，保持原旋转和相对深度形状。各组 12,000 步，混合 4,034 个窗口，种子 11、16 次递推、同源帧及相同深度支持，保存 4k、8k、12k。
- 预先固定选型。形状组用对齐 AbsRel、尺度组用原尺度 AbsRel，要求相应指标至少在一域改善、两域均不退步，并要求两域对齐 AbsRel 保持或改善。数值容差为 1e−5。NVS 沿用表 57 的两域短窗 PSNR 容差、Zurich 长窗最低提升和外推不退步。对照为原冻结模型。通过后才用 DSEC 21、EventScape 463 与 Thun 12 留出查询复核。
- 两组各完成 24 步，24 个训练窗都提供有效深度监督，同序及标注支持逐步一致，原场景张量逐项相同。短窗 checkpoint 重载逐窗 PSNR 差小于 0.002 dB。Zurich 四个长查询冒烟显示，形状组保持源平移，尺度组的对齐深度与对齐点图 AbsRel 在 0.0002 内重放，两组均保持相对平移方向与 AUC@20。GPU 0、1 上的冒烟更新段分别为 5.37 s 和 5.64 s。 [烟测逐窗、同窗图和哈希](../results/depth_gauge/smoke/) · [训练](../scripts/run_depth_gauge.sh) · [验证和留出](../scripts/evaluate_depth_gauge.sh)

## 2026-12-03 纯高斯特征残差

- 从原 20k/12k 学习四个独立的零初始化局部残差，只作用在 DVLT 的四级 24 通道投影后、高斯属性解码前。原 Event-DVLT、几何输出与投影、事件外观和全部高斯头权重冻结。混合 4,034 窗、种子 11、目标灰度 L1/SSIM、学习率 1e−4、每组预算 12k，保留 4k/8k/12k。与原冻结重放及同序、同预算的颜色续训对照比较。 [训练入口](../scripts/run_feature_readout.sh)
- GPU 0 冒烟 24 步，训练顺序与既有高斯组的前缀一致，四个残差单元获得非零梯度，原场景张量逐项一致。两域短窗重载的 PSNR 与原运行差小于 0.002 dB。Zurich 冒烟四个长查询，真实和全零各自核验深度、置信度、源位姿、内参、尺度与高斯数。高斯中心最大重放差 0.0153 mm。冒烟更新段用时 7.88 s。 [冒烟工件](../results/feature_readout/smoke/)
- 正式以两域短窗 PSNR 降幅至多 0.02 dB，Zurich 72 查询 PSNR 至少提升 0.05 dB，18 个外推查询不退步作为筛选。两域短窗与长窗同时报告相对同预算颜色续训的差。留出只评验证通过的特征支路和原冻结对照。 [验证与严格留出入口](../scripts/evaluate_feature_readout.sh)

## 2026-12-03 OTG / 多级高频 4k 里程碑

- 已核对 4,000 步权重和第 4,034 步同序训练记录。4,034 步各运行约 22.8 分钟。DSEC 真实事件 PSNR 为 17.208 / 17.253 dB，EventScape 为 18.456 / 18.455 dB。全零事件相对初始模型的提升更大，等预算颜色对照与固定长窗结果尚未收齐。4,000 步权重哈希和 4,034 步评分哈希分别归档。 [逐窗与同窗图](../results/gaussian_adapters/milestone_4000/)

## 2026-12-03 后段全局注意力 Q/K 频带对照

- 在循环后半程的全局注意力，对 patch 的 Q、K 加同一频带残差。局部注意力、相机与寄存器 token 的直接残差、V、原 DVLT、解码器和高斯头均冻结。高频组使用 Haar 三个方向子带，低频组使用相同参数数目的 LL 汇聚对照。两组从同一初始化出发，在 Town01–03 使用相同的 12k 样本、2–12 源视图、共享递推步数、深度形状监督，以及冻结 RGB 教师在训练时提供的 token 和射线监督。
- 完成两组各 24 步训练和冻结高斯头重载。两组按步共享完全相同的序列、源帧、递推步数和初始化哈希，原 Event-DVLT 张量逐项一致。真实和全零都复核了 Zurich 四个长窗查询，全零 PSNR 与原模型最大逐查询差为 0.000006 dB。DSEC Zurich 和 EventScape 验证分区各一条 18 帧轨迹已输出对齐及原尺度深度、点图、ATE 与 AUC，作为输入与评分联调。 [逐窗、图与权重哈希](../results/qk_band/smoke/)
- 正式固定 144 短查询、Zurich 72 长查询，另评 Zurich 201 条 18 帧轨迹和仅用 Town05_val 同一 PnP 协议预先生成的 18 帧相机。两域短窗沿用表 57 门槛，18 帧两域对齐 AbsRel 允许 1e−5 数值误差，ATE 相对退步至多 1%，且至少一域 ATE 改善。验证通过后固定留出的 NVS 查询配对原模型，最终 18 帧几何补充高频、低频与原模型同窗诊断。 [对照训练](../scripts/run_qk_band.sh) · [选型与严格留出](../scripts/evaluate_qk_band.sh)

## 2026-12-03 OTG 固定预算分配诊断

- 沿用原八叉树三层结构。只在同一层、占用子节点数相等的两个分支之间交换分裂决定，保留每层高斯数，并逐个核验最细层占用单元恰好有一个覆盖叶。不从可见区域移除整个分支。事件活动与时间熵两组共用深度局部一致性、原置信度及多视图支持。熵来自现有五个有符号体素时间 bin 的绝对值归一化，评分不使用灰度或目标图像。
- 原 20k/12k 冻结零训练诊断已通过两域短窗和 Zurich 四查询冒烟。真实活动与熵排序均触发分配，对每个输入保持原高斯预算、源深度、置信度和位姿。全零事件无交换并复现原渲染。已启动固定 144 短窗和 72 长查询。以熵排序为候选、活动量排序为同预算控制，沿用表 57 短窗容差、长窗最低提升及外推不退步；只有通过才读严格留出。 [运行与冒烟](../scripts/evaluate_leaf_allocation.sh) · [配对复算](../scripts/summarize_leaf_allocation.py) · [逐窗、哈希和渲染](../results/leaf_allocation/smoke/)
- 修正 4k/8k 定时验收命令的 systemd 变量展开。4k 已独立重算，服务器与仓库摘要逐字节一致；8k 调度改为从独立 shell 入口执行。原训练进程继续使用 GPU 0、1。 [里程碑入口](../scripts/wait_gaussian_adapter_milestone.sh)
- 144 短窗与 72 长查询验证已完成，结果从归档逐窗独立复算一致。时间熵相对原冻结模型在 DSEC / EventScape 短窗分别变化 +0.032 / −0.001 dB，Zurich 长窗 −0.003 dB、外推 +0.016 dB。活动量控制的外推为 +0.015 dB。两组每层计数一致，所有全零窗零交换。时间熵未通过长窗筛选，本轮未读严格留出。 [验证归档](../results/leaf_allocation/validation/)
- 固定预算分配结果已加入学术 PPT 末页。Draftpaper 单独准备 96 项验证证据预览 `binding-packet-d43c89343bc54a32902c14dc3aea4d2b`，哈希 `6c1fdbcabae2356f2cc9d2c1a856e0067311c5e6679ce594dc8ac5ac52809b86`，等待本批作者确认。

## 2026-12-03 OTG 落点与多级高频组合对照

- 固定同一个颜色头和所有原始场景张量，仅开关已训练的亚像素落点残差与多级频率残差。四个场景为共同对照、仅落点、仅高频和两者组合。正式颜色头从等预算颜色续训对照取用，两个分支分别来自同序 12k。组合不额外训练，逐窗计算真实／全零的二阶差分 `组合 − 仅落点 − 仅高频 + 对照`，分序列自助重采样给出不确定性。
- 24 步供体与原冻结颜色头已完成组合联调，四组在两域短窗与 Zurich 四查询上保持源几何和每窗高斯数。同一个原始高斯头与颜色张量可按清单重组。 [配对冒烟](../results/gaussian_factorial/smoke/)
- 预先锁定门槛。先要求两个独立 12k 分支各自通过原双域短窗与长窗筛选，再打开四路组合验证。四路采用共同颜色头，要求组合相对每个验证组中的最佳单项在两域短窗跌幅至多 0.02 dB，Zurich 长窗整体至少增加 0.05 dB 且外推不退步。严格留出只在组合通过后打开。 [组合入口](../scripts/run_gaussian_factorial.sh) · [复算](../scripts/summarize_gaussian_factorial.py)
- Q/K 的 18 帧相机清单已固定。DSEC 选型只读 Zurich 201 窗，严格几何留出只读 Thun 6 窗；原 207 窗汇总保留为既有协议参考。EventScape 的 Town05_val 有 98 序列、778 个合格验证窗，Town05_test 有 115 序列、948 个严格留出窗，两分区序列无交集。逐片段核对相机矩阵、无重叠时序窗和参考清单哈希。 [锁定清单](../results/qk_band/geometry_protocol/) · [复算入口](../scripts/lock_qk_geometry.py)

## 2026-12-03 OTG / 多级高频 8k 精确快照

- 两组跑完 8,068 步的固定短窗验证，前缀训练样本及顺序逐步匹配。另从第 8,000 步保存权重独立复放 144 窗，核对权重 SHA-256、源帧、目标帧和真实／全零的高斯数。OTG / 多级高频的 DSEC 真实 PSNR 为 17.255 / 17.330 dB，EventScape 为 18.492 / 18.491 dB。全零 PSNR 相对原初始化增幅 0.320–0.345 dB。两种评分各自归档，不能用 8,000 步权重标识 8,068 步评分。 [逐窗、同窗图与哈希](../results/gaussian_adapters/milestone_8000/) · [精确快照复放](../scripts/replay_gaussian_adapter_milestone.sh)

## 2026-12-04 12k 独立对照验收和 IncEventGS 六片段

- OTG 和多级高频的原验收在 OTG 唯一初始异常窗 `zurich_city_01_e/778` 停止，该窗相对颜色对照的 PSNR 复现差为 0.002764 dB。修正汇总器，使正式报告保留原 0.002 dB 门槛及逐组初始化、渲染判定。两个分支按原长窗门槛均未通过。OTG / 多级高频相对颜色续训的长窗增量分别为 +0.00445 / −0.00053 dB。正式组合按原门槛未触发。 [三组逐窗与快照哈希](../results/gaussian_adapters/validation_1203/) · [组合准入](../results/gaussian_factorial/validation_1203/)
- 形状、尺度和特征残差均从原 20k/12k 完成 12k，并重新执行原锁定汇总。共享尺度使两域原尺度 AbsRel 改善，Zurich 外推 +0.931 dB，DSEC 短窗 −0.548 dB。四级特征使两域短窗 +0.060 / +0.047 dB，长窗 +0.035 dB。三个分支均未进入严格留出。 [两种深度读出](../results/depth_gauge/validation_1203/) · [四级特征](../results/feature_readout/validation_1203/)
- Zurich 01b 和 Town05/sequence_105 已完成 IncEventGS 同窗复现。重新计算共同输入审核及上游光度评分，两类复算均与服务器存档逐字节一致。与原四片段按场景等权合并后，校正逐查询 PSNR 的 EPF / IncEventGS 在 DSEC 为 12.940 / 10.825 dB，在 EventScape 为 14.859 / 15.540 dB。Thun 仍单列。 [两段像素工件和审计](../results/inceventgs_local/independent_1203/) · [六片段汇总](../results/inceventgs_local/benchmark_six_scenes_1203.json)
- 12k 验证与六片段结果已加入学术 PPT。Draftpaper 已生成 64 条独立证据预览 `binding-packet-2cb2a4a2d3d149c2904890a093d7de1a`，候选 SHA-256 为 `86aa844f412071ebec2bbe6af892486d4f57756687a9eb30184fd4b6b5b96989`，待该批作者确认。

## 2026-12-04 固定验证窗的事件增益复算

- 在 144 个短窗与 72 个 Zurich 长查询上，逐窗计算真实、全零及二者的 PSNR 增益差。OTG 和多级高频相对颜色续训，其余相对原模型。按 Zurich 六个序列重采样，绝对 PSNR 增益与差值均保留。全过程只取既有验证逐窗，未新增留出评估。
- 尺度与四级高斯特征在 18 个外推查询上，真实相对全零的增益差分别为 +0.934 和 +0.172 dB。DSEC 短窗尺度组 −0.481 dB，四级特征在 Zurich +10 查询为 −0.172 dB。AdaptSplat 多级高频在 DSEC 短窗 +0.088 dB，在 +60 外推为 −0.015 dB。纯 DVLT 特征替换在 EventScape 短窗 +0.410 dB，同时真实 PSNR −0.065 dB。保留原准入结果。 [表 59](nextplan/1203.md) · [逐序列与哈希](../results/academic_1203/validation_event_gain.json) · [复算](../scripts/audit_validation_event_gain.py)

## 2026-12-04 四级特征的匹配源跨度

- 保留原 4,034 窗，增加来自六条原 DSEC 训练序列的 765 个锚点，固定 50 ms 左事件包与锚点查询。两组各 12,000 步，比较第二源偏移 2 与 12／24／50。新增锚点共用首帧、目标灰度、标定和查询相机。室外相机由原训练驱动的 Velodyne 轨迹独立生成，排除验证和留出驱动。 [相机清单与输入哈希](../results/span_feature_readout/protocol/)
- CPU 检查覆盖 48 个锚点及全部跨度／目标组合。两组各 24 步 GPU 冒烟，同序命中三个新增锚点，训练更新耗时 10.85／11.64 s。核验四个投影残差的梯度、其余参数冻结、真实／全零及短长窗渲染，归档重载权重哈希。两组正式预算均为 12k，按 4k、8k、12k 保存，每组预计约 95 分钟训练更新，再完成固定验证渲染。变跨度组排在 GPU 0 的 Q/K 低频组后，短源组排在 GPU 1 的 Q/K 正式验证后。定时验收检查两组权重及配对训练顺序。 [冒烟归档](../results/span_feature_readout/smoke/) · [训练入口](../scripts/run_span_feature_readout.sh) · [验收入口](../scripts/summarize_span_feature_readout.py)

## 2026-12-04 TUM-VIE desk2 公共查询复算

- 核验上游场景保存使用 `*_gaussians.npy`，本地旧配置关闭保存。锁定 50–77 拟合前缀和 80、83、86、89 四个公共查询。按上游时间范围复算带边界余量的拟合事件区间，共 40,812,024 条原始事件，区间末端距首个查询约 100 ms。
- 四张官方左视觉图像的去畸变 JPEG 与本地预处理逐字节一致。固定灰度目标、两种像素坐标约定下的内参、从首个事件相机坐标系到视觉查询的位姿。用另一条直接插值视觉相机中心的路径核验，最大位姿矩阵分量差 3.34 μm。定量渲染留待新保存场景的共同查询配对复算。 [锁定清单](../results/tumvie/desk2_common_query_protocol.json) · [复算入口](../scripts/lock_tumvie_queries.py)
- 上游实际用于拟合的 27 个相邻时间区间，经 float32 时间边界重放得到 37,831,446 条事件。分别用上游加载器和原 HDF5 重建各区间 `x,y,t,p`，区间字节哈希全部一致，四张目标像素同时通过校验。已有 12k 权重在 GPU 0 完成真实和全零的 27 视图冒烟，分别产生 1,175,212 / 29,741 个高斯并渲染同四张 640×480 查询。全零输入沿用 EPF 真实事件的相机对齐。 [区间验收与冒烟](../results/tumvie/desk2_common_smoke/) · [共同评分](../evaluate_tumvie_pair.py)
- IncEventGS 原优化入口使用 50–77 帧、事件损失及预测位姿，新增保存 splat 场景和拟合位姿。完整重拟合与直接／校正灰度评分已排在 GPU 0 的变跨度训练后。该批数值待优化结束后归档。 [重拟合与评分入口](../scripts/run_tumvie_common_pair.sh)

## 2026-12-04 Q/K 频带对照训练验收

- 低频和高频组均完成 12,000 次更新，逐步核验训练序列、源帧及递推次数相同。两组的 4k、8k、12k 权重已双份保存并核验哈希；合入原高斯头前核验其余几何适配器完全冻结。正式验证在两组权重齐备后提前启动，仍使用原固定短窗、长查询与 18 帧几何协议。 [训练顺序、配置与哈希](../results/qk_band/trained_1203/) · [训练验收](../scripts/prepare_qk_band_scenes.py) · [固定验证入口](../scripts/evaluate_qk_band.sh)
- GPU 0 在低频组完成后接续变跨度组，GPU 1 正在执行 Q/K 固定验证。短源匹配对照仍在 Q/K 正式验证后接续。
- 144 短窗和 Zurich 72 长查询已完成固定渲染复算。低频／高频的 Zurich 长窗 PSNR 增量为 −0.033／+0.008 dB，低于 +0.05 dB 筛选门槛。高频的 DSEC／EventScape 短窗为 +0.017／−0.005 dB。两组的短窗对齐 AbsRel 均增加。18 帧几何指标继续评分。 [逐窗、哈希及同窗图](../results/qk_band/validation_renders_1203/)
- 将 12k 高频和等参数低频只用于替换高斯头接收的后两级特征。两域短窗和 Zurich 四查询均完成联调，首两级和全零的四级投影特征一致。原深度、置信度、位姿、尺度、内参及高斯头权重保持冻结。新诊断复用既有权重，在正式 Q/K 评分后评固定验证窗，严格留出由各自的验证结果控制。 [冒烟与权重哈希](../results/qk_band/tap_swap_smoke/) · [固定验证入口](../scripts/run_qk_feature_only.sh)
- 变跨度正式组到 1,322 步时，更新累计 475 秒，约 0.36 秒/步。按当前吞吐估算 12k 更新约 72 分钟，固定短长窗复评及保存另计。

## 2026-12-04 IncEventGS 六片段留一复算

- 六个场景的逐查询记录、浮点渲染哈希和场景等权主表逐项对应。24 个目标、48 个方法／目标配对的 PSNR、SSIM 与 LPIPS 已从保存的浮点渲染用 CPU 复算，逐项均在 2e−4 容差内。依次省略同域一个场景后，校正 PSNR 的 EPF−IncEventGS 差值在 DSEC 为 +0.769 至 +2.915 dB，在 EventScape 为 −1.020 至 −0.160 dB。直接灰度仍在两域为正。Thun 单列保持原严格留出身份。 [留一结果与 CPU 复算](../results/inceventgs_local/scene_sensitivity_1203.json) · [复算入口](../scripts/audit_inceventgs_scene_sensitivity.py)

## 2026-12-04 Q/K 纯特征固定验证

- 高频纯特征的 DSEC／EventScape 短窗变化 +0.008／−0.001 dB，Zurich 长窗和外推 +0.005／+0.009 dB。低频纯特征的短窗为 −0.130／−0.046 dB，长窗和外推 +0.033／+0.233 dB。两组逐窗复算与服务器 JSON 逐字节一致，冻结基线在真实及全零模式下的最大 PSNR 复现差小于 0.00014 dB。两组均未通过各自渲染筛选，止于固定验证。 [逐窗、渲染与哈希](../results/qk_band/tap_swap_validation_1203/)
- Zurich 201 个几何验证窗全部完成。按原模型／高频／低频，对齐 AbsRel 为 0.174760／0.175406／0.190475，点图 AbsRel 为 0.190456／0.190689／0.200171，ATE 为 18.212／18.221／19.890 cm，AUC@20° 为 0.827696／0.827317／0.824796。源帧清单、权重哈希与逐窗均值已核验。 [18 帧逐窗](../results/qk_band/validation_renders_1203/dsec_18_validation.json)

## 2026-12-04 共享尺度的渲染监督

- 仅学习同窗共同的尺度倍率，保留现有米制 log-depth 损失和原冻结场景。对同一灰度查询加入 L1/SSIM。在前两个训练步，未加权渲染梯度范数为 0.060／0.070，纯深度对照为 7.054／7.471。将渲染权重锁定为 32，使这两个训练步上的渲染梯度约为深度梯度的 27%／30%。正式训练沿用原 4,034 窗、同序和 12k 预算。
- 24 步冒烟更新耗时 10.56 秒，两种损失均向尺度头反传。短窗真实／全零及 Zurich 四长查询已重载，原模型张量逐项相同。原深度尺度对照的既有正式汇总重算逐字节一致。新组排在 GPU 1 的短源匹配训练后，再按原固定验证门槛验收。 [梯度、权重哈希与配对渲染](../results/depth_gauge/scale_render_smoke_1204/) · [训练](../scripts/run_depth_gauge.sh) · [验收](../scripts/evaluate_depth_gauge.sh)

## 2026-12-04 事件覆盖与曝光

- 对固定 144 个短窗及 Zurich 72 个长查询，复算 EPF 源事件输入网格的非空像素。DSEC 的中、高覆盖中，AdaptSplat 多级高频相对等预算颜色续训提升 0.129、0.125 dB，低覆盖为 0.014 dB。EventScape 三组均在 0.007 dB 内。覆盖分组由源事件确定，按源帧对分组后再统计长查询。 [覆盖统计与配对复算](../results/academic_1203/validation_event_support.json)
- 冻结原模型重渲染 144 短窗。以目标拟合单独亮度偏移，DSEC／EventScape 的真实事件 PSNR 分别从 17.145／18.431 升至 17.620／19.253 dB。再拟合非负对比度后为 17.933／19.850 dB。这是有目标参与的诊断，仅供确定外观研究方向。 [逐窗与冻结重放](../results/render_photometric_oracle/validation_1204/)
- 接入一个事件单输入的全场景曝光读出，校正高斯颜色，各查询共用同一亮度与对比度。零初始化，原预测骨干及高斯头逐张量冻结。两域短窗真实／全零、Zurich 四长查询及 24 步后重载已通过。样本与已有颜色对照同序，正式仍跑 12k，排在 GPU 0 的 TUM-VIE 作业后。 [版本、梯度与渲染](../results/event_exposure/smoke_1204/) · [训练与复算](../scripts/run_event_exposure.sh)

## 2026-12-04 变跨度组 4k 重放

- 第 4,000 步权重独立重放 144 短窗与 Zurich 72 长查询。DSEC／EventScape 短窗真实 PSNR 为 17.178／18.496 dB，全零为 10.209／11.040 dB。Zurich 长窗和外推真实 PSNR 为 14.497／12.664 dB，全零为 8.579／7.604 dB。前 4k 命中 635 个新增源跨度样本，核验四级残差外的张量冻结及两组查询与深度支持。中期只保留冻结原模型参考；正式选型使用同预算短源对照。 [4k 权重哈希、逐窗和渲染](../results/span_feature_readout/milestone_4000/varying/) · [重放](../scripts/replay_span_feature_milestone.sh) · [核验](../scripts/audit_span_feature_milestone.py)

## 2026-12-04 12k 验收与 desk2 同窗结果

- Q/K 的 778 个 EventScape 18 帧窗已完成。原模型／高频／低频的对齐 AbsRel 为 0.156163／0.156176／0.161398，ATE 为 8.11489／8.11513／8.11996 cm。两域几何和 NVS 汇总独立复算逐字节一致，无分支进入严格留出。已冻结一批 54 条 Draftpaper 证据预览 `binding-packet-704e7df36bab40a49a9822ed9b2a57e0`，哈希 `8fd3601f6a65e444c49b3041966fc796fa80a45b52e1f04488fa3ffe1e9f2868`，待该批作者确认。 [两域逐窗及选型](../results/qk_band/validation_1203/)
- 共享尺度的渲染监督组完成 12k。DSEC 短窗相对原模型 −0.313 dB，较同序深度监督组恢复 0.235 dB。Zurich 长窗／外推仍比原模型高 0.358／0.499 dB，两域原尺度 AbsRel 下降，对齐 AbsRel 一致。原门槛下止于验证。 [逐窗与哈希](../results/depth_gauge/scale_render_validation_1204/)
- 事件曝光完成 12k 和严格留出。DSEC 21 窗 PSNR +0.015 dB，EventScape 463 窗 −0.001 dB，Thun 12 长查询 +0.069 dB。DSEC SSIM 与 LPIPS 退步，保留为独立消融。 [固定验证与严格留出](../results/event_exposure/evaluation_1204/)
- 源跨度验收修正了长窗文件名不一致和索引函数名遮蔽，重用已验证的 12k 权重与原逐窗评分。变跨度组相对短源同序对照的 Zurich 长窗 +0.030 dB，两组均通过已锁定门槛并开始严格留出。随后用各自通过验证的权重与曝光读出做冻结组合。联合验证使用单项最佳分数，要求两域短窗退步至多 0.02 dB、Zurich 长窗再提升 0.05 dB 且外推不下降。 [12k 验证](../results/span_feature_readout/validation_1204/) · [组合入口](../scripts/evaluate_span_exposure_combo.sh)
- TUM-VIE desk2 四个公共查询完成。IncEventGS／EPF 直接 PSNR 为 7.038／6.861 dB，校正 PSNR 为 11.522／11.332 dB，拟合源 ATE 为 0.140／1.461 cm，场景优化／前馈建图计时为 16,746.272／1.675 s。CPU 逐项复算真实、全零及 IncEventGS 的浮点渲染，并从拟合期位姿复算共同查询变换。 [工件、复算与计时](../results/tumvie/desk2_common_pair/)
- 两组源跨度的严格留出完成。短源组的 DSEC／EventScape 短窗 +0.025／+0.069 dB，Thun 长窗／外推 −0.046／−0.309 dB。变跨度组的短窗 −0.032／+0.066 dB，Thun 长窗／外推 +0.309／+0.465 dB。8k 精确快照与正式留出均已独立复算。 [8k 快照重放](../results/span_feature_readout/milestone_8000/varying/) · [严格留出](../results/span_feature_readout/evaluation_1204/)
- 完成短源／变跨度特征分别与事件曝光的冻结联合验证。相对各项最佳单支，Zurich 长窗 +0.064／+0.096 dB，DSEC 短窗 −0.041／−0.076 dB，均止于验证。 [冻结组合、哈希及同窗图](../results/span_exposure_combo/validation_1204/)

## 2026-12-04 对齐源灰度的空间颜色训练

- 仅训练可见性融合前的局部颜色残差，输入冻结 DVLT 特征和源事件的三个 Haar 方向子带。两组网络、种子、训练顺序与 12k 预算共用。仅查询组使用原渲染损失，源监督组增加权重 0.5 的源灰度及相邻像素梯度。DSEC 用原标定与两相机的实测深度配对，EventScape 保留原生共视点监督。两组推理仅使用事件与已知源内参。
- 各 24 步冒烟、冻结张量检查、权重重载、4 长查询和真实／全零复评已通过。对齐组在 DSEC 的两个源帧合计每窗有效像素中位数为 63,519，EventScape 为 614,400。两组在 GPU 0／1 启动正式 12k。按首批正式步的速度，更新约需 64／83 分钟，固定验证另计。定时验收检查两组权重、相同训练顺序、原 144 短窗与 Zurich 72 长查询。 [逐窗、重载、训练标签与哈希](../results/source_raster_color/smoke_1204/) · [训练](../scripts/run_source_raster_color.sh) · [验收](../scripts/summarize_source_raster_color.py)
- 新增冻结源灰度复评，使用已有前向的两个融合前颜色栅格。两域原模型、查询监督和对齐监督三组的真实／全零输入均已冒烟。共同样本的有效源像素 DSEC／EventScape 分别为 66,268／614,400，DSEC 的水平／垂直有效相邻对为 38,388／35,677。重放保留源图、掩码、两种输入的颜色预测、逐源和池化 PSNR、水平与垂直梯度 MAE 以及对应查询 PSNR。4k 精确权重及 12k 均已定时安排诊断，严格留出只由 12k 固定验证结果触发。 [同窗复评](../results/source_raster_color/details_smoke_1204/) · [复算入口](../scripts/summarize_source_raster_details.py)

## 2026-12-04 desk2 文献复核与两域长前缀

- GPERT 表 1 报告在 TUM-VIE desk2 复跑 IncEventGS 为 10.050 dB，GPERT 自身为 14.200 dB。我们的 desk2 CPU 重放以四个查询共同拟合一组灰度校正参数，逐查询 PSNR 均值复现为 IncEventGS 11.522、EPF 11.332 dB。 [GPERT 表 1](https://arxiv.org/html/2512.18640v1#S3.T1) · [CPU 逐项重放](../results/tumvie/desk2_common_pair/cpu_replay.json)
- Zurich `01_c` 和 Town05 `sequence_110` 各锁定 28 个拟合时刻与四个后续查询，共 31,849,408／382,874 条拟合事件。按 IncEventGS 上游与 EPF 共用的 float32 截点切成 27 段。EventScape 有一条事件从原始高精度边界的前段归入后段，两法均用同一划分。两域作业排在空间颜色验证及其后续评分之后。 [拟合配置、事件哈希与参考相机](../results/inceventgs_local/extended_1204/protocol/) · [运行与复算](../scripts/run_inceventgs_extended.sh)

## 2026-12-04 源灰度到新视角的成对诊断

- 在空间颜色组的相同验证窗检查源灰度改善是否传到查询。以仅查询组为对照，复用源像素掩码和事件覆盖三等分，记录源灰度、梯度和查询 PSNR 的变化、同时改善的窗口数及真实与全零的增量之差。24 步的两域冒烟均通过，4k 和 12k 已排在对应正式审计之后。 [冒烟复算](../results/source_raster_color/details_smoke_1204/transfer.json) · [诊断入口](../scripts/compare_source_raster_transfer.py)

## 2026-12-04 固定源运动下的事件深度诊断

- 两域 144 个固定短窗只用后一源帧的事件，固定离线 RGB-D PnP 源运动，比较动态投影在共同事件上的正负极性聚集度。实测相对常深度在 DSEC 26/27、EventScape 106/117 窗更好，平均比分别为 1.011／1.025。实测相对打乱深度分别赢 27/27、117/117 窗。共同有效像素过滤后，DSEC 只保留 6.9% 的抽样事件中位数，EventScape 为 91.8%。结果用于决定下一步冻结预测深度对照。 [逐窗与相机哈希](../results/event_motion_depth/validation_1204/validation.json) · [诊断入口](../scripts/audit_event_motion_depth.py)

- 四个冻结模型使用各自已保存的 12k 权重，以已知源内参和真实／全零事件预测第二源深度。两域各一窗重载通过，有 6,224／16,424 条共同事件。分别计原尺度、比例对齐和相对原模型的聚集度变化。所有非深度修正张量与原模型逐项一致。两域完整固定验证已排在 GPU 0 的空间颜色训练完成后。 [两域联调](../results/event_motion_depth/validation_1204/predicted_smoke.json) · [重放](../scripts/run_event_motion_depth.sh)
- 空间颜色两组的 4k 快照已齐备。修正了 systemd 把内嵌命令的组名提前展开为空值所致的等待，改由文件脚本读取快照并完成源灰度诊断，12k 训练继续运行。 [4k 重放入口](../scripts/replay_source_raster_milestone.sh)

- 两个 28 时刻 IncEventGS 片段在拟合前锁定八个查询的目标灰度哈希、相机内参、外参和时间戳。复算程序先验证这些工件，正式评分完成后从浮点缓存用 CPU 重放 PSNR、SSIM 和 LPIPS。 [查询清单](../results/inceventgs_local/extended_1204/protocol/query_registration.json) · [复算入口](../scripts/run_inceventgs_extended.sh)

## 2026-12-04 空间颜色 4k 成对复评

- 前 4,000 次更新序列逐步一致，四千步模型核验原骨干及高斯头其余张量冻结。源监督相对于仅查询使真实源 PSNR 增加 5.062／1.766 dB，同时使两域真实查询 PSNR 下降 0.678／0.634 dB。DSEC 为 0/27 窗同时改善，EventScape 为 21/117。全零查询下降 0.379／0.362 dB。两组继续训练至 12k，已安排 8k 复评源到查询的变化。 [逐窗、快照哈希与同窗图](../results/source_raster_color/details_4k_1204/)

- 对冻结颜色读出做 25% 和 50% 的 logit 插值。两个系数均通过真实／全零短窗与 Zurich 四长查询冒烟，几何及深度支持逐项一致。两域短窗相对同窗最佳对照的变化为 −0.156／−0.119 dB 和 −0.342／−0.244 dB。完成 12k 权重验收后复评完整固定集，两组排在各自 GPU 的 IncEventGS 扩展片段之后。 [冒烟与权重哈希](../results/source_raster_blend/smoke_1204/) · [复算](../scripts/summarize_source_raster_blend.py)

## 2026-12-04 空间颜色 12k 与两域长前缀结论

- 空间颜色两组同序跑满 12,000 步。仅查询组通过固定验证，严格留出真实 PSNR 相对原模型为 DSEC +0.014、EventScape +0.004、Thun 长窗 +0.039、Thun 外推 +0.148 dB。DSEC 短窗 SSIM 与两种 LPIPS 小幅退步。源监督继续改善源图，12k 查询较仅查询下降 0.593／0.657 dB。25% 和 50% 的冻结源色插值完整复评均止于固定验证。 [固定验证](../results/source_raster_color/validation_1204/) · [严格留出](../results/source_raster_color/strict_holdout_1204/) · [源灰度与插值](../results/source_raster_color/details_12k_1204/)
- 固定离线相机下，纯深度尺度组的 DSEC／EventScape 原尺度 AbsRel 较原模型降低 0.05246／0.03656，聚集度比为 1.01062／1.00155。逐源比例对齐后的两个量均恢复到原模型的显示精度。事件聚集度对形状组的跨域收益支持不足。 [两域 144 窗](../results/event_motion_depth/validation_1204/predicted_validation.json)
- DSEC Zurich `01_c`／EventScape Town05 `sequence_110` 各四个共同查询独立复算。EPF／IncEventGS 校正 PSNR 分别为 12.497／11.185 和 14.323／14.323 dB。EPF 前馈建图为 1.901／1.903 秒，IncEventGS 逐片段优化为 4,348.784／3,811.281 秒。两域独立提供直接灰度、校正、轨迹和逐查询结果。 [长前缀复算](../results/inceventgs_local/extended_1204/summary/)
- Replica `office0` 和 `room2` 按原官方配置锁定 50 个拟合时刻和 49 个共同目标，分别加载 42,193,952 和 30,604,908 条事件。GPU 0／1 在现有长前缀和颜色插值评估结束后启动两组完整 IncEventGS 优化，另外三场景的归档统计逐字节复放。 [Replica 配置、清单和历史结果](../results/inceventgs_local/replica_official/)
- Draftpaper 本地预览 `2026-12-04-raster-and-extended-inc` 整理了 12 份对应工件及各自 SHA-256。当前预览清单 SHA-256 为 `2514d178abf40c634d8cd2243b3483e99827176c4a3bad49e7ecb726fcf7a122`，待该批作者确认。

## 2026-12-04 深度形状的渲染监督

- 新增两组同初始、同样本的 12k 相对深度训练，保留零均值 log-depth 残差和原源位姿。两组使用权重 32 的训练用查询灰度 L1/SSIM。一组直接叠加两项梯度，另一组去掉渲染梯度中与深度梯度反向的分量。首两窗的余弦约为 +0.898／−0.866。梯度投影保留同向分量，第二窗的反向分量降到数值误差，24 步中 11 步检测到冲突。
- 两组通过 24 步、权重重载、真实与全零短窗、Zurich 四个长查询。相对纯深度形状组，四个长查询的位姿指标逐项相同。更新耗时约 10.7 秒，12k 预计更新约 89 分钟，固定验证另计。两组在各自 GPU 的 Replica 作业后接续。 [首两步梯度、快照和同窗图](../results/depth_gauge/shape_render_smoke_1204/) · [训练](../scripts/run_depth_gauge.sh) · [验证](../scripts/evaluate_depth_gauge.sh)

## 2026-12-04 TUM-VIE 五序列轨迹与 desk 公共查询

- 五条 EPF 轨迹从原始压缩包、A／B 标定和 mocap 重建参考，重放全长 ATE 和两条历史同帧 ATE。相邻帧相对平移 RMSE 为 0.827–1.574 cm，间隔四帧为 1.985–5.169 cm，两组使用每条轨迹的同一次尺度拟合。 [逐帧和输入哈希](../results/tumvie/five_sequence_trajectory_audit_1204.json) · [复算](../scripts/audit_tumvie_trajectories.py)
- desk 按官方时间范围锁定 90–117 拟合帧和 120、123、126、129 查询。两法逐包核验 44,435,523 条共同事件，真实及全零 EPF 均渲染四个相同相机。作者配置的 desk2 查询清单使用通用入口逐字节复现。desk 的 IncEventGS 完整优化与 CPU 重放排在 GPU 1 深度形状组之后。 [desk 相机](../results/tumvie/desk_common_query_protocol.json) · [两法公共输入冒烟](../results/tumvie/desk_common_smoke_1204/)

## 2026-12-04 Replica 五场景论文表

- 按 E2EGS 表 1 的五场景分组生成 LaTeX 对照，添加冻结 EPF 的零样本 PSNR、SSIM、LPIPS-Alex。每场景 49 个查询从逐帧复算，场景等权均值为 15.037 dB、0.6354、0.7357。通过权重和配置核对，20k 几何使用 EventScape，12k 高斯头使用 EventScape 与 DSEC。当前测试 Replica 五场景均未进入训练。 [LaTeX](../paper/replica_e2egs_table.tex) · [训练来源](../results/replica_epf/training_provenance_1204.json) · [E2EGS 表 1](https://arxiv.org/html/2603.14684v1#S3.T1)

## 2026-12-04 严格留出成对统计与 Replica 表编译

- 四个已通过验证的候选在同一严格留出查询上复算 PSNR、SSIM、LPIPS-VGG／Alex，保留真实与全零。EventScape 按 116 条序列做 10,000 次成对重采样，两组源跨度的真实 PSNR 区间为 +0.038 至 +0.098／+0.035 至 +0.097 dB。仅查询颜色与事件曝光的区间跨零。DSEC 短窗是一条序列，长窗为同一序列的三个源帧对，报告样本内改善数。 [统计与所有输入哈希](../results/academic_1203/selected_nvs_holdout_1204.json)
- Replica 的 E2EGS 样式表通过独立 LaTeX 与 BibTeX 编译，五个分组和 EPF 行均已检查。 [PDF 预览](../paper/replica_e2egs_table_preview.pdf)

## 2026-12-04 Replica 数据范围与域内适配

- 本地只有 IncEventGS 发布的五个 Replica 事件场景，共约 45 GiB，含模拟事件、灰度图及轨迹。Meta 原版 18 场景的三维资产未在服务器下载。上游 NVIDIA RGB DVLT 模型卡列出 Replica，占公开预训练混合 0.95%。已修正 LaTeX 表注，标明五场景主表使用未经过 Replica 事件适配的权重。 [LaTeX](../paper/replica_e2egs_table.tex) · [DVLT 模型卡](https://huggingface.co/nvidia/dvlt/blob/main/README.md#replica) · [原版 Replica](https://github.com/facebookresearch/Replica-Dataset)
- 按场景锁定三训一验一留出，训练为三个 office 共 1,491 窗，验证为 room0，留出为 room2。仅颜色 MLP 与完整高斯头两组各完成 24 步，训练顺序、冻结张量、权重重载及 49 个验证查询核对通过。两组 24 步约耗时 11.2 和 10.5 秒，12k 更新估计约 93 和 87 分钟。两组在深度形状之后并行，desk 的 IncEventGS 逐场景优化顺延至 Replica 高斯头组结束。 [划分](../results/replica_epf/adaptation_split_1204.json) · [烟测、权重哈希与同窗图](../results/replica_epf/adaptation_smoke_1204/)

## 2026-12-04 OTG 同表面采样冻结重放

- 旧亚像素 12k 逐张量核对一致，只换采样计算。零偏移、跨深度断层、同深度插值与反向梯度合成检查均通过。初始化 288 项最大偏差 0.000088 dB，无超差。144 短窗真实和全零高斯数与对照一致，72 长查询相对原亚像素 −0.00106 dB，相对颜色续训 +0.00339 dB，止于验证。学术版第 39、40 页分别补充 Replica 源灰度诊断与本次复算。 [结果](../results/gaussian_adapters/surface_1204/selection.json)
- 调用 `bash scripts/run_surface_subpixel.sh initial smoke 0` 与 `bash scripts/run_surface_subpixel.sh frozen smoke 1`，通过后将第二参数换为 `validation`。离线重算用 `source scripts/server_env.sh` 后执行 `PYTHONPATH="$PWD:$PYTHONPATH" python scripts/audit_surface_subpixel.py results/gaussian_adapters/surface_1204`。训练权重和派生权重的哈希分列，未读取严格留出。

## 2026-12-04 零样本几何和室内事件贡献复核

- Déjà-Events 表 I–III 采用 EventScape 训练、DSEC 零样本和预测内参。EPF 18 帧点图从预测射线恢复内参，源标定用于 3DGS。原生 RGB 504 的 900 个视角均值 0.06363，与 207 窗原档精确交集 35 窗。固定事件参考与有效像素后，Zurich 前两窗零样本学生 224／504 的深度 AbsRel 0.1755／0.1486，预测内参点图 0.1886／0.1321。两窗为联调结果。 [交集与哈希](../results/monocular_geometry/deja_audit_1204/) · [复算](../scripts/run_dsec_deja_audit.sh)
- Replica 两组同序各 12k。颜色头 8k 在 room0 校正 PSNR 提高 0.00256 dB，room2 校正 PSNR 降 0.350 dB。适配后真实输入在 49 帧中仅 5 帧校正 PSNR 优于全零。完整高斯头在 room0 最高 13.8570 dB。五场景 EPF 与 IncEventGS 校正均值 15.037／23.009 dB，换源位姿和灰度后的剩余差距包含多项因素。 [逐帧及模型选择](../results/replica_epf/adaptation_1204/) · [核对](../scripts/compare_replica_appearance.py)
- 复用 12k 颜色续训、OTG 亚像素与 AdaptSplat 高频权重，在同一颜色头上完成 144 个短窗和 72 个长查询的四组交互诊断。Zurich 长窗交互项 +0.00116 dB，序列重采样区间覆盖零。复算使用 `scripts/evaluate_gaussian_factorial.sh diagnostic all 0` 和 `scripts/summarize_gaussian_factorial.py diagnostic`。 [逐窗与同窗渲染](../results/gaussian_factorial/diagnostic_1204/)

## 2026-12-04 DSEC 504 完整复评

两档各 207 窗，权重与相机清单哈希、帧号及有效像素数一致。504 的对齐深度 AbsRel、点图 AbsRel、ATE、AUC@20° 为 0.1633、0.1383、0.0949 m、0.8679。修复混合评测切换模型时的 F³ 偏置残留，前三窗回放与独立 224 一致。用 `python3 scripts/summarize_dsec_deja.py` 从逐窗值重建表格。 [主表与消融](../results/monocular_geometry/deja_audit_1204/comparison.md) · [汇报页](../results/monocular_geometry/deja_audit_1204/DSEC_504.pdf)

## 2026-12-07 504 高斯头映射修正与成对复评

- 修正 DVLT 网格反投影、可见性投影和亚像素偏移的坐标系。金字塔由 patch 网格生成，224 保持原四层，504 使用 14×18、27×36、54×72、108×144。CPU 可见性、半像素变换和非零亚像素偏移回归通过。
- 24 步四窗冒烟后，短窗真实／全零 PSNR 为 15.962／12.752，可见性头为 15.718／12.970 dB。重载逐窗最大误差均小于 0.000006 dB。核对 85 个状态条目，仅高斯头、两个投影层和训练集标定的尺度发生变化。哈希见 `results/nvs_resolution_1207/smoke.json`。
- 北京时间 11:43，GPU 0 和 1 分别启动短窗与可见性头 12k 训练。仅用训练帧重估尺度为 7.997209。144 窗训练前真实／全零为 12.859／11.434 和 12.891／11.196 dB。该组采用修正后的相机条件，不能与原 1k 的 8.232 dB 直接相减来估算分辨率收益。

## 2026-12-07 504 四组 12k 与第 13 页复评

- 四组完成 12k。初始串联退出码为 127，失败发生在训练及最终验证写盘之后。使用原 12k 权重补跑冻结基线、短窗和共同未来帧评测。
- 参考源位姿短窗 DSEC／EventScape 的 504 增量为 +0.338／+0.004 dB。未来帧直接灰度为 −3.646／−0.173 dB，校正为 −1.474／+0.183 dB。未来帧对照中的 DSEC 两片段包含验证序列 Zurich 01a，严格序列留出另报 Thun 四查询。
- 从相同随机高斯头出发各训 12k，DSEC／EventScape 留出真实事件增量为 +0.304／+0.057 dB，全零为 −0.002／+1.034 dB。已复核训练顺序、144 个验证窗、公共查询、真实／全零同相机、渲染及权重哈希。
- 更新学术版第 13 页。以当前 20 页文件为基准核对 ZIP 内部条目，仅第 13 页 XML 发生改变。结果和复算清单位于 `results/nvs_resolution_1207/final`。

## 2026-12-07 504 长跨度验证与曝光头对照

- 72 个 Zurich 固定验证查询通过两档输入冒烟和正式评测。外推直接 PSNR 224／504 为 12.365／12.114 dB，参考源位姿及源尺度后为 15.328／14.193 dB。目标拟合非负灰度仿射为 13.952／14.349 dB，单列诊断。
- 504 对齐深度与点图 AbsRel 改善，原尺度深度 AbsRel 恶化。两组 504 曝光头采用相同初始化、相同 4,799 窗训练集合与固定顺序，比较短源与变跨度。冒烟仅曝光头发生变化。北京时间 13:49 并行启动两组各 12k，GPU 0 和 1。

## 2026-12-07 504 曝光与固定／动态金字塔复评

- 两组曝光均完成 12k，变跨度在 Zurich 长窗和外推相对原 504 分别增加 0.162 和 0.201 dB，EventScape 短窗下降 0.025 dB。短跨度组亦在 EventScape 越过 0.02 dB 容差。两个终点止于验证。
- 同初始化等预算金字塔两组均完成 12k。Zurich 外推动态比固定高 0.861 dB，Thun 外推高 0.068 dB。DSEC 和 EventScape 的短窗差值分别约 +0.002、−0.027 dB。最终长窗及留出已从原检查点独立复算，未重复训练。
- 源视图与 RGB 教师损失等预算复现已启动。分别使用 GPU 0 和 1，两档 24 步均记录到正的源视图和 RGB 特征损失并进入 12k 正式训练。

## 2026-12-07 224／504 原短窗外观损失复训

- 两档从同一混合头出发各训 12k，保留原源灰度损失 0.5 和冻结 RGB 教师损失 0.1。同序训练和几何冻结核验通过，训练尺度从同一批帧重新标定。
- 固定短窗留出真实 PSNR 为 DSEC 18.242／18.455 dB、EventScape 18.169／18.102 dB。全零为 DSEC 10.998／8.766 dB、EventScape 11.910／16.182 dB。第 13 页补两行原损失对照，历史基线及 504 续训行保留。

## 2026-12-07 504 RGB 教师网格验证

- 固定 504 事件学生和同一混合高斯头初始化，RGB 教师图像输入网格从 224×168 改为 504×378，完成同序 12k。DSEC 和 EventScape 短窗变化为 −0.022 和 +0.003 dB，未通过固定门槛，未开启留出。
- 复核 DSEC 时序高斯数据的实际源事件包长为 50 ms，修正文档中误用父类 20 ms 默认值的描述。20／50／100 ms 的对照保持相同相机和查询。

## 2026-12-07 504 米制尺度监督复评

- 纯深度与联合渲染两组同序 12k 完成。两域原尺度 AbsRel 改善，对齐深度不变。Zurich 18 个外推提高 0.841／0.782 dB，DSEC 27 个短窗下降 0.270／0.214 dB，均止于验证。
- 固定预算 OTG 在 504 的事件熵组外推提高 0.018 dB，72 长窗总体约 +0.0005 dB。逐窗和权重已归档。

## 2026-12-07 TUM-VIE desk 共同查询归档

- 核查已完成的 desk 共同输入评估。27 个拟合区间共 44,435,523 条左事件，固定 120、123、126、129 四查询。CPU 独立重算通过，最大评分偏差小于 0.000065。
- IncEventGS／EPF 直接 PSNR 为 9.892／7.177 dB，校正为 10.999／10.505 dB，源 ATE 为 0.195／1.939 cm。原浮点渲染、检查点哈希与同窗图位于 results/tumvie/desk_common_pair。

## 2026-12-07 新执行范围与源像素高斯属性头

- 本轮仅在 DSEC 和 EventScape 训练及评估 GS head，TUM-VIE 退出当前执行计划，原归档保留。
- 基线和像素属性头使用同一冻结 504 几何、同一可见性头起点、同序 4,034 训练窗和相同损失，各训 12k。候选参考 DepthSplat 的深度条件逐像素属性预测和 AnySplat 的体素内加权融合。两组 24 步冒烟、梯度、冻结几何、预算和权重重载核验通过。

## 2026-12-07 VolSplat 跨体素上下文消融

- 从 VolSplat 公共 GitHub 实现核对反投影、体素聚合、三维残差解码的顺序。EPF 使用原生 PyTorch 在每个八叉树层聚合六连通已占用体素，零初始化分支保持原叶描述符，复用现有属性解码器和固定几何。
- CPU 核对相邻及隔离单元、无边界绕回、初始恒等映射和反向传播。GPU 0 的 `epf-1207-sparse-context.service` 已排队，现有尺度训练释放容量后才启动。GPU 初始逐窗 PSNR、24 步梯度和重载通过后训练 12k，复用同数据、相机、窗顺序和损失的 12k 原头对照。
- 结果目录为 `/data/userwj/epf-runs/nvs_pixel_attributes_1207`，入口为 `bash scripts/run_nvs_sparse_context.sh queued`。审计输出 `sparse_smoke_audit.json`、`sparse_validation_audit.json`，仅通过验证时生成 `sparse_holdout_audit.json`。本轮训练、验证和留出只用 DSEC 和 EventScape。

## 2026-12-07 单目事件源外观分支

- 核对 2Xplat 的射线条件外观专家与 EvGGS 的源强度预测。EPF 实现仅接收事件特征、已知源内参射线和冻结预测深度。独立分支在原像素灰度上添加残差，再走相同的可见性融合。
- 以同一个 504 检查点、同序 4,034 训练窗、相同查询和相机，各重训 12k。两臂都有权重 0.5 的原生对齐源灰度及差分监督。验证记录每窗真实／全零的源灰度误差与查询指标，核对源标注覆盖和冻结几何。
- CPU 224／504 检查中，全体初始高斯输出及源灰度完全等于原头。只更新新增分支两步后，源图与高斯颜色改变，中心、半轴、旋转、不透明度和高斯数保持一致。`epf-1207-event-appearance.service` 已排队，首组验证结束后启动 24 步联调和重载。审计通过后才正式训练。入口 `bash scripts/run_nvs_event_appearance.sh`。

## 2026-12-07 高斯头固定留出重放与逐窗渲染

- 通过固定验证的候选及其对照重放 DSEC 21 短窗和 EventScape 463 短窗，再复算 Thun 12 个长窗，其中 3 个外推。保存 FP32 原评分灰度、每窗 SHA-256、权重和相机清单哈希。CPU 核对 PSNR、目标像素及逐窗标签。无损数组位于 `/data/userwj/epf-runs/nvs_pixel_attributes_1207/<候选>_raster_replay`。
- CPU 联调通过数组重载、PSNR 复算和故意篡改分数的拒绝检查。核对 Thun 查询数及序列分划，修正外观实验使用自身审计报告的归档入口。三组补充评测均已设定时任务，未入选时跳过。

## 2026-12-07 DSEC 224／504 内参与尺度分解

- 重算原 EventScape 20k 学生和冻结 RGB 教师在同一 207 窗上的指标。学生的预测 K／标定 K 点图 AbsRel 变化分别为 −0.0515／−0.0157，ATE 七条序列均下降。原尺度深度 AbsRel 增加 0.0183，对齐深度变化为 −0.0109，按七条序列重采样的 95% 区间为 [−0.0197, +0.0015]。
- 复核 Déjà-Events §IV-A。论文学生与教师用预测内参生成点图，DEVO 模块基线用标定内参。保留 EPF 已知源内参的 NVS 协议。入口 `python3 scripts/summarize_dsec_deja.py`。

## 2026-12-07 IncEventGS 六片段 CPU 重放

- 原四片段与独立两片段的事件区间、参考相机、目标像素、权重哈希和 IncEventGS 优化时间通过共同输入复算，两份审计逐字节一致。六片段浮点渲染的直接与校正 PSNR、SSIM、LPIPS 通过 CPU 重放。场景均值的 108 个指标与归档最大差为 0.000048。
- 六片段汇总和已有 Draftpaper 绑定来源保留原哈希。另生成 `benchmark_sequence_holdout_1207.json`，DSEC 严格留出只含 Thun 四查询，EventScape 含三个 Town05 测试片段的 12 查询。复算入口 `scripts/summarize_inceventgs_combined.py --sequence-holdout`。
- Draftpaper 的 731 条记录和 8 份回执仍可读，现有回执无漂移。两项新复算已列入本批证据预览，留待作者确认。

## 2026-12-07 224／504 新高斯头等预算验证

- 为通过 504 固定验证的最优新头排队 224 对照。二者共用 504 动态金字塔检查点的高斯权重、投影和米制尺度。相同损失、数据、相机和种子，各自 12k。先验证 24 步与重载，再执行正式训练。
- 已核对 224／504 的 Zurich 72 长窗身份及相机清单完全一致，选型测试确认未通过 504 门槛的候选不会触发 224 训练。入口 `scripts/run_nvs_head_224.py`，定时任务 `epf-1207-head-224.timer`。

## 2026-12-07 Replica 数据与适配复核

- IncEventGS 发布的五个事件场景本地可读。校对事件文件长度、时间覆盖、图像数、轨迹和时间戳哈希，共 1,483,664,946 条事件。Meta 原版场景资产的数量和本地事件场景数量分列。清单保留历史整流事件哈希，复核只读取数组元数据与首尾时间戳。
- 审计室内三组独立 12k，冻结参数与取窗顺序一致。room0 的颜色、完整高斯、局部对比度最佳校正 PSNR 为 13.9583、13.8570、13.9507 dB，原始为 13.9557 dB。仅颜色组进入 room2，同窗校正 PSNR 降 0.350 dB，直接 PSNR 升 2.619 dB。五场景 E2EGS 样式 LaTeX 与数据逐字节复现。

## 2026-12-07 像素属性头首轮固定验证

- 4,000 步两份快照的冻结张量、4,034 个训练窗逐步同序均通过复核，并保存哈希。第 4,034 步对同一 144 窗的真实 PSNR 差为 DSEC +0.041、EventScape +0.001 dB。全零事件为 +0.005、−0.029 dB。
- 两组仍按 12k 训练，正式验证另含 Zurich 72 个长窗。阶段审计入口 `python scripts/audit_nvs_head_milestone.py 4000 4034`。

## 2026-12-08 像素属性高斯头 12k 结果

- 两组完成同序 12k，验证的 DSEC 短窗、EventScape 短窗、Zurich 长窗及外推 PSNR 依次变化 +0.128、−0.003、+0.098、+0.103 dB，按预设规则进入留出。
- 固定 DSEC 21 窗由 19.029 升至 19.128 dB，EventScape 463 窗由 18.111 升至 18.129 dB。Thun 12 长窗由 15.607 升至 15.729 dB，三个外推从 14.124 升至 14.207 dB。Thun 全部灰度及 PSNR 通过 CPU 复算，外推 SSIM 下降 0.0109。第 13 页增加预测源位姿的 504 同条件对照。短窗无损重放在锁上排队。
- 两个后续新头的 24 步重载及初始渲染审计均通过，正式 12k 已运行。共同归档位于 `results/nvs_pixel_attributes_1207`。

## 2026-12-08 像素属性头逐窗效应

- DSEC Thun 短窗 16／21 改善。EventScape 297／463 改善，按 116 条序列重采样的真实 PSNR 增量区间为 [0.011, 0.024] dB。该域真实／全零变化为 +0.018／−0.261 dB，事件增益扩大 0.279 dB。逐窗、分序列、指标及输入哈希见 `paired_short_holdout.json`。
- 像素头短窗无损重放原在 GPU 锁上等待。核对两个子进程均等锁、输出尚未建立后，移到 GPU 1 的第二个并行槽，原头和候选顺序重放。GPU 0 上两项训练以及 GPU 1 上的外观候选训练继续运行。重放服务 `epf-1208-pixel-raster-spare1.service`。

## 2026-12-08 像素高斯头的匹配跨度监督

- 将原 DSEC 765 个长目标锚点接入完整像素属性头，继承已通过验证的 504 权重。两臂共享原 4,034 个混合窗、首源、查询、相机与目标损失，仅改变新增锚点的第二源间隔。配对审计检查冻结张量、源查询身份、同序和权重重放。
- CPU 核对 765 个训练锚点来自六条已训练序列，候选跨度为 12／24／50，测试和验证查询均独立。GPU 0、1 已排队，现有比较结束后先运行 24 步联调，合格后正式各 12k。入口 `scripts/run_nvs_pixel_span.sh`。

## 2026-12-08 像素头无损留出重放

- 两臂各 496 查询共导出 992 份 FP32 灰度包，含评分目标、真实事件与全零事件渲染。CPU 按文件哈希、相机和权重验证，重算每窗 PSNR。短窗 PSNR、SSIM、LPIPS-VGG 与初评最大绝对差 0.000873。原始数组存服务器，摘要与复算入口已归档。
- 两域短窗首个固定查询用于同窗图。目标像素逐项一致，图中的道路文字与边缘仍模糊。绘图文件可逐字节重建。

## 2026-12-08 同窗短窗图像误差分解

- 从已校验 FP32 灰度复算每窗 PSNR，并将同一 MSE 分为全图均值偏差、块间差异和块内残差。像素头真实事件的块间项在 DSEC／EventScape 降低 3.25%／0.53%，块内项降低 0.09%／0.03%。图像细节仍是弱项。
- 稀疏体素头首轮 4,034 步在同一 144 验证窗的真实 PSNR 相对共用原头为 DSEC −0.014、EventScape +0.008 dB。正式选型仍使用 12k 的短窗与长窗。

## 2026-12-08 504 固定验证窗的颜色与半轴诊断

- GPU 1 完成两份 12k 权重的 144 窗冻结复算，真实与全零事件按原协议评测。真实渲染与原验证误差通过 0.002 容差。新增控制单独替换源图灰度、目标灰度或将半轴减半。
- 像素头的源着色控制在 DSEC／EventScape 增加 +2.004／+7.535 dB，单独缩半轴为 −3.376／−0.866 dB。原头的源着色收益相近。实际成绩取事件推理，诊断使用参考灰度和相机。逐窗和渲染归档于 `results/nvs_pixel_attributes_1207/attribute_validation`。

## 2026-12-08 外观和稀疏体素的首轮审计

- 同一窗和源灰度有效像素下，独立外观头的源 PSNR 原头／新头为 DSEC 19.079／19.070、EventScape 18.152／18.105 dB。真实查询差 +0.088／−0.001 dB。此处为第 4,034 步阶段验证。
- 稀疏体素首轮差 −0.014／+0.008 dB。两项均核对 4,000 步快照冻结几何、同序训练和固定 144 窗，按登记的 12k 规则继续。

## 2026-12-08 504 权重直接切换 224 的短窗验证

- 原头和像素头均使用各自 504 终点权重与相同固定相机清单，不做优化，验证 144 个短窗。DSEC 真实 PSNR 由 17.638／17.766 变为 12.891／12.596 dB，EventScape 由 18.623／18.621 变为 17.087／17.187 dB。DSEC 对齐深度接近，切换输入的渲染退化明显。
- 保留 224 配对重训队列和独立验证门槛。冻结迁移复算为 `python scripts/run_nvs_head_224.py --frozen-transfer 1`，逐窗、真实与全零指标及哈希置于 `results/nvs_pixel_attributes_1207/frozen_transfer_224`。

## 2026-12-08 冻结分辨率和源位姿分解

- 504 像素头权重在 224／504 各重跑 144 固定窗，采用参考源位姿并保留同一档的预测深度、源内参和查询。短窗逐窗支持与深度通过核对。
- DSEC 的 504−224 真实 PSNR 差为预测／参考源位姿 5.170／5.231 dB，EventScape 为 1.434／1.399 dB。归档同时保存真实与全零指标、权重和逐窗哈希。

## 2026-12-08 224／504 四级 DVLT 特征互换

- 固定同一像素头、预测深度、置信度、标定内参和源位姿，双向替换投影后的四级特征并重采样至接收网格。相同 144 短窗同时复算真实和全零。逐窗高斯数保持，中心最大数值差 0.000023 m。
- 224 接收 504 特征，DSEC／EventScape 真实 PSNR +4.184／+0.984 dB。504 接收 224 特征，变化 −3.915／−1.261 dB。逐窗与运行入口已归档。

## 2026-12-08 像素头与 IncEventGS 的三片段共同查询

- 通过验证的像素头与同预算 504 原头在已登记的 Thun 4 查询和 EventScape 8 查询重放。核对共同事件、IncEventGS 权重、相机数值、目标像素和全零查询重用，同一 EPF 源几何一致。
- DSEC 原头／像素头直接 PSNR 5.575／5.523 dB，校正 11.391／11.393 dB。EventScape 直接 12.021／12.098 dB，校正 16.080／16.068 dB。像素头 Thun 真实灰度斜率 −0.439，全零直接 10.464 dB。该复算只用于报告固定终点。浮点图、权重哈希、逐场景计时及同窗图已保留。

## 2026-12-08 长前缀内的高斯源视图计数

- 在 Zurich 01a 和 01b 留档验证片段复用同一 13 包事件及 13 路几何推理。高斯头使用同源固定间距的 13、7 或 4 个视图。共同事件、查询和拟合期源轨迹一致，真实／全零结果分别验证。
- 八个未来查询真实直接均值为 11.532、11.909、12.171 dB，四视图较原多视图增加 0.640 dB。全零变化不足 0.006 dB。逐窗和计时归档，复算入口使用 `PYTHONPATH="$PWD:$PYTHONPATH" python scripts/audit_pixel_inceventgs_view_validation.py`。
- 稀疏体素头第二轮 8,068 步相对共用原头为 DSEC −0.067、EventScape +0.004 dB。冻结审计和 8,000 步权重哈希已保留。

## 2026-12-08 高斯头 224／504 配对终评与长窗消融

- 224／504 的原头和像素属性头各训 12k。DSEC 21 短窗真实 PSNR 原头／像素头在 224 为 18.845／18.936，在 504 为 19.029／19.128 dB。EventScape 463 窗对应为 18.225／18.230 和 18.111／18.129 dB。Thun 12 长窗像素头为 15.275／15.729 dB，3 个外推查询为 14.341／14.207 dB。224 逐窗灰度、哈希、全零事件与加权前的原始指标均已核验。第 13 页新增两行 224 训练结果，保留 504、参考位姿和序列级留出组。
- 504 稀疏体素头验证通过，短窗增量 DSEC +0.057、EventScape +0.011 dB。504 独立外观头未通过固定验证。Zurich 01c 的 27／13／4 源视图控制阐明减源的直接 PSNR 改善在该片段只有 0.114 dB，校正均约 11.20 dB。
- 宽源训练在 Zurich 外推提高 0.692 dB，EventScape 短窗下降 0.154 dB，原门槛下未进入留出。宽源与配对短源的归档保留两域验证、逐窗和权重哈希。启动新的 12k 配对，两臂用长窗替换 DSEC 短窗保持总窗数和 EventScape 顺序。首轮重载后的审计读取了旧记录没有提供的源帧字段，改用相同清单、序列和帧验证训练身份，复用已有冒烟结果后审计通过。运行服务 epf-1208-pixel-span-replacement-verified。新实验只使用 DSEC 和 EventScape。

- 追加 224 与 504 两档等预算像素属性头对 IncEventGS 的同事件未来帧终评，逐窗验证拟合事件、查询相机和目标像素。Thun 224／504 直接为 9.494／5.523 dB，校正为 11.185／11.393 dB，真实轨迹 ATE 为 0.066／0.068 m，灰度斜率为 +0.413／−0.439。EventScape 直接为 12.480／12.098 dB，校正为 15.900／16.068 dB。第 13 页使用这两档头的结果。Zurich 独立分解显示 01c 负斜率主要来自帧内块间的空间反相关。

- 未来帧评测复核发现中心 Sim(3) 在近直线前缀弱约束查询朝向。Thun 504 的源中心 ATE 为 0.068 m，源相机朝向差为 146.48°。先在 Zurich 12 查询冻结高斯验证，再用两方法共同的源朝向配准复算严格留出和全零对照。Thun 224／504 真实直接为 17.442／16.741 dB，IncEventGS 为 4.331 dB。EventScape 对应为 15.768／16.293／8.926 dB。Thun 504 灰度斜率转为 +0.928。归档包含旧配准、逐窗灰度哈希与原查询定义。第 13 页更新共同的朝向配准分数与说明。

## 2026-12-08 两套直接射线高斯头并行训练

- 学术报告第 13 页恢复 EA3D 表 2 的 E-NeRF、Event-3DGS 和 EA3D 三行。三行取自表 18，EventScape 留空。检查了原 15 行本地数据、3 行引用值、表格边界和重新生成的内容。
- 按用户指定移除 MVSplat 路线，停止对应进程。选择 OTG 风格热图定位与 AdaptSplat 风格跨视图高频注意力两种完整解码器。每个双源窗直接输出 153,600 个高斯，冻结 20k 事件几何，随机初始化解码器与特征投影。两组 24 步后重载的真实与全零事件 PSNR 最大偏差为 0，梯度和尺度已核验。热图头首次核对读取了未记录的源帧字段，改按序列、帧和高斯数复核，正式训练另记录源与目标帧。
- GPU 0 热图、GPU 1 高频注意力，原八叉树像素头在 GPU 0 排队。每组同一 4,034 个混合窗、12k 更新、每 4k 保存，使用 DSEC 和 EventScape，固定验证 144 短窗与 72 长窗。运行入口为 scripts/run_ray_heads.sh，参数依次为 heatmap、frequency、control。服务器归档 /data/userwj/epf-runs/ray_heads_1208，启动记录见 results/ray_heads_1208/start。

## 2026-12-08 射线高斯头和长窗覆盖

- 随机初始化的八叉树像素属性头、热图头、高频注意力头各完成 12k。逐步训练顺序、投影层初始化、几何张量、标定尺度和相机清单复核通过。相对同起点原头，两种新头的 DSEC / EventScape 短窗 PSNR 分别变化 +0.871 / +0.280 和 +0.851 / +0.430 dB，Zurich 外推下降 0.318 和 0.587 dB。均未进入留出。等量长窗替换也因 DSEC 短窗下降 0.279 dB 未通过。 [逐窗数据](../results/ray_heads_1208/final/) · [长窗替换](../results/nvs_pixel_attributes_1207/span_replacement_final/validation_audit.json)
- 72 窗渲染重放核对真实与全零 PSNR。外推时 α < 0.5 的像素占比从 8.99% 增至 19.59% / 25.83%。保留原热图前层，增加独立背景几何与纹理解码，局部远表面和远平面分别在 GPU 0 / 1 启动。各 192,000 个高斯，24 步后两个背景分支都有梯度，4 窗重载的真实与全零 PSNR 最大误差均为 0，正式预算各 12k。 [覆盖误差](../results/ray_heads_1208/coverage/summary.json) · [复算与选型](../scripts/audit_ray_heads.py) · [条件留出](../scripts/finish_ray_layers.sh)

## 2026-12-08 双层高斯严格留出及感知监督复核

四组附加消融同序各完成 12k。depth、joint 未通过验证，supervised、gray 进入留出。supervised 的 DSEC / EventScape 短窗为 19.410 / 18.688 dB，LPIPS-VGG 为 .5287 / .4812。gray 为 20.020 / 18.498 dB，外推 3 帧为 15.917 dB，高于 supervised 的 14.793。验证首选和留出分开记录，保留全零、权重与逐窗哈希。[交接与复算](nextplan/1208.md) · [SHARP 方法专题](readnotes/47_SHARP_EPF3DGSS_1208.md)

## 2026-12-09 射线头配对接手与 504 留出复算

- 504 验证汇总逐字节重现。gray 与 supervised 各 496 查询的 FP32 图通过哈希、评分尺寸及逐窗 PSNR、SSIM、VGG／Alex LPIPS 的 CPU 重放。包含真实与全零事件。supervised 的真实两域等权和逐窗等权为 19.049／18.720 dB，全零为 11.369／13.808 dB。 [加权前分域数据及两种均值](../results/ray_heads_1208/refine/short_aggregates.json)
- 224 四组通过冒烟与重载并继续正式训练。初始可训练张量、配对训练日志前缀、相机清单及短窗身份核对通过。224 与 504 分别使用训练标定尺度 5.839408 和 7.997209。 `python scripts/audit_ray_resolution.py --preflight` 复核执行中的训练，`--arm` 复核已经完成的组。
- Zurich 共同查询的三段前缀通过事件 SHA-256、逐区间事件数、查询时间、IncEventGS 权重与优化计时预检。入口为 `python scripts/audit_ray_inceventgs_pair.py validation --preflight`。
- 表 56、57、纯 DVLT 特征替换、DSEC 207 窗几何汇总和 Replica 五场景事件清单与 E2EGS 表一数据逐字节复算。保留原尺度和对齐深度及预测／标定内参点图。
- Draftpaper 的 504 短窗留出批次已建立 48 条值与来源定位的预览，包标识为 `binding-packet-6c49f3d3770943cca8c7afbf24b47fab`。对应作者确认尚待处理。

## 2026-12-09 原生 224 终评和共同查询恢复

- 224 四组完成 12k 和固定验证，Plane、gray、supervised 分别过门槛，gray 在 224 的验证主项增益等权排序领先。12 月 9 日 01:59（北京时间）留出服务完成，原训练权重和原始浮点渲染保留在 `/data/userwj/epf-runs/ray_heads_224_1209`。 [逐窗验证与留出](../results/ray_heads_224_1209/)
- 两项共同查询在 Zurich 01c 遇到 IncEventGS 朝向配准非正尺度（−3.110），两个依赖服务随之退出。已逐片核验并复用 Zurich 01a 与 01b，续跑 01c 的 EPF 朝向配准及之后的固定留出。01c 的 IncEventGS 中心配准单列，三方法朝向均值只用共同有解的 8 个 Zurich 查询。
- Thun 4 查询直接 PSNR 为 IncEventGS／gray／supervised 4.331／18.545／18.448 dB，Town05 8 查询为 8.926／16.518／15.961 dB。已核对共同前缀与查询、场景权重、原始灰度、直接评分、计时和全零查询重用。第 13 页补入 224 同预算短窗和新 504 共同查询，三行论文原值与其他幻灯片均通过文件核验。 [共同查询归档](../results/ray_heads_1208/inceventgs/)
- 224 短窗留出另建 96 条 Draftpaper 证据预览 `binding-packet-5b9c177ed6c04ee4ae4cf80aa9516197`，作者确认待处理。
- GPU 0 运行 `epf-ray-single-budget-504`。单层 300×320 网格与双层 Plane 同为双源 192,000 高斯。CPU 已验证共享参数初值、同预算、单表面深度和梯度。验证走原短窗与 Zurich 门槛，冒烟只检查实现。

## 2026-12-09 固定窗干预与 504 新一轮 12k

- 已归档两组预测／参考位姿下的 144 个短窗干预及 Zurich 72 查询的共同覆盖分解。EventScape 源灰度替换提升 8.677／8.828 dB。Zurich 外推中仅 gray 覆盖的 6.07% 像素贡献 .00335 的 supervised 相对 gray 的 MSE 增量。 [固定窗证据](../results/ray_heads_1208/attribute_validation/)
- 以后续训练均用 504 为准。新增细节头的 224 排队任务在生成检查点前停止；四组已完成的 224 对照继续作为历史分辨率数据。GPU 1 的 `epf-ray-detail-504` 和 GPU 0 的 `epf-ray-single-budget-504` 已通过 24 步联调与权重重载，进入 12k。 [细节头](../scripts/finish_ray_detail.sh) · [等数单层](../scripts/finish_ray_budget.sh)
- 共同查询的 12 份报告已全部完成 CPU 指标重放。严格留出已另存 Draftpaper 60 条证据预览 `binding-packet-0ea94f8cc2144c918201c7966fab9f01`。 [重放输出](../results/ray_heads_1208/inceventgs/cpu_replay/)

## 2026-12-09 504 等高斯数单层终点

- 单层按原次序完成 12k，真实与全零均为双源 192,000 个高斯。相对 Plane，Zurich 外推由 13.802 降至 12.587 dB，α < 0.5 的像素由 1.40% 增至 24.10%。预设门槛未通过，留出目录未建立。 [终点、逐窗和校验](../results/ray_heads_1208/equal_budget/)
- Town05 冻结几何的 504 复算完成，948 窗身份与有效像素数均与 224 匹配。预测 K 点图 AbsRel 为 .4159→.3248，ATE 为 .0911→.1118 m。原尺度深度和对齐深度分列。 [逐窗与汇总](../results/monocular_geometry/eventscape_504_1209/)
- 504 原生事件灰度细节分支完成 12k。相对 supervised，两个短窗域及 Zurich 整体 PSNR 分别下降 .103、.100 和 .105 dB。外推提高 .127 dB，仍未过预设门槛。 [终点与复算](../results/ray_heads_1208/detail/)

## 2026-12-09 504 相机监督与粗体素回注

- GPU 0 运行四臂相机监督与投影视差对照，GPU 1 运行跨视图回注与逐视图等容量对照。各臂从同一 504 supervised 权重续训 12k。六臂已通过重载核对。训练运行于 `/data/userwj/epf-runs/ray_research_504_1209`，终点服务按同窗验证选择后复算。 [清单、复现与归档](../results/ray_research_504_1209/README.md)
- 固定验证逐窗复算了同像素及 ±2 像素范围内的目标强边缘响应。504 supervised 的局部同向梯度为 DSEC／EventScape 真值强度的 28.0%／37.5%。只换参考源位姿为 29.5%／39.0%。EventScape 只替换可用源灰度后的局部值为 49.5%。 [逐窗与栅格哈希](../results/ray_heads_1208/attribute_validation/edge_support.json)
- 在源时刻之间累加的真实左事件与同坐标灰度变化同号率为 83.6%／85.1%。新增同起点、等 12k 预算的事件亮度监督和对照，在 GPU 1 终评与层交换后接续。两个源时刻共享事件建出的高斯地图。两域均报告真实与全零事件的归一化亮度变化误差。 [传感器复算](../results/ray_heads_1208/attribute_validation/event_contrast.json) · [训练入口](../scripts/run_ray_event_contrast.sh)
- 两项灰度诊断已生成 Draftpaper 26 条证据预览 `binding-packet-4bc93a1fbe264893aec5a36b425cb059`，待对应批次确认。

## 2026-12-09 粗体素回注终点与逐视图候选

- 跨视图和等容量逐视图两组均完成 12k。真实外推为 13.729／14.323 dB，逐视图组比原 504 supervised 提高 .443 dB。原跨视图候选止于验证。逐视图组按同一主线验证门槛单独进入严格留出，后续实验沿用 GPU 1 队列。参考相机＋远视差组完成 12k，实际训练覆盖与近视差组相同的 765 个锚点，外推 13.518 dB。 [复算、训练日志及预览](../results/ray_research_504_1209/README.md)

## 2026-12-10 504 逐视图严格留出与事件亮度联调

- 逐视图回注权重完成 21／463 短窗与 12 个固定 Thun 查询。DSEC／EventScape 真实 PSNR 为 20.397／18.866 dB，两域等权 19.631，484 窗等权 18.932。Thun 外推三帧为 15.911 dB。两域真实与全零均完成 CPU PSNR、SSIM、LPIPS-VGG／Alex 复算，逐窗指标、服务器浮点图路径及权重哈希入档。 [严格留出](../results/ray_research_504_1209/spatial_control/) · [配对区间](../results/ray_research_504_1209/spatial_control_paired.json)
- 事件亮度联调修复了 DSEC 事件局部时间戳转全局时的 uint32 溢出及训练函数中的哈希名遮蔽。两次失败均只留下配置，已迁出原冒烟目录备查。保留同一输入、监督和 12k 预算，24 步和重载通过后启动完整对照。 [训练入口](../scripts/run_ray_event_contrast.sh)

## 2026-12-10 两组 504 高斯头 20k 训练与终点复算
- 从相同 spatial_control 权重启动同预算对照及近层颜色＋目标梯度监督。两组 24 步重载均通过，正式第零步 144 条逐窗记录逐项一致。GPU 0、1 各自的续训与终点验证使用同一设备锁依次运行。原始目录为 `/data/userwj/epf-runs/ray_front_color_1210`。
- 终点两份栅格回放结束后运行 `python scripts/audit_ray_validation_tone.py /data/userwj/epf-runs validation_tone.json --front-color`，由同窗图像核验 PSNR，统计边缘及灰度，执行预先登记的门槛。 [两组权重和训练配置入口](../scripts/run_ray_front_color.sh)
- 两组均达 20k，全部训练样本逐步一致。联合监督的 DSEC／EventScape／Zurich 外推 PSNR 分别为 19.169／19.964／13.725 dB，三项验证条件均未通过。真实和全零查询均按栅格哈希及 PSNR 复核。 [终点](../results/ray_front_color_1210/validation_tone.json)

## 12 月 10 日 · 空间回注与近远查询终点

- 两组各 20k，固定验证与栅格归档均结束。训练清单的 3,797 步 DSEC 配对已逐步核验。远视差相对近视差在 Zurich 外推提高 .216 dB，DSEC 短窗相对起点下降 .164 dB，按预设规则止于验证。 [归档](../results/ray_spatial_queries_1210/) · [复算](../scripts/finish_spatial_queries.sh)
