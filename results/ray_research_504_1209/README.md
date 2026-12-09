# 504 相机监督与粗体素回注对照

2026-12-09 在原服务器 GPU 0、1 启动。全部从同一份 504 supervised 12k 权重续训，各组再训练 12,000 步，学习率 1e−4，种子 11。按固定 DSEC / EventScape 训练序列和同一条更新顺序。推理使用左事件时序、已知源内参及预测源位姿，目标相机只用于指定查询。24 步与重载用于联调。

| GPU | 对照 | 操作 |
|---|---|---|
| 0 | predicted / reference × near / far | 参考组用有效训练深度约束预测深度的尺度，将同一尺度用于参考源相机和目标相机的平移。查询组固定源事件和选窗，在较小和较大投影视差查询间切换。 |
| 1 | spatial_control / feedback | 两组均池化粗体素、插值最近四个体素，以零初始化残差回注 DVLT 最终空间 token，再解码几何。控制组仅在单视图池化，实验组用其他视图中的深度重投影检验可见性并跨视图池化。两组的参数量、深度及射线监督、192,000 个高斯相同。 |

GPU 0 共采用 6 条训练序列的 765 个查询锚点。每对目标都位于相同的两源时刻之间。按稀疏参考深度反投影和查询视锥支持检查，两个查询组的角视差中位数分别为 1.432° 和 2.954°。这是驾驶序列上的相对高低视差对照。查询到最近源包末端的时间距离至少为 199,862 μs，每个源事件包为 50,000 μs。EventScape 训练窗口保持原取样。

配对清单还显示，近／远组查询在两源帧间隔中所处位置的中位数为 16.7%／50.0%，距最近源时刻的帧数中位数为 4／10。两组同时获得两源视锥支持的目标数为 757／741。因而该实验估计保持同源事件和内插条件时改变目标选择策略的效应，目标位置和视差会同时变化。 [逐序列复算](query_pair_audit.json) · [审计入口](../../scripts/audit_ray_query_pairs.py)

首份 GPU 0 清单中 534 / 765 对同时改变了视差与内插／外推条件。已保留首轮联调和早期训练目录，重生成同属内插的配对后统一重启四组。GPU 1 的训练独立继续，首轮重载的随机拟合偏差已通过固定光线拟合与确定性体素聚合排除。

相机分支借鉴 InfiniSplat v2 的冻结几何、尺度一致相机与宽基线目标监督，直接沿用 EPF 的事件头和光度损失。粗体素分支借鉴 VG²GT 的粗尺度几何特征回注。两组使用轻量投影与体素池化，在共同深度和射线监督下隔离跨视图证据的作用。 [InfiniSplat v2 论文](https://arxiv.org/html/2610.20341v1#S3) · [VG²GT 公开实现](https://github.com/Zhaoyibinn/VGVGGT/blob/8b0784200becc305a5159f6db0fd7e5ee800e0a6/vggt/models/amb3r/model.py#L110-L134)

固定验证为 DSEC 27、EventScape 117、Zurich 72 个查询，Zurich 含 18 个外推。分列真实与全零事件、PSNR、SSIM、LPIPS-VGG／Alex、覆盖、原尺度与对齐深度、点图与相对位姿。通过原 PSNR 门槛的分支按验证排序选择权重，自动运行固定严格留出并复算。两项研究的对比均以原 504 supervised 为公共参照，粗体素结果另报相对等容量逐视图控制的变化。

严格留出的浮点栅格经 CPU 重放后，分别汇报 DSEC 21 窗、EventScape 463 窗、两域等权和 484 窗等权。真实与全零都覆盖 PSNR、SSIM、LPIPS-VGG 和 LPIPS-Alex。Thun 三个长窗外推查询独立汇报。 [重放入口](../../scripts/audit_nvs_holdout_rasters.py)

终点评估逐项核对固定 Zurich 相机文件和查询身份，以及短窗两种输入的 192,000 个高斯。补充报告同窗的真实输入 PSNR 增量、全零输入 PSNR 增量及两者之差。区间以序列为单位配对重采样 10,000 次，反映固定权重的序列间变化。原晋级门槛仍按验证 PSNR 判定。

四组相机实验完成后，另对已固定的查询做两因素配对分析。分别计算参考相机和远视差查询策略的平均效应，再计算参考相机对近／远训练组是否产生不同影响。真实和全零事件各有按序列配对重采样的区间。区间限于当前固定权重和序列，训练种子之间的差异另需重复实验。

训练审计按日志定位每次 DSEC 配对更新，从锁定清单重建两个源帧及目标帧，核验两个目标都在源时刻之间，并核对实际使用的相机尺度条件。组内配置除指定实验因素和输出目录外逐项一致。已完成的 `predicted_near` 在 12,000 次更新中采用 2,281 次配对更新，覆盖清单全部 765 个锚点。粗体素路线另外报告回注覆盖率，等容量对照保持相同训练配置。

首批完成的两组均与原 supervised 在相同 Zurich 18 个外推查询复算。`predicted_near` 的真实／全零分别变化 −.995／+.627 dB，`feedback` 分别变化 −.150／+.578 dB。真实输入相对全零输入的优势分别收窄 1.622 和 .728 dB。此处两组仍需各自的完整对照，尤其是 `feedback` 与等容量逐视图回注的比较。

将固定 Zurich 查询按目标偏移 10／25／40／60 拆分后，近视差训练组相对原 supervised 的真实 PSNR 差分别为 +.203／−.581／−.963／−.995 dB，每档 18 个相同查询。距源较远的三个查询档均退化。终评按这些档保留真实、全零及配对结果，等其余相机条件满预算后再归因。

参考相机＋远视差组也已完成 12k，在 DSEC／EventScape 短窗得到 18.538／19.326 dB，在 Zurich 全窗／外推得到 15.048／13.518 dB。相对原 supervised 分别变化 −.008／+.155／−.478／−.361 dB，按预设停在验证。训练与近视差组配对 2,281 次更新、覆盖同一批 765 个锚点。当前两个已完成组同时改变了相机条件和查询策略；剩余两组用于拆解两种效应。

两组体素实验均完成 12k。跨视图组相对等容量逐视图组的真实 PSNR 差在 DSEC／EventScape 短窗、Zurich 全窗／外推分别为 −.042／−.023／−.228／−.594 dB。原实验的跨视图候选止于验证。逐视图组相对原 supervised 的同四项变化为 +.438／+.390／+.138／+.443 dB，按原固定验证门槛独立选定，开启同协议严格留出。记录此选择时尚未使用留出结果，复评只使用现有逐视图 12k 权重。 [固定验证归档](feedback/validation.json) · [逐视图严格留出入口](../../scripts/run_ray_spatial_holdout.sh)

GPU 1 层交换已完成，逐视图严格留出随后获取 GPU。事件亮度对照在逐视图组的 Thun 渲染写完后接续，逐视图组的 CPU 感知复算可以并行。 [层交换逐窗及栅格校验](../ray_heads_1208/layer_swap/)

- 服务器目录 `/data/userwj/epf-runs/ray_research_504_1209`。训练使用的 `query_pairs.json` 已按原始字节压缩归档，可用 `gzip -dc query_pairs.json.gz` 恢复。两项实验的原终点权重、初始化几何和输入清单哈希保存于输入清单，仓库内的训练／验证相机与服务器逐字节核对。 [训练配对清单](query_pairs.json.gz) · [相机实验输入](queries.inputs.sha256) · [回注实验输入](feedback.inputs.sha256) · [短窗相机](../source_view_supervision/camera_manifests/) · [Zurich 相机](../dsec_wide_nvs/cameras.json)
- 训练服务为 `epf-ray504-query-study` 与 `epf-ray504-voxel-feedback`。终点任务为 `epf-ray504-query-finish` 与 `epf-ray504-feedback-finish`。
- [查询清单生成](../../scripts/prepare_ray_query_pairs.py) · [训练入口](../../scripts/run_ray_research_504.sh) · [验证审计](../../scripts/audit_ray_research_504.py) · [归档与条件留出](../../scripts/finish_ray_research_504.sh)

### 用左事件约束两源渲染的亮度变化

在 GPU 1 的粗体素终评与层交换归档后，比较同起点 504 supervised 的等步续训对照与事件亮度组，两组各 12,000 步。沿用预测源位姿、已知源内参、共享地图和 192,000 个高斯。两个源时刻各渲染一次，计算灰度 linlog 差，并与同传感器栅格上两源时刻之间的左事件净计数比较。DSEC 使用整流事件像素，EventScape 使用原生事件像素。只在净计数非零像素监督，将灰度差和有符号计数分别除以各自的均方根，再计算平滑 L1。两组照常使用原灰度和感知损失。事件亮度组额外加入权重 .05 的训练损失，对照组只记录同一诊断量。归一化方式和两时刻渲染借鉴 E-NeRF，训练沿用 EPF 的前馈高斯地图，推理接口保持单左相机事件和已知源内参。 [E-NeRF 公开代码](https://github.com/knelk/enerf/blob/3fb17cde79bb1c1967b3560d1a52bca6ab9168f5/nerf/utils.py#L493-L528) · [固定验证传感器审计](../ray_heads_1208/attribute_validation/event_contrast.json)

24 步和重载用于联调。终点评估核对两组逐步事件计数、相同训练顺序及固定验证相机。相对同预算对照与原 supervised 都满足既有门槛时，事件亮度组进入严格留出。 [训练、终评和归档入口](../../scripts/run_ray_event_contrast.sh)

两组在固定验证分别输入真实和全零事件，分别渲染两源画面。四种条件都使用同一个真实事件计数栅格作为评分参照，逐窗校验计数栅格哈希。分域报告归一化亮度变化误差，可判断目标视图指标的变化是否伴随源时刻事件一致性改善。该分数记录为诊断，晋级仍由预设的 NVS 验证门槛决定。

两组在原服务器保留终点的 144 个短窗、72 个 Zurich 查询的 FP32 渲染与真值。终点评估逐图核对文件哈希、目标像素及真实／全零 PSNR。仓库保存预览、逐窗哈希和栅格相对路径，验证汇总记录可复算的服务器目录。

学术汇报的新视角合成表可从完整归档重建。504 续训组需通过验证并完成严格留出，归档哈希、验证终点权重、共同参考权重与相机清单均一致后才进入表格。更新入口为 `bash scripts/rebuild_ray_slide13.sh <输出 PPTX>`，同时保留论文表中的三行 DSEC 原值及输入条件。 [PPT 重建入口](../../scripts/rebuild_ray_slide13.sh)

### 逐视图回注严格留出

追加 12k 的逐视图候选完成同协议留出。DSEC／EventScape 真实 PSNR 为 20.397／18.866 dB，真实 LPIPS-VGG 为 .5096／.4677。两域等权与全部窗口等权分别为 19.631／18.932 dB。Thun 三个独立长窗外推为 15.911 dB。CPU 重放已覆盖真实／全零事件及两种 LPIPS。 [留出汇总和轨迹清单哈希](spatial_control/holdout.json) · [逐窗、配置、预览](spatial_control/spatial_control_holdout/) · [配对效应与 EventScape 序列区间](spatial_control_paired.json)

逐窗配对可从仓库根目录复算。

```bash
source scripts/server_env.sh
archive=results/ray_research_504_1209/spatial_control
reference=/data/userwj/epf-runs/ray_heads_1208/supervised_holdout
(cd "$archive"; sha256sum -c archive.sha256)
python scripts/audit_ray_short_holdout_pair.py "$archive/holdout.json" "$reference" \
    "$archive/spatial_control_holdout" supervised spatial_control
```
