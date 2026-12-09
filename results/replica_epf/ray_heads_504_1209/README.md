# Replica 五场景零样本复评 · 2026-12-09

504 supervised 和 gray 使用已有 12k 权重，沿用原 224 visibility 12k 的 Replica 协议。两组均在 DSEC 和 EventScape 完成高斯头训练。推理使用两包单目事件和已知源内参，预测源相对位姿。渲染使用参考查询相机，按 Replica 原生 768×480 灰度评分。每场景 49 查询，共 245 张。位姿评测沿用 49 个源时刻、18 帧重叠片段和每场景一次 Sim(3) 对齐。

直接灰度按原输出评分。log-affine 使用各场景的参考目标图拟合一次灰度校正，同时沿用历史评测的两套 SSIM 窗。表中 NVS 顺序为 PSNR（dB）/ SSIM / LPIPS-Alex / LPIPS-VGG。ATE 为厘米。跨方法核对了事件、配置、轨迹与时间戳文件的哈希、每张查询的源帧配对，以及 15 组预览的参考像素。

同轨迹 ATE 复算把本地 IncEventGS 的全局 BA 输出与 504 supervised 的前馈拼接轨迹对到同一批参考相机。五场景各有 49 个相同的跟踪帧，两套参考相机矩阵逐元素最大差为 2.27×10⁻⁷。各方法每场景独立拟合一次 Sim(3)，再算位置 RMSE。

| Replica 场景 | IncEventGS 论文表 2（cm） | IncEventGS 本地逐场景优化（cm） | EPF 504 supervised（cm） |
|---|---:|---:|---:|
| room0 | .046 | .397 | 3.876 |
| room2 | .067 | .167 | 1.707 |
| office0 | .045 | .313 | 6.537 |
| office2 | .046 | .210 | 3.272 |
| office3 | .054 | .246 | 2.549 |
| 五场景等权 | .052 | .267 | 3.588 |

本地同轨迹的五场景均有差距，均值约 13.5 倍。两种本地方法的相机评分统一，事件输入和优化预算各自沿用原协议。IncEventGS 使用场景级增量全局优化，EPF 使用 18 帧前馈片段拼接。论文表值保留原出处。 [CVPR 2025 表 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Huang_IncEventGS_Pose-Free_Gaussian_Splatting_from_a_Single_Event_Camera_CVPR_2025_paper.pdf#page=7) · [共同相机、逐帧误差和哈希](common_ate.json) · [复算脚本](../../../scripts/audit_replica_common_ate.py)

在相同 49 时刻，用相机局部坐标分解相邻平移的方向和长度，再逐项替换为参考值，保留预测旋转。每次重组整条轨迹后应用一次 Sim(3)。表内为五场景等权 ATE，单位 cm。两套 504 头的轨迹与干预结果一致。

| 模型 | 原预测 | 只修正反向 | 参考方向 | 参考步长 | 参考方向和步长 |
|---|---:|---:|---:|---:|---:|
| 224 visibility | 8.499 | 8.027 | 4.775 | 6.970 | .905 |
| 504 supervised／gray | 3.588 | 3.559 | 2.252 | 2.525 | .153 |

240 个有效步长中，预测方向和参考方向成钝角的步数由 20 降到 1。504 剩余误差对相邻平移方向和长度均敏感，两项干预会相互影响。参考替换用于定位误差，数值不作为方法成绩。 [504 逐步轨迹干预](translation_controls.json) · [224 逐步轨迹干预](../../replica_pose_stitching/translation_controls.json) · [复算入口](../../../scripts/diagnose_replica_translation.py)

| 模型 | 直接灰度 | log-affine 校正 | Sim(3) ATE ↓ |
|---|---|---|---:|
| 224 visibility 12k | 10.351 / 0.5211 / 0.7795 / 0.6509 | 15.037 / 0.6354 / 0.7357 / 0.6301 | 8.499 |
| 504 supervised 12k | 10.310 / 0.5370 / 0.5887 / 0.5564 | 14.882 / 0.6433 / 0.6395 / 0.5681 | 3.588 |
| 504 gray 12k | 10.548 / 0.5398 / 0.6571 / 0.5899 | 14.994 / 0.6420 / 0.6579 / 0.5834 | 3.588 |

指标先按场景内查询等权，再按场景等权。五场景查询数相同，NVS 的两级等权与全部查询等权一致。

supervised 在五个场景的直接 LPIPS-Alex 与 VGG 均低于两个对照。两组 504 的源位姿逐帧一致。gray 的直接 PSNR 最高，校正后两组 504 的平均 PSNR 均略低于 224。预览中家具轮廓较清楚，百叶窗和地毯纹理仍缺失。与 224 的比较同时改变输入分辨率和高斯头，反映模型整体迁移表现。

| 场景 | 模型 | 直接灰度 | log-affine 校正 | Sim(3) ATE ↓ |
|---|---|---|---|---:|
| room0 | [224 visibility 12k](../room0/results.json) | 7.544 / 0.4435 / 0.8169 / 0.6819 | 13.956 / 0.5777 / 0.7696 / 0.6580 | 11.550 |
| room0 | [504 supervised 12k](supervised/room0/results.json) | 7.720 / 0.4317 / 0.6665 / 0.5974 | 13.855 / 0.5770 / 0.7567 / 0.6286 | 3.876 |
| room0 | [504 gray 12k](gray/room0/results.json) | 7.602 / 0.4416 / 0.7265 / 0.6289 | 13.857 / 0.5773 / 0.7636 / 0.6362 | 3.876 |
| room2 | [224 visibility 12k](../room2/results.json) | 10.107 / 0.5171 / 0.7227 / 0.6188 | 15.952 / 0.6550 / 0.6632 / 0.5955 | 6.495 |
| room2 | [504 supervised 12k](supervised/room2/results.json) | 10.851 / 0.5351 / 0.5861 / 0.5462 | 15.710 / 0.6586 / 0.5605 / 0.5357 | 1.707 |
| room2 | [504 gray 12k](gray/room2/results.json) | 10.356 / 0.5337 / 0.6701 / 0.5897 | 15.744 / 0.6568 / 0.6123 / 0.5663 | 1.707 |
| office0 | [224 visibility 12k](../office0/results.json) | 17.105 / 0.6577 / 0.6653 / 0.5743 | 19.055 / 0.6981 / 0.7278 / 0.5540 | 11.190 |
| office0 | [504 supervised 12k](supervised/office0/results.json) | 14.067 / 0.6749 / 0.4788 / 0.4832 | 19.013 / 0.7047 / 0.6850 / 0.5131 | 6.537 |
| office0 | [504 gray 12k](gray/office0/results.json) | 16.259 / 0.6971 / 0.5481 / 0.5074 | 19.117 / 0.7084 / 0.6680 / 0.5198 | 6.537 |
| office2 | [224 visibility 12k](../office2/results.json) | 7.807 / 0.4583 / 0.8869 / 0.7293 | 12.808 / 0.6149 / 0.7657 / 0.6991 | 5.752 |
| office2 | [504 supervised 12k](supervised/office2/results.json) | 8.676 / 0.5066 / 0.6323 / 0.6009 | 12.457 / 0.6358 / 0.6264 / 0.6115 | 3.272 |
| office2 | [504 gray 12k](gray/office2/results.json) | 8.624 / 0.4960 / 0.6978 / 0.6365 | 12.702 / 0.6316 / 0.6431 / 0.6241 | 3.272 |
| office3 | [224 visibility 12k](../office3/results.json) | 9.193 / 0.5290 / 0.8056 / 0.6503 | 13.415 / 0.6311 / 0.7522 / 0.6437 | 7.507 |
| office3 | [504 supervised 12k](supervised/office3/results.json) | 10.236 / 0.5365 / 0.5801 / 0.5543 | 13.376 / 0.6406 / 0.5689 / 0.5514 | 2.549 |
| office3 | [504 gray 12k](gray/office3/results.json) | 9.900 / 0.5306 / 0.6433 / 0.5867 | 13.549 / 0.6358 / 0.6024 / 0.5706 | 2.549 |

[逐窗复算汇总和权重哈希](summary.json) · [五场景直接渲染对照](direct_five_scenes.png) · [五场景校正渲染对照](log_affine_five_scenes.png) · [评测脚本](../../../scripts/run_replica_epf.sh)

以下命令在项目根目录执行。两个 504 作业分别使用 GPU 0 和 GPU 1。

```bash
run=/data/userwj/epf-runs/ray_heads_1208
out=results/replica_epf/ray_heads_504_1209
REPLICA_GPU=0 REPLICA_WEIGHTS="$run/supervised_train/step_012000.pt" REPLICA_OUT="$PWD/$out/supervised" bash scripts/run_replica_epf.sh /data/userwj/datasets/event_replica
REPLICA_GPU=1 REPLICA_WEIGHTS="$run/gray_train/step_012000.pt" REPLICA_OUT="$PWD/$out/gray" bash scripts/run_replica_epf.sh /data/userwj/datasets/event_replica
python3 scripts/audit_replica_504.py results/replica_epf "$out"
```
