# Replica 最新 504 权重复测

复测 504 逐视图体素回注（`spatial_control`）与 504 较大视差训练（`predicted_far`）。两组权重均先按 DSEC 与 EventScape 的固定验证门槛选定。Replica 使用房间 room0、room2 和办公室 office0、office2、office3 的相同查询，每场景 49 张。EPF 使用原权重推理，源输入仅为左事件及标定内参，预测源相对位姿。渲染使用参考查询视角。ATE 使用同一冻结几何骨干输出的 49 个源时刻轨迹。每场景独立拟合 Sim(3)，再计算位置 RMSE。该轨迹评测沿用原协议，不经过渲染头。

直接灰度使用模型原输出。亮度校正在每个场景按参考目标做一次 log-affine 拟合。两种口径都报告 PSNR、SSIM、LPIPS-Alex 和 LPIPS-VGG。汇总按场景等权，逐窗保存在各场景的 `results.json`，同帧预览保存在相同目录。论文 E2EGS 表 1 的引用值沿用该论文设置。 [本地复测汇总](summary.json)

在项目根目录复现。

```bash
root=/data/userwj/datasets/event_replica
weights=/data/userwj/epf-runs/ray_research_504_1209
out=results/replica_epf/ray_continuations_504_1210
REPLICA_GPU=0 REPLICA_WEIGHTS="$weights/spatial_control_train/step_012000.pt" REPLICA_OUT="$out/spatial_control" \
    bash scripts/run_replica_epf.sh "$root"
REPLICA_GPU=1 REPLICA_WEIGHTS="$weights/predicted_far_train/step_012000.pt" REPLICA_OUT="$out/predicted_far" \
    bash scripts/run_replica_epf.sh "$root"
python3 scripts/audit_replica_504.py results/replica_epf "$out" --continuations
```
