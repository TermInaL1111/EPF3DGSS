# 四级特征的匹配源跨度协议

新增 765 个训练锚点来自六条 DSEC 训练序列。锚点按 5 帧间隔扫描，要求 0–60 帧内的图像时间连续，所需相机可在 LiDAR 轨迹上同步。两组按相同顺序访问 4,034 个原训练窗和这组新增锚点。新增锚点覆盖以下第二源偏移和查询偏移，两组查询相同。

| 短源对照第二源 | 候选第二源 | 查询偏移 |
| ---: | ---: | --- |
| 2 | 12 | 6、15 |
| 2 | 24 | 12、30 |
| 2 | 50 | 10、25、40、60 |

每个锚点按序列内的升序位置轮转选择一个跨度和目标。两组都只更新四级高斯特征投影后的残差。真值与 LiDAR 参考只参与标签和查询相机生成。源端预测固定使用左事件包及已知源内参。

从仓库根目录解压精确的训练相机清单并核验 SHA-256。

```bash
work=/data/userwj/epf-runs/span_training_20261204
mkdir -p "$work"
gzip -dc results/span_feature_readout/protocol/dsec_train.json.gz > "$work/dsec_train.json"
echo "575fba0bec8a19595cd12723db66fde33be35674453758c8fd85aa11ba4b9684  $work/dsec_train.json" | sha256sum -c -
```

从原始训练数据重新生成相机时，先用 [LiDAR 输入哈希](odometry.sha256) 核验文件。服务器运行使用 KISS-ICP 1.3.0、rosbags 0.11.11、NumPy 1.26.4 和 SciPy 1.17.1。

```bash
source scripts/server_env.sh
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH:/data/userwj/projects/epf-deps/kiss-icp-1.3.0"
sha256sum -c results/span_feature_readout/protocol/odometry.sha256
python scripts/prepare_dsec_span_training.py "$EPF_DSEC" /data/userwj/datasets/DSEC/odometry \
  /data/userwj/epf-runs/dsec_temporal_cameras "$work/dsec_train_replayed.json"
```

正式选型使用原双域 144 短窗、Zurich 72 长查询及其中 18 个外推查询。变源跨度组还要求真实事件的长窗 PSNR 高于同预算短源对照。
