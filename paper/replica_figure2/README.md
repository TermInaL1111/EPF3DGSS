# Replica 对照图

基线和真值来自 Huang 等人的 IncEventGS 论文图 2。重新排列为每行一个场景，增加冻结的 EPF 504 supervised 直接灰度渲染。论文图像保留原像素。 [CVPR 2025 论文图 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Huang_IncEventGS_Pose-Free_Gaussian_Splatting_from_a_Single_Event_Camera_CVPR_2025_paper.pdf#page=6)

每行的论文真值、数据集真值和 EPF 输出面板中的真值都做了 768×480 灰度逐像素比对。office2 第 181 帧独立作定性展示，当前 49 帧定量区间使用 701 至 797 帧。两种方法沿用各自的源事件和建图协议。 [帧号、配对与哈希](matching.json)

在项目根目录运行以下命令，用 LaTeX 生成 PDF。评测入口的 `--preview-frame` 只影响保存的预览帧。

```bash
tectonic paper/replica_figure2/replica_figure2.tex
```

EPF 使用 `/data/userwj/epf-runs/ray_heads_1208/supervised_train/step_012000.pt`。在服务器加载 `scripts/server_env.sh` 并将 `CUDA_VISIBLE_DEVICES` 设为 0 或 1，按以下方式生成各场景预览，实际帧号见 `matching.json`。

```bash
deps=/data/userwj/projects/epf-deps
export PYTHONPATH="$PWD:$PYTHONPATH:$deps/OctreeSplat:$deps/octree-cpu-deps"
python evaluate_replica_epf.py "/data/userwj/datasets/event_replica/$scene" "$config" \
  "$EPF_ASSETS" /data/userwj/epf-runs/ray_heads_1208/supervised_train/step_012000.pt \
  "$output" --preview-frame "$frame"
```

`config` 使用 IncEventGS 的 `configs/SimuEvent/replica_<场景>.yaml`。office2 定性渲染使用该配置的一份副本，覆盖 `data.training_start_index=80`、`data.training_end_index=130`、`eval_start_idx=181`、`eval_end_idx=182`。EPF 对第 180 和 182 帧的事件包预测源位姿，并使用第 181 帧的参考查询相机。
