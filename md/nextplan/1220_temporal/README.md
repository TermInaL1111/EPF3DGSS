# EP³F 双分支时序实验结论

> **Replica 官方主表已更新。** 与 IncEventGS 比较请使用[官方相机插值、渲染和打分复评](inc_native_replica.md)。本页保留上轮本地诊断值，包括校正后 SSIM 和 LPIPS-VGG。TUM-VIE 四帧外推是自定义实验。另见[同图查询与时间路径复测](query_audit.md)。

2026-12-20，原分支 codex/dsec-long-training。两张 A40 分别完成 20,000 步 TartanAir 训练。每组 728,666 个可训练参数，共享冻结的 504 室内 12k 与同一 sharp 起点。40 份千步检查点、两套各六轮开发验证、20,000 对训练记录全部通过审计。两组终点各完成 Replica 五场景 245 帧、TUM-VIE 五序列 20 帧。两组 Replica 另各渲染 245 帧同地图的学习中点对照。没有测试时优化。

[方法与文献依据](method.md) · [预先登记](protocol.md) · [全部表格](tables.md) · [逐场景分数](report.json) · [权重与训练审计](selection.json) · [原始流检查](input_audit.json) · [保存图像复算](raster_check.json)

## 结论和使用建议

保留旧 sharp 作为跨域开发主参照，Replica 同时展示 graph_20k。按登记规则，这次新增的两组中 pooled 排第一，加权校正 PSNR 为 15.5823 dB，ordered 为 15.5760 dB。两组都没有超过旧 sharp 的双数据集成绩。只有一个训练种子，开发集只有三个环境，两个外部数据集也已多次查看。

|校正 PSNR，dB|TartanAir 原视场|TartanAir 未来|Replica|TUM-VIE|
|---|---:|---:|---:|---:|
|pooled 20k|17.119|14.755|19.129|11.963|
|ordered 20k|17.080|14.766|19.028|12.015|
|旧 sharp 20k|16.791|14.704|19.178|12.329|

新增分支看见五通道顺序，原视场 18/48 个片段提高，未来 28/48 个提高。Replica 2/5 场景提高，TUM-VIE 5/5 序列提高，后者均值只高 0.052 dB，中位数高 0.032 dB。相对于旧 sharp，ordered 的两套外测分别下降 0.150 和 0.314 dB。相对本地 IncEventGS，ordered 在 TUM-VIE 高 0.728 dB，但 SSIM、LPIPS 和 ATE 仍落后，3d-trans 单序列贡献了总 PSNR 差的大部分。负亮度斜率也使 IncEventGS 部分场景的校正结果难以解释。不能声称综合领先。

## 时间究竟用在了哪里

* 在 TartanAir 48 段内，ordered 相对固定 12k 源几何的 AbsRel 由 0.1276 降至 0.1136，δ1 由 87.58% 升至 89.69%，ATE 由 5.078 降至 4.942 cm，RPE 旋转由 1.993° 降至 1.627°。pooled 同样改善，不能单独归因于顺序或蒸馏。
* 反转新增分支的五通道后，ordered 源灰度下降 0.247 dB、渲染下降 0.136 dB。直接比较预测中点，旋转只变 0.0004°、平移只变 0.0009 cm。循环错置中间包则改变 0.317° 和 0.116 cm。说明运动主要响应中间包来自哪个时刻，细粒度顺序的可测作用集中在外观。单独对反转不敏感也无法排除模型利用其他时间统计量。
* 用真值端点仅作局部运动诊断，线性插值旋转误差 1.026°、平移 2.943 cm，ordered 为 0.802°、2.928 cm。旧 15 时刻联合几何诊断为 0.455°、1.694 cm。新的小残差头未达到该参照。Replica 在同一高斯地图上换成学习中点，ordered 从 19.028 降到 18.909 dB。TUM-VIE 的查询来自对齐后的给定相机，不使用该中点修正作为未来查询。
* 关闭新增外观融合时，ordered 原视场 PSNR 上升 0.108 dB，边缘 F1 从 0.3723 降到 0.3664。源灰度 PSNR 和源边缘 F1 同时上升。融合引入的局部边缘未必与真实纹理对齐。

## 跨域失败分析

这些推理干预在读过主结果后追加，没有改写终点排名。对固定权重分别将源位姿或深度的修正量置零。TUM-VIE 只保留深度修正得到 12.274 dB，只保留源位姿修正得到 12.006 dB。3d-trans 单场景对应 16.060 与 15.031 dB。切回旧源位姿会同时改变地图及源中心 Sim(3) 所决定的查询，因此不能把全部差值归到地图纹理。Replica 两项都关闭得到 19.316 dB，仍低于旧 graph_20k 的 19.423 dB。详见[池化干预](pooled_factor.json)和[有序干预](ordered_factor.json)。

TUM-VIE 有序组前景平均 alpha 从旧 sharp 的 0.658 变成 0.661。在固定的旋转视野掩码内外，校正 PSNR 从 13.166 / 11.332 降至 12.717 / 11.126。视野覆盖的微小变化解释不了质量下降。主要风险是用 TartanAir 200 ms 源间隔训练的校正直接作用在不同时间尺度的输入上。本轮没有显式输入物理间隔，不能仅凭域间差异断言时间尺度是唯一原因。

下一轮优先保留旧源几何作为稳定参照，独立验证带实际时间尺度的局部运动估计。用交错 15 时刻产生的相对端点中点残差监督轻量头，同时做真值端点误差、同地图换查询与中间包错序对照。单独保留同等追加预算的 sharp 续训，不把继续训练的收益算作时序模块贡献。若要论证前馈效率，应以相同硬件、原始流到可渲染地图的统一计时重测优化型基线。

## 复核

代码版本 274aa4f 包含训练和主评测。仓库保留逐帧结果 JSON、开发集逐段验证、终点检查点哈希与消融。模型和图像留在本机。已有 Python 环境带 torch 时，从项目根目录运行以下命令可仅用仓库中保存的数字重新生成主表。

```bash
source scripts/server_env.sh
PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH" python scripts/temporal_report.py
```

本机训练目录为 /data/userwj/epf-runs/tartanair_1215/temporal_1220/formal，两个子目录 pooled、ordered 的终点均为 step_020000.pt。原始渲染和带亮度切换的本地浏览器入口在 results/temporal_1220/index.html。首次运行依赖项目既有的 DVLT、12k、graph、sharp 权重，训练数据，TartanAir 因果短包和区间缓存，以及既有 IncEventGS 与跨域输入档案。源位姿数组可用 scripts/transfer_clips.py 从解压轨迹重建。仅凭 Git 仓库无法从零重训。

复评命令按依赖顺序列出，已有结果时无需重复运行。训练入口会检查已有快照和配置。评测读取两个已核验终点，自动衔接脚本会等待两组终点验证落盘。

```bash
source scripts/server_env.sh
export PYTHONPATH="$PWD:$PWD/scripts:$PYTHONPATH"
python scripts/temporal_test.py
python scripts/temporal_inputs.py audit
bash scripts/temporal_run.sh 0 formal &
bash scripts/temporal_run.sh 1 formal &
wait
bash scripts/temporal_finish.sh
for gpu in 0 1; do
    bash scripts/temporal_diagnose.sh "$gpu"
    bash scripts/temporal_motion_test.sh "$gpu"
    bash scripts/temporal_factor.sh "$gpu"
done
python scripts/temporal_gallery.py
python scripts/temporal_report.py
```
