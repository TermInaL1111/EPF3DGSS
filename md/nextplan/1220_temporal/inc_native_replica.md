# Replica 按 IncEventGS 发布代码复评

2026-12-20。该表取代旧报告中用于对比 IncEventGS 的 Replica 本地 NVS 表。历史实验的自定义量化、校正 SSIM 和 LPIPS-VGG 仅用于既有消融。

## 同一官方相机插值、渲染器与评分入口

|方法|校正 PSNR ↑|SSIM ↑|LPIPS-Alex ↓|直接 PSNR ↑|
|---|---:|---:|---:|---:|
|IncEventGS|22.9389|0.7468|0.2317|12.2501|
|ordered|19.0019|0.5792|0.5368|13.7800|
|pooled|19.1042|0.5787|0.5288|13.7670|
|sharp|19.1582|0.5955|0.5299|14.0462|
|graph_20k|19.3996|0.5464|0.5560|13.9927|

五场景等权平均。每场景取官方输出文件最后一行。直接 PSNR 来自 comppsnr.py 校正前的 gamma 灰度输出。官方 SSIM 和 LPIPS 均读未校正的 est_3ch，LPIPS 骨干为 AlexNet。

|校正 PSNR|room0|room2|office0|office2|office3|
|---|---:|---:|---:|---:|---:|
|IncEventGS|23.8955|24.6588|25.0170|21.0595|20.0639|
|ordered|17.1216|17.5258|22.0148|18.2975|20.0498|
|pooled|17.6629|17.4716|22.3929|17.7263|20.2673|
|sharp|17.2293|17.4818|22.8135|17.9750|20.2916|
|graph_20k|17.5141|17.6903|22.8056|19.0169|19.9708|

## 镜头、图像和指标的来源

使用 [IncEventGS 固定版本](https://github.com/WU-CVGL/IncEventGS/tree/28d070f5c5eff1c62869006741a1c794ef587c14)。IncEventGS 直接使用本机该版本逐场景优化后存档的 img_eval/est 和 img_eval/gt，未重新训练。EPF 由冻结权重重建地图，测试时不优化。每种方法提供自己的控制位姿。没有直接借用基线位姿，也没有把真值姿态给 EPF 做渲染。

1. 对每个场景加载官方配置和 ReplicaEventDataset。读取事件文件时仅映射官方时间范围的记录，核对原加载总数。50 个端点和 49 张目标沿用官方清单。以 room0 为例，9.10 s 和 9.20 s 对应 180、182 帧，9.15 s 查询 181 帧。
2. 直接调用 [SLAM.get_poses_lie](https://github.com/WU-CVGL/IncEventGS/blob/28d070f5c5eff1c62869006741a1c794ef587c14/main.py#L1445) 的 linear 分支、[SLAM.rasterize_splats](https://github.com/WU-CVGL/IncEventGS/blob/28d070f5c5eff1c62869006741a1c794ef587c14/main.py#L605)、to8b 和 imageio.imwrite。EPF 把自身的灰度、尺度和透明度换成官方的零阶球谐、对数尺度和 logit 格式。相机内参直接用官方 K，主点 (384, 240)，768×480，白色背景，官方 gsplat 默认 eps2d 为 0.3。未增加学习中点修正。
3. 980 张 EPF 渲染逐帧核对时间戳、查询位姿和文件哈希。官方查询矩阵与之前线性插值存档的元素最大绝对差为 5.96e-08。配对目标按文件内容哈希核对。
4. 在官方 metrics/event_nerf 目录运行 [auto_single.sh](https://github.com/WU-CVGL/IncEventGS/blob/28d070f5c5eff1c62869006741a1c794ef587c14/metrics/event_nerf/auto_single.sh)。PSNR 在整段图像上逐颜色通道拟合一次 log 灰度线性变换，再转回 gamma 灰度统一计算。曝光拟合用了真值像素，只在评分时发生。

## TUM-VIE 边界

[IncEventGS 原文](https://arxiv.org/html/2410.08107v2)在真实数据集只做定性 NVS，定量位姿另报。官方 [desk 配置](https://github.com/WU-CVGL/IncEventGS/blob/28d070f5c5eff1c62869006741a1c794ef587c14/configs/TUM_VIE/mocap-desk.yaml) 启用事件相机视角，关闭帧相机视角。灰度帧与事件相机视点不重合。这里不提供所谓的官方 TUM-VIE PSNR。原来本地只用前 27 个事件包、由动捕和外参指定四个未来帧相机、用源相机中心拟合 Sim(3) 的实验保留为单独诊断。[SwiftEvGS](https://arxiv.org/html/2612.08153v1#S4) 的帧相机打分另有协议。

## 复算

[官方原始输出、图片及脚本哈希](inc_native_replica.json) · [仅旧图换评分脚本的中间检查](inc_official_replica.json) · [开发集同地图复测](query_audit.md)。原始输出图片在本机 results/inc_native_1220/场景名/方法名/est。中间检查在加入 --native 选项前执行，其启动器哈希与最终版不同。

在项目根目录执行以下命令。依赖本机权重、缓存和指定的官方检出。仅生成报告时使用最后一行即可。

```bash
for gpu in 0 1; do bash scripts/inc_replica_maps.sh "$gpu" && bash scripts/inc_replica_streamed.sh "$gpu" || exit 1; done
bash scripts/inc_official_replay.sh --native
source scripts/server_env.sh
python scripts/report_inc_native.py
```
