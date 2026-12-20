"""Descriptive TartanAir diagnostics, distinct from official Replica scores."""
from pathlib import Path
import json,statistics
dir_=Path(__file__).resolve().parents[1]/'md/nextplan/1220_temporal'
def read(p):return json.loads(p.read_bytes())
def load(tag):return read(dir_/(tag+'_query_audit.json'))
a,b=load('pooled'),load('ordered')
p=read(dir_/'ordered_path_audit.json')
q=read(dir_.parent/'1217_transfer/pose_project.json')['rows']
s=read(dir_.parent/'1217_transfer/singlepass.json')['rows']
for i,j,k,l,m in zip(a['rows'],b['rows'],p['rows'],q,s,strict=True):
    assert (i['scene'],i['frame'])==(j['scene'],j['frame'])==(k['scene'],k['frame'])==(l['scene'],l['i'])==(m['scene'],m['i'])
assert len(q)==48
def avg(rows):return {k:statistics.mean(r[k] for r in rows) for k in ('cal','ssim','lpips')}
out=['## TartanAir 同一地图只换查询相机','','以下均为 TartanAir 开发诊断，沿用旧实验的校正灰度、SSIM、LPIPS-VGG。与 IncEventGS 官方 Replica 评分分开。先构建一次地图，再分别渲染七个查询时刻。每组区间修正的局部平移按源轨迹长度比转换。胜数按逐段 PSNR 相对于同一地图的线性插值计算。','',
     '|固定地图|查询来源|校正 PSNR|SSIM|LPIPS-VGG|胜线性段数|','|---|---|---:|---:|---:|---:|']
def add(model,method,r):
    out.append(f"|{model}|{method}|{r['cal']:.4f}|{r['ssim']:.4f}|{r['lpips']:.4f}|{r.get('wins','—') if method!='线性' else '—'}|")
for model,group in [('旧 sharp','sharp'),('pool 20k','endpoint'),('ordered 20k','endpoint')]:
    record=a if model.startswith('pool') else b
    for n,label in [('linear','线性'),('cubic','三次'),('light','20k 轻量残差'),('dense','15 时刻 DVLT 残差')]:
        add(model,label,record['summary'][group][n])
        if model=='旧 sharp' and n=='light':add(model,'pool 20k 轻量残差',a['summary'][group][n])
add('真值源直接投影','线性',avg([r['mid'] for r in q]))
add('真值源直接投影','ordered 20k 轻量残差',b['summary']['gt_projection']['light'])
add('真值源直接投影','15 时刻 DVLT 残差',avg([r['true_input_projection'] for r in s]))
add('真值源直接投影','真值查询',avg([r['exact'] for r in q]))
out+=['','旧 sharp 的第一组轻量残差来自 ordered。15 时刻方法需要额外一次冻结几何计算。真值源投影使用真实源姿态、深度和灰度，未生成高斯。该组线性、15 时刻残差与真值查询来自 1217 原记录，轻量残差来自本次补测。','','## 时间特征与纹理特征分别反转','','仅在新增分支内做干预，保留旧主干和 sharp 输入。第一条路径包含时间注意力、双轴池化和特征融合，第二条路径直接堆叠五片极性特征用二维卷积处理。分别替换两路输出。','','|Ordered 20k|校正 PSNR|SSIM|LPIPS-VGG|源灰度 PSNR|预测中点旋转变化 °|','|---|---:|---:|---:|---:|---:|']
for key,name in [('full','原顺序'),('patch_reverse','只反转图块路径'),('texture_reverse','只反转纹理路径'),('both_reverse','同时反转')]:
    r=p['summary'][key]
    out.append(f"|{name}|{r['cal']:.5f}|{r['ssim']:.5f}|{r['lpips']:.5f}|{r['src']:.5f}|{r['mid_deg']:.6f}|")
out+=['','本检查只能说明模型对顺序反转的敏感性。图块分支仍可使用平均结构、运动幅值以及中间包本身。没有证据支持将渲染的反转差值归到时间注意力。']
file=dir_/'query_audit.md'
file.write_text(file.read_text().split('## TartanAir 同一地图')[0].rstrip()+'\n\n'+'\n'.join(out)+'\n')
