"""Recompute DSEC paired-resolution tables from the archived 18-view windows."""
import csv
import json
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

root = Path('results/monocular_geometry/deja_audit_1204')
reports = {w: json.loads((root/f'full_{w}.json').read_text()) for w in (224, 504)}
assert reports[224]['sha256'] == reports[504]['sha256']
metrics = ['absrel','delta1','predicted_point_absrel','predicted_inlier25','ate_m','auc20']
headers = ['方法','深度 AbsRel ↓','δ1 ↑','点图 AbsRel ↓','Inl@25 ↑','ATE (m) ↓','AUC@20° ↑']
paper = [.145,.841,.148,.855,.105,.811]
rows = {}
for w, report in reports.items():
    assert report['size'] == [w, w*3//4] and report['steps'] == 16
    rows[w] = {(r['sequence'],tuple(r['frames'])):r for r in report['rows']}
    assert len(rows[w]) == len(report['rows']) == 207
    for arm in ['student','teacher']:
        for key, value in report['scores'][arm].items():
            assert abs(fmean(r[arm][key] for r in rows[w].values()) - value) < 1e-10
assert rows[224].keys() == rows[504].keys()
assert all(len(k[1]) == 18 and r['pixels'] == rows[504][k]['pixels'] for k,r in rows[224].items())
sequences = sorted({k[0] for k in rows[224]})
assert len(sequences) == 7


def scores(w, arm, keys=metrics, seq=None):
    group = [r[arm] for k,r in rows[w].items() if seq is None or k[0]==seq]
    return [fmean(r[m] for r in group) for m in keys]


def table(title, header, records):
    lines.extend(['', '## '+title, '', '| '+' | '.join(header)+' |', '|---'+'|---:'*(len(header)-1)+'|'])
    for row in records:
        lines.append('| '+' | '.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in row)+' |')


def paired_delta(arm, metric):
    deltas = {seq: [] for seq in sequences}
    for key in sorted(rows[224]):
        deltas[key[0]].append(rows[504][key][arm][metric] - rows[224][key][arm][metric])
    blocks = [(sum(values), len(values)) for values in deltas.values()]
    change = sum(total for total, _ in blocks) / sum(count for _, count in blocks)
    rng = Random(11)
    bootstrap = []
    for _ in range(10000):
        sample = rng.choices(blocks, k=len(blocks))
        bootstrap.append(sum(total for total, _ in sample) / sum(count for _, count in sample))
    cuts = quantiles(bootstrap, n=1000, method='inclusive')
    lower, upper = cuts[24], cuts[974]
    signs = sum(fmean(values) < 0 for values in deltas.values())
    return change, f'[{lower:.4f}, {upper:.4f}]', f'{signs}/{len(deltas)}'


main = [['Déjà-Events 论文',*paper],['EPF 224×168',*scores(224,'student')],['EPF 504×378',*scores(504,'student')],
        ['DVLT 论文教师',.060,.965,.058,.976,.043,.897],
        ['DVLT 224×168',*scores(224,'teacher')],['DVLT 504×378',*scores(504,'teacher')]]
lines = ['# DSEC 零样本几何 · 207 窗配对复评', '',
         '本地两档使用同一 EventScape 20k 学生、冻结 RGB 教师和 16 步递推。7 条序列共 207 个非重叠 18 帧窗口，窗口等权，逐窗帧号和有效像素数已核对。点图用预测内参，点图和轨迹各自做 Sim(3) 对齐。',
         '', '论文用 10 条序列及中位数尺度与偏移。主表本地深度沿用逐窗中位比，下一表给出对齐敏感性。跨论文数值仅供参考。 [Déjà-Events §IV–V](https://arxiv.org/html/2611.21302v1#S4)']
table('几何主表',headers,main)
table('深度与内参消融',['模型','原尺度 AbsRel','逐窗尺度','逐窗尺度加偏移','逐视角尺度加偏移','预测 K 点图','标定 K 点图','焦距比 fx'],
      [[f'{label} {w}',*scores(w,arm,['unscaled_absrel','absrel','window_affine_absrel','view_affine_absrel','predicted_point_absrel','calibrated_point_absrel','fx_ratio'])]
       for arm,label in [('student','EPF'),('teacher','DVLT')] for w in reports])
wins=[sum((rows[504][k]['student'][m]-r['student'][m])*sign>0 for k,r in rows[224].items())
      for m,sign in zip(metrics,[-1,1,-1,1,-1,1],strict=True)]
table('504 相对 224 的改善窗数',headers,[['EPF',*wins]])
table('504 减 224 的配对误差变化',
      ['模型', '指标', '逐窗均值差', '序列重采样 95% 区间', '误差下降的序列'],
      [[label, name, *paired_delta(arm, metric)]
       for arm, label in [('student', 'EPF'), ('teacher', 'DVLT')]
       for metric, name in [('unscaled_absrel', '原尺度深度 AbsRel'), ('absrel', '对齐深度 AbsRel'),
                            ('predicted_point_absrel', '预测 K 点图 AbsRel'),
                            ('calibrated_point_absrel', '标定 K 点图 AbsRel'), ('ate_m', 'ATE (m)')]])
lines.extend(['', '抽样单位为整条序列，保留每次抽中序列的全部窗口，按窗口重新加权。区间描述当前七条序列的稳定性。'])
table('504 学生分序列结果',headers,[[s,*scores(504,'student',seq=s)] for s in sequences])
lines.extend(['','旧版混合评测在 F³ 之后加载无 F³ 权重时保留了偏置。这里采用独立加载的 224 结果。原尺度为几何解码器原始输出。','',
              '在仓库根目录执行 `python3 scripts/summarize_dsec_deja.py` 可从两份逐窗 JSON 重新生成表格。'])
(root/'comparison.md').write_text('\n'.join(lines)+'\n')
with (root/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    csv.writer(stream, lineterminator='\n').writerows([headers,*main])
