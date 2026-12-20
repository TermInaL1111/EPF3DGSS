"""Aggregate paired development clips and the two pre-registered five-scene evaluations."""
from temporal_audit import NOTE,ROOT,DOC,ARMS,read,write,h,stats
import csv

BASE=NOTE/'validation'
EXTERNAL=ROOT/'results/temporal_1220'
DATA={'Replica':['room0','room2','office0','office2','office3'],
      'TUM-VIE':['mocap-'+t for t in ('desk','desk2','1d-trans','3d-trans','6dof')]}
OLD=['IncEventGS','graph_20k','sharp']

def average(rows):
    return {k:stats.mean(r[k] for r in rows) for k in rows[0]}
def score(r):
    x=r['scores']['log_affine']
    return dict(cal=x['psnr_pooled'],frame=x['psnr'],direct=r['scores']['direct']['psnr'],
                ssim=x['ssim'],vgg=x['lpips_vgg'],slope=r['brightness']['slope'])
def paired(rows):
    keys=sorted({x[0] for x in rows})
    delta=[b-a for _,a,b in rows]
    return dict(count=len(delta),mean=stats.mean(delta),median=stats.median(delta),wins=sum(x>0 for x in delta),
                group={s:stats.mean(b-a for k,a,b in rows if k==s) for s in keys})

def load():
    choice=read(NOTE/'selection.json')
    baseline=read(DOC/'external.json')
    result=dict(rank=choice['rank'],paper=baseline['paper'],summary={},scenes={},paired={},ablations={},dev={},evidence={})
    with (NOTE.parent/'1215_paper_review/swift_v1.csv').open() as f:
        rows=list(csv.DictReader(f))
    result['paper_metrics']={}
    for dataset in DATA:
        methods=result['paper_metrics'][dataset]={}
        for method,psnr in result['paper'].items():
            selected=[x for x in rows if x['method']==method and x['dataset']==dataset]
            assert len(selected)==5
            vals={k:stats.mean(float(x[k]) for x in selected) for k in ['psnr_db','ssim','lpips','ate_cm']
                  if all(x[k] for x in selected)}
            assert abs(psnr[dataset]-vals['psnr_db'])<1e-6
            methods[method]=vals
    for mode in ['native','future']:
        a,b=[read(BASE/arm/(mode+'_020000.json'))['rows'] for arm in ARMS]
        compare={}
        for key in ['cal','edge_f1','direct','motion','ssim']:
            compare[key]=paired([(i['seq'].split('/')[0],i[key],j[key]) for i,j in zip(a,b,strict=True)])
        result['dev'][mode]=compare
    for arm in ARMS:
        st=read(NOTE/(arm+'_ablation.json'))
        assert st['meta']['checkpoint']==choice['results'][arm]['head']
        rows=st['rows']
        ref=read(BASE/arm/'native_020000.json')['rows']
        assert len(rows)==len(ref)==48
        for x,y in zip(rows,ref):
            assert (x['scene'],x['i'])==(y['seq'],y['frame'])
            assert abs(x['variants']['full']['cal']-y['cal'])<.025,(x['scene'],x['i'])
        result['ablations'][arm]={v:average([x['variants'][v] for x in rows]) for v in rows[0]['variants']}
    for ds,names in DATA.items():
        for s in names:
            scene=result['scenes'][s]={m:baseline['scenes'][s][m] for m in OLD}
            for arm in ARMS:
                path=EXTERNAL/s/arm/'result.json'
                x=read(path)
                result['evidence'][s+'/'+arm]=h(path)
                assert x['audit']['head']==choice['results'][arm]['head']
                assert len(x['rows'])==(49 if ds=='Replica' else 4)
                a=x['diagnostics']
                scene[arm]=dict(**score(x),ate=x['ate_cm'],rpet=x['rpet_cm'],rper=x['rper_deg'],
                                edge_f1=a['full']['edge_f1'],fg=a['foreground'],gaussians=x['gaussians'],
                                seconds=x['map_s'],mib=x['map_peak_mib'])
                if ds=='Replica':
                    scene[arm+'_learned']=dict(**score(x['learned']),ate=x['ate_cm'])
                else:
                    scene[arm]['in_fov']=a['in_fov']
                    for k in ['in','out']:
                        if k in a['full']:scene[arm]['cal_'+k]=a['full'][k]['cal']
        summary=result['summary'][ds]={}
        for name in scene:
            items=[result['scenes'][s][name] for s in names]
            keys=set.intersection(*(set(x) for x in items))
            summary[name]={k:stats.mean(x[k] for x in items) for k in sorted(keys)}
            if name in OLD:assert abs(summary[name]['cal']-baseline['local'][ds][name]['cal'])<1e-7
        comparisons=[('pooled','ordered'),('sharp','ordered'),('sharp','pooled'),('IncEventGS','ordered')]
        if ds=='Replica':comparisons.extend((a,a+'_learned') for a in ARMS)
        result['paired'][ds]={b+' minus '+a:paired([(s,result['scenes'][s][a]['cal'],result['scenes'][s][b]['cal'])
                                                   for s in names]) for a,b in comparisons}
    result['motion']={}
    result['posthoc']={}
    for arm in ARMS:
        motion=read(NOTE/(arm+'_motion.json'))
        post=read(NOTE/(arm+'_posthoc.json'))
        factor=read(NOTE/(arm+'_factor.json'))
        head=choice['results'][arm]['head']
        assert motion['head']==post['checkpoint']==factor['checkpoint']==head
        assert len(motion.pop('rows'))==48
        result['motion'][arm]=motion
        result['posthoc'][arm]={}
        for ds,names in DATA.items():
            values=[]
            for s in names:
                row={k:v['cal'] for k,v in post['scenes'][s].items()}
                assert row['full']==factor['scenes'][s]['full']
                row.update(factor['scenes'][s])
                assert abs(row['full']-result['scenes'][s][arm]['cal'])<.01
                values.append(row)
            result['posthoc'][arm][ds]=average(values)
    return result

def render(report):
    def table(head,rows):
        out.append('|'+'|'.join(head)+'|')
        out.append('|---|'+'---:|'*(len(head)-1))
        for row in rows:
            assert len(row)==len(head)
            out.append('|'+'|'.join('—' if z is None else f'{z:.4f}' if isinstance(z,float) else str(z) for z in row)+'|')
        out.append('')
    out=['# 双分支终点结果','','> **Replica 官方主表已更新。** 与 IncEventGS 比较请使用[官方相机插值、渲染和打分复评](inc_native_replica.md)。本页保留上轮本地诊断值，包括校正后 SSIM 和 LPIPS-VGG。TUM-VIE 四帧外推是自定义实验。另见[同图查询与时间路径复测](query_audit.md)。','','[方法](method.md) · [预登记](protocol.md) · [训练审计](selection.json) · [逐场景数字](report.json) · 本地渲染对照见 `results/temporal_1220/index.html`','',
         '## 五场景平均 PSNR（dB）','',
         '论文行来自 [SwiftEvGS 实验表](https://arxiv.org/html/2612.08153v1#S4) 的[逐场景记录](../1215_paper_review/swift_v1.csv)。本地结果逐场景一次拟合 log 灰度仿射，合并像素后转 dB，再等权平均。该校正使用目标图。论文输入、曝光和聚合未全部复现，直接差值只用于本地同协议结果。','']
    rows=[[a+'（论文）',*[r[d] for d in DATA]] for a,r in report['paper'].items()]
    for m in OLD+ARMS+[a+'_learned' for a in ARMS]:
        rows.append([m+'（本地）',*[report['summary'][ds].get(m,{}).get('cal') for ds in DATA]])
    table(['方法',*DATA],rows)
    out.extend(['主行沿用 Replica 预测源轨迹的李代数线性插值。learned 只对同一张地图的查询位姿加中点修正。TUM-VIE 用源相机中心对齐后给定的未来跨相机查询，不能据此主张能预测未来运动。',''])
    for ds,names in DATA.items():
        out.extend(['## '+ds,'','直接列按帧平均，SSIM 和 LPIPS-VGG 使用校正灰度。ATE 和 RPE 平移为 cm，旋转为度。建图秒数从已加载到 GPU 的事件张量开始，含冻结几何和高斯解码，未含事件读取与查询渲染。不同 GPU 各一次，不能用于严格的跨方法加速比。',''])
        keys=['cal','direct','ssim','vgg','ate','rpet','rper','edge_f1','fg','gaussians','seconds','mib']
        table(['本地','校正','直接','SSIM','LPIPS↓','ATE','RPE-t','RPE-r','边缘 F1','前景','高斯数','秒','MiB'],
              [[a,*[r.get(k) for k in keys]] for a,r in report['summary'][ds].items()])
        out.extend(['以下论文值仅作参照，LPIPS 网络、相机查询与本地协议的差异仍待核实。',''])
        table(['论文','PSNR','SSIM','LPIPS','ATE cm'],
              [[a,*[r.get(k) for k in ['psnr_db','ssim','lpips','ate_cm']]] for a,r in report['paper_metrics'][ds].items()])
        table(['校正 PSNR',*names],[[a,*[report['scenes'][s][a]['cal'] for s in names]] for a in report['summary'][ds]])
        table(['亮度斜率',*names],[[a,*[report['scenes'][s][a]['slope'] for s in names]] for a in OLD+ARMS])
    out.extend(['## TartanAir 开发集','','只按 20k 的 0.35 × 原视场加 0.65 × 未来查询排序。开发集第一为 **'+report['rank'][0]+'**。每项 48 片段，两个条件使用相同起点。',''])
    choice=read(NOTE/'selection.json')
    table(['分组','步数','原视场','未来','加权','原视场 F1','未来 F1','运动损失'],
          [[arm,i,r['native']['cal'],r['future']['cal'],r['score'],r['native']['edge_f1'],r['future']['edge_f1'],r['native']['motion']]
           for arm in ARMS for i,r in choice['results'][arm]['nodes'].items()])
    out.extend(['## 原视场同权重干预','','源深度每段按中位数比例对齐，真值范围 (0.1, 200] m。源和稠密轨迹分别用各自全部相机中心拟合 Sim(3)。中点误差使用后者，只作几何诊断。反转仅影响新增分支。fixed 固定源深度和源相机。linear 同时去掉建图补偿与查询中的区间残差。identity 关闭对中点纹理的位移采样。no_fusion 去掉新增的灰度和体素特征修正。均为推理干预。',''])
    keys=['cal','edge_f1','gray','gray_edge','absrel','delta1','ate_cm','rpet_cm','rper_deg','mid_cm']
    table(['组别','校正','边缘 F1','源灰度','源 F1','AbsRel','δ1','ATE cm','RPE cm','RPE °','中点 cm'],
          [[arm+' '+mode,*[r[k] for k in keys]] for arm,variants in report['ablations'].items() for mode,r in variants.items()])
    out.extend(['## 跨域事后干预','','只用于诊断。固定两组终点权重，主查询协议不变。只改深度或只改源位姿指保留对应残差，另一项恢复 12k 预测。更换源位姿也会影响对齐与查询。',''])
    keys=['full','fixed','pose_only','depth_only','no_fusion','reverse','identity','linear']
    table(['校正 PSNR','完整','固定源几何','只改源位姿','只改深度','无新融合','包内反转','无位移采样','无中点残差'],
          [[arm+' '+ds,*[v[k] for k in keys]] for arm in ARMS for ds,v in report['posthoc'][arm].items()])
    out.extend(['## TartanAir 中点运动响应','','用真实两端相机和源路径长度对齐，只评判局部插值修正。右侧两列为干预后相对完整模型预测中点的变化。每段先平均七个区间，再等权平均 48 段。roll3 将中间包循环移动三位，empty 只清零所加中间包。',''])
    table(['组别','局部旋转 °','局部平移 cm','预测旋转变化 °','预测平移变化 cm'],
          [['原插值',*report['motion']['pooled']['base'],None,None]]+
          [[arm+' '+k,*r[k]['local_error'],*r[k]['midpoint']] for arm,r in report['motion'].items()
           for k in ['full','reverse','roll3','empty']])
    (NOTE/'tables.md').write_text('\n'.join(out).rstrip()+'\n')
if __name__=='__main__':
    report=load()
    write(NOTE/'report.json',report)
    render(report)
