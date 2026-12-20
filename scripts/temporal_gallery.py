"""Verify exposure scores from saved rasters. Produce a local paired viewer without altering originals."""
from temporal_report import read,ROOT,NOTE,EXTERNAL,DATA,ARMS,h,write
import cv2,numpy as np,json
from pathlib import Path
import sys

def export(s,rep,arm):
    path=(ROOT/'results/transfer_real' if arm=='sharp' else EXTERNAL)/s/arm
    x=read(path/'result.json')
    if rep:
        frames=[r['frame'] for r in x['rows']]
        src=[path/f'frame{f:06}.jpg' for f in frames]
        for p,r in zip(src,x['rows'],strict=True):assert h(p)==r['jpeg_sha256']
        gt=[ROOT/'results/transfer_real/gallery_sharp'/s/'gt'/f'frame{f:06}.png' for f in frames]
        raw=[cv2.imread(str(p),0) for p in src]
        target=[cv2.imread(str(p),0) for p in gt]
    else:
        frames=x['targets']
        with np.load(path/'views.npz') as f:
            raw=(np.clip(f['pred'],0,1)*255).astype(np.uint8)
            target=f['gt']
    a,b=x['brightness']['slope'],x['brightness']['offset']
    err=[]
    def save(name,u):
        base=EXTERNAL/'panels'/s
        base.mkdir(exist_ok=True,parents=True)
        p=base/name
        if name.startswith('gt') and p.exists():np.testing.assert_array_equal(u,cv2.imread(str(p),0))
        else:assert cv2.imwrite(str(p),u)
    for i,u,t in zip(frames,raw,target,strict=True):
        y=(np.exp(a*np.log((u.astype(float)/255)**2.2+.1)+b)-.1).clip(min=0)**(1/2.2)
        err.append(np.mean((y-t.astype(float)/255)**2))
        save(f'gt_{i}.png',t)
        save(f'{arm}_raw_{i}.png',u)
        save(f'{arm}_cal_{i}.png',(y*255).clip(0,255).astype(np.uint8))
    pooled=float(-10*np.log10(np.mean(err)))
    assert abs(pooled-x['scores']['log_affine']['psnr_pooled'])<.0003,(s,arm,pooled)
    return frames,pooled

def main(test):
    cv2.setNumThreads(1)
    meta={}
    for ds,names in DATA.items():
        for s in names:
            values={}
            for a in ['sharp']+([] if test else ARMS):
                frames,c=export(s,ds=='Replica',a)
                values[a]=c
            meta[s]=dict(frames=frames,values=values)
            print(s,values)
    if test:return
    write(NOTE/'raster_check.json',meta)
    template="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EP³F 时序实验</title>
<style>body{max-width:1600px;margin:auto;padding:2vw;background:#f3f6fa;color:#123;font-family:system-ui}section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}img{width:100%;display:block}figure{margin:0;background:white}figcaption{font-size:1rem;font-weight:600;padding:8px}nav{display:flex;align-items:center;flex-wrap:wrap;gap:12px;position:sticky;top:0;background:#f3f6fa;padding:10px 0}label,select,button{font:inherit;padding:6px}input[type=range]{flex-grow:1}small{color:#476678}</style>
<h1>同一查询下的外观与细节</h1><p>Replica 使用原插值。TUM-VIE 使用给定的未来相机。校正模式会利用整段目标灰度拟合亮度。图注给出场景校正 PSNR。点击图像可看原尺寸。</p>
<nav><select id="scene"></select><button id="prev">上一帧</button><input id="slider" type="range" min="0" value="0"><button id="next">下一帧</button><b id="number"></b><label><input type="checkbox" checked id="cal">亮度校正</label></nav><section id="grid"></section>
<script>const data=__DATA__, el=id=>document.getElementById(id), scene=el('scene'),slider=el('slider');
Object.keys(data).forEach(s=>scene.add(new Option(s,s)));
function show(){const s=scene.value,r=data[s],i=r.frames[+slider.value],mode=el('cal').checked?'cal':'raw';
el('number').textContent='帧 '+i+' · '+(+slider.value+1)+' / '+r.frames.length;
el('grid').replaceChildren();
for(const [a,title] of [['gt','目标灰度'],['sharp','原高频细化'],['pooled','新增分支池化'],['ordered','新增分支有序']]){
const n=a==='gt'?a:a+'_'+mode,url='panels/'+s+'/'+n+'_'+i+'.png';
let box=document.createElement('figure');const score=a==='gt'?'':' · 校正 '+r.values[a].toFixed(3)+' dB';
box.innerHTML='<figcaption>'+title+score+'</figcaption><a href="'+url+'"><img src="'+url+'" alt="'+title+'"></a>';
el('grid').appendChild(box)}}
function reset(){slider.max=data[scene.value].frames.length-1;slider.value=0;show()}
scene.onchange=reset;slider.oninput=show;el('cal').onchange=show;
el('next').onclick=()=>{slider.stepUp();show()};el('prev').onclick=()=>{slider.stepDown();show()};
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();el(e.key==='ArrowLeft'?'prev':'next').click()}});reset()</script></html>"""
    (EXTERNAL/'index.html').write_text(template.replace('__DATA__',json.dumps(meta)))
if __name__=='__main__':main('--test' in sys.argv)
