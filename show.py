"""Create a local chart using the raw frames and actual masks from our pilot."""
from sample import *
import json
s=json.loads(Path('scores.json').read_text())
def path_for(a):
 p=[]
 for i,row in enumerate(a):
  xx=np.flatnonzero(np.diff(np.r_[False,row,False].astype(int)))
  for j,k in zip(xx[::2],xx[1::2]):p.append(f'M{j} {i}H{k}v1H{j}Z')
 return ''.join(p)
def panel(q,o,t):
 filename=f'{t:05d}'
 truth=np.asarray(Image.open(data/q/'Annotations'/(filename+'.png')).resize((214,120),Image.Resampling.NEAREST))==o
 pred=np.load(data/(q+str(o)+'True.npy'))[t-1]
 def borders(a):
  edges=[]
  for i,j in zip(*np.where(a)):
   if not i or not a[i-1,j]:edges.append(f'M{j} {i}h1')
   if i==119 or not a[i+1,j]:edges.append(f'M{j} {i+1}h1')
   if not j or not a[i,j-1]:edges.append(f'M{j} {i}v1')
   if j==213 or not a[i,j+1]:edges.append(f'M{j+1} {i}v1')
  return ''.join(edges)
 return f'''<div class="pic"><img src="{data/q/'JPEGImages'/(filename+'.jpg')}"><svg viewBox="0 0 214 120"><path d="{path_for(pred)}" fill="#37eec4" opacity=".68"/><path d="{borders(truth)}" fill="none" stroke="#ffcf54" stroke-width="1.25"/></svg><b>#{t}</b></div>'''
html='''<!doctype html><meta charset=utf-8><style>
body{margin:0;font:13px/1.45 system-ui;color:var(--foreground,#303844)}
.row{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.pic{aspect-ratio:214/120;position:relative;overflow:hidden;border-radius:7px;background:#131417}
.pic img,svg{position:absolute;width:100%;height:100%;top:0;left:0}.pic b{position:absolute;bottom:4px;right:4px;color:white;background:#0a0b10bf;border-radius:3px;font:10px monospace;padding:2px 4px}
.header{display:flex;align-items:center;justify-content:space-between;gap:5px;flex-wrap:wrap;margin-bottom:9px}.note{color:var(--muted-foreground,#868c9a);font-size:11px}.line{display:grid;grid-template-columns:76px 1fr 46px;gap:6px;align-items:center;margin:5px 0;font-size:12px}.line span{font-variant-numeric:tabular-nums;text-align:right}.bar{height:8px;background:var(--secondary,#eee);border-radius:2px}.bar i{height:100%;display:block;border-radius:2px}.case{margin-top:8px;display:grid;grid-template-columns:100px 1fr;align-items:center;gap:12px}.case em{font:12px system-ui}
@media(max-width:500px){.case{grid-template-columns:77px 1fr;gap:7px}.row{gap:4px}.pic b{font-size:9px}.line{grid-template-columns:67px 1fr 43px;font-size:11px}}
</style><div class="header"><strong>同一套规则能追踪多久？</strong><span class="note"><span style="color:#14b492">■</span> 加边缘后的预测　<span style="color:#e5ad25">▢</span> 人工轮廓</span></div>'''
for q,o,name,times in [('blackswan',1,'黑天鹅',[2,24,48]),('bmx-trees',2,'骑车人',[2,40,68])]:
 html+='<div class="row">'+''.join(panel(q,o,t) for t in times)+'</div>'
 html+=f'<div class="case"><em>{name}<br><span class="note">全片平均 IoU</span></em><div>'
 for k,label,col in [('False','颜色','#909ba9'),('True','颜色＋边缘','#14b492')]:
  v=100*np.mean(s[q][str(o)][k])
  html+=f'<div class="line">{label}<div class="bar"><i style="width:{v}%;background:{col}"></i></div><span>{v:.1f}%</span></div>'
 html+='</div></div><div style="height:8px"></div>'
html+='<div class="note">DAVIS 2017 · 214×120 初测，去掉首尾帧。两版都用上一帧的位置，图中挑选了跟住和跟丢的例子。</div>'
Path('.work/fig.html').write_text(html)
