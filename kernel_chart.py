"""Offline score explorer for the frozen delivery."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
raw = json.loads((root/'results/kernel/summary.json').read_text())
page = """<!doctype html>
<html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,CanvasText);font:14px/1.48 var(--font-sans,system-ui)}
nav,header,aside{display:flex;align-items:center;gap:5px;flex-wrap:wrap}
header,aside{justify-content:space-between;gap:8px}aside{padding:10px 0 5px}
button,select{font:inherit;font-size:13px;border:1px solid var(--border,#8885);border-radius:7px;background:transparent;color:inherit;padding:6px 10px}
button{cursor:pointer}button[aria-pressed="true"]{font-weight:650;outline:1px solid var(--chart-1,#2976d0)}
small,footer{font-size:12px;color:var(--muted-foreground,GrayText)}
section{display:grid;grid-template-columns:132px 1fr 46px;align-items:center;gap:7px;height:32px;font-size:13px}
.bar{background:color-mix(in srgb,currentColor 7%,transparent);height:13px;border-radius:3px;overflow:hidden;position:relative}
.bar div{height:100%;border-radius:3px}.bar:after{content:"";position:absolute;inset:0 50% 0 auto;border-left:1px dashed color-mix(in srgb,currentColor 40%,transparent)}
output{font:13px var(--font-mono,monospace);font-variant-numeric:tabular-nums;text-align:right}
main section:first-of-type{font-weight:700}
footer{border-top:1px solid var(--border,#8885);padding-top:8px;margin-top:7px;min-height:44px}
#detail{margin-top:8px;border-top:1px solid var(--border,#8885)}
@media(max-width:420px){section{grid-template-columns:116px 1fr 40px;gap:5px}button,select{padding:5px 8px}}
</style>
<header><select id="pool" aria-label="选择评测集"></select><nav id="toggle"></nav></header>
<aside><b id="label"></b><small>满分 100，虚线为 50 分</small></aside>
<main id="scores"></main><div id="detail"></div><footer id="note"></footer>
<script>
const data=RECORD,get=id=>document.getElementById(id),menu=get('pool')
const names={Kernel:'新版 · 无光流',Vote:'旧版 · 图块投票',DIS:'原版 · DIS 光流',NumPy:'早期 NumPy 版',Stride1:'逐帧输入',Stride2:'隔帧输入'}
const cats={appearance_change:'外观变化',slow_motion:'慢速运动',deformation:'形变',motion_blur:'运动模糊',occlusion:'遮挡',interaction:'多物体交互'}
for(const [k,t] of [['transfer','跨数据集 · SegTrack v2'],['validation','CNN 对比 · DAVIS 验证集'],['replication','复核 · 另外 45 段 DAVIS'],['matched','跳帧测试 · 相同画面'],['excluding_pilot','DAVIS · 去掉早期 3 段']])menu.add(new Option(t,k))
let metric='JF'
for(const [v,t] of [['JF','J&F 综合'],['J','J 区域'],['F','F 轮廓']]){
 const b=document.createElement('button');b.textContent=t;b.dataset.key=v;b.onclick=()=>{metric=v;show()};get('toggle').append(b)
}
function bar(title,value,color,area='scores'){
 const r=document.createElement('section')
 r.innerHTML='<span>'+title+'</span><div class="bar"><div style="width:'+value+'%;background:'+color+'"></div></div><output>'+value.toFixed(2)+'</output>'
 get(area).append(r)
}
function show(){
 const k=menu.value,group=data[k]
 for(const b of get('toggle').children)b.setAttribute('aria-pressed',metric==b.dataset.key)
 get('label').textContent=group.videos+' 段视频 · '+group.objects+' 个目标'
 get('scores').replaceChildren();get('detail').replaceChildren()
 for(const [i,[key,v]] of Object.entries(group.metrics).entries()){
   bar(names[key]||key,v[metric],!i?'var(--chart-1,#3278d8)':i==1?'var(--chart-2,#199779)':'color-mix(in srgb,currentColor 46%,transparent)')
 }
 if(k=='transfer'){
  const p=document.createElement('aside');p.innerHTML='<b>新场景中的表现</b><small>括号内为目标数，分组可重叠</small>';get('detail').append(p)
  for(const [c,v] of Object.entries(data.attributes).sort((a,b)=>b[1][metric]-a[1][metric]))bar(cats[c]+' <small>('+v.objects+')</small>',v[metric],'var(--chart-1,#3278d8)','detail')
 }
 get('note').textContent=k=='transfer'?'全新视频只提供首帧蒙版。这里采用项目统一评分，未取得同口径的 CNN 成绩。':k=='matched'?'仅比较两个版本都处理过的 470 帧，按物体等权。':k=='replication'?'来自 DAVIS 训练集的 45 段视频。早期实验已用过这批数据。':'同一批目标等权。历史 CNN 成绩取自 DAVIS 逐目标记录。这批视频已用于早期实验。'
}
menu.onchange=show;show()
</script></html>"""
(root/'Generalization.html').write_text(page.replace('RECORD',json.dumps(raw,separators=(',',':')))+'\n')
