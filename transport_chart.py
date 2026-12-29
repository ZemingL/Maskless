"""Render only recorded scores, allowing each video to be inspected separately."""
import json
from pathlib import Path

result=json.loads(Path('results/transport/summary.json').read_text())
html="""<!doctype html>
<html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;font:14px/1.45 var(--font-sans,system-ui);color:var(--foreground,CanvasText)}
header,nav{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
header{margin-bottom:10px}nav{gap:4px}
select,button{padding:6px 9px;font:inherit;font-size:13px;border-radius:7px;background:transparent;color:inherit;border:1px solid var(--border,#8886)}
button{cursor:pointer}button[aria-pressed=true]{font-weight:650;outline:1px solid var(--chart-1,#168578)}
small,footer{font-size:12px;color:var(--muted-foreground,GrayText)}
section{display:grid;align-items:center;grid-template-columns:143px 1fr 47px;gap:8px;height:34px}
.track{background:color-mix(in srgb,currentColor 7%,transparent);height:13px;border-radius:3px;position:relative;overflow:hidden}
.track:after{content:'';position:absolute;inset:0 auto 0 50%;border-left:1px dashed color-mix(in srgb,currentColor 40%,transparent)}
.track div{height:100%;border-radius:3px}
output{font:13px var(--font-mono,monospace);font-variant-numeric:tabular-nums;text-align:right}
section:first-of-type{font-weight:700}
footer{margin-top:8px;padding-top:8px;border-top:1px solid var(--border,#8887)}
aside{font-size:13px;display:flex;align-items:center;gap:12px;margin:8px 0 6px}
@media(max-width:460px){section{grid-template-columns:129px 1fr 40px;gap:5px;font-size:13px}}
</style>
<header><select id="pick" aria-label="视频范围"></select><nav id="nav"></nav></header>
<aside><b id="scope"></b><small>分数越高越好，虚线为 50</small></aside>
<main id="rows"></main><footer id="hint"></footer>
<script>
const data=DATA,byId=id=>document.getElementById(id),pick=byId('pick')
const labels={Vote:'图块投票',Appearance:'仅外观与位置',Differential:'手写光流',DIS:'原版 DIS',OSMN:'OSMN',OSVOS:'OSVOS'}
const sizes={Vote:1270,Appearance:818,Differential:1287,DIS:990}
const colors={Vote:'var(--chart-1,#287bcc)',Differential:'var(--chart-2,#068c82)',DIS:'var(--chart-3,#e78e29)'}
for(const [k,t] of [['validation','完整验证集 · 30 段'],['replication','另 45 段视频'],['excluding_pilot','去掉 3 段开发视频'],...Object.keys(data.validation.per_video.Vote).map(n=>[n,'单段 / '+n])])pick.add(new Option(t,k))
let metric='JF'
for(const [m,t] of [['JF','J&F 综合'],['J','J 区域'],['F','F 轮廓']]){
 const b=document.createElement('button');b.textContent=t;b.dataset.key=m;b.onclick=()=>{metric=m;draw()};byId('nav').append(b)
}
function draw(){
 const single=!data[pick.value],s=single?data.validation:data[pick.value]
 if(single)metric='JF'
 for(const b of byId('nav').children){b.disabled=single&&b.dataset.key!='JF';b.setAttribute('aria-pressed',b.dataset.key==metric)}
 byId('scope').textContent=single?pick.value:s.videos+' 段 · '+s.objects+' 个目标'
 byId('rows').replaceChildren()
 for(const k of ['Vote','Appearance','Differential','DIS','OSMN','OSVOS']){
  if(!s.metrics[k])continue
  const v=single?s.per_video[k][pick.value]:s.metrics[k][metric],bar=document.createElement('section')
  const color=colors[k]||'color-mix(in srgb,currentColor 43%,transparent)'
  bar.innerHTML='<span>'+labels[k]+(sizes[k]?' <small>'+sizes[k]+' B</small>':'')+'</span><div class="track"><div style="width:'+v+'%;background:'+color+'"></div></div><output>'+v.toFixed(2)+'</output>'
  byId('rows').append(bar)
 }
 byId('hint').textContent=pick.value=='replication'?'这 45 段只比较图块投票与原版 DIS。两版使用同一首帧标注。':'DAVIS 2017，按目标等权。CNN 分数来自官方记录。字节仅计 Python 源码，首两项不计算光流。'
}
pick.onchange=draw;draw()
</script></html>"""
Path('Transport.html').write_text(html.replace('DATA',json.dumps(result,separators=(',',':')))+'\n')
