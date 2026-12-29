"""Generate a standalone comparison using only verified per-object aggregates."""
import json
from pathlib import Path

data=json.loads(Path('results/summary.json').read_text())
sizes={k:Path(v).stat().st_size for k,v in
       [('Motion','motion.py'),('Maskless','track.py'),('NumPy','numpy_only/fused.py')]}
contents="""<!doctype html>
<html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;font:14px/1.45 var(--font-sans,system-ui);color:var(--foreground,CanvasText)}
select,button{font:inherit;color:inherit;background:transparent;border:1px solid var(--border,#8886);border-radius:8px;padding:5px 9px}
button{cursor:pointer;font-size:13px}
button.on{background:var(--secondary,#8882);border-color:var(--ring,#8889);font-weight:650}
header,nav{display:flex;align-items:center;gap:6px;flex-wrap:wrap}header{justify-content:space-between}
nav{margin:8px 0}select{max-width:100%}#buttons{display:flex;gap:4px}
small,footer{font-size:12px;color:var(--muted-foreground,GrayText)}
section{display:grid;align-items:center;grid-template-columns:128px 1fr 48px;gap:8px;height:32px}
strong{font-weight:520;white-space:nowrap;font-size:13px}section:first-of-type strong,section:first-of-type output{font-weight:740}
output{text-align:right;font:13px var(--font-mono,monospace);font-variant-numeric:tabular-nums}
.track{height:13px;background:color-mix(in srgb,currentColor 7%,transparent);position:relative;border-radius:3px;overflow:hidden}
.fill{height:100%;border-radius:3px;background:var(--chart-1,#16816c)}
.mid{position:absolute;inset:0 50% 0 auto;border-left:1px dashed color-mix(in srgb,currentColor 35%,transparent)}
footer{border-top:1px solid var(--border,#8885);padding-top:7px;margin-top:5px;min-height:44px}
@media(max-width:475px){section{grid-template-columns:117px 1fr 40px;gap:5px}header{gap:8px}strong{font-size:12px}}
</style>
<header><select id="set" aria-label="评测范围"></select><div id="buttons"></div></header>
<nav><b id="scope"></b><small id="unit">J&amp;F 满分 100，虚线为 50</small></nav>
<main id="bars"></main>
<footer id="note"></footer>
<script>
const data=PAYLOAD,sizes=SIZES,$=id=>document.getElementById(id)
const selection=$('set'),list=Object.keys(data.follow30.per_video.Motion);
for(const [value,name] of [['follow30','30 段 · 完整验证集'],['follow27','27 段 · 排除早期试验片段'],['replication','45 段 · 新增独立复核'],...list.map(n=>[n,'单段 / '+n])]) selection.add(new Option(name,value))
let metric='JF'
for(const [m,label] of [['JF','J&F 综合'],['J','J 区域'],['F','F 轮廓']]){
 const btn=document.createElement('button');btn.innerText=label;btn.dataset.key=m;btn.onclick=()=>{metric=m;draw()};$('buttons').append(btn)
}
function draw(){
 const idx=selection.value,individual=list.includes(idx),key=individual?'follow30':idx,d=data[key]
 if(individual)metric='JF'
 for(const b of $('buttons').children){b.disabled=individual&&b.dataset.key!='JF';b.className=metric==b.dataset.key?'on':'';b.setAttribute('aria-pressed',b.className=='on')}
 $('scope').innerText=individual?idx:d.videos+' 段视频 · '+d.objects+' 个目标'
 $('unit').innerText=(metric=='JF'?'J&F':metric)+' 满分 100，虚线为 50'
 $('bars').replaceChildren()
 for(const [k,v] of Object.entries(d.metrics)){
   const n=individual?d.per_video[k][idx]:v[metric],label=({Motion:'运动版',Maskless:'首版',NumPy:'纯 NumPy'})[k]||k
   const color=({Motion:'var(--chart-1,#15856d)',Maskless:'var(--chart-2,#6395c9)',NumPy:'var(--chart-3,#aa8d62)'})[k]||'color-mix(in srgb,currentColor 48%,transparent)'
   const row=document.createElement('section')
   row.innerHTML='<strong>'+label+(sizes[k]?' <small>'+sizes[k]+' B</small>':'')+'</strong><div class="track"><div class="fill" style="width:'+n+'%;background:'+color+'"></div><div class="mid"></div></div><output>'+n.toFixed(2)+'</output>'
   $('bars').append(row)
 }
 $('note').innerText=key=='replication'?'两个版本锁定后对比，按目标等权。新增视频来自 DAVIS 2017 训练集，未用于调规则。':(individual?'单段按目标等权，只展示综合分。':key=='follow30'?'探索性比较，含 3 段早期开发视频。':'首版在查看这 27 段前锁定，运动版属于后续探索。')+' CNN 分数来自 DAVIS。字节数仅计源码，首版和运动版使用 OpenCV DIS。'
}
selection.onchange=draw;draw()
</script></html>"""
Path('Compare.html').write_text(contents.replace('PAYLOAD',json.dumps(data,separators=(',',':'))).replace('SIZES',json.dumps(sizes))+'\n')
