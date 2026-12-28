"""Build a self-contained English report with a browser-based class explorer."""
from pathlib import Path
import json,csv
root=Path(__file__).resolve().parent
b=root/'imagenet/6.3/evaluation'
e=root/'imagenet/extension/evaluation'
def read(f):return json.loads(f.read_text(encoding='utf8'))
base=read(b/'summary.json')
splits={s:read(e/(s+'-summary.json')) for s in ['dev','test','valid']}
names=read(b/'classes.json')
classes={}
for s in splits:
    counts=[[0]*4 for _ in names]
    with (e/(s+'-predictions.csv')).open() as f:
        for row in csv.DictReader(f):
            y=row['true_class']
            for j,k in enumerate(('original63','independent','dense','resnet18')):
                counts[int(y)][j]+=row[k+'_1']==y
    classes[s]=counts
table=[]
for key,name in [('hl','Local 6.3'),('published','Published 6.3'),('alexnet','AlexNet V1'),('resnet18','ResNet-18 V1')]:
    row='<tr><th>'+name+'</th>'
    for s in ['valid','v2']:
        a=base[s]['models'][key]
        row+=f"<td>{a['top1']:,}</td><td>{a['top1_pct']:.3f}%</td><td>{a['top5_pct']:.3f}%</td>"
    table.append(row+'</tr>')
template=r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Heuristic Learning on ImageNet</title>
<style>
body{background:#f2f6f6;color:#122f40;font:16px/1.6 system-ui,sans-serif;margin:0;font-variant-numeric:tabular-nums}
main{max-width:1020px;margin:30px auto;padding:0 14px}section,header{background:white;border:1px solid #d5e2e1;border-radius:15px;padding:26px 32px;margin-bottom:18px}header{border-top:5px solid #067664}
h1,h2{margin:0 0 .5em;line-height:1.2}h1{font-size:clamp(27px,4vw,44px)}a,strong,small{color:#006a5a}small{letter-spacing:.12em;font-weight:700}p{margin:.8em 0}
section>div{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}
th,td{text-align:right;padding:7px 11px;border-bottom:1px solid #e2ebed}th:first-child{text-align:left}thead{background:#eef3f4}
tr.focus{background:#dff3ee;font-weight:650}select,input{border:1px solid #92adb3;font:inherit;color:inherit;padding:6px 10px;background:white;max-width:100%;border-radius:6px;box-sizing:border-box}label{display:inline-block;margin:8px 10px 14px 0}
.bar{display:grid;grid-template-columns:125px 1fr 78px;gap:12px;align-items:center;margin:9px 0}.bar b{text-align:right}.bar i{height:12px;background:#edf2f3}.bar span{display:block;height:100%;background:#047467}
.muted{font-size:14px;color:#466271}#rows{max-height:380px}#rows thead{position:sticky;top:0}
@media(max-width:640px){section,header{padding:16px}main{margin:12px auto;padding:0 8px}.bar{font-size:13px;grid-template-columns:104px 1fr 68px;gap:6px}}
</style></head><body><main>
<header><small>IMAGENET / REPLICATION AND EXTENSIONS</small>
<h1>How close did the statistical classifier get to ResNet-18?</h1>
<p>On 50,000 ImageNet validation photos, continuous fusion recovered <strong>1,131 net correct answers</strong> over the original classifier. ResNet-18 still answered 757 more correctly. The score comparison uses the same images and labels throughout.</p>
<div id="bars"></div><p class="muted">Top-1 accuracy on the full validation set. Bars run from 0 to 100%.</p>
<p><a href="results/replication.md">Replication report</a> · <a href="results/extensions.md">Extension report</a> · <a href="results/research-directions.md">Research directions</a> · <a href="REPRODUCE.md">Run the study</a></p></header>
<section><h2>01 / Replicate the original result</h2><p>We evaluated Jiayi Weng's released 6.3 classifier and two TorchVision V1 baselines. The baseline study used the entire V2 collection.</p>
<div><table><thead><tr><th>Model</th><th colspan="3">ImageNet · 50,000</th><th colspan="3">ImageNetV2 · 10,000</th></tr><tr><th></th><th>Correct</th><th>Top-1</th><th>Top-5</th><th>Correct</th><th>Top-1</th><th>Top-5</th></tr></thead><tbody>@@BASE@@</tbody></table></div>
<p>The local 6.3 run reproduced the published ImageNet count within five images. The validation archive included 799 images with exact training-file matches under other labels. The baseline report gives results with these images excluded.</p></section>
<section><h2>02 / Inspect the extensions</h2>
<p>Three views combine two 6.3 statistical discriminants. The fixed rule adds rank bonuses from 6.2. The continuous alternative adds standardized scores from all 1,000 classes. No neural predictions enter either rule.</p>
<label>Evaluation set <select id="split"><option value="valid">ImageNet · 50,000</option><option value="test">V2 holdout · 8,000</option><option value="dev">V2 development · 2,000</option></select></label>
<div><table><thead><tr><th>Method</th><th>Top-1 hits</th><th>Top-1</th><th>Top-5</th><th>Change vs 6.3 (pp)</th></tr></thead><tbody id="methods"></tbody></table></div>
<p class="muted">The bottom six methods use the known class distribution of the entire batch. Their scores do not describe single-image use. Development data informed model selection.</p>
<h3>Paired changes</h3><div><table><thead><tr><th>Comparison</th><th>Gained</th><th>Lost</th><th>Net</th><th>Difference (pp)</th><th>95% interval</th></tr></thead><tbody id="pairs"></tbody></table></div>
<p class="muted">Paired class bootstrap with 10,000 resamples. The intervals are conditional on the selected rules and predictions.</p></section>
<section><h2>03 / Explore individual classes</h2>
<p id="denom"></p><label>Class name or ID <input id="filter" type="search" placeholder="Try goldfish or 1"></label>
<label>Order <select id="order"><option value="id">Class ID</option><option value="gain">Largest gain vs 6.3</option><option value="loss">Largest loss vs 6.3</option></select></label>
<div id="rows"><table><thead><tr><th>Class</th><th>6.3</th><th>Fixed</th><th>Continuous</th><th>ResNet-18</th><th>Continuous minus 6.3</th></tr></thead><tbody id="byClass"></tbody></table></div></section>
<section><h2>04 / What remains open</h2>
<p>The strongest single-image result still falls short of ResNet-18. The study used about 186.64 MiB of parameter files, multiple statistical models, an additional development set, a stretched view and cached projections. The original 64 MiB and H200 latency targets were outside this experiment.</p>
<p>Future work could examine ambiguous regions, fit discriminants for frequently confused classes and rebuild the feature representation with access to the full training data. These hypotheses still need independent evaluation.</p>
<p class="muted">Independent replication of <a href="https://github.com/Trinkle23897/beating-neural-nets">Beating Neural Nets with Code</a> · upstream revision aac624e3ac36</p></section>
</main><script>
const metrics=@@SCORES@@,classes=@@COUNTS@@,names=@@NAMES@@;
const $=id=>document.getElementById(id);
const methods={original63:'Original 6.3',resnet18:'ResNet-18 V1',archive62:'Published 6.2',fresh62:'Local 6.2',float63:'Skip rounding',base62:'Original view + 6.2',sal_single:'Salient crop only',views_single:'Three views',views_both:'Three views + two heads',independent_archive:'Fixed with published ranks',independent:'Fixed rank bonuses',two_views:'Two-view alternative',dense:'Continuous fusion',balanced_soft:'Batch · soft',balanced_ipf:'Batch · fixed',two_balanced_ipf:'Batch · two views',dense_balanced_ipf:'Batch · continuous',rank_prior_independent:'Batch · rank-only fixed',rank_prior_resnet18:'Batch · rank-only ResNet'};
const row=(a,on=false)=>'<tr class="'+(on?'focus':'')+'"><th>'+a[0]+'</th>'+a.slice(1).map(x=>'<td>'+x+'</td>').join('')+'</tr>';
const pp=x=>(x>0?'+':'')+x.toFixed(4);
$('bars').innerHTML=['original63','independent','dense','resnet18'].map((k,i)=>{let t=metrics.valid.accuracy[k].top1;return '<div class="bar"><div>'+['Original 6.3','Fixed rule','Continuous','ResNet-18'][i]+'</div><i><span style="width:'+t+'%;background:'+['#889aa5','#42978a','#046c59','#254a70'][i]+'"></span></i><b>'+t.toFixed(3)+'%</b></div>'}).join('');
function show(){
 const s=$('split').value,m=metrics[s],a=m.accuracy;
 $('methods').innerHTML=Object.entries(methods).map(([k,name])=>row([name,a[k].n1.toLocaleString('en-US'),a[k].top1.toFixed(4)+'%',a[k].top5.toFixed(4)+'%',pp(a[k].top1-a.original63.top1)],k==='dense'||k==='independent')).join('');
 $('pairs').innerHTML=['independent__original63','dense__original63','dense__resnet18','dense__independent'].map(k=>{const p=m.paired[k];return row([k.split('__').map(x=>methods[x]).join(' vs '),p.gained,p.lost,p.net,pp(p.pp),p.ci95_pp.map(x=>x.toFixed(2)).join(' to ')])}).join('');
 $('denom').textContent='Correct first choices out of '+(m.n/1000)+' images per class. The last column counts the change in hits.';
 const q=$('filter').value.trim().toLowerCase(),o=$('order').value;
 const ids=names.map((n,i)=>i).filter(i=>String(i)===q||names[i].toLowerCase().includes(q));
 const diff=i=>classes[s][i][2]-classes[s][i][0];
 if(o!=='id')ids.sort((i,j)=>(diff(i)-diff(j))*(o==='gain'?-1:1));
 $('byClass').innerHTML=ids.map(i=>row([i+' · '+names[i],...classes[s][i],diff(i)])).join('');
 $('rows').scrollTop=0;
}
for(const k of ['split','order','filter'])$(k).oninput=show;show();
</script></body></html>"""
html=template.replace('@@BASE@@',''.join(table))
for marker,data in [('SCORES',splits),('COUNTS',classes),('NAMES',names)]:
    html=html.replace('@@'+marker+'@@',json.dumps(data,separators=(',',':')).replace('</','<\\/'))
(root/'index.html').write_text(html,encoding='utf8',newline='\n')
