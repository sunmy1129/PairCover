"""A self-contained Chinese reader for the locked results."""

from pathlib import Path
import json, csv, os

OUT = Path(os.environ.get("ROBUST_OUT", Path(__file__).resolve().parent / "results"))


def data(k):
    with (OUT / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


fields = ["sites", "tests", "blocks", "summary", "control_means", "changes", "example"]
vals = {k: data(k) for k in fields}
# Retain historical keys in the raw replication tables only.
for key in ('blocks','summary'):
    for row in vals[key]:
        if row['method']=='rc8':
            row['method']='gene_control'
page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PairCover · 跨队列复现</title>
<style>
:root{--v:#5b3785;--j:#006d60;--ink:#231d33;--sub:#5f596f;--line:#ded9e8}
*{box-sizing:border-box}body{background:#f6f5fa;color:var(--ink);margin:0;font:15px/1.65 system-ui,"PingFang SC",sans-serif}main{max-width:1040px;margin:auto;padding:34px 3% 60px}header{border-top:4px solid var(--v);padding:14px 0}h1{font-size:clamp(24px,4vw,36px);margin:10px 0;line-height:1.32}h2{font-size:20px;margin:0 0 10px}h3{font-size:16px;margin:14px 0 4px}small,p{color:var(--sub)}b,a,strong{color:var(--v)}p{margin:7px 0 14px}.tag{display:flex;gap:10px;flex-wrap:wrap;justify-content:space-between;font-size:13px;font-weight:700;letter-spacing:.7px;color:var(--j)}section{background:white;border-radius:13px;padding:22px;margin-bottom:19px;border:1px solid var(--line)}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:8px 10px;text-align:right;border-bottom:1px solid #ece9f2}th{font-size:13px;color:var(--sub);font-weight:600;border-top:1px solid var(--v)}td:first-child,th:first-child{text-align:left}tr:last-child td{border-bottom:1px solid var(--v)}select{font:inherit;color:var(--ink);padding:5px 10px;background:white;border-radius:7px;border:1px solid #a098b3}.pos,.yes{color:var(--j);font-weight:700}.neg{color:var(--v);font-weight:700}.bars{display:grid;grid-template-columns:minmax(98px,1fr) 4fr 58px;align-items:center;font-variant-numeric:tabular-nums;gap:7px;font-size:14px}.bars div{position:relative;height:15px;background:linear-gradient(90deg,transparent 49.8%,#938ca2 49.8%,#938ca2 50.2%,transparent 50.2%),#f7f6fa}.bars i{position:absolute;top:2px;height:11px}.bars span{text-align:right}.row{display:flex;flex-wrap:wrap;gap:11px 22px;margin-top:16px}.hi{background:#eef8f5}details{margin:9px 0}summary{cursor:pointer;color:var(--v);font-weight:700}.list{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:9px;margin:8px 0}.list div{padding:9px 14px;border-left:2px solid var(--j);background:#f5faf8}.list strong{font-size:24px;font-weight:650;display:block;color:var(--j)}@media(max-width:550px){section{padding:14px}main{padding-top:14px}}@media print{section{break-inside:avoid}body{background:white}main{padding:0}}</style><main>
<header><div class=tag><span>PAIRCOVER</span><span>跨队列复现　·　内部结果核对</span></div><h1>替换相同数量的基因对，哪些信息能提高复现率？</h1><p>每次用 20 份源队列表达谱提名 100 对基因。若某一对在另一研究的全部可测基因对中，绝对 Pearson 相关系数排在前 5%，记为一次命中。保留环节采用 66 个特征，新增环节采用 54 个。</p></header>
<section><h2>四项预设检验</h2><div class=list id=numbers></div><p id=conclusion></p><div class=scroll id=tests></div><p>差值为正表示分步方法较好。命中数用分步方法减对照。损失是相对原始 ridge 少命中的数量，若未减少则为零。损失改善用对照减分步方法。区间为未做多重校正的配对 t 区间。按研究区组枚举符号翻转，在四项检验内用 Holm 校正，单侧门槛为 0.025。</p></section>
<section><h2>逐区组比较</h2><div class=row>
<label>替换数　<select id=budget><option value=natural>自然预算</option><option value=k5>5 对</option><option value=k10>10 对</option><option value=k20>20 对</option></select></label>
<label>对照　<select id=ref></select></label><label>指标　<select id=metric><option value=hits>命中数</option><option value=loss>损失改善</option><option value=strict>前 1% 命中数</option><option value=signed>同向命中数</option><option value=spearman>Spearman 命中数</option></select></label></div>
<p id=diff aria-live=polite></p><div id=bars class=bars></div><p>左侧负值表示对照更好，右侧正值表示分步方法更好。切换选项会同步调整横轴。固定预算与替代指标仅作敏感性分析。</p><div class=scroll id=methods></div></section>
<section><h2>保留环节和新增环节各自贡献多少？</h2><p>与 54 特征对照相比，入选的新基因对完全相同。与 66 特征对照相比，保留的基因对完全相同。下表均为自然预算下每 100 个提名的区组平均值。</p><div id=change class=scroll></div><p id=placebos></p></section>
<section><h2>海马 CA1 实例</h2><p>第一个预先指定的源样本来自 GSE28146，目标为 GSE29378。下面列出分步方法与 ridge 之间所有变动。单次抽样仅用于解释算法。</p><div class=scroll id=example></div></section>
<section><h2>研究范围</h2><p>每组研究双向各抽样 20 次。两组肝组织研究在同一区组内平均。样本、抽样和候选基因对均未当作独立研究。结果描述共表达复现，不能证明功能、调控方向或临床效用。</p><details><summary>查看 GEO 编号、样本和平台</summary><div class=scroll id=sites></div></details><p><a href="https://github.com/sunmy1129/PairCover/blob/b9c07e0/robustrank/PLAN.md">锁定方案</a>　<a href="https://github.com/sunmy1129/PairCover/tree/codex/robust-ranking/robustrank">代码与明细</a></p></section></main><script>
const D=__DATA__, $=s=>document.getElementById(s), f=x=>(+x).toFixed(3), sg=x=>(+x>0?'+':'')+f(x),t=D.tests;
const rules={gene:'45 · 不加辅助库',average:'46 · 加一个均值',mean:'54 · 加九项摘要',full:'66 · 加邻域信息',split:'分步方法',fixed:'固定权重',ridge_order:'等预算 ridge',ridge:'原始 ridge（零替换）',raw_mean:'仅用辅助库均值',both31:'早期双向排序',admit31:'早期新增排序',gene_control:'基因特征对照',core:'25 · 基础',reverse:'反向组合'};
const names={CA1:'海马 CA1',Liver:'肝组织',Adenocarcinoma:'肺腺癌',Uveal:'葡萄膜黑色素瘤',Mammary:'乳腺',Cortex:'大脑皮层',Psoriasis:'银屑病',Glial:'胶质瘤',Melanoma:'黑色素瘤',Lung:'肺部疾病',Endometrium:'子宫内膜',Graft:'移植肾',Mucosa:'结肠黏膜'};
function table(k,headers,items){$(k).innerHTML='<table><thead><tr>'+headers.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+items.map(row=>'<tr'+(row[0]=='分步方法'?' class=hi':'')+'>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
$('numbers').innerHTML=[['新研究对',D.sites.length],['表达谱',D.sites.reduce((a,b)=>a+(+b.n_a)+(+b.n_b),0)],['分析区组',t[0].n],['通过校正',t.filter(v=>+v.holm<=.025).length+' / 4']].map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join('');
$('conclusion').textContent=+t[2].holm<=.025?'在相同新增名单下，保留环节的邻域信息通过了预设检验。':'在相同新增名单下，保留环节的邻域信息未通过预设检验。均值差异不能单独证明该组件有效。';
table('tests',['对照','指标','差值','95% 区间','正 / 平 / 负','校正 P','判定'],t.map(x=>[rules[x.ref],x.metric=='hits'?'命中数':'损失改善',sg(x.mean),f(x.lower)+' 至 '+f(x.upper),[x.positive,x.tied,x.negative].join(' / '),(+x.holm).toFixed(5),+x.holm<=.025?'<span class=yes>通过</span>':'未通过']));
for(const [k,v] of Object.entries(rules))if(k!='split')$('ref').add(new Option(v,k));$('ref').value='mean';
function draw(){
 const b=$('budget').value,m=$('metric').value,c=$('ref').value,r=D.blocks.filter(x=>x.budget==b);
 let series=r.filter(x=>x.method=='split').map(x=>[names[x.block]||x.block,(m=='loss'?-1:1)*(x[m]-r.find(y=>y.block==x.block&&y.method==c)[m])]).sort((a,b)=>b[1]-a[1]);
 let avg=series.reduce((a,v)=>a+v[1],0)/series.length,scale=Math.max(.001,...series.map(v=>Math.abs(v[1])));
 $('diff').textContent='区组平均差值 '+sg(avg)+'　·　'+series.filter(v=>v[1]>1e-10).length+' 个区组为正';
 $('bars').innerHTML=series.map(([k,v])=>'<label>'+k+'</label><div><i style="background:'+(v>=0?'var(--j)':'var(--v)')+';left:'+(50+Math.min(0,49*v/scale))+'%;width:'+Math.abs(49*v/scale)+'%"></i></div><span class='+(v>=0?'pos':'neg')+'>'+sg(v)+'</span>').join('');
 table('methods',['方法','替换数','命中','损失','低于 ridge','同向命中','Spearman'],D.summary.filter(x=>x.budget==b&&['split',c,'gene','average','full','mean','fixed','ridge'].includes(x.method)).map(x=>[rules[x.method],f(x.k),f(x.hits),f(x.loss),(100*x.harm).toFixed(1)+'%',f(x.signed),f(x.spearman)]));
}
['ref','metric','budget'].forEach(k=>$(k).onchange=draw);draw();
table('change',['对照','保留变化','新增变化','命中增加','命中损失','净变化'],D.changes.filter(x=>rules[x.ref]).map(x=>[rules[x.ref],f(x.inside),f(x.outside),f(x.gained),f(x.lost),sg(x.difference)]));
$('placebos').textContent='在三个打乱邻域特征并重新训练的对照中，分步方法的命中差值分别为 '+D.control_means.map(x=>sg(x.delta)).join('、')+'。这是探索性检查。';
table('example',['基因对','决策','目标名次','可测对数','命中'],D.example.filter(x=>x.ridge!=x.split).map(x=>[x.gene_1+' · '+x.gene_2,x.split=='True'?'新增':'移出',x.rank,x.eligible,x.hit=='True'?'是':'否']));
table('sites',['研究','队列 A','队列 B','样本数','平台 A','平台 B'],D.sites.map(x=>[x.site,x.first,x.second,x.n_a+' / '+x.n_b,x.platform_a,x.platform_b]));
</script></html>"""
(OUT / "report.html").write_text(
    page.replace(
        "__DATA__",
        json.dumps(vals, ensure_ascii=False, separators=(",", ":")).replace(
            "<", "\\\\u003c"
        ),
    )
)
