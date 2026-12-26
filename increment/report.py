"""Generate a self-contained Chinese reader for the published tables."""

from pathlib import Path
from html import escape
import os
import pandas as pd

root = Path(__file__).resolve().parent
out = Path(os.getenv("INCREMENT_OUT", root / "results"))


def load(prefix):
    files = [
        "studies" if prefix == "external" else "follow_studies",
        prefix + "_means",
        prefix + ("_studies" if prefix == "external" else "_pairs"),
        prefix + "_tests",
    ]
    r, m, p, t = [pd.read_csv(out / (n + ".csv")) for n in files]
    return (
        r,
        m.set_index(["budget", "model"]),
        p.set_index(["budget", "model", "project"]),
        t.set_index("endpoint"),
    )


data = [load(x) for x in ("external", "follow")]


def row(name, source, target, f, x):
    def effect(value):
        tag = "up" if value > 1e-7 else "down" if value < -1e-7 else ""
        return f'<td class="{tag}">{value:+.3f}</td>'

    return (
        f"<tr><th>{escape(name)}<small>{source} ↔ {target}</small></th><td>{x.quota:.2f}</td><td>{f.hits:.3f}</td><td>{x.hits:.3f}</td>"
        + effect(x.hits - f.hits)
        + f"<td>{f.shortfall:.4f}</td><td>{x.shortfall:.4f}</td>"
        + effect(f.shortfall - x.shortfall)
        + "</tr>"
    )


def panel(tag, j):
    studies, means, perf, tests = data[j]
    left, right = [("simple", "admission"), ("fixed", "recruit")][j]
    a, b = means.loc[tag, right], means.loc[tag, left]
    name = ["新增 20 项基因测量", "仅学习新基因对的补入顺序"][j]
    comp = ["25 项基础特征", "固定权重"][j]
    rule = [
        "两种模型都用相同的 59 组历史数据训练。保留名单相同，仅补入时使用的输入特征不同。",
        "保留固定权重选中的原有基因对，其他位置改用 31 组历史研究训练的排序。",
    ][j]
    grouping = ["两组肌肉研究", "鼻腔和支气管研究"][j]
    description = f"{grouping}合并计权，每组研究正反两向各抽样 20 次。"
    p = tests.loc["hits"]
    sub = (
        f"主检验单侧 P = {p.one_sided:.5f}，阈值为 0.025。命中数提高、持平和降低的研究组分别为 {p.positive}、{p.tied} 和 {p.negative} 组。"
        if tag == "natural"
        else "固定名额为预设敏感性分析，只作描述性比较。"
    )
    lines = [row("11 组等权均值", "双向", "汇总", b, a)]
    for r in studies.itertuples():
        lines.append(
            row(
                r.project,
                r.first,
                r.second,
                perf.loc[tag, left, r.project],
                perf.loc[tag, right, r.project],
            )
        )
    assert abs(a.retained - b.retained) < 1e-9
    desc = ""
    if j == 1:
        comp2 = [
            ("ridge_in", "按 ridge 顺序补入"),
            ("fixed", "固定权重"),
            ("recruit", "仅学习补入"),
            ("retention", "仅学习保留"),
            ("both", "同时学习两步"),
            ("simple_in", "基础模型，固定保留"),
            ("extended_in", "增加特征，固定保留"),
            ("simple", "基础重训模型"),
            ("admission", "增加 20 项特征"),
        ]
        extra = []
        for key, label in comp2:
            r0 = means.loc[tag, key]
            extra.append(
                f"<tr><th>{label}</th><td>{r0.hits:.3f}</td><td>{r0.new_hits:.3f}</td><td>{r0.shortfall:.4f}</td><td>{r0.below:.1%}</td></tr>"
            )
        desc = f"""<h3>同一名额下的其他对照</h3><div class="scroll"><table><thead><tr><th>决策</th><th>命中数</th><th>补入命中数</th><th>损失</th><th>低于 ridge</th></tr></thead><tbody>{''.join(extra)}</tbody></table></div>"""
        if tag == "natural":
            desc += "<p>第 2 项检验相对按 ridge 顺序补入的 P = 0.03027，未通过。第 3 项相对固定权重的损失降幅只作描述，按顺序校正后 P = 0.03027。其他模型的均值用于比较，不能推断最优方法。</p>"
    return f"""<section class="s{tag}"><h2>实验 {j+1}　{name}</h2>
    <p>对照为{comp}。{rule}{description}</p><p class="sub">{sub}</p>
    <div class="cards"><div>平均替换数<b>{a.quota:.2f}</b>每份清单 100 对</div>
    <div>新增命中<b>{a.hits-b.hits:+.3f}</b>实验减对照</div>
    <div>避免的损失<b>{b.shortfall-a.shortfall:+.3f}</b>对照减实验</div>
    <div>低于 ridge 的比例<b>{a.below:.1%}</b>对照为 {b.below:.1%}</div></div>
    <p>原有基因对的命中差为 0。新补入的基因对平均命中 {a.new_hits:.3f} 对，对照为 {b.new_hits:.3f} 对。</p>
    <div class="scroll"><table aria-label="{name}"><thead><tr><th>队列与来源</th><th>替换数</th><th>对照命中</th><th>实验命中</th><th>命中差</th><th>对照损失</th><th>实验损失</th><th>避免的损失</th></tr></thead><tbody>{''.join(lines)}</tbody></table></div>{desc}</section>"""


opts = {"natural": "实际匹配", "5": "5 对", "10": "10 对", "20": "20 对"}
controls = "".join(
    f'<input type="radio" name="k" id="k{k}" {"checked" if k=="natural" else ""}><label for="k{k}">{v}</label>'
    for k, v in opts.items()
)
css = "".join(f"#k{k}:checked ~ .s{k}" + "{display:block}" for k in opts)
page = (
    """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PairCover · 等预算比较</title><style>
*{box-sizing:border-box}body{background:#faf9fd;color:#272136;margin:0 auto;max-width:1120px;padding:2.8vw 3vw;font:15px/1.62 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header{color:#65418e;letter-spacing:.08em;font-weight:700}h1{line-height:1.25;font-size:clamp(24px,3.5vw,36px);margin:.45em 0}p{color:#554d63}input{position:absolute;opacity:0}label{display:inline-block;border:1px solid #d4cede;background:white;cursor:pointer;font-weight:600;padding:.38em 1.3em;margin:.25em .3em .25em 0;border-radius:2em}input:focus-visible+label{outline:3px solid #2a8d82}input:checked+label{background:#593c83;color:white}
section{display:none}section+section{margin-top:22px}h2{font-size:20px;color:#503976;margin:22px 0 8px}.sub{background:#efebf6;border-left:3px solid #65418e;padding:.8em 1em}.sub{font-weight:600;color:#533879}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.cards div{padding:16px;background:#fff;border:1px solid #e9e6ef;border-radius:9px;font-size:13px}b{display:block;font-size:28px;line-height:1.5;color:#006f60}.scroll{overflow:auto;border:1px solid #e6e2ed;border-radius:9px}table{border-collapse:collapse;width:100%;background:white;white-space:nowrap;text-align:right}tr{border-bottom:1px solid #ebe8f1}th,td{padding:9px 12px}th:first-child{text-align:left}small{display:block;color:#6a6474;font-weight:400}thead,tfoot{color:white;background:#4f386a}table[aria-label] tbody tr:first-child{background:#eee9f6;font-weight:700}tr:hover td{background:#f5f4fa}.up{color:#006f60;font-weight:700}.down{color:#67428c;font-weight:700}footer{font-size:13px;color:#655e72;margin-top:20px}@media(max-width:760px){.cards{grid-template-columns:1fr 1fr}label{padding:.4em .7em}.cards div{padding:10px}table{font-size:13px}}@media print{body{padding:0;font-size:11px}label{display:none}th,td{padding:4px}.scroll{overflow:visible}}
"""
    + css
    + """</style>
<header>PAIRCOVER　/　0.4.0rc8</header>
<h1>保留相同的基因对，换一种补入顺序有用吗？</h1>
<p>两轮研究使用不同队列，分别检验两个问题。每轮包含 12 组 GEO 配对。每次从 20 份来源表达谱中选取 300 个基因。提名的基因对进入目标队列绝对相关性前 5% 计为命中。损失是每次抽样比 ridge 少的命中数，超过 ridge 时记为零。命中差和避免的损失均以正值表示改善。</p>
<p>切换两轮实验的替换名额。实际匹配沿用固定权重相对于 ridge 的替换数。</p>
"""
    + controls
    + "".join(panel(k, j) for k in opts for j in range(2))
    + """<footer>独立统计单位为研究组。两次检验序列分别控制错误率。实验一的首项检验未通过。实验二源自事后分析，并另行锁定研究方案。两个实验的效应不可直接合并。供体重叠不能完全排除，相关性复现不能证明生物机制。<br>方案与清单　e8d1073 · 660b9c9 · 3d59857　/　943767a · 4c6b7e8<br>数据来自 increment/results，差值用未舍入数据计算。</footer></html>"""
)
assert (
    page.count("<tr>") == 152
    and page.count("<section ") == 8
    and page.count('type="radio"') == 4
)
(out / "report.html").write_text(page, encoding="utf-8")
