"""Generate a self-contained Chinese reader for the published tables."""

from pathlib import Path
from html import escape
import os
import pandas as pd

root = Path(__file__).resolve().parent
out = Path(os.getenv("BUDGET_OUT", root / "results"))
studies = pd.read_csv(root / "results/studies.csv")
means = pd.read_csv(out / "means.csv").set_index(["budget", "model"])
perf = pd.read_csv(out / "performance.csv").set_index(["budget", "model", "project"])
tests = pd.read_csv(out / "tests.csv").set_index("endpoint")
p1, p2 = tests.loc["hits", "one_sided"], tests.loc["shortfall", "one_sided"]
decision = "两项均通过预设检验" if max(p1, p2) <= 0.025 else "未通过预设联合检验"


def row(name, source, target, f, x):
    def effect(value):
        tag = "up" if value > 1e-7 else "down" if value < -1e-7 else ""
        return f'<td class="{tag}">{value:+.3f}</td>'

    return (
        f"<tr><th>{escape(name)}<small>{source} → {target}</small></th><td>{x.changes:.2f}</td><td>{f.hits:.3f}</td><td>{x.hits:.3f}</td>"
        + effect(x.hits - f.hits)
        + f"<td>{f.shortfall:.3f}</td><td>{x.shortfall:.3f}</td>"
        + effect(f.shortfall - x.shortfall)
        + "</tr>"
    )


def panel(tag):
    a = means.loc[tag, "proposed"]
    b = means.loc[tag, "fixed"]
    sub = (
        f"主分析 · {decision}。两项单侧精确 P 值依次为 {p1:.5f} 和 {p2:.5f}，均须 ≤ 0.025。"
        if tag == "natural"
        else "预设敏感性分析 · 固定权重和 PairCover 均按此名额重新选取。此处只报告描述性结果。"
    )
    lines = [row("研究均值", "等权", "汇总", b, a)]
    for r in studies.itertuples():
        lines.append(
            row(
                r.project,
                r.source,
                r.target,
                perf.loc[tag, "fixed", r.project],
                perf.loc[tag, "proposed", r.project],
            )
        )
    return f"""<section class="s{tag}"><p class="sub">{sub}</p>
    <div class="cards"><div>平均替换数<b>{a.changes:.2f}</b>每份清单 100 对</div>
    <div>命中差<b>{a.hits-b.hits:+.3f}</b>PairCover 减固定权重</div>
    <div>减少的损失<b>{b.shortfall-a.shortfall:+.3f}</b>固定权重减 PairCover</div>
    <div>低于 ridge 的比例<b>{a.below:.1%}</b>固定权重为 {b.below:.1%}</div></div>
    <p>命中差中，保留原有基因对贡献 {a.retained_hits-b.retained_hits:+.3f}，新引入基因对贡献 {a.new_hits-b.new_hits:+.3f}。两项差值均以正值表示有利于 PairCover。</p>
    <div class="scroll"><table><thead><tr><th>队列与来源</th><th>替换数</th><th>固定命中</th><th>新命中</th><th>命中差</th><th>固定损失</th><th>新损失</th><th>减少的损失</th></tr></thead><tbody>{''.join(lines)}</tbody></table></div></section>"""


opts = {"natural": "实际匹配", "5": "5 对", "10": "10 对", "20": "20 对"}
controls = "".join(
    f'<input type="radio" name="k" id="k{k}" {"checked" if k=="natural" else ""}><label for="k{k}">{v}</label>'
    for k, v in opts.items()
)
css = "".join(f"#k{k}:checked ~ .s{k}" + "{display:block}" for k in opts)
page = (
    """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PairCover · 等预算比较</title><style>
*{box-sizing:border-box}body{background:#faf9fd;color:#272136;margin:0 auto;max-width:1120px;padding:4.5vw 3vw;font:15px/1.62 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header{color:#65418e;letter-spacing:.08em;font-weight:700}h1{line-height:1.25;font-size:clamp(24px,3.5vw,36px);margin:.45em 0}p{color:#554d63}input{position:absolute;opacity:0}label{display:inline-block;border:1px solid #d4cede;background:white;cursor:pointer;font-weight:600;padding:.38em 1.3em;margin:.25em .3em .25em 0;border-radius:2em}input:focus-visible+label{outline:3px solid #2a8d82}input:checked+label{background:#593c83;color:white}
section{display:none}.sub{font-weight:600;color:#533879}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.cards div{padding:16px;background:#fff;border:1px solid #e9e6ef;border-radius:9px;font-size:13px}b{display:block;font-size:28px;line-height:1.5;color:#006f60}.scroll{overflow:auto;border:1px solid #e6e2ed;border-radius:9px}table{border-collapse:collapse;width:100%;background:white;white-space:nowrap;text-align:right}tr{border-bottom:1px solid #ebe8f1}th,td{padding:9px 12px}th:first-child{text-align:left}small{display:block;color:#6a6474;font-weight:400}thead,tfoot{color:white;background:#4f386a}tbody tr:first-child{background:#eee9f6;font-weight:700}tr:hover td{background:#f5f4fa}.up{color:#006f60;font-weight:700}.down{color:#67428c;font-weight:700}footer{font-size:13px;color:#655e72;margin-top:20px}@media(max-width:760px){.cards{grid-template-columns:1fr 1fr}label{padding:.4em .7em}.cards div{padding:10px}table{font-size:13px}}@media print{body{padding:0;font-size:11px}label{display:none}th,td{padding:4px}.scroll{overflow:visible}}
"""
    + css
    + """</style><header>PAIRCOVER &nbsp; / &nbsp; 0.4.0rc7</header><h1>同样替换名额下，哪些基因对能跨队列复现？</h1>
<p>每组研究抽样 20 次，每次从 20 个来源样本选出 300 个基因。每份清单提名 100 对。进入目标队列绝对相关性前 5% 计为命中。损失是每次抽样比 ridge 少的命中数，超过 ridge 时记为零。表中“新”表示 PairCover。</p>
"""
    + controls
    + "".join(panel(k) for k in opts)
    + """<footer>14 组 GEO 研究等权汇总。实际匹配沿用固定权重相对 ridge 的替换数。重复抽样共享数据，统计推断单位为研究配对。不同队列可能共享供体。复现相关性不等于验证生物机制。<br>方案 7b8bb2f · 样本清单 6233781 · 数据来自 budget/results，显示值经过四舍五入。</footer></html>"""
)
(out / "report.html").write_text(page, encoding="utf-8")
