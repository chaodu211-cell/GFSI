"""把 output/web 里的结果填进模板，生成 _site/index.html。只有两块：走势图和预警机制。"""
import html
import json

import pandas as pd

from . import config as C
from .config import OUT, ROOT, SITE
from .signals import FRAGILITY, WEAKNESS

e = html.escape
md = lambda d: f"{int(d[5:7])} 月 {int(d[8:10])} 日"
minus = lambda s: s.replace("-", "−")
pct = lambda x: "—" if x is None else minus(f"{x:+.1f}%")
num = lambda x, n=0: "—" if x is None else minus(f"{x:.{n}f}")


def headline(s):
    if s["top"]["fired"]:
        return f"{md(s['date'])}收盘：顶"
    if s["bottom"]["fired"] or s["bottom"]["again"]:
        return f"{md(s['date'])}收盘：{'再报底' if s['bottom']['again'] else '底'}"
    return "现在没有顶，也没有底"


def rules(rows):
    """条件表：(条件, 门槛, 今天的读数, 到没到)。"""
    return '<table><thead><tr><th>条件</th><th>门槛</th><th class="num">现在</th><th>到了吗</th></tr></thead><tbody>' + "".join(
        f'<tr><td>{e(a)}</td><td>{e(b)}</td><td class="num">{e(c)}</td><td class="{"yes" if ok else "no"}">{"✓ 到了" if ok else "没到"}</td></tr>' for a, b, c, ok in rows) + "</tbody></table>"


def build():
    web = OUT / "web"
    s = json.loads((web / "status.json").read_text())
    M = pd.read_csv(web / "model.csv")
    M = M[M.date <= s["through"]]
    S = pd.read_csv(web / "signals.csv")
    t, b = s["top"], s["bottom"]
    w, r, h, d = t["breadth"], t["rate"], b["high10"], b["today"]
    T = {"headline": headline(s), "css": (ROOT / "web" / "style.css").read_text(encoding="utf8").strip()}
    T["lead"] = (f"数据到 {s['date']} 收盘：纳斯达克 {s['nasdaq']:,.0f}，离一年最高收盘 {abs(s['dd']):.1f}%。最近一次{b['last_kind']}是 {b['last']}（{b['last_close']:,.0f} 点），最近一次顶亮到 {t['last']}。"
                 + (f"顶亮后的 {C.TOP_HOLD} 个空仓日还剩 {t['hold_left']} 天。" if t["hold_left"] else ""))
    T["bottom"] = rules([
        ("GFSI 三年分位，近 10 天最高", f"到 {C.GAUGE}", num(h["gfsi"]), h["gfsi"] >= C.GAUGE),
        ("跌破 20 日线的标普成分股，近 10 天最高", f"到 {C.GAUGE}%", f"{num(h['below20'])}%", h["below20"] >= C.GAUGE),
        ("隐含相关性三年分位，近 10 天最高", f"到 {C.GAUGE}", num(h["cor3m"]), h["cor3m"] >= C.GAUGE),
        ("上面三个量表到门槛的个数", f"至少 {C.VOTES} 个", f"{b['votes']} 个", b["votes"] >= C.VOTES),
        ("纳斯达克 20 个交易日跌幅", f"{C.FALL * 100:.0f}% 以上", pct(b["r20"]), b["r20"] <= -C.FALL * 100),
        ("200 日均线", f"不低于 {C.MA_SLOPE} 个交易日前", "向上" if b["rising"] else "向下", b["rising"]),
        ("离上一轮条件成立或再报", f"超过 {C.BOTTOM_COOL} 个交易日", f"还差 {b['cool_left']} 天" if b["cool_left"] else "已过", not b["cool_left"])])
    chg, (lo, hi) = (s["nasdaq"] / b["last_close"] - 1) * 100, C.AGAIN_GAP
    T["again"] = rules([
        ("离上一次底或再报底", f"{lo} 到 {hi} 个交易日", f"{b['last_age']} 天", lo <= b["last_age"] <= hi),
        ("收盘比上一次报底时", f"再低 {C.AGAIN_DROP:.0%} 以上", pct(chg), chg <= -C.AGAIN_DROP * 100),
        ("当天的 GFSI 三年分位", f"到 {C.AGAIN_GFSI}", num(d["gfsi"]), d["gfsi"] >= C.AGAIN_GFSI),
        ("底的条件（冷却除外）", "当天仍全部成立", f"{b['votes']} 个量表，{pct(b['r20'])}", b["votes"] >= C.VOTES and b["r20"] <= -C.FALL * 100 and b["rising"])])
    T["breadth"] = rules([
        ("QQQ 离一年最高收盘", f"{C.WEAK_NEAR:.0%} 以内", f"{abs(w['qqq_dd']):.1f}%", w["high"]),
        ("宽度背离分", f"到 {C.WEAK}", num(w["weak"], 1), (w["weak"] or 0) >= C.WEAK),
        ("两条同时成立", f"连续 {C.WEAK_DAYS} 个交易日", f"{w['days']} 天", w["days"] >= C.WEAK_DAYS)])
    T["rate"] = rules([
        ("纳斯达克离一年最高收盘", f"{C.NEAR_HIGH:.0%} 以内", f"{abs(s['dd']):.1f}%", r["near"]),
        ("脆弱度", f"到 {C.FRAGILE}", num(r["fragility"], 1), (r["fragility"] or 0) >= C.FRAGILE),
        ("2 年期美债收益率 63 个交易日变化", f"升 {C.RATE_RISE:.2f} 个百分点以上", minus(f"{r['y2_63']:+.2f}"), r["y2_63"] >= C.RATE_RISE),
        ("三条同时成立", f"连续 {C.RATE_DAYS} 个交易日", f"{r['days']} 天", r["days"] >= C.RATE_DAYS),
        ("离上一次利率急升", f"超过 {C.RATE_COOL} 个交易日", f"还差 {r['cool_left']} 天" if r["cool_left"] else "已过", not r["cool_left"])])
    T["weak_items"] = "、".join(WEAKNESS.values())
    T["aspects"] = "、".join(f"{k} {num(t['aspects'].get(k))}" for k in FRAGILITY)
    T["n_again"] = "、".join(S.date[S.kind == "再报底"])
    T["frozen"] = C.FROZEN
    # ---- 图 ----
    whole = lambda x, k=1: [None if v != v else int(round(v * k)) for v in x.astype(float)]
    near = lambda c, x: M[c].where(M[x])
    M["high"], M["near"] = M.qqq_dd_pct >= -C.WEAK_NEAR * 100, M.dd_pct >= -C.NEAR_HIGH * 100
    at = {x: i for i, x in enumerate(M.date)}
    kind = {"底部信号": 1, "再报底": 2, "顶部预警": 0}
    data = dict(d=M.date.str.replace("-", "").astype(int).tolist(), n=whole(M.nasdaq), h=whole(M.dd_pct, 10), r=whole(M.r20_pct, 10), g=whole(M.gfsi_pct3y), s=whole(M.second), b=whole(M.below20), c=whole(M.cor3m_pct3y),
                w=whole(near("weak", "high")), f=whole(near("fragility", "near")), q=whole(M.qqq_dd_pct, 10), y=whole(M.y2_63d, 100),
                sig=[[at[a.date], kind[a.kind], a.why] for a in S.itertuples() if a.date in at], gap=C.SEG_GAP, line=dict(g=C.AGAIN_GFSI, s=C.GAUGE, w=C.WEAK, f=C.FRAGILE))
    T["data"] = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = (ROOT / "web" / "template.html").read_text(encoding="utf8")
    for k, v in T.items():
        assert f"[[{k}]]" in page, k
        page = page.replace(f"[[{k}]]", v)
    assert "[[" not in page.split('id="data"')[0], "模板里还有没填的占位"
    SITE.mkdir(exist_ok=True)
    (SITE / "index.html").write_text(page, encoding="utf8")
    return s
