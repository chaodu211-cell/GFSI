"""从原始文件到顶、底信号，一次算完（约 3 秒）。"""
import json

import pandas as pd

from . import breadth, components, features, index, loaders, signals
from . import config as C
from .config import OUT, ROOT

SIGNALS, RECORD = ROOT / "data" / "signals.csv", ROOT / "data" / "record.csv"
KINDS = {"底": "底部信号", "再报底": "再报底", "顶": "顶部预警"}      # strategy- 按这几个名字读 output/web/signals.csv


def compute(write_breadth=False):
    if write_breadth:
        breadth.sp(write=True)
    X, meta = components.build()
    Z = index.zscore(X)
    F = features.build(Z)
    parts, fam, R = signals.fragility(F)
    W = signals.weakness(F)
    return dict(X=X, meta=meta, Z=Z, G=index.gfsi(Z), share=index.css_share(Z), F=F, parts=parts, fam=fam, R=R, W=W, T=signals.table(F, R, W))


def ny():
    return pd.Timestamp.now(tz="America/New_York").tz_localize(None)


def through(T):
    """信号算到哪天为止可以用：已经收盘定盘（纽约 17 点以后），GFSI 分位有当天的数，成分股宽度和隐含相关性也有当天的数。
    后两样到第二天凌晨 1 点还没来就不再等，按最近的数算，赶在策略盘前读取之前。"""
    gauge, late = loaders.gauge_pct().index, [loaders.breadth_cache("sp").index, loaders.cb("COR3M").index]
    for d in T.index[::-1]:
        if (d < ny().normalize() or ny().hour >= 17) and d in gauge and (all(d in x for x in late) or ny() >= d + pd.Timedelta(hours=25)):
            return d


def log(b):
    """data/signals.csv：FROZEN 及以前是冻结的回算，之后每出一个新信号追加一行，写下来就不改、不删。顶亮几天就记几行。
    「实盘」：下一个收盘之前就写下了，来得及用；「补记」：漏跑之后补的，来不及用。返回新追加的行。"""
    T, S = b["T"], pd.read_csv(SIGNALS)
    have, end = set(zip(S.date, S.kind)), through(T)
    new = [dict(date=d.strftime("%Y-%m-%d"), kind=k, why=w, close=round(float(T.close[d]), 2), how="实盘" if d == T.index[-1] else "补记", written_ny=ny().strftime("%Y-%m-%d %H:%M"))
           for d, k, w in signals.events(T) if pd.Timestamp(C.FROZEN) < d <= end and (d.strftime("%Y-%m-%d"), k) not in have]
    if new:
        pd.DataFrame(new).to_csv(SIGNALS, mode="a", header=False, index=False)
    return new


def record(b):
    """每个交易日收盘后第一次算齐的读数记一行，以后不改。规则是看过历史才定的，只有这份记录能检验它。"""
    day = through(b["T"])
    if RECORD.exists() and day.strftime("%Y-%m-%d") <= pd.read_csv(RECORD).date.iloc[-1]:
        return
    r, f = b["T"].loc[day], lambda x, n: round(float(x), n)
    row = dict(date=day.strftime("%Y-%m-%d"), nasdaq=f(r.close, 1), dd_pct=f(r.dd * 100, 1), r20_pct=f(r.r20 * 100, 1), gfsi_pct3y=r.gfsi, below20=r.below20, cor3m_pct3y=r.cor3m, votes=int(r.votes), ma200_ok=int(r.rising),
               qqq_dd_pct=f(r.qqq_dd * 100, 1), weak=f(r.weak, 1), fragility=r.fragility, y2_63d=r.y2_63, top=int(r.top), bottom=int(r.bottom), again=int(r.again), written_ny=ny().strftime("%Y-%m-%d %H:%M"))
    pd.DataFrame([row]).to_csv(RECORD, mode="a", header=not RECORD.exists(), index=False)


def write(b):
    """落盘给网页和策略读的三个文件。只有收盘价和算出来的分位、分数，没有原始行情。
    signals.csv：每个底、再报底和每个顶亮着的日子；model.csv：每天的条件读数；status.json：今天离信号还差什么，through 是信号算到哪天。"""
    T, S = b["T"], pd.read_csv(SIGNALS)
    S.assign(kind=S.kind.map(KINDS))[S.date >= "2007"][["date", "kind", "why", "close", "how"]].to_csv(OUT / "web" / "signals.csv", index=False)
    d = pd.DataFrame({"nasdaq": T.close.round(2), "dd_pct": (T.dd * 100).round(2), "r20_pct": (T.r20 * 100).round(2), "gfsi_pct3y": T.gfsi, "below20": T.below20, "cor3m_pct3y": T.cor3m, "second": T.second,
                      "ma200_ok": T.rising.astype(int), "qqq_dd_pct": (T.qqq_dd * 100).round(2), "weak": T.weak.round(1), "fragility": T.fragility, "y2_63d": T.y2_63})[C.PAGE_FROM:]
    d.to_csv(OUT / "web" / "model.csv", index_label="date")
    (OUT / "web" / "status.json").write_text(json.dumps(status(b), ensure_ascii=False, indent=1))


def streak(cond):
    """到最后一天为止，连续成立了几天。"""
    x = cond.to_numpy()[::-1]
    return len(x) if x.all() else int(x.argmin())


def status(b):
    T = b["T"][:through(b["T"])]
    n, r = len(T) - 1, T.iloc[-1]
    f = lambda x, k=1: None if pd.isna(x) else round(float(x), k)
    ymd = lambda i: T.index[i].strftime("%Y-%m-%d")
    t, (bots, b0) = signals.tops(T), signals.bottoms(T)
    t0, lit = t["利率"][-1], sorted(t["宽度"] + t["利率"])[-1]
    ref = bots[-1][0]
    return dict(through=ymd(-1), date=ymd(-1), nasdaq=f(r.close), dd=f(r.dd * 100), r20=f(r.r20 * 100),
                top=dict(fired=bool(r.top), last=ymd(lit), hold_left=max(0, C.TOP_HOLD - (n - lit)),
                         breadth=dict(fired=bool(r.wide), high=bool(r.high), qqq_dd=f(r.qqq_dd * 100), weak=f(r.weak), days=streak(T.high & (T.weak >= C.WEAK))),
                         rate=dict(fired=bool(r.rate), near=bool(r.near), fragility=f(r.fragility), y2_63=f(r.y2_63, 2), days=streak(T.near & T.fragile & T.rates), cool_left=max(0, C.RATE_COOL - (n - t0) + 1)),
                         aspects={k: f(v, 0) for k, v in b["fam"].loc[T.index[-1]].items()}),
                bottom=dict(fired=bool(r.bottom), again=bool(r.again), votes=int(r.votes), today={k: f(r[k]) for k in signals.GAUGES}, high10={k: f(r[k + "_10d"]) for k in signals.GAUGES}, r20=f(r.r20 * 100), rising=bool(r.rising),
                            last=ymd(ref), last_kind=bots[-1][1], last_close=f(T.close.iloc[ref]), last_age=n - ref, last_hit=ymd(b0), cool_left=max(0, C.BOTTOM_COOL - (n - b0) + 1)))
