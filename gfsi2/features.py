"""把所有输入对齐到纳斯达克综合指数的交易日。第 t 行只用第 t 日当晚已经公布的数据。"""
import numpy as np
import pandas as pd

from . import breadth, loaders
from .components import splice
from .index import css_share, gfsi
from .loaders import aaii, breadth_cache, cb, fr, oas, putcall, yh


def join(new, old):
    """新口径有数之前用旧口径，按头五年重叠期的均值/标准差对齐（后面只取分位，不影响含义）。"""
    o = pd.concat([new, old], axis=1, sort=True).dropna().iloc[:1260]
    if len(o) < 20:
        return new.where(new.notna(), old)
    m, s = o.mean(), o.std()
    z = (old - m.iloc[1]) / s.iloc[1] * s.iloc[0] + m.iloc[0]
    return new.where(new.notna(), z.where(z.index < new.first_valid_index()))


def build(Z):
    ix = yh("IXIC")
    c, cal = ix.close, ix.index

    def al(s, lag=0, limit=10):
        s = s.dropna().sort_index()
        if lag:
            s = s.set_axis(s.index + pd.offsets.BDay(lag))
        s = s[~s.index.duplicated(keep="last")]
        return s.reindex(cal.union(s.index)).ffill(limit=limit).reindex(cal)

    F = pd.DataFrame(index=cal)
    off_low = lambda s, n: s - s.rolling(n).min()
    # ---- 价格 ----
    F["close"] = c
    F["dd"] = c / c.rolling(252, min_periods=200).max() - 1
    q = al(yh("QQQ").close, limit=3)
    F["qqq_dd"] = q / q.rolling(252, min_periods=252).max() - 1
    F["ext200"], F["ext50"] = c / c.rolling(200).mean() - 1, c / c.rolling(50).mean() - 1
    for n in (20, 63, 252):
        F[f"r{n}"] = c / c.shift(n) - 1
    r = np.log(c).diff()
    rv = lambda n: r.rolling(n).std() * np.sqrt(252) * 100
    F["rv_off"], F["rv_accel"] = np.log(rv(21) / rv(21).rolling(126).min()), np.log(rv(21) / rv(63))
    v = ix.volume.replace(0, np.nan)
    F["dist25"] = ((r < -.002) & (v > v.shift(1))).rolling(25).sum().where(v.rolling(25).count() >= 24)
    F["downvol"] = v.where(r < 0, 0).rolling(21).sum() / v.rolling(21).sum()
    # ---- 宽度 ----
    s, f = breadth.sp().reindex(cal).ffill(limit=2), breadth_cache("ff").reindex(cal)   # 盘前没有当天宽度，沿用昨天
    if loaders.CUTOFF is not None:
        s = s[s.index <= loaders.CUTOFF]

    def six(b, t):
        ad = b[f"{t}_ad"]
        line = ad.fillna(0).cumsum().where(ad.notna())
        return dict(ma20=b[f"{t}_ma20"], ma50=b[f"{t}_ma50"], ma200=b[f"{t}_ma200"], near10=b[f"{t}_near10"],
                    hl20=(b[f"{t}_nh"] - b[f"{t}_nl"]).rolling(20).mean(), nl10=b[f"{t}_nl"].rolling(10).mean(),
                    adl=line - line.rolling(252, min_periods=200).max())
    S_, F_ = six(s, "sp"), six(f, "ff")
    for k in S_:
        F["b_" + k] = join(S_[k], F_[k])
    # ---- 领涨 ----
    rel = lambda a, b, n: (np.log1p(a) - np.log1p(b)).rolling(n).sum() * 100
    lg = lambda x: np.log(al(x))
    spy, me = yh("SPY").adj, np.log(c)
    dfn = pd.concat([np.log(yh(k).adj).diff() for k in ("XLP", "XLU", "XLV")], axis=1, sort=True).mean(axis=1) - np.log(spy).diff()
    F["lead_ew"] = join((lg(yh("RSP").adj) - lg(spy)).diff(63) * 100, rel(f.ff_ew, f.ff_mkt, 63))
    F["lead_small"] = join((lg(yh("RUT").close) - me).diff(63) * 100, f.ff_smb.rolling(63).sum() * 100)
    for n in (63, 21):
        F[f"lead_semi{n}"] = join((lg(yh("SOX").close) - me).diff(n) * 100, rel(f.ff_chips, f.ff_mkt, n))
        F[f"lead_def{n}"] = join(al(dfn.rolling(n).sum() * 100), rel(f.ff_def, f.ff_mkt, n))
    # ---- 波动与期权 ----
    vix = al(splice(cb("VIX"), fr("VXOCLS")))
    spx = lg(yh("GSPC").close)
    F["vix"] = vix
    F["vix_vs63"], F["vix_20"], F["vix_vs1y"] = np.log(vix / vix.rolling(63).min()), np.log(vix / vix.shift(20)), np.log(vix / vix.rolling(252).median())
    F["vix_rv"] = np.log(vix / (spx.diff().rolling(21).std() * np.sqrt(252) * 100))
    F["term"] = vix / al(splice(cb("VIX3M"), yh("VIX3M").close))
    F["skew"], F["cor3m"], F["corskew"] = al(cb("SKEW")), al(cb("COR3M")), al(cb("COR90D") - cb("COR10D"))
    pc = putcall()
    F["pc_all"], F["pc_eq"] = al(pc.total_pc.rolling(10, min_periods=7).mean()), al(pc.equity_pc.rolling(10, min_periods=7).mean())
    F["aaii"] = al(aaii().rolling(4).mean())
    # ---- 利率、信用、宏观 ----
    y10, y2 = al(fr("DGS10"), 1), al(fr("DGS2"), 1)
    F["y10_63"], F["y2_63"], F["y10_21"] = y10.diff(63), y2.diff(63), y10.diff(21)
    F["curve"] = al(fr("DGS10") - fr("DTB3"), 1)
    F["ff_1y"] = al(fr("DFF").rolling(5).mean(), 1).diff(252)
    baa, ccc, bb = al(fr("BAA10Y"), 1), al(oas("ccc"), 1), al(oas("bb"), 1)
    F["baa_off"], F["baa_20"] = off_low(baa, 126), baa.diff(20)
    F["qual_20"] = al(fr("DBAA") - fr("DAAA"), 1).diff(20)
    F["ccc"], F["ccc_off"], F["ccc_20"], F["ccc_ma200"] = ccc, off_low(ccc, 126), ccc.diff(20), ccc / ccc.rolling(200).mean() - 1
    F["bb_off"], F["bb_20"] = off_low(bb, 126), bb.diff(20)
    F["nfci_13w"] = al(fr("NFCI"), 5, 15).diff(63)
    F["usd63"] = np.log(al(splice(fr("DTWEXBGS"), fr("DTWEXM")))).diff(63) * 100
    F["oil63"] = lg(yh("CL_F").close.where(lambda x: x > 5)).diff(63) * 100
    # ---- 压力指数 ----
    G = gfsi(Z)
    F["gfsi"] = al(G)
    F["gfsi_20"], F["gfsi_off"] = F.gfsi.diff(20), off_low(F.gfsi, 126)
    F["gfsi_pct"] = al(loaders.gauge_pct(), limit=3)
    F["css"] = al(css_share(Z))
    F["css10"] = F.css.rolling(10).max()
    return F.replace([np.inf, -np.inf], np.nan)
