"""模型只出两种信号：顶和底。门槛都在 config.py。
顶有两种来路：宽度背离（六项宽度等权）和利率急升（脆弱度等权）；底是三个恐慌量表各占一票。方向按常识定死，没有拟合系数。"""
import bisect
from collections import deque

import numpy as np
import pandas as pd

from . import config as C

# 脆弱度：八个家族，家族内等权、家族间等权。数值越高越脆弱；前缀 - 表示取反
FRAGILITY = {
    "利率": {"y10_63": "10 年期 63 日升幅", "y2_63": "2 年期 63 日升幅", "y10_21": "10 年期 21 日升幅", "ff_1y": "政策利率一年升幅", "-curve": "曲线平坦"},
    "宽度": {"-b_ma50": "站上 50 日线占比低", "-b_ma200": "站上 200 日线占比低", "-b_near10": "距高点 10% 内占比低", "b_nl10": "创新低占比高", "-b_hl20": "新高减新低低", "-b_adl": "涨跌线离高点远"},
    "领涨": {"-lead_ew": "等权跑输", "-lead_small": "小盘跑输", "-lead_semi63": "半导体跑输 63 日", "-lead_semi21": "半导体跑输 21 日", "lead_def63": "防御跑赢 63 日", "lead_def21": "防御跑赢 21 日"},
    "信用": {"ccc_off": "CCC 离低点", "ccc_ma200": "CCC 相对 200 日", "ccc_20": "CCC 20 日", "bb_off": "BB 离低点", "bb_20": "BB 20 日", "baa_off": "Baa 离低点", "baa_20": "Baa 20 日", "qual_20": "Baa−Aaa 20 日", "nfci_13w": "NFCI 13 周"},
    "波动": {"vix_vs63": "VIX 离 63 日低点", "vix_20": "VIX 20 日", "vix_vs1y": "VIX 相对一年中位", "rv_off": "已实现波动离低点", "rv_accel": "已实现波动升速", "term": "期限结构平", "gfsi_20": "GFSI 代理 20 日", "gfsi_off": "GFSI 代理离低点", "css10": "CSS 广度"},
    "期权情绪": {"-pc_all": "看跌看涨比低（全部）", "-pc_eq": "看跌看涨比低（个股）", "-vix_rv": "隐波溢价低", "skew": "SKEW", "corskew": "相关性偏度", "-cor3m": "隐含相关性低", "aaii": "AAII 乐观"},
    "过热": {"ext200": "高于 200 日线", "ext50": "高于 50 日线", "r252": "一年涨幅", "r63": "三个月涨幅", "dist25": "派发日", "downvol": "下跌日量占比"},
    "宏观冲击": {"oil63": "油价 63 日", "usd63": "美元 63 日"},
}
WEAKNESS = {"b_ma50": "站上 50 日线的股票", "b_ma200": "站上 200 日线的股票", "b_near10": "离一年高点 10% 以内的股票", "b_hl20": "新高减新低，20 日平均", "b_adl": "涨跌线离一年高点", "lead_ew": "等权相对市值加权，63 日"}
GAUGES = {"gfsi": "GFSI 三年分位", "below20": "跌破 20 日线的股票", "cor3m": "隐含相关性三年分位"}
TOPS = {"宽度": "宽度背离", "利率": "利率急升"}


def ranks(x, win=2520, minr=504, gate=None):
    """今天的读数在过去 win 个交易日里的分位（0–100），不含今天。gate 给定时只和 gate 为真的日子比。"""
    v = x.to_numpy(float)
    g = np.ones(len(v), bool) if gate is None else gate.to_numpy(bool)
    out, q, s = np.full(len(v), np.nan), deque(), []
    for i, a in enumerate(v):
        while q and q[0][0] < i - win:
            s.pop(bisect.bisect_left(s, q.popleft()[1]))
        if a != a:
            continue
        if len(s) >= minr:
            out[i] = (bisect.bisect_left(s, a) + bisect.bisect_right(s, a)) / 2 / len(s) * 100
        if g[i]:
            bisect.insort(s, a)
            q.append((i, a))
    return pd.Series(out, index=x.index)


def weakness(F):
    """宽度背离的六项分位（0–100）：各自比过去五年里「也在高点附近」的日子弱多少。平均就是宽度背离分。"""
    gate = F.qqq_dd >= -C.WEAK_NEAR
    return pd.DataFrame({k: ranks(-F[k], win=C.WEAK_WIN, minr=C.WEAK_MIN, gate=gate) for k in WEAKNESS})


def fragility(F):
    """返回 (逐项分位, 家族分, 分位)。分位只和离高点 5% 以内的历史日子比。"""
    gate = F.dd >= -C.RANK_GATE
    P = {n: pd.DataFrame({k: ranks(-F[k[1:]] if k[0] == "-" else F[k], minr=250, gate=gate) for k in d}) for n, d in FRAGILITY.items()}
    fam = pd.DataFrame({k: p.mean(axis=1) for k, p in P.items()})
    raw = fam.mean(axis=1).where(fam.notna().sum(axis=1) >= 5)
    return P, fam, ranks(raw.rolling(3, min_periods=1).mean(), minr=250, gate=gate)


def gauges(F):
    """底部三个量表，0–100，越高越恐慌。GFSI 用 gauge/ 每天算的三年分位；取不到时用 gfsi2 自己的代理。"""
    own = ranks(F.gfsi, win=756, minr=253)
    return pd.DataFrame({"gfsi": F.gfsi_pct.where(F.gfsi_pct.notna(), own), "below20": 100 - F.b_ma20, "cor3m": ranks(F.cor3m, win=756, minr=253)})


def spaced(hit, cool):
    """成立的行号里，离上一次报（或上一轮成立）超过 cool 天的才报。返回 (行号, 最近一次)。"""
    out, last = [], -10 ** 9
    for i in np.flatnonzero(hit).tolist():
        if i - last > cool:
            out.append(i)
            last = i
    return out, last


def lasting(cond, days):
    """连续 days 天都成立。"""
    return (cond.astype(int).rolling(days).sum() >= days).to_numpy()


def bottoms(T):
    """报「底」的行号 [(行号, '底' 或 '再报底')]，以及最近一轮条件成立（或再报）的行号，冷却从它数起。
    200 日线往下走时不报，但照样开始冷却。再报：上次报底后又跌得更深，GFSI 分位也到了高位。"""
    hit, close, gfsi, rising = ((T.votes >= C.VOTES) & (T.r20 <= -C.FALL)).to_numpy(), T.close.to_numpy(), T.gfsi.to_numpy(), T.rising.to_numpy()
    out, last, ref = [], -10 ** 9, None
    for i in np.flatnonzero(hit).tolist():
        if i - last > C.BOTTOM_COOL:
            last, ref = i, i if rising[i] else None
            if rising[i]:
                out.append((i, "底"))
        elif ref is not None and rising[i] and C.AGAIN_GAP[0] <= i - ref <= C.AGAIN_GAP[1] and close[i] <= close[ref] * (1 - C.AGAIN_DROP) and gfsi[i] >= C.AGAIN_GFSI:
            last = ref = i
            out.append((i, "再报底"))
    return [(i, k) for i, k in out if T.index[i] >= pd.Timestamp(C.BOTTOM_FROM)], last


def tops(T):
    """报「顶」的行号：{'宽度': 每个亮灯日, '利率': 每次}。"""
    wide = lasting(T.high & (T.weak >= C.WEAK), C.WEAK_DAYS) & (T.index >= pd.Timestamp(C.WEAK_FROM))
    return {"宽度": np.flatnonzero(wide).tolist(), "利率": spaced(lasting(T.near & T.fragile & T.rates, C.RATE_DAYS), C.RATE_COOL)[0]}


def table(F, R, W):
    """每天的全部条件和当天是否报顶、报底。R 是脆弱度，W 是六项宽度的分位。门槛按页面上显示的位数比较，看到多少就是多少；宽度背离分不取整。"""
    g = gauges(F).round(1)
    peak = g.rolling(C.LOOK, min_periods=1).max()
    ma = F.close.rolling(C.MA, min_periods=C.MA * 3 // 4).mean()
    T = pd.DataFrame({"close": F.close, "dd": F.dd, "qqq_dd": F.qqq_dd, "r20": F.r20, "weak": W.mean(axis=1).where(W.notna().all(axis=1)), "fragility": R.round(1), "y2_63": F.y2_63.round(2), **{k: g[k] for k in g}, **{k + "_10d": peak[k] for k in g}})
    T["votes"] = (peak >= C.GAUGE).sum(axis=1)
    T["second"] = np.sort(peak.fillna(0).to_numpy(), axis=1)[:, -2]            # 第二高的量表；到 80 就是两票
    T["rising"] = ma >= ma.shift(C.MA_SLOPE)
    T["high"], T["near"], T["fragile"], T["rates"] = F.qqq_dd >= -C.WEAK_NEAR, F.dd >= -C.NEAR_HIGH, T.fragility >= C.FRAGILE, T.y2_63 >= C.RATE_RISE
    t, b = tops(T), bottoms(T)[0]
    at = lambda rows: np.isin(np.arange(len(T)), rows)
    T["wide"], T["rate"] = at(t["宽度"]), at(t["利率"])
    T["bottom"], T["again"] = at([i for i, k in b if k == "底"]), at([i for i, k in b if k == "再报底"])
    T["top"] = T.wide | T.rate
    return T


def events(T):
    """[(日期, '顶'、'底' 或 '再报底', 来路)]，按时间排。顶的来路是 宽度、利率 或 宽度+利率。"""
    return sorted([(d, "顶", "+".join(k for k, c in (("宽度", "wide"), ("利率", "rate")) if T.at[d, c])) for d in T.index[T.top]] + [(d, k, "恐慌") for k, c in (("底", "bottom"), ("再报底", "again")) for d in T.index[T[c]]])


def segments(dates, index):
    """把亮灯日并成段：相隔不超过 SEG_GAP 个交易日的算同一段。返回 [[日期, …], …]。"""
    pos, out = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(index)}, []
    for d in sorted(dates):
        if out and pos[d] - pos[out[-1][-1]] <= C.SEG_GAP:
            out[-1].append(d)
        else:
            out.append([d])
    return out
