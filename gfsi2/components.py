"""美银 GFSI 的 42 个成分逐项找免费替代，共 39 项。统一方向：数值越高越紧张。
每项都按「美股第 t 日收盘后当晚能看到的数据」对齐：T+1 公布的序列整体后移一个工作日。"""
import numpy as np
import pandas as pd

from .loaders import cb, ecb, euribor, fr, fund, nikkei_vi, oas, ofr, putcall, synth_iv, tibor, tona, vstoxx, vxj, yh

CAL_START = "1996-01-02"


def splice(new, old):
    """新序列之前用旧序列补，按头一年重叠期的中位数比例对齐。"""
    if not len(new):
        return old
    o = pd.concat([new, old], axis=1, sort=True).dropna().iloc[:252]
    k = (o.iloc[:, 0] / o.iloc[:, 1]).median() if len(o) > 20 else 1.0
    return pd.concat([old[old.index < new.index[0]] * k, new])


def splice_fwd(old, new):
    """旧序列停更后用替代序列接着走，按最后一年重叠期对齐。"""
    if not len(old):
        return new
    o = pd.concat([old, new], axis=1, sort=True).dropna().iloc[-252:]
    return pd.concat([old, new[new.index > old.index[-1]] * (o.iloc[:, 0] / o.iloc[:, 1]).median()])


def splice_z(new, old):
    """两种不同量纲的指标：把旧的映射到新的均值和标准差上（头三年重叠期）。"""
    if not len(new):
        return old
    o = pd.concat([new, old], axis=1, sort=True).dropna().iloc[:756]
    m, s = o.mean(), o.std()
    return pd.concat([(old[old.index < new.index[0]] - m.iloc[1]) / s.iloc[1] * s.iloc[0] + m.iloc[0], new])


def fx(h10, yname):
    """美联储 H.10 汇率，最近几天用 Yahoo 补。"""
    a, b = fr(h10), yh(yname).close
    return pd.concat([a, b[b.index > a.index[-1]]])


def excess_dd(asset, hedge, n=252):
    """久期对冲后的累计超额收益离一年高点多远（%）。信用利差走阔时上升。对冲系数用前一天为止的滚动贝塔。"""
    r = np.log(pd.concat([asset, hedge], axis=1, sort=True).dropna()).diff().dropna()
    a, h = r.iloc[:, 0], r.iloc[:, 1]
    b = (a.rolling(252, min_periods=63).cov(h) / h.rolling(252, min_periods=63).var()).shift(1).clip(0, 2).fillna(1.0)
    e = (a - b * h).cumsum()
    return -(e - e.rolling(n, min_periods=21).max()) * 100


def fx_dd(p):
    """外汇偏度的替代：即期离 63 日高点的跌幅（%），日元急升时变大。"""
    return -(np.log(p) - np.log(p).rolling(63, min_periods=5).max()) * 100


def split_adjusted(shares, nav):
    """去掉份额拆分：份额跳变的同时净值反向跳变。"""
    d = pd.concat([shares, nav], axis=1, sort=True).dropna()
    s, n = np.log(d.iloc[:, 0]).diff(), np.log(d.iloc[:, 1]).diff()
    is_split = (s + n).abs().lt(.08) & (n.abs() > .35)
    return d.iloc[:, 0] * np.exp(s.where(is_split, 0.0)[::-1].cumsum()[::-1].shift(-1).fillna(0))


def flow(funds, n=20):
    """n 日净申购占规模的百分比。规模用当天真实的份额 × 净值；份额变动先剔除拆分，所以日后的拆分不会改写以前的权重。"""
    num = den = None
    for nav, sh in funds:
        aum = (sh * nav).dropna()
        f = split_adjusted(sh, nav).pct_change() * aum.shift(1)
        num = f if num is None else num.add(f, fill_value=0)
        den = aum if den is None else den.add(aum, fill_value=0)
    return num.rolling(n).sum() / den.shift(n) * 100


def drop_bad_prints(v, k=4):
    """丢掉明显错误的报价（VXHYG 有过 −1974 万）。"""
    v = v[v > 0]
    m = v.rolling(63, min_periods=5).median().shift(1)
    return v[~((v > k * m * 1.8) | (v < m / k))]


def volume_spike(v):
    v = v[v > 0].dropna()
    return np.log(v.rolling(5, min_periods=3).mean() / v.rolling(252, min_periods=126).mean())


def rate_vol(y):
    return (y.diff().ewm(halflife=10, min_periods=20).std() * np.sqrt(252) * 100).dropna()


def table():
    """[(键, 序列, 公布滞后, 大类, 资产, 替代质量, 美银原成分, 替代说明)]"""
    sm3 = lambda s: s.rolling(3, min_periods=1).mean()
    nk = splice(nikkei_vi(), vxj())
    hsi = yh("HSI").close
    hsi_iv = splice(yh("HSIL").close, synth_iv(hsi))
    aaa10, all10, aaa3 = (ecb("YC_B.U2.EUR.4F.G_N_" + k) for k in ("A.SV_C_YM.SR_10Y", "C.SV_C_YM.SR_10Y", "A.SV_C_YM.SR_3M"))
    eonia, estr = ecb("EON_D.EONIA_TO.RATE"), ecb("EST_B.EU000A2X2A25.WT")
    on = (pd.concat([eonia[eonia.index < estr.index[0]], estr + .085]) if len(estr) else eonia).rolling(5, min_periods=1).median()
    e3 = euribor()
    eur, gbp, jpy, aud = fx("DEXUSEU", "EURUSD_X"), fx("DEXUSUK", "GBPUSD_X"), fx("DEXJPUS", "USDJPY_X"), fx("DEXUSAL", "AUDUSD_X")
    ff, tb3, tb4 = fr("DFF").rolling(5, min_periods=1).median(), fr("DTB3"), fr("DTB4WK")
    cp3 = fr("RIFSPPFAAD90NB").combine_first(fr("DCPN3M"))
    move = splice(yh("MOVE").close, (fr("DGS10").diff().ewm(halflife=10).std() * np.sqrt(252) * 100).dropna())
    evz = splice(fr("EVZCLS"), synth_iv(eur))
    evz = splice_fwd(evz, synth_iv(eur))
    pc = putcall()
    hyg, jnk, eem, lqd = fund("HYG"), fund("JNK"), fund("EEM"), fund("LQD")
    cash = [fund("SHV"), fund("BIL"), fund("SGOV")]
    # 日元 TIBOR − 隔夜：2014-04 前只有月度数，次月才算已知
    ti, to = tibor(), tona()
    tb = (ti - to.reindex(ti.index, method="ffill")).dropna()
    om = (fr("IR3TIB01JPM156N") - to.resample("MS").mean()).dropna()
    om.index = om.index + pd.offsets.MonthBegin(1)
    if len(tb):
        om = om[om.index < tb.index[0]]
    tb = pd.concat([om.resample("B").ffill(), tb])
    corr = pd.concat([cb("COR90D"), cb("COR10D")], axis=1, sort=True).dropna()
    corr_skew = (corr.iloc[:, 0] - corr.iloc[:, 1]).clip(-10, 100).rolling(2, min_periods=1).mean()
    discount = lambda n, nav: -(yh(n).close / nav.reindex(yh(n).index) - 1).dropna().clip(-.1, .1) * 100
    basis = pd.concat([discount("LQD", lqd[0]), discount("HYG", hyg[0])], axis=1, sort=True).mean(axis=1).rolling(5, min_periods=1).mean()
    richness = lambda iv, px: (np.log(iv) - np.log(synth_iv(px))).dropna()   # 隐波相对已实现波动偏贵＝有人在抢保护
    sx5e = splice(yh("STOXX50E").close, yh("GDAXI").close)
    oil = yh("CL_F").close.where(lambda s: s > 5).dropna()
    f, s, w = "风险", "偏度/对冲", "资金流"
    return [
        ("SPX_IV", cb("VIX"), 0, f, "股票", "同一指标", "SP500 Imp Vol", "VIX"),
        ("SX5E_IV", vstoxx(), 0, f, "股票", "同一指标", "ESTX50 Imp Vol", "VSTOXX"),
        ("FTSE_IV", synth_iv(yh("FTSE").close), 0, f, "股票", "合成", "FTSE Imp Vol", "富时100 合成隐波"),
        ("NKY_IV", nk, 0, f, "股票", "同一指标", "Nikkei Imp Vol", "日经 VI（2023 年前接大阪大学 VXJ）"),
        ("HSI_IV", hsi_iv, 0, f, "股票", "同一指标", "HSI Imp Vol", "恒指波幅指数"),
        ("SPX_SKEW", splice_z(corr_skew, cb("SKEW")), 0, s, "股票", "近似", "SP500 Skew", "隐含相关性偏度 COR90D−COR10D（2006 年前用 SKEW）"),
        ("NKY_SKEW", sm3(richness(nk, yh("N225").close)), 0, s, "股票", "弱近似", "Nikkei Skew", "日经隐波相对已实现波动的溢价"),
        ("SX5E_SKEW", sm3(richness(vstoxx(), sx5e)), 0, s, "股票", "弱近似", "ESTX50 Skew", "VSTOXX 相对已实现波动的溢价"),
        ("PCR", splice(pc.equity_pc.dropna(), pc.total_pc.dropna()).rolling(5, min_periods=3).mean(), 0, w, "股票", "近似", "Volume Flow", "Cboe 个股期权看跌/看涨比（5 日）"),
        ("PUTVOL", volume_spike(pc.equity_put), 0, w, "股票", "近似", "US equity put volume", "个股看跌期权成交量（5 日/1 年）"),
        ("EM_FLOW", -flow([eem])["2006":], 1, w, "股票", "近似", "Equity Fund Flow EM", "EEM 20 日净申购（取反）"),
        ("MMF_FLOW", flow(cash)["2009":], 1, w, "利率", "近似", "Money Mkt Flow", "SHV+BIL+SGOV 20 日净申购"),
        ("HY_FLOW", -flow([hyg, jnk])["2009":], 1, w, "信用", "近似", "HY Bond Flow", "HYG+JNK 20 日净申购（取反）"),
        ("USD_RATEVOL", move, 0, f, "利率", "同一指标", "Int Rate Imp Vol USD", "MOVE"),
        ("EUR_RATEVOL", rate_vol(aaa10), 1, f, "利率", "近似", "Int Rate Imp Vol EUR", "欧元区 AAA 10 年期波动"),
        ("GOVTOIS_USD", sm3(ff - tb4.combine_first(tb3)), 1, f, "利率", "近似", "Govt-OIS USD", "联邦基金 − 4 周国库券"),
        ("LIBOROIS_USD", sm3(cp3 - tb3), 1, f, "利率", "近似", "Libor-OIS USD", "3 月金融票据 − 3 月国库券"),
        ("GOVTOIS_EUR", sm3((on - aaa3).dropna()), 1, f, "利率", "近似", "Govt-OIS EUR", "隔夜利率 − AAA 3 月收益率"),
        ("EURIBOR_OIS", pd.concat([(e3 - on)[:"2004-09-05"], (e3 - aaa3)["2004-09-06":]]).dropna(), 1, f, "利率", "近似", "Euribor-OIS", "3 月 Euribor − AAA 3 月收益率"),
        ("TIBOR_OIS", tb[~tb.index.duplicated(keep="last")], 0, f, "利率", "近似", "Tibor-OIS", "3 月 TIBOR − 隔夜拆借"),
        ("BASIS_USD", basis, 1, f, "利率", "弱近似", "Bond Basis USD", "LQD/HYG 相对净值折价"),
        ("IG_USD", fr("BAA10Y"), 1, f, "信用", "近似", "IG Corp CDS USD", "Baa − 10 年美债"),
        ("HY_USD", oas("bb"), 1, f, "信用", "近似", "HY Corp CDS USD", "BB 级利差（ICE）"),
        ("IG_EUR", excess_dd(yh("IEAC.L").adj, yh("IBGM.L").adj), 0, f, "信用", "近似", "IG Corp CDS EUR", "IEAC 久期对冲后回撤"),
        ("HY_EUR", excess_dd(yh("IHYG.L").adj, yh("IBGM.L").adj), 0, f, "信用", "近似", "HY Corp CDS EUR", "IHYG 久期对冲后回撤"),
        ("CDX_SKEW", drop_bad_prints(cb("VXHYG")), 0, s, "信用", "近似", "CDS Index Skew USD", "VXHYG（高收益债 ETF 隐波）"),
        ("EM_IG", excess_dd(yh("EMB").adj, yh("IEF").adj), 0, f, "信用", "近似", "IG Foreign Sovrn Bond Spread", "EMB 久期对冲后回撤"),
        ("EM_HY", excess_dd(yh("EMHY").adj, yh("IEF").adj), 0, f, "信用", "近似", "Sub IG Foreign Sovrn Bond Spread", "EMHY 久期对冲后回撤"),
        ("EUR_PERIPH", (all10 - aaa10).dropna(), 1, f, "信用", "同一指标", "Euro member Bond Spread", "欧元区全体 − AAA 10 年"),
        ("EURUSD_IV", evz, 0, f, "外汇", "同一指标/合成", "EURUSD Imp Vol", "EVZ（2025-03 停更后接合成隐波）"),
        ("GBPUSD_IV", synth_iv(gbp), 0, f, "外汇", "合成", "GBPUSD Imp Vol", "英镑合成隐波"),
        ("USDJPY_IV", synth_iv(jpy), 0, f, "外汇", "合成", "USDJPY Imp Vol", "日元合成隐波"),
        ("USDJPY_SKEW", fx_dd(jpy), 0, s, "外汇", "弱近似", "USDJPY Skew", "美元/日元距 63 日高点"),
        ("AUDJPY_SKEW", fx_dd((aud * jpy).dropna()), 0, s, "外汇", "弱近似", "AUDJPY Skew", "澳元/日元距 63 日高点"),
        ("EURJPY_SKEW", fx_dd((eur * jpy).dropna()), 0, s, "外汇", "弱近似", "EURJPY Skew", "欧元/日元距 63 日高点"),
        ("XCCY_BASIS", ofr()["Funding"], 2, f, "外汇", "近似", "Basis Swap EURUSD / USDJPY", "OFR 压力指数的融资分项"),
        ("OIL_IV", splice(cb("OVX").combine_first(fr("OVXCLS")), synth_iv(oil)), 0, f, "大宗商品", "同一指标", "Comdty Imp Vol Crude", "OVX"),
        ("GOLD_IV", splice(cb("GVZ").combine_first(fr("GVZCLS")), synth_iv(yh("GC_F").close)), 0, f, "大宗商品", "同一指标", "Comdty Imp Vol Gold", "GVZ"),
        ("COPPER_IV", synth_iv(yh("HG_F").close), 0, f, "大宗商品", "合成", "Comdty Imp Vol Copper", "铜合成隐波"),
    ]


def build():
    """返回 (日期 × 39 项的原始读数, 说明表)。最多向前填 8 个交易日，覆盖黄金周等长假；再久就算缺失。"""
    cal = yh("GSPC").index
    cal = cal[cal >= CAL_START]
    X, meta = {}, []
    for key, s, lag, pillar, asset, quality, bofa, proxy in table():
        s = pd.Series(s).dropna().astype(float)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if not len(s):
            continue
        first, last = s.index[0], s.index[-1]
        if lag:
            s.index = s.index + pd.offsets.BDay(lag)
            s = s[~s.index.duplicated(keep="last")]
        x = s.reindex(cal.union(s.index)).ffill(limit=8).reindex(cal)
        x[cal < s.index[0]] = np.nan
        X[key] = x
        meta.append((key, pillar, asset, quality, bofa, proxy, lag, first.date(), last.date()))
    m = pd.DataFrame(meta, columns=["key", "pillar", "asset", "quality", "bofa", "proxy", "lag", "start", "last"]).set_index("key")
    return pd.DataFrame(X), m
