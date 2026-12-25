"""读原始文件。LIVE 里有盘中报价时，自动把当天这一行补到序列末尾（只改内存，不写盘）。"""
import json

import numpy as np
import pandas as pd

from .config import CACHE, GAUGE_CSV, RAW, SEED
from .download import sibling

LIVE: dict[str, tuple[pd.Timestamp, float]] = {}   # {'GSPC': (日期, 价格)}，由 nowcast 填
CUTOFF: pd.Timestamp | None = None                 # 自检用：假装今天是这一天，后面的数据都看不见
_cache: dict = {}


def reset():
    _cache.clear()


def _cut(s):
    return s if CUTOFF is None else s[s.index <= CUTOFF]


def yh(name):
    """Yahoo 日线：close / adj / volume。"""
    if name not in _cache:
        d = pd.read_csv(RAW / f"yahoo/{name}.csv", index_col=0, parse_dates=True)
        _cache[name] = d[d.close > 0]
    d = _cut(_cache[name])
    if name in LIVE and len(d) and LIVE[name][0] >= d.index[-1]:
        day, px = LIVE[name]
        past = d[d.index < day]
        k, vol = (past.adj.iloc[-1] / past.close.iloc[-1], past.volume.iloc[-1]) if len(past) else (1.0, np.nan)
        d = pd.concat([past, pd.DataFrame(dict(close=px, adj=px * k, volume=vol), index=[day])])   # 当天成交量未知，先用前一天的
    return d


def cb(name):
    """Cboe 指数：官网历史文件。缺的日子用 Yahoo 同名指数补：官网晚一晚才更新；VXHYG 官网缺 2021-09 至 2025-05。"""
    k = "cboe_" + name
    if k not in _cache:
        d = pd.read_csv(RAW / f"cboe/{name}.csv")
        d.columns = [c.strip().upper() for c in d.columns]
        c = "CLOSE" if "CLOSE" in d.columns else d.columns[-1]
        _cache[k] = pd.Series(pd.to_numeric(d[c], errors="coerce").values, pd.to_datetime(d.DATE)).dropna().sort_index()
    s = _cut(_cache[k])
    if not len(s):
        return s
    try:
        s = s.combine_first(yh(name).close)
        if name in LIVE and LIVE[name][0] >= s.index[-1]:
            s = pd.concat([s[s.index < LIVE[name][0]], pd.Series({LIVE[name][0]: LIVE[name][1]})])
    except FileNotFoundError:
        pass
    return s


def fr(name):
    k = "fred_" + name
    if k not in _cache:
        d = pd.read_csv(RAW / f"fred/{name}.csv", index_col=0, parse_dates=True)
        _cache[k] = pd.to_numeric(d.iloc[:, 0], errors="coerce").dropna()
    return _cut(_cache[k])


def ecb(name):
    k = "ecb_" + name
    if k not in _cache:
        d = pd.read_csv(RAW / f"ecb/{name}.csv", usecols=["TIME_PERIOD", "OBS_VALUE"])
        _cache[k] = pd.Series(pd.to_numeric(d.OBS_VALUE, errors="coerce").values, pd.to_datetime(d.TIME_PERIOD)).dropna().sort_index()
    return _cut(_cache[k])


def oas(which):
    """ICE 美银 CCC / BB 期权调整利差：FRED 只给近三年，更早的历史来自用户自己的 ccc-spread 仓库。"""
    k = "oas_" + which
    if k not in _cache:
        old = pd.read_csv(sibling(f"ccc-spread/data/{which}_oas.csv"), index_col=0, parse_dates=True).iloc[:, 0]
        new = pd.read_csv(RAW / f"fred/{dict(ccc='BAMLH0A3HYC', bb='BAMLH0A1HYBB')[which]}.csv", index_col=0, parse_dates=True)
        new = pd.to_numeric(new.iloc[:, 0], errors="coerce").dropna()
        _cache[k] = pd.concat([old[old.index < new.index[0]], new])
    return _cut(_cache[k])


def vstoxx():
    d = pd.read_csv(RAW / "misc/v2tx.txt", sep=";")
    return _cut(pd.Series(d.Indexvalue.values, pd.to_datetime(d.Date, format="%d.%m.%Y")))


def nikkei_vi():
    d = pd.read_csv(RAW / "misc/nikkei_vi.csv", skipfooter=1, engine="python", encoding="latin1")
    return _cut(pd.Series(pd.to_numeric(d.Close, errors="coerce").values, pd.to_datetime(d.iloc[:, 0], format="%Y/%m/%d")).dropna())


def vxj():
    """大阪大学 VXJ，1998 起。三段文件拼接，近的覆盖旧的。"""
    got = {}

    def take(path, lo="0", hi="9"):
        for ln in open(path, encoding="shift_jis", errors="replace"):
            p = ln.strip().split(",")
            if p[0].isdigit() and lo <= p[0] < hi:
                try:
                    got[pd.Timestamp(p[0])] = float(p[2])
                except (ValueError, IndexError):
                    pass
    take(RAW / "vxj/hist_2.csv")
    take(RAW / "vxj/hist_3.csv", "20201001", "20220401")
    take(RAW / "vxj/recent.csv")
    last = max(got)
    for d, v in json.loads((RAW / "vxj/latest.json").read_text()):
        if pd.Timestamp(d) > last:
            got[pd.Timestamp(d)] = float(v)
    return _cut(pd.Series(got).sort_index())


def tibor():
    d = json.loads((RAW / "tibor/3m.json").read_text())
    return _cut(pd.Series({pd.Timestamp(k): v for k, v in d.items()}).sort_index())


def tona():
    """日本隔夜拆借利率（日本银行）。"""
    got = {}
    for ln in open(RAW / "misc/boj_tona.csv", encoding="utf8", errors="replace"):
        p = [q.strip('"') for q in ln.strip().split(",")]
        day = [x for x in p if x.isdigit() and len(x) == 8]
        if ln.startswith("STRDCLUCON") and day:
            try:
                got[pd.Timestamp(day[-1])] = float(p[-1])
            except ValueError:
                pass
    return _cut(pd.Series(got).sort_index())


def euribor():
    d = pd.read_csv(RAW / "misc/euribor3m.csv", header=None, skiprows=10)
    s = pd.Series(pd.to_numeric(d[1], errors="coerce").values, pd.to_datetime(d[0], errors="coerce")).dropna()
    return _cut(s[s.index.notna()])


def ofr():
    return _cut(pd.read_csv(RAW / "misc/ofr_fsi.csv", index_col=0, parse_dates=True))


def aaii():
    """AAII 多空差（周频）。它的网站常拦自动下载，没有文件时返回空，脆弱度少算这一项。"""
    f = RAW / "misc/aaii.xls"
    if not f.exists():
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    d = pd.read_excel(f, header=None).iloc[5:, :7]
    day = pd.to_datetime(d[0], errors="coerce", format="mixed")
    k = day.notna()
    return _cut(pd.Series(pd.to_numeric(d.loc[k, 6], errors="coerce").values, day[k]).dropna())


def putcall():
    """Cboe 看跌/看涨：1995–2003 只有比率，2003-10 起有个股期权成交量。"""
    if "pc" not in _cache:
        def rd(n, k):
            lines = open(RAW / f"pc/{n}.csv", encoding="utf8", errors="replace").read().splitlines()
            i = next(i for i, x in enumerate(lines) if x.strip().upper().startswith(("DATE,", "TRADE_DATE")))
            d = pd.DataFrame([[x.strip() for x in ln.split(",")[:k]] for ln in lines[i + 1:] if ln[:1].isdigit()])
            d.index = pd.to_datetime(d[0], format="mixed")
            d = d.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").sort_index()
            return d[~d.index.duplicated(keep="last")]
        a = rd("pcratioarchive", 4)
        a.columns = ["total_pc", "index_pc", "equity_pc"]
        now = pd.read_csv(RAW / "pc/modern.csv", index_col=0, parse_dates=True)
        out = []
        for s in ("equity", "total"):
            o, n = rd(s + "pcarchive", 5), rd(s + "pc", 5)
            o.columns = n.columns = ["call", "put", "tot", "pc"]
            m = now[[s + "_call", s + "_put"]].set_axis(["call", "put"], axis=1)
            v = pd.concat([o.loc[:"2006-10-31", ["call", "put"]], n[["call", "put"]], m])
            v = v[~v.index.duplicated(keep="last")]
            pc, b = v.put / v.call, a[s + "_pc"]
            out += [v.put.rename(s + "_put"), pd.concat([b[b.index < v.index[0]], pc]).rename(s + "_pc")]
        _cache["pc"] = pd.concat(out, axis=1, sort=True).sort_index()
    return _cut(_cache["pc"])


def fund(name):
    """基金每日净值与份额。"""
    d = pd.read_csv(RAW / f"flows/{name}.csv")
    if "As Of" in d:
        d = d[d["As Of"].astype(str).str.contains(",")]
        ix, nav = pd.to_datetime(d["As Of"], format="%b %d, %Y"), "NAV per Share"
    else:
        ix, nav = pd.to_datetime(d["Date"], format="%d-%b-%Y", errors="coerce"), "NAV"
    num = lambda c: pd.Series(pd.to_numeric(d[c].astype(str).str.replace(",", ""), errors="coerce").values, ix)
    f = lambda s: _cut(s[s.index.notna()].dropna().sort_index())
    return f(num(nav)), f(num("Shares Outstanding"))


# ---------- 合成隐含波动率 ----------
def vol_features(px):
    r = np.log(px).diff().clip(-.25, .25)
    v = lambda h: np.sqrt((r ** 2).ewm(halflife=h, min_periods=20).mean() * 252) * 100
    return pd.DataFrame({"v3": np.log(v(3)), "v10": np.log(v(10)), "v40": np.log(v(40)), "v160": np.log(v(160)),
                         "ret10": -np.log(px).diff(10) * 10 / (v(40) / 100 * np.sqrt(10 / 252) * 10)}).replace([np.inf, -np.inf], np.nan)


def synth_iv(px):
    """没有免费隐波的资产：用快慢四档已实现波动和 10 日跌幅拼出隐波。系数在 9 个有真隐波的资产上估计。"""
    coef = pd.Series(json.loads((SEED / "siv_coef.json").read_text()))
    return np.exp((vol_features(px.dropna()) * coef).sum(axis=1, min_count=5)).dropna()


def gauge_pct():
    """gauge/ 每天算的 GFSI 三年分位（pct3y）。逐日只用当时的数据算；同表的 gfsi 列用全样本标准化，会改写历史，不能拿来发信号。"""
    if "gauge" not in _cache:
        d = pd.read_csv(GAUGE_CSV, index_col=0, parse_dates=True)
        _cache["gauge"] = pd.to_numeric(d.pct3y, errors="coerce").dropna()
    return _cut(_cache["gauge"])


def breadth_cache(tag):
    return _cut(pd.read_csv(CACHE / f"breadth_{tag}.csv", index_col=0, parse_dates=True))
