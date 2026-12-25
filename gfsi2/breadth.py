"""市场宽度。
sp：标普 500 历史成分，每只股票只在它属于指数的日子里计数（2000 年前后数据较薄，且拿不到已退市股票的行情，早年偏乐观）。
ff：Ken French 49 个行业，1960 年起，没有幸存者偏差，只在 sp 之前的年代使用。
历史放在 data/cache，每天用近两年行情接上最近 60 天；盘中用 503 只成分股的现价补当天。"""
import io
import json
import zipfile

import numpy as np
import pandas as pd

from .config import CACHE, RAW
from .download import get, sibling

STOCK_LIVE: tuple[pd.Timestamp, dict] | None = None   # (日期, {代码: 现价})


def measure(px, member=None, tag=""):
    ok = px.notna() if member is None else (member & px.notna())
    pct = lambda hit, valid: (hit & valid).sum(axis=1) / valid.sum(axis=1).replace(0, np.nan) * 100
    o = {}
    for n in (20, 50, 200):
        m = px.rolling(n, min_periods=n).mean()
        o[f"ma{n}"] = pct(px > m, ok & m.notna())
    hi, lo = px.rolling(252, min_periods=200).max(), px.rolling(252, min_periods=200).min()
    v = ok & hi.notna()
    o["near10"], o["nh"], o["nl"] = pct(px >= hi * .9, v), pct(px >= hi, v), pct(px <= lo, v)
    l20 = px.rolling(20).min()
    o["nl20"] = pct(px <= l20, ok & l20.notna())
    c = px.diff()
    vv = ok & c.notna()
    up, dn = ((c > 0) & vv).sum(axis=1), ((c < 0) & vv).sum(axis=1)
    o["ad"] = (up - dn) / vv.sum(axis=1).replace(0, np.nan) * 100
    o["upshare"] = up / (up + dn).replace(0, np.nan)
    return pd.DataFrame(o).add_prefix(tag)


def member_mask(px):
    mem = json.loads(sibling("best-weights/members.json").read_text())
    mask = pd.DataFrame(False, index=px.index, columns=px.columns)
    for s in px.columns:
        for a, b in mem.get(s, {}).get("spans") or []:
            a, b = pd.Timestamp(a or "1900-01-01"), pd.Timestamp(b or "2099-01-01")
            mask.loc[(px.index >= a) & (px.index < b), s] = True
    return mask


def _recent():
    px = pd.read_pickle(RAW / "stocks_2y.pkl")
    if STOCK_LIVE is not None:
        day, q = STOCK_LIVE
        px = pd.concat([px[px.index < day], pd.DataFrame(q, index=[day]).reindex(columns=px.columns)])
    return px


def sp(write=False):
    """历史缓存 + 最近 60 个交易日重算（含盘中当天）。"""
    old = pd.read_csv(CACHE / "breadth_sp.csv", index_col=0, parse_dates=True)
    px = _recent().dropna(how="all")
    new = measure(px, member_mask(px), "sp_").iloc[-60:]
    new = new[(px.notna().sum(axis=1) > 400).reindex(new.index)]
    out = pd.concat([old[old.index < new.index[0]], new])
    if write:
        out.round(4).to_csv(CACHE / "breadth_sp.csv", index_label="date")
    return out


def rebuild_ff():
    """从 Ken French 数据库重建行业宽度（只需跑一次）。"""
    base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"

    def table(lines, k):
        e = k + 1
        while e < len(lines) and lines[e][:8].strip().isdigit():
            e += 1
        d = pd.read_csv(io.StringIO("\n".join(lines[k:e])), index_col=0)
        d.index = pd.to_datetime(d.index.astype(str))
        return d.replace([-99.99, -999], np.nan) / 100

    def lines(name):
        z = zipfile.ZipFile(io.BytesIO(get(base + name).content))
        return z.read(z.namelist()[0]).decode("latin1").splitlines()
    t = lines("49_Industry_Portfolios_daily_CSV.zip")
    heads = [i for i, x in enumerate(t) if x.strip().startswith(",")]
    vw, ew = table(t, heads[0])["1960":], table(t, heads[1])["1960":]
    u = lines("F-F_Research_Data_Factors_daily_CSV.zip")
    fa = table(u, next(i for i, x in enumerate(u) if x.startswith(",Mkt")))
    f = measure((1 + vw.fillna(0)).cumprod().where(vw.notna()), None, "ff_")
    col = lambda *n: [c for c in vw.columns if c.strip() in n]
    f["ff_ew"], f["ff_mkt"], f["ff_smb"] = ew.mean(axis=1), fa["Mkt-RF"] + fa["RF"], fa["SMB"]
    f["ff_def"], f["ff_chips"] = vw[col("Util", "Food", "Drugs", "Hshld")].mean(axis=1), vw[col("Chips")].iloc[:, 0]
    f.round(5).to_csv(CACHE / "breadth_ff.csv", index_label="date")
    return f


def rebuild_sp():
    """用成分股全历史重建标普宽度（下载约 500 只股票，只需跑一次）。"""
    import concurrent.futures as cf

    from .download import yahoo_frame
    names = sorted(json.loads(sibling("best-weights/members.json").read_text()))

    def one(s):
        try:
            return s, yahoo_frame(s.replace(".", "-"), period1=883612800, period2=4102444800).adj
        except (RuntimeError, KeyError, TypeError, IndexError):
            return s, None
    with cf.ThreadPoolExecutor(12) as ex:
        px = pd.DataFrame({s: v for s, v in ex.map(one, names) if v is not None}).sort_index()
    px = px[px.notna().sum(axis=1) > 100]
    out = measure(px, member_mask(px), "sp_")
    out.round(4).to_csv(CACHE / "breadth_sp.csv", index_label="date")
    return out
