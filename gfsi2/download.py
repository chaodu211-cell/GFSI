"""下载全部免费数据。每个来源一个函数；失败时保留旧文件，并在返回值里说明。"""
import concurrent.futures as cf
import io
import json
import os
import re
import time
import zipfile
from urllib.parse import quote

import pandas as pd
import requests

from .config import CACHE, RAW, SIBLINGS

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36"}
YCHART = "https://query1.finance.yahoo.com/v8/finance/chart/"

YAHOO = """^IXIC ^GSPC ^RUT ^SOX ^VIX ^VIX3M ^SKEW ^COR90D ^COR10D ^COR3M ^VXHYG ^OVX ^GVZ ^MOVE
^STOXX50E ^FTSE ^GDAXI ^N225 ^HSI ^HSIL QQQ SPY RSP XLP XLU XLV HYG LQD EMB EMHY IEF IEAC.L IHYG.L IBGM.L
EURUSD=X GBPUSD=X USDJPY=X AUDUSD=X HG=F CL=F GC=F ES=F NQ=F ^FVX""".split()
CBOE = "VIX VIX3M SKEW COR90D COR10D COR3M VXHYG OVX GVZ".split()
FRED = """VXOCLS EVZCLS OVXCLS GVZCLS BAA10Y DBAA DAAA DGS10 DGS2 DTB3 DTB4WK DFF RIFSPPFAAD90NB DCPN3M
DEXUSEU DEXUSUK DEXJPUS DEXUSAL NFCI DTWEXBGS DTWEXM IR3TIB01JPM156N BAMLH0A3HYC BAMLH0A1HYBB""".split()
ECB = """YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y YC/B.U2.EUR.4F.G_N_C.SV_C_YM.SR_10Y YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_3M
EON/D.EONIA_TO.RATE EST/B.EU000A2X2A25.WT""".split()
FILES = {
    "misc/ofr_fsi.csv": "https://www.financialresearch.gov/financial-stress-index/data/fsi.csv",
    "misc/v2tx.txt": "https://www.stoxx.com/document/Indices/Current/HistoricalData/h_v2tx.txt",
    "misc/nikkei_vi.csv": "https://indexes.nikkei.co.jp/nkave/historical/nikkei_stock_average_vi_daily_en.csv",
    "misc/boj_tona.csv": "https://www.stat-search.boj.or.jp/api/v1/getDataCode?format=csv&lang=en&db=FM01"
                         "&code=STRDCLUCON&startDate=199801&endDate={ym}",
    "misc/aaii.xls": "https://www.aaii.com/files/surveys/sentiment.xls",
    "misc/euribor3m.csv": "https://api.statistiken.bundesbank.de/rest/data/BBIG1/D.D0.EUR.MMKT.EURIBOR.M03.BID._Z"
                          "?format=csv&lang=en",
}
ISHARES = dict(HYG=239565, EEM=239637, LQD=239566, SHV=239466, SGOV=314116)
SSGA = ("JNK", "BIL")


def get(url, headers=UA, timeout=60, tries=3, **kw):
    """重试三次；403/404 不重试（对方明确拒绝或没有）。"""
    why = "?"
    for i in range(tries):
        try:
            r = requests.get(url, headers=headers, timeout=timeout, **kw)
            if r.status_code == 200 and r.content:
                return r
            why = r.status_code
            if r.status_code in (403, 404):
                break
        except requests.RequestException as e:
            why = type(e).__name__
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"{why}")


def put(name, content):
    """写文件。对方偶尔用 200 状态返回反爬虫网页，这种一律当失败，保留旧文件。"""
    if content.lstrip(b"\xef\xbb\xbf \r\n\t")[:1] == b"<":
        raise RuntimeError("返回的是网页，不是数据，保留旧文件")
    p = RAW / name
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(p)


def yname(s):
    return s.replace("^", "").replace("=", "_")


def yahoo_frame(symbol, **params):
    j = get(YCHART + quote(symbol), params=dict(interval="1d", events="div,split", **params)).json()["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    ix = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(j["meta"]["exchangeTimezoneName"])
    adj = (j["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    d = pd.DataFrame(dict(close=q["close"], adj=adj or q["close"], volume=q["volume"]),
                     index=ix.tz_localize(None).normalize().rename("date"))
    s = j["meta"].get("currentTradingPeriod", {}).get("regular")
    if s and s["end"] - s["start"] < 20 * 3600 and time.time() < s["end"]:        # 还没收盘的当天不算；外汇全天交易，不受影响
        d = d[d.index < pd.Timestamp(s["start"], unit="s", tz="UTC").tz_convert(j["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize()]
    return d[~d.index.duplicated(keep="last")]


def yahoo(symbol):
    d = yahoo_frame(symbol, period1=-631152000, period2=int(time.time()) + 86400)
    put(f"yahoo/{yname(symbol)}.csv", d.to_csv().encode())


def cboe(s):
    put(f"cboe/{s}.csv", get(f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{s}_History.csv").content)


def fred(s):
    # 有 FRED_API_KEY 就走官方接口：公开的 fredgraph.csv 常拒绝 GitHub 的机器。对浏览器 UA 会超时，用 requests 默认 UA
    key = os.environ.get("FRED_API_KEY", "").strip()
    if re.fullmatch("[0-9a-f]{32}", key):
        try:
            obs = get("https://api.stlouisfed.org/fred/series/observations", headers={}, timeout=90, params=dict(series_id=s, api_key=key, file_type="json")).json()["observations"]
        except (requests.RequestException, KeyError, ValueError):
            raise RuntimeError("FRED 接口返回异常") from None      # 不把带密钥的网址写进日志
        put(f"fred/{s}.csv", ("observation_date," + s + "\n" + "\n".join(f"{o['date']},{'' if o['value'] == '.' else o['value']}" for o in obs)).encode())
        return
    put(f"fred/{s}.csv", get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}", headers={}, timeout=90).content)


def ecb(k):
    flow, key = k.split("/")
    put(f"ecb/{flow}_{key}.csv", get(f"https://data-api.ecb.europa.eu/service/data/{flow}/{key}?format=csvdata", timeout=90).content)


def file(name):
    put(name, get(FILES[name].format(ym=time.strftime("%Y%m")), timeout=90).content)


def ishares(name):
    """iShares 基金每日净值和份额（算真实申赎）。"""
    u = ("https://www.blackrock.com/varnish-api/blk-one01-product-data/product-data/api/v1/get-fund-document"
         f"?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=us-ishares&locale=en_US&portfolioId={ISHARES[name]}"
         "&component=fundDownload&userType=individual")
    x = get(u).content.decode("utf-8-sig", "replace")
    m = re.search(r'<ss:Worksheet ss:Name="Historical">(.*?)</ss:Worksheet>', x, re.S)
    rows = [re.findall(r"<ss:Data[^>]*>(.*?)</ss:Data>", r, re.S) for r in re.findall(r"<ss:Row[^>]*>(.*?)</ss:Row>", m.group(1), re.S)]
    d = pd.DataFrame([r for r in rows[1:] if len(r) == len(rows[0])], columns=rows[0])
    put(f"flows/{name}.csv", d.to_csv(index=False).encode())


def ssga(name):
    r = get(f"https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-{name.lower()}.xlsx")
    put(f"flows/{name}.csv", pd.read_excel(io.BytesIO(r.content), skiprows=3).to_csv(index=False).encode())


def vxj():
    """大阪大学 MMDS 的 VXJ（日经隐波，1998 起），学术/个人用途免费，须注明出处。历史压缩包只下一次。"""
    base = "http://www-mmds.sigmath.es.osaka-u.ac.jp/"
    if not (RAW / "vxj/hist_3.csv").exists():
        z = zipfile.ZipFile(io.BytesIO(get(base + "database/vxj_data/1_36.zip").content))
        for i, n in enumerate(z.infolist()):
            put(f"vxj/hist_{i}.{n.filename.split('.')[-1][:4]}", z.read(n))
    put("vxj/recent.csv", get(base + "database/vxj_data/1_27.csv").content)
    r = get(base + "structure/activity/vxj.php")
    r.encoding = "utf8"
    x = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.text))
    put("vxj/latest.json", json.dumps(re.findall(r"(\d{8}) \(\w{3}\) ([\d.]+)", x)).encode())


def tibor():
    """全银协 TIBOR 公布表（PDF）。只留 3 个月期，往年文件只下一次；数值不得再分发，只用来算 z。"""
    import pdfplumber
    store = RAW / "tibor/3m.json"
    d = json.loads(store.read_text()) if store.exists() else {}
    year = int(time.strftime("%Y"))

    def table(url, pat):
        with pdfplumber.open(io.BytesIO(get(url).content)) as pdf:
            return re.findall(pat, "\n".join(p.extract_text() or "" for p in pdf.pages))

    for y in range(2014, year + 1):
        if y < year and any(k.startswith(f"{y}-12") for k in d):
            continue
        path = "rate/pdf/JAPANESEYEN20142.pdf" if y == 2014 else ("english/" if y in (2016, 2017) else "") + f"rate/pdf/JAPANESEYEN{y}.pdf"
        for a, b, c, rest in table("https://www.jbatibor.or.jp/" + path, r"(?m)^\s*(\d{4})[/.\-](\d{1,2})[/.\-](\d{1,2})\s+(.*)$"):
            v = re.findall(r"-?\d+\.\d+", rest)
            k = 2 if len(v) == 5 else 3 if len(v) in (6, 13) else None
            if k is not None:
                d[f"{a}-{int(b):02d}-{int(c):02d}"] = float(v[k])
    page = get("https://www.jbatibor.or.jp/english/rate/").text
    u = re.findall(r'href="([^"]+JAPANESEYENTIBOR\d+\.pdf)"', page)
    if u:
        for a, b, c, _, _, v in table(u[0], r"(\d{4})/(\d\d)/(\d\d) ([\d.]+) ([\d.]+) ([\d.]+)"):
            d[f"{a}-{b}-{c}"] = float(v)
    put("tibor/3m.json", json.dumps(dict(sorted(d.items()))).encode())


def putcall():
    """Cboe 看跌/看涨成交：两份历史档 + 2019-10 起的每日统计，只补缺的日子。"""
    base = "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/"
    for n in ("pcratioarchive", "equitypcarchive", "totalpcarchive", "equitypc", "totalpc"):
        if not (RAW / f"pc/{n}.csv").exists():
            put(f"pc/{n}.csv", get(base + n + ".csv").content)
    store = RAW / "pc/modern.csv"
    old = pd.read_csv(store, index_col=0) if store.exists() else pd.DataFrame()
    want = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2019-10-07", pd.Timestamp.today().normalize())]
    seg = {"SUM OF ALL PRODUCTS": "total", "EQUITY OPTIONS": "equity"}

    def day(d):
        try:
            r = get(f"https://cdn.cboe.com/data/us/options/market_statistics/daily/{d}_daily_options", timeout=30)
            j = r.json()
        except (RuntimeError, ValueError):
            return None
        o = {"date": d}
        for k, s in seg.items():
            v = next((x for x in j.get(k, []) if x.get("name") == "VOLUME"), None)
            if v:
                o[s + "_call"], o[s + "_put"] = v["call"], v["put"]
        return o if len(o) > 1 else None

    # 只重试最近两个月里缺的日子；更早的缺口是休市日
    miss = [d for d in want if d not in old.index and (old.empty or d > str(old.index.max())[:10] or d > want[-40])]
    with cf.ThreadPoolExecutor(12) as ex:
        new = [r for r in ex.map(day, miss) if r]
    if new:
        n = pd.DataFrame(new).set_index("date")
        put("pc/modern.csv", pd.concat([old, n]).sort_index().to_csv().encode())


def sibling(rel):
    """在用户自己的仓库副本里找文件（CCC/BB 利差、标普历史成分）。"""
    for s in SIBLINGS:
        if (s / rel).exists():
            return s / rel
    raise RuntimeError(f"找不到 {rel}，把对应仓库放到 siblings/ 下，或设环境变量 GFSI_SIBLINGS")


def members_now():
    m = json.loads(sibling("best-weights/members.json").read_text())
    return sorted(k for k, v in m.items() if any(b is None for _, b in v.get("spans") or []))


def stocks():
    """标普现有成分近两年收盘价，用来接续广度历史。"""
    def one(s):
        try:
            d = yahoo_frame(s.replace(".", "-"), range="2y")
            return s, d.adj
        except (RuntimeError, KeyError, TypeError, IndexError):
            return s, None
    with cf.ThreadPoolExecutor(12) as ex:
        got = {s: v for s, v in ex.map(one, members_now()) if v is not None}
    if len(got) < 450:
        raise RuntimeError(f"只拿到 {len(got)} 只成分股")
    d = pd.DataFrame(got).sort_index()
    p = RAW / "stocks_2y.pkl"
    d.to_pickle(p)


def run(skip_slow=False):
    """全部下载，失败的再补一轮；返回失败清单。"""
    import openpyxl, pdfplumber  # noqa: E401,F401  先在主线程加载：两个线程同时首次加载会撞车
    RAW.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(yahoo, s) for s in YAHOO] + [(cboe, s) for s in CBOE] + [(ecb, s) for s in ECB] + [(file, s) for s in FILES]
    jobs += [(ishares, s) for s in ISHARES] + [(ssga, s) for s in SSGA]
    if not skip_slow:
        jobs += [(f, None) for f in (vxj, tibor, putcall, stocks)]
    t0, bad = time.time(), []
    with cf.ThreadPoolExecutor(16) as ex, cf.ThreadPoolExecutor(4) as ex2:
        todo = {(ex.submit(f, a) if a is not None else ex.submit(f)): f"{f.__name__} {a or ''}" for f, a in jobs}
        todo.update({ex2.submit(fred, s): f"fred {s}" for s in FRED})
        for f in cf.as_completed(todo):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001  任何一个来源坏了都不应拖垮全部
                bad.append((todo[f], str(e)[:120]))
    calls, again, bad = {f"{f.__name__} {a or ''}": (f, a) for f, a in jobs + [(fred, s) for s in FRED]}, bad, []
    for name, _ in again:
        f, a = calls[name]
        try:
            f(a) if a is not None else f()
        except Exception as e:  # noqa: BLE001
            bad.append(f"{name.strip()}：{str(e)[:120]}")
    print(f"下载 {len(todo)} 项，用时 {time.time() - t0:.0f} 秒，失败 {len(bad)} 项" + ("：\n  " + "\n  ".join(bad) if bad else ""))
    return bad
