"""Download Cboe daily put/call volumes.
- 2006-11 .. 2019-10-04 : legacy CSVs (totalpc, equitypc, indexpc, etppc)
- 2019-10-07 .. today   : daily JSON market statistics (one request per business day)
Output: data/cboe_putcall.csv  (date, <segment>_call, <segment>_put, <segment>_pc)
"""
import json, os, sys, time, concurrent.futures as cf
import pandas as pd, requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw', 'cboe_daily_json'); os.makedirs(RAW, exist_ok=True)
SEG = {'SUM OF ALL PRODUCTS': 'total', 'INDEX OPTIONS': 'index', 'EQUITY OPTIONS': 'equity',
       'EXCHANGE TRADED PRODUCTS': 'etp', 'SPX + SPXW + SPXO': 'spx', 'SPX + SPXW': 'spx',
       'CBOE VOLATILITY INDEX (VIX)': 'vix'}

def legacy():
    out = []
    for f in ['totalpc', 'equitypc', 'indexpc', 'etppc']:
        p = os.path.join(ROOT, 'data', 'raw', f'cboe_old_{f}.csv')
        lines = open(p).read().splitlines()
        hdr = next(i for i, l in enumerate(lines) if l.upper().startswith('DATE'))
        df = pd.read_csv(p, skiprows=hdr, skipinitialspace=True)
        df.columns = [c.strip().upper() for c in df.columns]
        df['DATE'] = pd.to_datetime(df['DATE'], format='mixed')
        seg = f.replace('pc', '')
        df = df.rename(columns={'CALLS': 'CALL', 'PUTS': 'PUT'})
        df = df.set_index('DATE')[['CALL', 'PUT']].rename(columns={'CALL': f'{seg}_call', 'PUT': f'{seg}_put'})
        out.append(df)
    return pd.concat(out, axis=1)

def fetch(d):
    fn = os.path.join(RAW, f'{d}.json')
    if not os.path.exists(fn):
        for k in range(4):
            try:
                r = requests.get(f'https://cdn.cboe.com/data/us/options/market_statistics/daily/{d}_daily_options', timeout=30)
                if r.status_code == 200 and r.text.strip().startswith('{'):
                    open(fn, 'w').write(r.text); break
                if r.status_code in (403, 404):
                    return None
            except Exception:
                time.sleep(1 + 2 * k)
        else:
            return None
    try:
        j = json.load(open(fn))
    except Exception:
        return None
    row = {'date': pd.Timestamp(d)}
    for k, seg in SEG.items():
        if k in j:
            v = next((x for x in j[k] if x.get('name') == 'VOLUME'), None)
            if v:
                row[f'{seg}_call'] = v['call']; row[f'{seg}_put'] = v['put']
    return row

def modern(start='2019-10-07'):
    days = pd.bdate_range(start, pd.Timestamp.today().normalize()).strftime('%Y-%m-%d')
    rows = []
    with cf.ThreadPoolExecutor(8) as ex:
        for r in ex.map(fetch, days):
            if r and len(r) > 1:
                rows.append(r)
    return pd.DataFrame(rows).set_index('date').sort_index()

if __name__ == '__main__':
    a = legacy(); b = modern()
    df = pd.concat([a[a.index < b.index.min()], b])
    df = df[~df.index.duplicated(keep='last')]
    for seg in ['total', 'index', 'equity', 'etp', 'spx', 'vix']:
        if f'{seg}_put' in df:
            df[f'{seg}_pc'] = df[f'{seg}_put'] / df[f'{seg}_call']
    df.index.name = 'date'
    df.to_csv(os.path.join(ROOT, 'data', 'cboe_putcall.csv'))
    print(df.shape, df.index.min(), df.index.max()); print(df.tail())
