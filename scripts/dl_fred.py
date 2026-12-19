"""Download FRED series: the official API if FRED_API_KEY is set, else the public fredgraph.csv endpoint."""
import os, io, re, time, concurrent.futures as cf
import pandas as pd, requests
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERIES = [
 # vol
 'VIXCLS','EVZCLS','VXEEMCLS','OVXCLS','GVZCLS',
 # credit
 'BAMLH0A0HYM2','BAMLC0A0CM','BAMLC0A4CBBB','BAMLH0A3HYC','BAMLHE00EHYIOAS','BAMLEMCBPIOAS',
 'BAMLEMHBHYCRPIOAS','BAA10Y','AAA10Y',
 # funding / money markets
 'DCPF3M','DCPN3M','DTB3','DTB4WK','SOFR','IORB','DFF','TEDRATE','RIFSPPFAAD90NB',
 # rates
 'DGS10','DGS2','DGS3MO','T10Y2Y','T10YIE','DFII10',
 # fx
 'DEXJPUS','DEXUSEU','DEXSZUS','DEXUSAL','DEXMXUS','DEXBZUS','DEXKOUS','DEXCHUS','DEXCAUS','DEXINUS','DTWEXBGS','DTWEXEMEGS','DTWEXAFEGS',
 # equity / commodities
 'SP500','NASDAQCOM','DJIA','NIKKEI225','DCOILWTICO','DCOILBRENTEU',
 # official stress indices
 'STLFSI4','NFCI','ANFCI','KCFSI',
]
KEY = os.environ.get('FRED_API_KEY', '').strip()
if not re.fullmatch(r'[0-9a-f]{32}', KEY):
    KEY = ''
def fetch(sid):
    """Official FRED API when FRED_API_KEY is set (fredgraph.csv refuses most requests from CI runners)."""
    if KEY:
        r = requests.get('https://api.stlouisfed.org/fred/series/observations',
                         params={'series_id': sid, 'api_key': KEY, 'file_type': 'json'}, timeout=60)
        if r.status_code != 200:
            return None, r.status_code
        obs = r.json().get('observations') or []
        s = pd.Series({pd.Timestamp(o['date']): pd.to_numeric(o['value'], errors='coerce') for o in obs},
                      name=sid, dtype=float)
        return (s.sort_index(), None) if len(s) else (None, 'empty')
    r = requests.get(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}', timeout=60)
    if r.status_code == 200 and r.text[:4] in ('obse', 'DATE'):
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = ['date', sid]
        df['date'] = pd.to_datetime(df['date'])
        df[sid] = pd.to_numeric(df[sid], errors='coerce')
        return df.set_index('date')[sid], None
    return None, r.status_code
def get(sid):
    last = None
    for k in range(5):
        try:
            s, last = fetch(sid)
            if s is not None:
                return sid, s
        except Exception as e:
            last = repr(e)
        # FRED answers 403/429 when a runner sends too many requests: back off longer
        time.sleep((10 if last in (403, 429) else 2) + 5 * k)
    print('FAILED', sid, last); return sid, None
if __name__ == '__main__':
    print('    source:', 'FRED API (FRED_API_KEY)' if KEY else 'fredgraph.csv (no key)')
    out = {}
    with cf.ThreadPoolExecutor(2) as ex:
        for sid, s in ex.map(get, SERIES):
            if s is not None:
                out[sid] = s
                v = s.dropna()
                print(f'{sid:22s} {v.index.min().date()} -> {v.index.max().date()}  n={len(v)}  last={v.iloc[-1]}')
    df = pd.DataFrame(out).sort_index(); df.index.name = 'date'
    df.to_csv(os.path.join(ROOT, 'data', 'fred.csv'))
