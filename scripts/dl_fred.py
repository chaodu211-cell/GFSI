"""Download FRED series via the public fredgraph.csv endpoint (no API key)."""
import os, io, time, concurrent.futures as cf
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
def get(sid):
    last = None
    for k in range(5):
        try:
            r = requests.get(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}', timeout=60)
            if r.status_code == 200 and r.text[:4] in ('obse', 'DATE'):
                df = pd.read_csv(io.StringIO(r.text))
                df.columns = ['date', sid]
                df['date'] = pd.to_datetime(df['date'])
                df[sid] = pd.to_numeric(df[sid], errors='coerce')
                return sid, df.set_index('date')[sid]
            last = r.status_code
        except Exception as e:
            last = repr(e)
        # FRED answers 403/429 when a runner sends too many requests: back off longer
        time.sleep((10 if last in (403, 429) else 2) + 5 * k)
    print('FAILED', sid, last); return sid, None
if __name__ == '__main__':
    out = {}
    with cf.ThreadPoolExecutor(2) as ex:
        for sid, s in ex.map(get, SERIES):
            if s is not None:
                out[sid] = s
                v = s.dropna()
                print(f'{sid:22s} {v.index.min().date()} -> {v.index.max().date()}  n={len(v)}  last={v.iloc[-1]}')
    df = pd.DataFrame(out).sort_index(); df.index.name = 'date'
    df.to_csv(os.path.join(ROOT, 'data', 'fred.csv'))
