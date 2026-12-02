"""Extra Yahoo series: closes for FX/Europe/EM credit, plus volume for flow proxies."""
import os, time
import pandas as pd, yfinance as yf
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLOSE = {'^FTSE': 'FTSE', 'EURJPY=X': 'EURJPY', 'GBPUSD=X': 'GBPUSD', 'EMHY': 'EMHY', 'IHYG.L': 'IHYG_L',
         'IEAC.L': 'IEAC_L', 'IBGM.L': 'IBGM_L', 'HYGE.L': 'HYGE_L'}
VOL = {'SPY': 'SPY', 'EEM': 'EEM', 'HYG': 'HYG', 'JNK': 'JNK'}
def dl(tk):
    for k in range(3):
        try:
            df = yf.download(tk, start='1995-01-01', progress=False, auto_adjust=False, threads=False)
            if df is not None and len(df):
                if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                return df
        except Exception as e:
            print('err', tk, e)
        time.sleep(2 + 2 * k)
    return None
if __name__ == '__main__':
    out = {}
    for tk, nm in {**CLOSE, **VOL}.items():
        df = dl(tk)
        if df is None: print(f'{tk:10s} FAILED'); continue
        out[nm] = df['Adj Close'] if 'Adj Close' in df else df['Close']
        if tk in VOL:
            out[nm + '_close'] = df['Close']; out[nm + '_vol'] = df['Volume']
        s = out[nm].dropna(); print(f'{tk:10s} {s.index.min().date()} -> {s.index.max().date()} n={len(s)}')
        time.sleep(0.6)
    d = pd.DataFrame(out).sort_index(); d = d.groupby(level=0).last(); d.index.name = 'date'
    d.to_csv(os.path.join(ROOT, 'data', 'yahoo2.csv'))
