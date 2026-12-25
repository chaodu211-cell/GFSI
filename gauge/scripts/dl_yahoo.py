"""Download daily closes from Yahoo Finance via yfinance (free, unofficial)."""
import os, time
import pandas as pd, yfinance as yf
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TICKERS = {
 # rates vol / other vol
 '^MOVE': 'MOVE', '^V2TX': 'VSTOXX', '^VXJ': 'VXJ', '^VHSI': 'VHSI', '^JNIV': 'JNIV',
 # equity indices (for drawdowns / "global equity lows")
 '^IXIC': 'IXIC', '^NDX': 'NDX', 'ACWI': 'ACWI', 'URTH': 'URTH', '^GSPC': 'SPX', '^STOXX50E': 'SX5E', '^N225': 'N225', '^HSI': 'HSI',
 'EEM': 'EEM', 'EFA': 'EFA', 'VT': 'VT', 'SPY': 'SPY',
 # credit / bonds ETFs
 'HYG': 'HYG', 'JNK': 'JNK', 'LQD': 'LQD', 'EMB': 'EMB', 'IEF': 'IEF', 'TLT': 'TLT', 'SHY': 'SHY', 'IHY': 'IHY',
 # banks / sectors / factor
 'KBE': 'KBE', 'KRE': 'KRE', 'XLF': 'XLF', 'XLU': 'XLU', 'XLP': 'XLP', 'XLY': 'XLY', 'SPHB': 'SPHB', 'SPLV': 'SPLV', 'IWM': 'IWM',
 # fx & commodities
 'JPY=X': 'USDJPY', 'CHF=X': 'USDCHF', 'EURUSD=X': 'EURUSD', 'AUDJPY=X': 'AUDJPY', 'CEW': 'CEW',
 'GC=F': 'GOLD', 'HG=F': 'COPPER', 'CL=F': 'WTI', 'GLD': 'GLD',
 # crypto (risk appetite)
 'BTC-USD': 'BTC',
}
if __name__ == '__main__':
    out = {}
    for tk, name in TICKERS.items():
        for k in range(3):
            try:
                df = yf.download(tk, start='1995-01-01', progress=False, auto_adjust=True, threads=False)
                if df is not None and len(df):
                    s = df['Close']
                    if isinstance(s, pd.DataFrame): s = s.iloc[:, 0]
                    out[name] = s.rename(name)
                    print(f'{tk:10s} {name:8s} {s.index.min().date()} -> {s.index.max().date()} n={len(s)} last={s.iloc[-1]:.3f}')
                    break
            except Exception as e:
                print('err', tk, e)
            time.sleep(2 + 2 * k)
        else:
            print(f'{tk:10s} {name:8s} FAILED/empty')
        time.sleep(0.6)
    df = pd.DataFrame(out).sort_index(); df.index = pd.to_datetime(df.index).tz_localize(None).normalize(); df.index.name = 'date'
    df = df.groupby(level=0).last()
    df.to_csv(os.path.join(ROOT, 'data', 'yahoo.csv'))
