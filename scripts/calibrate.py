"""Grid-search the CSS trigger rule on the proxy breadth against BofA's published trigger months."""
import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import build_proxy as bp

# complete list of BofA CSS trigger months Jan-2020 .. Nov-2026 (Feb-20 + the 8 after it)
KNOWN_2020 = ['2020-02', '2021-11', '2022-02', '2022-06', '2022-09', '2023-03', '2024-08', '2025-04', '2026-11']
KNOWN_OTHER = ['2018-02', '2011-07']

def breadth_window(Z, h=10, thr=0.5, mode='p2p'):
    if mode == 'p2p':
        dz = Z - Z.shift(h)
    else:  # rise from the lowest point inside the window
        dz = Z - Z.rolling(h + 1, min_periods=h).min()
    n = dz.notna().sum(axis=1)
    return pd.DataFrame({'n': n, 'up': (dz > thr).sum(axis=1), 'up_share': (dz > thr).sum(axis=1) / n})

def triggers_quiet(br, on, K, min_n=10):
    """fire when share >= on and no day in the previous K days had share >= on"""
    hit = (br['up_share'] >= on) & (br['n'] >= min_n)
    prev = hit.shift(1).rolling(K, min_periods=1).max().fillna(0).astype(bool)
    return br.index[hit & ~prev]

def score(trig):
    t = pd.DatetimeIndex(trig)
    t20 = t[(t >= '2020-01-01')]
    months = set(t20.strftime('%Y-%m'))
    # allow the proxy to fire in the known month or the one before
    def matched(m):
        p = pd.Period(m, 'M')
        return m in months or str(p - 1) in months
    hits = sum(matched(m) for m in KNOWN_2020)
    ok = set()
    for m in KNOWN_2020:
        p = pd.Period(m, 'M'); ok |= {m, str(p - 1)}
    fp = sum(1 for m in t20.strftime('%Y-%m') if m not in ok)
    return hits, fp, len(t[(t >= '2013-01-01')]), len(t[(t < '2013-01-01')])

if __name__ == '__main__':
    d, C, P, Z, meta, gfsi, sub, br0, dz = bp.main()
    rows = []
    for mode in ['p2p', 'win']:
        br = breadth_window(Z, mode=mode)
        for on, K in itertools.product([0.25, 0.30, 0.35, 0.40, 0.45, 0.50], [20, 40, 60, 90, 120]):
            trig = triggers_quiet(br, on, K)
            h, fp, n13, npre = score(trig)
            rows.append(dict(mode=mode, on=on, K=K, hits_2020_26=h, false_pos_2020_26=fp, n_since2013=n13, n_2000_12=npre))
    res = pd.DataFrame(rows)
    res['score'] = res['hits_2020_26'] - 0.5 * res['false_pos_2020_26'] - 0.1 * (res['n_since2013'] - 16).abs()
    print(res.sort_values('score', ascending=False).head(25).to_string(index=False))
    res.to_csv(os.path.join(bp.OUT, 'calibration_grid.csv'), index=False)


def breadth_both(Z, h=10, thr=0.5):
    up = Z - Z.rolling(h + 1, min_periods=h).min()
    dn = Z - Z.rolling(h + 1, min_periods=h).max()
    n = up.notna().sum(axis=1)
    return pd.DataFrame({'n': n, 'up': (up > thr).sum(axis=1), 'down': (dn < -thr).sum(axis=1),
                         'up_share': (up > thr).sum(axis=1) / n, 'down_share': (dn < -thr).sum(axis=1) / n})


def triggers_symmetric(br, on, off, min_dur=10, min_n=10):
    """risk-off when up_share >= on; back to risk-on when down_share >= off (after min_dur days)."""
    state, since, trig, st = 0, 0, [], []
    for t, r in zip(br.index, br.itertuples()):
        if r.n >= min_n:
            if state == 0 and r.up_share >= on:
                state, since = 1, 0; trig.append(t)
            elif state == 1 and since >= min_dur and r.down_share >= off:
                state = 0
        since += 1
        st.append(state)
    return pd.DatetimeIndex(trig), pd.Series(st, index=br.index)


def run_symmetric_grid(Z):
    br = breadth_both(Z)
    rows = []
    for on, off, md in itertools.product([0.35, 0.40, 0.45], [0.30, 0.35, 0.40, 0.45, 0.50, 0.60], [5, 10, 20]):
        trig, st = triggers_symmetric(br, on, off, md)
        h, fp, n13, npre = score(trig)
        rows.append(dict(on=on, off=off, min_dur=md, hits_2020_26=h, false_pos_2020_26=fp, n_since2013=n13, n_2000_12=npre,
                         riskoff_2011_08_15=int(st.loc['2011-08-15']), riskoff_2011_11_15=int(st.loc['2011-11-15']),
                         riskoff_2012_02_15=int(st.loc['2012-02-15'])))
    res = pd.DataFrame(rows)
    res['score'] = res['hits_2020_26'] - 0.5 * res['false_pos_2020_26'] - 0.1 * (res['n_since2013'] - 16).abs()
    return br, res
