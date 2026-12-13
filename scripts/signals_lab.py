"""Event-study helpers for two-sided (top / bottom) warnings built on the proxy GFSI."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import build_proxy as bp, calibrate as cb, evaluate as ev, market as mk

def load(zmode='pit'):
    """signal inputs on point-in-time z scores, with each component as of its publication (build_proxy.asof):
    no day's reading uses data the next morning's run could not have had"""
    d, C, P, Z, meta, gfsi, sub, br0, dz = bp.main(zmode)
    up = Z - Z.rolling(11, min_periods=10).min()
    dn = Z - Z.rolling(11, min_periods=10).max()
    n = up.notna().sum(axis=1)
    F = pd.DataFrame({'g': gfsi, 'risk': sub['pillar:Risk'], 'skew': sub['pillar:Skew'], 'flow': sub['pillar:Flow'],
                      'up': (up > 0.5).sum(axis=1) / n, 'dn': (dn < -0.5).sum(axis=1) / n, 'n': n})
    px = mk.series(d)
    px = px[px.index >= '2000-01-03']
    F = F.reindex(px.index).ffill(limit=3)
    F['px'] = px
    spx = d['y1']['SPX'].dropna()
    F['spx'] = spx.reindex(F.index).ffill(limit=3)
    return F, Z

def fwd(F, col='px'):
    p = F[col].values; N = len(p)
    out = {}
    for h in (21, 63, 126):
        r = np.full(N, np.nan); mdd = np.full(N, np.nan); mup = np.full(N, np.nan)
        for i in range(N - h):
            w = p[i:i + h + 1]
            r[i] = w[-1] / p[i] - 1; mdd[i] = w.min() / p[i] - 1; mup[i] = w.max() / p[i] - 1
        out[f'ret{h}'] = r; out[f'mdd{h}'] = mdd; out[f'mup{h}'] = mup
    lo = np.full(N, np.nan); hi = np.full(N, np.nan)
    for i in range(63, N - 63):
        w = p[i - 63:i + 64]
        lo[i] = p[i] / w.min() - 1; hi[i] = p[i] / w.max() - 1
    out['above_low'] = lo; out['below_high'] = hi
    return pd.DataFrame(out, index=F.index) * 100

def first_days(cond, cooldown):
    """first day of each run of cond, with no signal in the previous `cooldown` rows"""
    idx = []; last = -10**9
    c = cond.fillna(False).values
    for i in range(len(c)):
        if c[i] and (i - last) > cooldown and (i == 0 or not c[i - 1] or (i - last) > cooldown):
            idx.append(i); last = i
    return cond.index[idx]

def summarize(dates, R, kind):
    r = R.loc[R.index.intersection(dates)]
    done = r.dropna(subset=['ret63', 'above_low'])
    if kind == 'bottom':
        return dict(n=len(r), near_low5=(done['above_low'] < 5).mean(), ret21=r['ret21'].median(), ret63=r['ret63'].median(),
                    pos63=(r['ret63'] > 0).mean(), ret126=r['ret126'].median(), mdd63_med=r['mdd63'].median(), mdd63_worst=r['mdd63'].min())
    return dict(n=len(r), near_high5=(done['below_high'] > -5).mean(), near_high3=(done['below_high'] > -3).mean(),
                fall5_63=(r['mdd63'] <= -5).mean(), fall10_63=(r['mdd63'] <= -10).mean(), ret63=r['ret63'].median(),
                pos63=(r['ret63'] > 0).mean(), mup63_med=r['mup63'].median())
