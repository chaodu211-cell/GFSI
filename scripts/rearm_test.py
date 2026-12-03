"""Test (decided on 2000-2012 only): allow a second bottom signal inside the cooldown when the decline escalates
in a bull-market correction: index >= e below the previous signal, GFSI percentile at a new high for the episode,
200-day average still rising."""
import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L, calibrate_two_sided as C

def escalations(base, X, p, r, e, cooldown=60):
    cond = (X.pmax10 >= p) & (X.ret20 <= -r)
    idx = X.index; out = []
    for d0 in base:
        i0 = idx.get_loc(d0); px0 = X.px.iloc[i0]; ep = X.pct3y.iloc[i0]
        for i in range(i0 + 1, min(i0 + cooldown + 1, len(idx))):
            if cond.iloc[i] and X.px.iloc[i] <= px0 * (1 - e) and X.pct3y.iloc[i] > ep and X.ma200_slope.iloc[i] >= 0:
                out.append(idx[i]); break
            ep = max(ep, X.pct3y.iloc[i])
    return pd.DatetimeIndex(out)

if __name__ == '__main__':
    F, Z = L.load(); R = L.fwd(F); X = C.features(F, Z)
    p, r = 0.80, 8
    raw = L.first_days((X.pmax10 >= p) & (X.ret20 <= -r), C.COOLDOWN)
    rows = []
    for filt, e in itertools.product(['repeat_fail', 'bear_repeat'], [None, 0.05, 0.08]):
        base = C.trend_filter(raw, X, filt)
        sig = base if e is None else base.union(escalations(base, X, p, r, e))
        a = C.outcome(R, C.window(sig, b=C.IS_END), 'bottom'); b = C.outcome(R, C.window(sig, C.OS_START), 'bottom')
        esc = [] if e is None else [f'{d:%Y-%m-%d}' for d in sig.difference(base)]
        rows.append(dict(filter=filt, rearm=e, score_is=round(C.score(a, 'bottom'), 3), is_=f"{a['hits']}/{a['n']}", ret63_is=round(a['ret63'], 1),
                         os_=f"{b['hits']}/{b['n']}", ret63_os=round(b['ret63'], 1), added=' '.join(esc)))
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
    print(pd.DataFrame(rows).to_string(index=False))
