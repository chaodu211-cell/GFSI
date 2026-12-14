"""Pre-registered test (output/bottom_nofilter/预注册.md, 2026-12-14): B1 without its trend filter (B1n).

B1 = GFSI >= 80% of its trailing 3-year history within 10 days, Nasdaq 20-day return <= -8%, 60-day cooldown, and
the Nasdaq 200-day average not falling on the candidate day. B1n drops the last condition; the cooldown comes before
the filter, so B1n is B1 plus the candidates the filter removed. Both are written for the same data versions,
percentile windows, leave-one-out panels and parameter neighbourhood as bottom_confirm (2010 onwards).
The strategy-level tests are in bottom_nofilter_strategy.mjs.
"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import build_proxy as bp, signals_lab as L, calibrate_two_sided as C, bottom_confirm as B

warnings.filterwarnings('ignore')
OUT = os.path.join(bp.OUT, 'bottom_nofilter'); os.makedirs(OUT, exist_ok=True)
START = '2010-01-01'


def rules(X, p=0.80, r=8.0, cooldown=60):
    raw = L.first_days((X.pmax10 >= p) & (X.ret20 <= -r), cooldown)
    return {'B1': C.trend_filter(raw, X, 'ma200_up'), 'B1n': raw}


if __name__ == '__main__':
    d = bp.load_all()
    Vs = {k: B.variant(d, *v) for k, v in B.DATA.items()}
    V = Vs['main']; X = B.features(V)
    sets = []
    def add(fam, var, S, extra=None):
        sets.extend(dict(family=fam, variant=str(var), rule=k, dates=[f'{x:%Y-%m-%d}' for x in s if x >= pd.Timestamp(START)], **(extra or {}))
                    for k, s in S.items())
    add('main', 'main', rules(X))
    for k in list(B.DATA)[1:]:
        add('data', k, rules(B.features(Vs[k])))
    for w in range(378, 1261, 21):
        add('win', w, rules(X if w == 756 else B.features(V, win=w)))
    for c in V['Z'].columns:
        add('loo', c, rules(B.features(V, drop=c)))
    nb = {'p': [.64, .68, .72, .76, .84, .88, .92, .96], 'r': [6.4, 6.8, 7.2, 7.6, 8.4, 8.8, 9.2, 9.6], 'cooldown': [48, 54, 66, 72]}
    for par, vals in nb.items():
        for v in vals:
            add('param', f'{par}={v}', rules(X, **{par: v}))
    json.dump(sets, open(os.path.join(OUT, 'signals_all.json'), 'w'))
    for s in sets:
        if s['family'] == 'main': print(s['rule'], s['dates'])
