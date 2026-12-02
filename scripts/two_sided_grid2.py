import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L

F, Z = L.load(); R = L.fwd(F)
feats = pd.read_pickle('output/feats.pkl').reindex(F.index)
g = F['g']; pct = feats['g_pct3y']; ddhi = feats['px_vs_hi252']
IS = ('2000-01-01', '2012-12-31'); OS = ('2013-01-01', '2026-09-01')
def split(dates):
    d = pd.DatetimeIndex(dates); return d[(d >= IS[0]) & (d <= IS[1])], d[(d >= OS[0]) & (d <= OS[1])]
pd.set_option('display.width', 250)

# ---------- bottom: extreme stress percentile + deep drawdown (+ optional turn)
pmax10 = pct.rolling(10, min_periods=5).max()
rows = []
for p_ext, dd, turn, cd in itertools.product([0.85, 0.90, 0.95], [8, 12, 15], ['none', 'g-0.1', 'g-0.2', 'dn0.3'], [40, 60]):
    cond = (pmax10 >= p_ext) & (ddhi <= -dd)
    if turn == 'g-0.1': cond &= feats['g_from_max15'] <= -0.1
    if turn == 'g-0.2': cond &= feats['g_from_max15'] <= -0.2
    if turn == 'dn0.3': cond &= F['dn'] >= 0.3
    sig = L.first_days(cond, cd); a, b = split(sig)
    A = L.summarize(a, R, 'bottom'); B = L.summarize(b, R, 'bottom')
    rows.append(dict(p=p_ext, dd=dd, turn=turn, cd=cd, n_is=A['n'], low5_is=A['near_low5'], ret63_is=A['ret63'], pos_is=A['pos63'],
                     n_os=B['n'], low5_os=B['near_low5'], ret63_os=B['ret63'], pos_os=B['pos63'], mdd_os=B['mdd63_med'], worst_os=B['mdd63_worst']))
Bt = pd.DataFrame(rows)
Bt['score_is'] = Bt.low5_is + 0.5 * Bt.pos_is + Bt.ret63_is / 20 - 0.3 * (Bt.n_is < 8)
print('BOTTOM (extreme + depth), top-15 by in-sample score'); print(Bt.sort_values('score_is', ascending=False).head(15).round(2).to_string(index=False))

# ---------- top: calm base, stress turning up, price still near the high
pmin = {k: pct.rolling(k, min_periods=k // 2).min() for k in (40, 60)}
rows = []
for q, win, k, p, cd in itertools.product([0.2, 0.3, 0.4], [40, 60], [0.15, 0.25, 0.35], [3, 5], [60]):
    cond = (pmin[win] <= q) & (feats['g_ch10'] >= k) & (ddhi >= -p)
    sig = L.first_days(cond, cd); a, b = split(sig)
    A = L.summarize(a, R, 'top'); B = L.summarize(b, R, 'top')
    rows.append(dict(q=q, win=win, k=k, p=p, n_is=A['n'], fall5_is=A['fall5_63'], hi5_is=A['near_high5'], ret63_is=A['ret63'],
                     n_os=B['n'], fall5_os=B['fall5_63'], fall10_os=B['fall10_63'], hi5_os=B['near_high5'], hi3_os=B['near_high3'], ret63_os=B['ret63'], pos_os=B['pos63']))
Tt = pd.DataFrame(rows)
Tt['score_is'] = Tt.fall5_is + 0.5 * Tt.hi5_is - Tt.ret63_is / 20 - 0.3 * (Tt.n_is < 8)
print('\nTOP (calm + stress turning up + near high), top-15 by in-sample score'); print(Tt.sort_values('score_is', ascending=False).head(15).round(2).to_string(index=False))
Bt.to_csv('output/grid_bottom2.csv', index=False); Tt.to_csv('output/grid_top2.csv', index=False)
