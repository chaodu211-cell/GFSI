import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L

F, Z = L.load(); R = L.fwd(F)
g = F['g']
IS = ('2000-01-01', '2012-12-31'); OS = ('2013-01-01', '2026-09-01')
def split(dates):
    d = pd.DatetimeIndex(dates)
    return d[(d >= IS[0]) & (d <= IS[1])], d[(d >= OS[0]) & (d <= OS[1])]

# ---------------- bottom: stress spike then broad relief
peak15 = g.rolling(15, min_periods=10).max()
base120 = g.shift(15).rolling(120, min_periods=60).min()
spike = peak15 - base120
rows = []
for s_min, r, d_min, cd in itertools.product([0.4, 0.6, 0.8, 1.0], [0.0, 0.25, 0.4], [0.0, 0.25, 0.35], [40, 60]):
    if r == 0 and d_min == 0: continue
    cond = (spike >= s_min)
    if r > 0: cond &= (g <= peak15 - r * spike)
    if d_min > 0: cond &= (F['dn'] >= d_min)
    sig = L.first_days(cond, cd)
    a, b = split(sig)
    A = L.summarize(a, R, 'bottom'); B = L.summarize(b, R, 'bottom')
    rows.append(dict(s=s_min, r=r, d=d_min, cd=cd, n_is=A['n'], low5_is=A['near_low5'], ret63_is=A['ret63'], pos_is=A['pos63'],
                     n_os=B['n'], low5_os=B['near_low5'], ret63_os=B['ret63'], pos_os=B['pos63'], worst_os=B['mdd63_worst']))
Bt = pd.DataFrame(rows)
Bt['score_is'] = Bt.low5_is + 0.5 * Bt.pos_is + Bt.ret63_is / 20 - 0.3 * (Bt.n_is < 8)
pd.set_option('display.width', 250)
print('BOTTOM top-12 by in-sample score'); print(Bt.sort_values('score_is', ascending=False).head(12).round(2).to_string(index=False))

# ---------------- top: calm regime + first broad stress pickup + price near high
pct3y = g.rolling(756, min_periods=252).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
calm60 = pct3y.rolling(60, min_periods=40).min()      # lowest percentile reached in last 60 days
hi252 = F['px'].rolling(252, min_periods=126).max()
near_hi = F['px'] / hi252 - 1
rows = []
for q, u, p, cd, cap in itertools.product([0.10, 0.20, 0.35], [0.20, 0.25, 0.30, 0.35], [0.02, 0.03, 0.05], [60], [0.2, 9]):
    cond = (calm60 <= q) & (F['up'] >= u) & (near_hi >= -p) & (g <= cap)
    sig = L.first_days(cond, cd)
    a, b = split(sig)
    A = L.summarize(a, R, 'top'); B = L.summarize(b, R, 'top')
    rows.append(dict(q=q, u=u, p=p, cap=cap, n_is=A['n'], fall5_is=A['fall5_63'], hi5_is=A['near_high5'], ret63_is=A['ret63'],
                     n_os=B['n'], fall5_os=B['fall5_63'], fall10_os=B['fall10_63'], hi5_os=B['near_high5'], ret63_os=B['ret63'], pos_os=B['pos63']))
Tt = pd.DataFrame(rows)
Tt['score_is'] = Tt.fall5_is + 0.5 * Tt.hi5_is - Tt.ret63_is / 20 - 0.3 * (Tt.n_is < 8)
print('\nTOP top-12 by in-sample score'); print(Tt.sort_values('score_is', ascending=False).head(12).round(2).to_string(index=False))
# conditional base rates
nh = near_hi >= -0.03
base = R.dropna(subset=['ret63', 'above_low'])
bnh = base[nh.reindex(base.index).fillna(False)]
print('\nbase all days: P(fall5)=%.2f ret63=%.2f | days within 3%% of 52w high: P(fall5)=%.2f P(fall10)=%.2f ret63=%.2f' % (
    (base.mdd63 <= -5).mean(), base.ret63.median(), (bnh.mdd63 <= -5).mean(), (bnh.mdd63 <= -10).mean(), bnh.ret63.median()))
Bt.to_csv('output/grid_bottom.csv', index=False); Tt.to_csv('output/grid_top.csv', index=False)
