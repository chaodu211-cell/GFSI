import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L

F, Z = L.load(); R = L.fwd(F)
feats = pd.read_pickle('output/feats.pkl').reindex(F.index)
meta = pd.read_csv('output/components_meta.csv', index_col=0)
Zr = Z.reindex(F.index).ffill(limit=3)
credit = Zr[[c for c in Zr.columns if meta.loc[c, 'asset_class'] == 'Credit']].mean(axis=1)
g = F['g']; pct = feats['g_pct3y']; ddhi = feats['px_vs_hi252']; ret20 = F['px'].pct_change(20) * 100
g20 = g - g.shift(20)
IS = ('2000-01-01', '2012-12-31'); OS = ('2013-01-01', '2026-09-01')
def split(dates):
    d = pd.DatetimeIndex(dates); return d[(d >= IS[0]) & (d <= IS[1])], d[(d >= OS[0]) & (d <= OS[1])]
pd.set_option('display.width', 250)
# directions
D = pd.DataFrame({'g20': g20, 'ret20': ret20, 'dn': F['dn'], 'above_low': R['above_low'], 'mdd63': R['mdd63'], 'ddhi': ddhi}).dropna()
print('corr (days >=5% below high) with above_low:', D[D.ddhi <= -5][['g20', 'ret20', 'dn']].corrwith(D[D.ddhi <= -5].above_low).round(2).to_dict())
print('corr (days within 5% of high) with mdd63:', D[D.ddhi >= -5][['g20', 'ret20', 'dn']].corrwith(D[D.ddhi >= -5].mdd63).round(2).to_dict())

rows = []
pmax10 = pct.rolling(10, min_periods=5).max()
for p, r, dd, cd in itertools.product([0.80, 0.85, 0.90, 0.95], [0, 5, 8, 10], [0, 10, 15], [40, 60]):
    cond = (pmax10 >= p)
    if r: cond &= ret20 <= -r
    if dd: cond &= ddhi <= -dd
    if not (r or dd): continue
    sig = L.first_days(cond, cd); a, b = split(sig)
    A = L.summarize(a, R, 'bottom'); B = L.summarize(b, R, 'bottom')
    rows.append(dict(p=p, ret20=r, dd=dd, cd=cd, n_is=A['n'], low5_is=A['near_low5'], ret63_is=A['ret63'], pos_is=A['pos63'],
                     n_os=B['n'], low5_os=B['near_low5'], ret63_os=B['ret63'], pos_os=B['pos63'], mdd_os=B['mdd63_med'], worst_os=B['mdd63_worst']))
Bt = pd.DataFrame(rows); Bt['score_is'] = Bt.low5_is + 0.5 * Bt.pos_is + Bt.ret63_is / 20 - 0.3 * (Bt.n_is < 8)
print('\nBOTTOM grid (top 15 in-sample)'); print(Bt.sort_values('score_is', ascending=False).head(15).round(2).to_string(index=False))

rows = []
for k, p, q, cd in itertools.product([0.2, 0.3, 0.4, 0.5], [3, 5], [1.0, 0.6], [60]):
    cond = (g20 >= k) & (ddhi >= -p) & (pct <= q)
    sig = L.first_days(cond, cd); a, b = split(sig)
    A = L.summarize(a, R, 'top'); B = L.summarize(b, R, 'top')
    rows.append(dict(rule=f'g20>={k} near{p} pct<={q}', n_is=A['n'], fall5_is=A['fall5_63'], fall10_is=A['fall10_63'], ret63_is=A['ret63'],
                     n_os=B['n'], fall5_os=B['fall5_63'], fall10_os=B['fall10_63'], ret63_os=B['ret63'], pos_os=B['pos63']))
for x, p in itertools.product([0.2, 0.3, 0.4], [3, 5]):
    cond = ((credit - credit.shift(20)) >= x) & (ddhi >= -p) & (g20 >= 0.1)
    sig = L.first_days(cond, 60); a, b = split(sig)
    A = L.summarize(a, R, 'top'); B = L.summarize(b, R, 'top')
    rows.append(dict(rule=f'credit20>={x} & g20>=0.1 near{p}', n_is=A['n'], fall5_is=A['fall5_63'], fall10_is=A['fall10_63'], ret63_is=A['ret63'],
                     n_os=B['n'], fall5_os=B['fall5_63'], fall10_os=B['fall10_63'], ret63_os=B['ret63'], pos_os=B['pos63']))
Tt = pd.DataFrame(rows); Tt['score_is'] = Tt.fall5_is - Tt.ret63_is / 20 - 0.3 * (Tt.n_is < 8)
print('\nTOP grid (sorted by in-sample)'); print(Tt.sort_values('score_is', ascending=False).round(2).to_string(index=False))
