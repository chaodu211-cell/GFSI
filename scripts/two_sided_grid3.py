import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L, build_proxy as bp

F, Z = L.load(); R = L.fwd(F)
feats = pd.read_pickle('output/feats.pkl').reindex(F.index)
meta = pd.read_csv('output/components_meta.csv', index_col=0)
Zr = Z.reindex(F.index).ffill(limit=3)
def grp(col, val): return Zr[[c for c in Zr.columns if meta.loc[c, col] == val]].mean(axis=1)
credit, equity, rates, fxg = grp('asset_class', 'Credit'), grp('asset_class', 'Equities'), grp('asset_class', 'Rates'), grp('asset_class', 'FX')
g = F['g']; pct = feats['g_pct3y']; ddhi = feats['px_vs_hi252']
IS = ('2000-01-01', '2012-12-31'); OS = ('2013-01-01', '2026-09-01')
def split(dates):
    d = pd.DatetimeIndex(dates); return d[(d >= IS[0]) & (d <= IS[1])], d[(d >= OS[0]) & (d <= OS[1])]
base = R.dropna(subset=['ret63'])
for p in (3, 5):
    m = (ddhi >= -p).reindex(base.index).fillna(False)
    b = base[m]; print(f'base days within {p}% of 52w high: n={len(b)} P(fall5)={(b.mdd63<=-5).mean():.2f} P(fall10)={(b.mdd63<=-10).mean():.2f} ret63={b.ret63.median():.2f} mup63={b.mup63.median():.2f}')
rows = []
def run(name, cond, cd=60):
    sig = L.first_days(cond, cd); a, b = split(sig)
    A = L.summarize(a, R, 'top'); B = L.summarize(b, R, 'top')
    ra = R.reindex(a); rb = R.reindex(b)
    rows.append(dict(rule=name, n_is=A['n'], fall5_is=A['fall5_63'], ret63_is=A['ret63'], mup_is=ra['mup63'].median(),
                     n_os=B['n'], fall5_os=B['fall5_63'], fall10_os=B['fall10_63'], ret63_os=B['ret63'], mup_os=rb['mup63'].median()))
trend = g.rolling(20).mean() - g.rolling(100).mean()
for t, p, c in itertools.product([0.10, 0.20, 0.30], [3, 5], [0.5, 0.7]):
    run(f'T3 trend>{t} near{p} pct<{c}', (trend >= t) & (ddhi >= -p) & (pct <= c))
for x, p in itertools.product([0.2, 0.3, 0.5], [3, 5]):
    run(f'T4 credit20d>{x} near{p}', ((credit - credit.shift(20)) >= x) & (ddhi >= -p))
    run(f'T4b credit20d>{x} & eq calm near{p}', ((credit - credit.shift(20)) >= x) & (equity <= 0) & (ddhi >= -p))
skw = F['skew']
for x, p in itertools.product([0.2, 0.3, 0.5], [3, 5]):
    run(f'T5 skew10d>{x} near{p}', ((skw - skw.shift(10)) >= x) & (ddhi >= -p))
for x, p in itertools.product([0.3, 0.5], [3, 5]):
    run(f'T6 credit+rates20d>{x} near{p}', (((credit + rates) / 2 - ((credit + rates) / 2).shift(20)) >= x) & (ddhi >= -p))
T = pd.DataFrame(rows)
T['score_is'] = T.fall5_is - T.ret63_is / 20 - 0.3 * (T.n_is < 8)
pd.set_option('display.width', 250)
print(T.sort_values('score_is', ascending=False).head(20).round(2).to_string(index=False))
