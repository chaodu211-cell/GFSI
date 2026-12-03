"""How much can GFSI features tell tops / bottoms apart? Logistic model, fit 2000-2012, test 2013-2026."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import signals_lab as L, calibrate_two_sided as C

F, Z = L.load(); R = L.fwd(F)
feats = pd.read_pickle('output/feats.pkl').reindex(F.index)
meta = pd.read_csv('output/components_meta.csv', index_col=0)
Zr = Z.reindex(F.index).ffill(limit=3)
def grp(val): return Zr[[c for c in Zr.columns if meta.loc[c, 'asset_class'] == val]].mean(axis=1)
X = pd.DataFrame({'g': F.g, 'pct3y': feats.g_pct3y, 'g_ch10': feats.g_ch10, 'g_ch20': feats.g_ch20,
                  'trend': F.g.rolling(20).mean() - F.g.rolling(100).mean(), 'up': F.up, 'dn': F.dn,
                  'skew': F['skew'], 'risk': F.risk, 'flow': F.flow, 'g_from_max15': feats.g_from_max15,
                  'credit': grp('Credit'), 'credit_ch20': grp('Credit').diff(20), 'equity': grp('Equities'),
                  'rates_ch20': grp('Rates').diff(20), 'fx_ch20': grp('FX').diff(20)})
X_px = pd.DataFrame({'ddhi': feats.px_vs_hi252, 'ret20': F.px.pct_change(20) * 100, 'ret60': F.px.pct_change(60) * 100})
D = pd.concat([X, X_px, R], axis=1).dropna()
IS = D.index <= '2012-12-31'; OS = (D.index >= '2013-01-01')
def fit_eval(name, mask, y, cols):
    d = D[mask]; yy = y[mask]
    tr = d.index <= '2012-12-31'; te = d.index >= '2013-01-01'
    sc = StandardScaler().fit(d.loc[tr, cols]); m = LogisticRegression(C=0.5, max_iter=2000).fit(sc.transform(d.loc[tr, cols]), yy[tr])
    p_te = m.predict_proba(sc.transform(d.loc[te, cols]))[:, 1]; p_tr = m.predict_proba(sc.transform(d.loc[tr, cols]))[:, 1]
    print(f'{name:58s} base rate IS {yy[tr].mean():.2f} OS {yy[te].mean():.2f} | AUC in-sample {roc_auc_score(yy[tr], p_tr):.2f}  out-of-sample {roc_auc_score(yy[te], p_te):.2f}')
    return m, sc
gcols = list(X.columns)
near_hi = D.ddhi >= -5
in_dd = D.ddhi <= -5
y_top = (D.mdd63 <= -C.TOP_HIT).astype(int)
y_bot = (D.above_low < C.BOT_HIT).astype(int)
print(f'--- TOP: days within 5% of 52w high, target = >={C.TOP_HIT:.0f}% drawdown within 3 months')
fit_eval('GFSI features only', near_hi, y_top, gcols)
fit_eval('GFSI + price features', near_hi, y_top, gcols + list(X_px.columns))
fit_eval('price features only', near_hi, y_top, list(X_px.columns))
print('--- BOTTOM: days >=5% below 52w high, target = within 5% of the +-3m low')
fit_eval('GFSI features only', in_dd, y_bot, gcols)
fit_eval('GFSI + price features', in_dd, y_bot, gcols + list(X_px.columns))
fit_eval('price features only', in_dd, y_bot, list(X_px.columns))
print('--- single-feature AUCs (out-of-sample, sign-adjusted)')
for nm, mask, y in [('TOP', near_hi, y_top), ('BOTTOM', in_dd, y_bot)]:
    d = D[mask & OS]; yy = y[mask & OS]
    aucs = {c: roc_auc_score(yy, d[c]) for c in gcols + list(X_px.columns)}
    s = pd.Series(aucs); s = s.where(s >= 0.5, 1 - s).sort_values(ascending=False)
    print(nm, ' '.join(f'{k}:{v:.2f}' for k, v in s.head(8).items()))
