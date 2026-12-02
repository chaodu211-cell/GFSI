"""Two-sided warning mechanism on top of the proxy GFSI.

Bottom signal (capitulation): within the last 10 trading days the GFSI reached >= 85th percentile of
  its own trailing 3-year history, AND global equities (ACWI) fell >= 8% over the last 20 trading days.
Top warning (credit-led divergence): credit-stress sub-index up >= 0.3 sigma over 20 days, GFSI up >= 0.1
  over 20 days, while ACWI is still within 5% of its 52-week high.
Each signal fires on the first qualifying day and is silenced for the next 60 trading days.
Parameters were chosen on 2000-2012 only; 2013-2026 is out of sample.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L, calibrate as cb, build_proxy as bp

RULES = dict(bottom=dict(pct=0.85, look=10, ret20=-8.0), top=dict(credit20=0.3, g20=0.1, near=5.0), cooldown=60)
WEB = os.path.join(bp.OUT, 'web')

def build():
    F, Z = L.load(); R = L.fwd(F)
    meta = pd.read_csv(os.path.join(bp.OUT, 'components_meta.csv'), index_col=0)
    Zr = Z.reindex(F.index).ffill(limit=3)
    credit = Zr[[c for c in Zr.columns if meta.loc[c, 'asset_class'] == 'Credit']].mean(axis=1)
    g = F['g']
    pct = g.rolling(756, min_periods=252).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
    X = pd.DataFrame({'pct3y': pct, 'pmax10': pct.rolling(RULES['bottom']['look'], min_periods=5).max(),
                      'ret20': F['px'].pct_change(20) * 100,
                      'ddhi': (F['px'] / F['px'].rolling(252, min_periods=126).max() - 1) * 100,
                      'g20': g - g.shift(20), 'credit20': credit - credit.shift(20)})
    b = RULES['bottom']; t = RULES['top']
    bot = L.first_days((X.pmax10 >= b['pct']) & (X.ret20 <= b['ret20']), RULES['cooldown'])
    top = L.first_days((X.credit20 >= t['credit20']) & (X.g20 >= t['g20']) & (X.ddhi >= -t['near']), RULES['cooldown'])
    br = cb.breadth_window(Z, mode='win'); css = cb.triggers_quiet(br, 0.40, 40)
    return F, Z, R, X, bot, top, css

def partial(F, d, h=63):
    """outcome so far for signals whose window is not complete"""
    p = F['px']; i = p.index.get_loc(d); w = p.iloc[i:i + h + 1]
    return (w.min() / p.iloc[i] - 1) * 100, (w.max() / p.iloc[i] - 1) * 100, (w.iloc[-1] / p.iloc[i] - 1) * 100, len(w) - 1

if __name__ == '__main__':
    F, Z, R, X, bot, top, css = build()
    rows = []
    for kind, dates in [('底部信号', bot), ('顶部预警', top)]:
        for d in dates:
            r = R.loc[d]; x = X.loc[d]
            done = not np.isnan(r['mdd63'])
            mdd, mup, ret, nd = (r['mdd63'], r['mup63'], r['ret63'], 63) if done else partial(F, d)
            if kind == '底部信号':
                verdict = ('近低点' if r['above_low'] < 5 else '之后又跌') if not np.isnan(r['above_low']) else '待验证'
            else:
                verdict = ('之后跌超 5%' if mdd <= -5 else '误报') if done else ('已跌超 5%' if mdd <= -5 else '待验证')
            rows.append(dict(date=f'{d:%Y-%m-%d}', kind=kind, pct3y=None if np.isnan(x.pct3y) else int(round(x.pct3y * 100)), ret20=round(x.ret20, 1), ddhi=round(x.ddhi, 1),
                             credit20=round(x.credit20, 2), g20=round(x.g20, 2), days=nd,
                             mdd63=round(mdd, 1), mup63=round(mup, 1), ret63=round(ret, 1),
                             above_low=None if np.isnan(r['above_low']) else round(r['above_low'], 1),
                             below_high=None if np.isnan(r['below_high']) else round(r['below_high'], 1), verdict=verdict))
    S = pd.DataFrame(rows).sort_values('date').reset_index(drop=True)
    def txt(v, dd=1):
        if v is None or (isinstance(v, float) and np.isnan(v)): return ''
        s = f'{v:.{dd}f}'; return s[1:] if s.startswith('-') and float(s) == 0 else s
    Out = S.copy()
    Out['pct3y'] = S['pct3y'].map(lambda v: '' if v is None or (isinstance(v, float) and np.isnan(v)) else str(int(v)))
    for c, dd in [('ret20', 1), ('ddhi', 1), ('credit20', 2), ('g20', 2), ('mdd63', 1), ('mup63', 1), ('ret63', 1), ('above_low', 1), ('below_high', 1)]:
        Out[c] = S[c].map(lambda v: txt(v, dd))
    Out.to_csv(os.path.join(WEB, 'signals.csv'), index=False)

    # statistics vs base rates
    base = R.dropna(subset=['ret63', 'above_low'])
    nh = (X.ddhi >= -5).reindex(base.index).fillna(False)
    stat = []
    def add(rule, period, dates, kind):
        a, b2 = period
        dd = pd.DatetimeIndex(dates); dd = dd[(dd >= a) & (dd <= b2)]
        r = R.reindex(dd).dropna(subset=['ret63', 'above_low'])
        if kind == 'bottom':
            stat.append(dict(rule=rule, period=f'{a[:4]}–{b2[:4]}', n=len(r), hit=f"{(r.above_low < 5).sum()}/{len(r)}",
                             hit_pct=round((r.above_low < 5).mean() * 100), base_pct=round((base.above_low < 5).mean() * 100),
                             ret63=round(r.ret63.median(), 1), base_ret63=round(base.ret63.median(), 1),
                             pos63=round((r.ret63 > 0).mean() * 100), base_pos63=round((base.ret63 > 0).mean() * 100)))
        else:
            bb = base[nh]
            stat.append(dict(rule=rule, period=f'{a[:4]}–{b2[:4]}', n=len(r), hit=f"{(r.mdd63 <= -5).sum()}/{len(r)}",
                             hit_pct=round((r.mdd63 <= -5).mean() * 100), base_pct=round((bb.mdd63 <= -5).mean() * 100),
                             ret63=round(r.ret63.median(), 1), base_ret63=round(bb.ret63.median(), 1),
                             pos63=round((r.ret63 > 0).mean() * 100), base_pos63=round((bb.ret63 > 0).mean() * 100)))
    P_IS, P_OS, P_ALL = ('2000-01-01', '2012-12-31'), ('2013-01-01', '2026-12-31'), ('2000-01-01', '2026-12-31')
    for per in (P_IS, P_OS, P_ALL): add('底部信号', per, bot, 'bottom')
    for per in (P_IS, P_OS, P_ALL): add('原 CSS 代理（当抄底信号用）', per, css, 'bottom')
    for per in (P_IS, P_OS, P_ALL): add('顶部预警', per, top, 'top')
    ST = pd.DataFrame(stat); ST['key'] = ST['rule'] + ' ' + ST['period']
    ST.to_csv(os.path.join(WEB, 'sigstats.csv'), index=False)

    # add percentile + signal flags to daily export (used by the page)
    D = pd.read_csv(os.path.join(WEB, 'daily.csv'), index_col=0, parse_dates=True)
    D['pct3y'] = (X['pct3y'] * 100).reindex(D.index).round(0).astype('Int64')
    D.to_csv(os.path.join(WEB, 'daily.csv'), date_format='%Y-%m-%d')
    pd.set_option('display.width', 250)
    print(ST.drop(columns='key').to_string(index=False)); print(Out.to_string(index=False))
