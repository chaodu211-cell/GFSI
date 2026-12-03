"""Two-sided warnings on top of the proxy GFSI, calibrated for the chosen market (default Nasdaq Composite).

Rules were picked by scripts/calibrate_two_sided.py on 2000-2012 data only (procedure fixed in advance, see there):
  Bottom signal: within the last 10 trading days the GFSI reached >= 80th percentile of its trailing 3-year history,
                 AND the index fell >= 8% over the last 20 trading days,
                 AND the trend filter passes: no earlier candidate within 126 trading days at a higher index level
                 (i.e. the previous bottom call in this decline has not failed yet).
  Top warning:   GFSI up >= 0.2 over 20 trading days while the index is within 5% of its 52-week high.
  Every rule is silenced for 60 trading days after it fires.
Hits: bottom = close within 5% of the lowest close in the +-63 days around the signal;
      top    = index falls >= 8% within the next 63 trading days.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L, calibrate as cb, build_proxy as bp
import calibrate_two_sided as C

RULES = dict(bottom=dict(pct=0.80, ret20=8, filter='repeat_fail'), top=dict(family='B', credit20=0, g20=0.2, near=5))
WEB = os.path.join(bp.OUT, 'web')


def build():
    F, Z = L.load(); R = L.fwd(F); X = C.features(F, Z)
    b, t = RULES['bottom'], RULES['top']
    raw = L.first_days((X.pmax10 >= b['pct']) & (X.ret20 <= -b['ret20']), C.COOLDOWN)
    bot = C.trend_filter(raw, X, b['filter'])
    top = C.top_signals(X, t['family'], t['credit20'], t['g20'], t['near'])
    css = cb.triggers_quiet(cb.breadth_window(Z, mode='win'), 0.40, 40)
    return F, Z, R, X, raw, bot, top, css


def extra85(X, bot, gap=5):
    """bottom signals of the same rule at the 85th percentile that are not the same episode as an 80% signal"""
    s85 = C.trend_filter(L.first_days((X.pmax10 >= 0.85) & (X.ret20 <= -RULES['bottom']['ret20']), C.COOLDOWN), X, RULES['bottom']['filter'])
    pos = {d: i for i, d in enumerate(X.index)}
    return pd.DatetimeIndex([d for d in s85 if all(abs(pos[d] - pos[b]) > gap for b in bot)])


def partial(F, d, h=63):
    p = F['px']; i = p.index.get_loc(d); w = p.iloc[i:i + h + 1]
    return (w.min() / p.iloc[i] - 1) * 100, (w.max() / p.iloc[i] - 1) * 100, (w.iloc[-1] / p.iloc[i] - 1) * 100, len(w) - 1


def txt(v, dd=1):
    if v is None or (isinstance(v, float) and np.isnan(v)): return ''
    s = f'{v:.{dd}f}'; return s[1:] if s.startswith('-') and float(s) == 0 else s


if __name__ == '__main__':
    F, Z, R, X, raw, bot, top, css = build()
    last_year = F.index[-1].year
    filtered = raw.difference(bot)
    add85 = extra85(X, bot)
    rows = []
    for kind, dates in [('底部信号', bot), ('85% 门槛新增底部', add85), ('被过滤的底部信号', filtered), ('顶部预警', top)]:
        for d in dates:
            r = R.loc[d]; x = X.loc[d]
            done = not np.isnan(r['mdd63'])
            mdd, mup, ret, nd = (r['mdd63'], r['mup63'], r['ret63'], 63) if done else partial(F, d)
            if kind != '顶部预警':
                verdict = ('近低点' if r['above_low'] < C.BOT_HIT else '之后又跌') if not np.isnan(r['above_low']) else '待验证'
            else:
                hit = mdd <= -C.TOP_HIT
                verdict = ('之后跌超 8%' if hit else '误报') if done else ('已跌超 8%' if hit else '待验证')
            rows.append(dict(date=f'{d:%Y-%m-%d}', kind=kind, verdict=verdict,
                             pct3y='' if np.isnan(x.pct3y) else str(int(round(x.pct3y * 100))),
                             ret20=txt(x.ret20), ddhi=txt(x.ddhi), credit20=txt(x.credit20, 2), g20=txt(x.g20, 2),
                             days=nd, mdd63=txt(mdd), mup63=txt(mup), ret63=txt(ret),
                             above_low=txt(r['above_low']), below_high=txt(r['below_high'])))
    S = pd.DataFrame(rows).sort_values('date').reset_index(drop=True)
    S.to_csv(os.path.join(WEB, 'signals.csv'), index=False)

    # statistics vs base rates
    base = R.dropna(subset=['ret63', 'above_low'])
    nh = (X.ddhi >= -5).reindex(base.index).fillna(False)
    stat = []
    def add(rule, label, dates, kind):
        r = R.reindex(pd.DatetimeIndex(dates)).dropna(subset=['ret63', 'above_low'])
        bb = base if kind == 'bottom' else base[nh]
        if kind == 'bottom':
            hit, bhit = r.above_low < C.BOT_HIT, bb.above_low < C.BOT_HIT
        else:
            hit, bhit = r.mdd63 <= -C.TOP_HIT, bb.mdd63 <= -C.TOP_HIT
        stat.append(dict(rule=rule, period=label, n=len(r), hit=f'{int(hit.sum())}/{len(r)}',
                         hit_pct=round(hit.mean() * 100) if len(r) else '', base_pct=round(bhit.mean() * 100),
                         ret63=round(r.ret63.median(), 1) if len(r) else '', base_ret63=round(bb.ret63.median(), 1),
                         pos63=round((r.ret63 > 0).mean() * 100) if len(r) else '', base_pos63=round((bb.ret63 > 0).mean() * 100)))
    P = [('2000–2012', None, C.IS_END), (f'2013–{last_year}', C.OS_START, None), (f'2000–{last_year}', None, None)]
    nofilter = raw
    for rule, dates, kind in [('底部信号', bot, 'bottom'), ('底部信号（不加趋势过滤）', nofilter, 'bottom'),
                              ('原 CSS 代理（当抄底信号用）', css, 'bottom'), ('顶部预警', top, 'top')]:
        for label, a, b2 in P:
            add(rule, label, C.window(dates, a, b2), kind)
    # walk-forward: re-select the rule every year using only earlier data (same grid and score as the calibration)
    Bc, Tc = C.grids(X)
    for rule, cands, kind in [('底部信号', Bc, 'bottom'), ('顶部预警', Tc, 'top')]:
        sig, picks = C.walk_forward(cands, R, kind, X)
        add(rule, f'滚动前推 2013–{last_year}', sig, kind)
    ST = pd.DataFrame(stat)
    ST.to_csv(os.path.join(WEB, 'sigstats.csv'), index=False)

    D = pd.read_csv(os.path.join(WEB, 'daily.csv'), index_col=0, parse_dates=True)
    D['pct3y'] = (X['pct3y'] * 100).reindex(D.index).round(0).astype('Int64')
    D.to_csv(os.path.join(WEB, 'daily.csv'), date_format='%Y-%m-%d')
    pd.set_option('display.width', 250)
    print(ST.to_string(index=False)); print(S.to_string(index=False))
