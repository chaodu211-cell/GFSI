"""Two-sided warnings on top of the proxy GFSI, calibrated for the chosen market (default Nasdaq Composite).

The bottom rule was selected once, at the start of 2010, on 2000-2009 and is used for every year since; the top rule is
re-selected at the start of every year on the previous 10 years (procedure fixed in advance, see calibrate_two_sided.py).
Candidate families:
  Bottom signal: within the last 10 trading days the GFSI reached >= p-th percentile of its trailing 3-year history,
                 AND the index fell >= r% over the last 20 trading days, AND a trend filter passes.
  Top warning:   GFSI up >= k over 20 trading days (family A also: credit stress up >= c) while the index is within q%
                 of its 52-week high.
  Every rule is silenced for 60 trading days after it fires.
Hits: bottom = close within 5% of the lowest close in the +-63 days around the signal;
      top    = index falls >= 8% within the next 63 trading days.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L, calibrate as cb, build_proxy as bp
import calibrate_two_sided as C

WEB = os.path.join(bp.OUT, 'web')
FILT = {'repeat_fail': '近 126 个交易日内已有底部候选信号、而纳指现在比那次还低时不发信号',
        'ma200_up': '纳指 200 日均线近 20 天不向下时才发信号',
        'bear_repeat': '纳指 200 日均线向上，或近 126 个交易日内没有更高位置的失败候选时才发信号'}


def bdesc(k):
    return f'近 10 个交易日内 GFSI 达到过去 3 年分布的 {int(round(k[1] * 100))}% 分位以上，且纳指 20 个交易日跌幅 ≥ {k[2]:g}%'


def tdesc(k):
    fam, c, g, q = k[1:]
    s = f'GFSI 20 天上升 ≥ {g:g}'
    if fam == 'A':
        s = f'信用类成分 20 天上升 ≥ {c:g}，' + s
    return s + f'，且纳指距 52 周高点不到 {q:g}%'


def build(with_picks=False):
    F, Z = L.load(); R = L.fwd(F); X = C.features(F, Z)
    bot, raw, top, PB, PT = C.rolling_signals(X, R)
    css = cb.triggers_quiet(cb.breadth_window(Z, mode='win'), 0.40, 40)
    out = (F, Z, R, X, raw, bot, top, css)
    return out + (PB, PT) if with_picks else out


def extra85(X, bot, PB, gap=5):
    """bottom signals of each year's rule with the percentile threshold raised to 85% that are not the same episode
    as a regular signal (nothing is added in years whose rule already uses >= 85%)"""
    def sig(k):
        if k[1] >= 0.85: return pd.DatetimeIndex([])
        return C.bottom_signals(X, 0.85, k[2], k[3])
    s85 = C.assemble(sig, PB, X.index)
    pos = {d: i for i, d in enumerate(X.index)}
    return pd.DatetimeIndex([d for d in s85 if all(abs(pos[d] - pos[b]) > gap for b in bot)])


def partial(F, d, h=63):
    p = F['px']; i = p.index.get_loc(d); w = p.iloc[i:i + h + 1]
    return (w.min() / p.iloc[i] - 1) * 100, (w.max() / p.iloc[i] - 1) * 100, (w.iloc[-1] / p.iloc[i] - 1) * 100, len(w) - 1


def txt(v, dd=1):
    if v is None or (isinstance(v, float) and np.isnan(v)): return ''
    s = f'{v:.{dd}f}'; return s[1:] if s.startswith('-') and float(s) == 0 else s


if __name__ == '__main__':
    F, Z, R, X, raw, bot, top, css, PB, PT = build(with_picks=True)
    last_year = F.index[-1].year
    OS = f'{C.ROLL_FIRST}-01-01'; IS_END = f'{C.ROLL_FIRST - 1}-12-31'
    filtered = raw.difference(bot)
    add85 = extra85(X, bot, PB)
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
            # 2000-2009 come from a rule picked on those same years: shown, never traded
            shown = '样本内' + kind if kind != '顶部预警' and d.year < C.ROLL_FIRST else kind
            rows.append(dict(date=f'{d:%Y-%m-%d}', kind=shown, verdict=verdict,
                             sample='样本内' if d.year < C.ROLL_FIRST else '样本外',
                             pct3y='' if np.isnan(x.pct3y) else str(int(round(x.pct3y * 100))),
                             ret20=txt(x.ret20), ddhi=txt(x.ddhi), credit20=txt(x.credit20, 2), g20=txt(x.g20, 2),
                             days=nd, mdd63=txt(mdd), mup63=txt(mup), ret63=txt(ret),
                             above_low=txt(r['above_low']), below_high=txt(r['below_high'])))
    S = pd.DataFrame(rows).sort_values('date').reset_index(drop=True)
    S.to_csv(os.path.join(WEB, 'signals.csv'), index=False)

    # the rule used in every year, and the data each was selected on (bottom: once, in 2010)
    idx = X.index
    def train(Y):
        cut = idx[max(0, idx.searchsorted(pd.Timestamp(f'{Y}-01-01')) - 64)]
        return f'{max(Y - C.ROLL_YEARS, 2000)}-01 至 {cut:%Y-%m}'
    rr = []
    for Y in PB:
        kb, kt = PB[Y], PT[Y]
        rr.append(dict(year=str(Y) if Y > C.ROLL_FIRST else f'2000–{Y}', btrain=train(C.ROLL_FIRST),
                       bottom=bdesc(kb), bfilter=FILT[kb[3]], ttrain=train(Y), top=tdesc(kt)))
    pd.DataFrame(rr).to_csv(os.path.join(WEB, 'rules.csv'), index=False)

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
    P = [(f'2000–{C.ROLL_FIRST - 1}（样本内）', None, IS_END), (f'{C.ROLL_FIRST}–{last_year}（样本外）', OS, None),
         (f'2000–{last_year}', None, None)]
    for rule, dates, kind in [('底部信号', bot, 'bottom'), ('底部信号（不加趋势过滤）', raw, 'bottom'),
                              ('原 CSS 代理（当抄底信号用）', css, 'bottom'), ('顶部预警', top, 'top')]:
        for label, a, b2 in P:
            add(rule, label, C.window(dates, a, b2), kind)
    ST = pd.DataFrame(stat)
    ST.to_csv(os.path.join(WEB, 'sigstats.csv'), index=False)

    D = pd.read_csv(os.path.join(WEB, 'daily.csv'), index_col=0, parse_dates=True)
    D = D.drop(columns=['zone'], errors='ignore')
    D['pct3y'] = (X['pct3y'] * 100).reindex(D.index).round(0).astype('Int64')
    D.to_csv(os.path.join(WEB, 'daily.csv'), date_format='%Y-%m-%d')
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80)
    print(pd.DataFrame(rr).to_string(index=False)); print(ST.to_string(index=False)); print(S.to_string(index=False))
