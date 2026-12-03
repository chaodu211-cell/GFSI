"""Two-sided warnings on top of the proxy GFSI, calibrated for the chosen market (default Nasdaq Composite).

Rules are re-selected at the start of every year on the previous 10 years (rolling window, procedure fixed in advance,
see calibrate_two_sided.py). Candidate families:
  Bottom signal: within the last 10 trading days the GFSI reached >= p-th percentile of its trailing 3-year history,
                 AND the index fell >= r% over the last 20 trading days, AND a trend filter passes.
  Top warning:   GFSI up >= k over 20 trading days (family A also: credit stress up >= c) while the index is within q%
                 of its 52-week high.
  Every rule is silenced for 60 trading days after it fires.
Top-warning zone (not calibrated, no fitted threshold): the 20-day average of the GFSI is above its 100-day average,
i.e. stress is trending up. It is a warning state only; the model says nothing about positions.
Hits: bottom = close within 5% of the lowest close in the +-63 days around the signal;
      top    = index falls >= 8% within the next 63 trading days.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L, calibrate as cb, build_proxy as bp
import calibrate_two_sided as C, turning_points as TP

ZONE = (20, 100)          # top-warning zone: MA20(GFSI) > MA100(GFSI)
DD_MIN = 15.0             # drawdowns checked against the zone: peak-to-trough falls of at least this many %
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


def zone_state(F):
    g = F['g']; a, b = ZONE
    ma = lambda n: g.rolling(n, min_periods=int(n * 0.8)).mean()
    return (ma(a) > ma(b)) & ma(b).notna()


def drawdowns(px, depth=DD_MIN):
    """swing declines of >= depth% from a 15% zigzag: (peak, trough, peak value, trough value, trough not yet confirmed)"""
    zz = TP.zigzag(px, depth)
    piv = list(zz['kind'].items()); out = []
    for i, (d, k) in enumerate(piv):
        if k != 'top': continue
        nxt = piv[i + 1][0] if i + 1 < len(piv) else None
        seg = px.loc[d:nxt] if nxt is not None else px.loc[d:]
        tr = seg.idxmin()
        if (seg.min() / px.loc[d] - 1) * 100 <= -depth:
            out.append((d, tr, px.loc[d], seg.min(), nxt is None))
    return out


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
            rows.append(dict(date=f'{d:%Y-%m-%d}', kind=kind, verdict=verdict,
                             sample='样本内' if d.year < C.ROLL_FIRST else '样本外',
                             pct3y='' if np.isnan(x.pct3y) else str(int(round(x.pct3y * 100))),
                             ret20=txt(x.ret20), ddhi=txt(x.ddhi), credit20=txt(x.credit20, 2), g20=txt(x.g20, 2),
                             days=nd, mdd63=txt(mdd), mup63=txt(mup), ret63=txt(ret),
                             above_low=txt(r['above_low']), below_high=txt(r['below_high'])))
    S = pd.DataFrame(rows).sort_values('date').reset_index(drop=True)
    S.to_csv(os.path.join(WEB, 'signals.csv'), index=False)

    # the rule used in every year
    idx = X.index
    rr = []
    for Y in PB:
        cut = idx[max(0, idx.searchsorted(pd.Timestamp(f'{Y}-01-01')) - 64)]
        kb, kt = PB[Y], PT[Y]
        rr.append(dict(year=str(Y) if Y > C.ROLL_FIRST else f'2000–{Y}', train=f'{max(Y - C.ROLL_YEARS, 2000)}-01 至 {cut:%Y-%m}',
                       bottom=bdesc(kb), bfilter=FILT[kb[3]], top=tdesc(kt)))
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

    # top-warning zone: how often it is on, and what followed zone days vs other days
    zone = zone_state(F)
    zs = []
    rz = R.dropna(subset=['mdd63'])
    for label, a, b2 in P:
        z = zone.loc[a:b2]; r = rz.loc[a:b2]; zi = zone.reindex(r.index).fillna(False)
        ins, out = r[zi], r[~zi]
        ent = int((z & ~z.shift(1, fill_value=False)).sum())
        zs.append(dict(period=label, days_pct=round(z.mean() * 100), entries=ent,
                       fall_in=round((ins.mdd63 <= -C.TOP_HIT).mean() * 100), fall_out=round((out.mdd63 <= -C.TOP_HIT).mean() * 100),
                       ret63_in=round(ins.ret63.median(), 1), ret63_out=round(out.ret63.median(), 1)))
    ZS = pd.DataFrame(zs)
    ZS.to_csv(os.path.join(WEB, 'zonestats.csv'), index=False)
    # every swing decline of >= 15%: was the zone on before half of the fall had happened? lead = trading days from the
    # start of that zone spell to the peak (negative: the zone came on after the peak)
    px = F['px'].dropna(); dd = []
    zr = zone.reindex(px.index).fillna(False); run_start = zr.index.to_series().where(zr & ~zr.shift(1, fill_value=False)).ffill()
    pos = {d: i for i, d in enumerate(px.index)}
    for pk, tr, pv, tv, open_ in drawdowns(px):
        depth = (tv / pv - 1) * 100
        seg = px.loc[pk:tr]
        half = seg.index[(seg / pv - 1) * 100 <= depth / 2][0]
        on = zr.loc[pk:tr]
        first = on[on].index[0] if on.any() else None
        st = run_start.loc[first] if first is not None else None
        dd.append(dict(peak=f'{pk:%Y-%m-%d}', trough=f'{tr:%Y-%m-%d}' + ('（未确认）' if open_ else ''), depth=txt(depth),
                       zone_start=f'{st:%Y-%m-%d}' if st is not None else '',
                       lead=(pos[pk] - pos[st]) if st is not None else '',
                       fall_at=txt((px.loc[first] / pv - 1) * 100) if first is not None else '',
                       half=f'{half:%Y-%m-%d}', early='是' if first is not None and first <= half else '否',
                       sample='样本内' if pk.year < C.ROLL_FIRST else '样本外'))
    DDT = pd.DataFrame(dd)
    DDT.to_csv(os.path.join(WEB, 'zone_dd.csv'), index=False)
    pk_ = pd.to_datetime(DDT.peak)
    for i, (label, a, b2) in enumerate(P):
        m = DDT[(pk_ >= (a or '1900')) & (pk_ <= (b2 or '2100'))]
        ZS.loc[i, 'early'] = f"{(m.early == '是').sum()}/{len(m)}"
    ZS.to_csv(os.path.join(WEB, 'zonestats.csv'), index=False)

    D = pd.read_csv(os.path.join(WEB, 'daily.csv'), index_col=0, parse_dates=True)
    D['pct3y'] = (X['pct3y'] * 100).reindex(D.index).round(0).astype('Int64')
    D['zone'] = zone.reindex(D.index).fillna(False).astype(int)
    D.to_csv(os.path.join(WEB, 'daily.csv'), date_format='%Y-%m-%d')
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80)
    print(pd.DataFrame(rr).to_string(index=False)); print(ST.to_string(index=False)); print(ZS.to_string(index=False))
    print(DDT.to_string(index=False)); print(S.to_string(index=False))
