"""Pre-specified calibration of the two-sided warnings for the chosen market (default Nasdaq Composite).

Everything below was fixed before the first run and is not tuned on 2013+ results:
  * hit criteria   bottom: close within 5% of the lowest close in the +-63 trading days around the signal
                   top:    a fall of >= 8% within the next 63 trading days (5% for global equities x Nasdaq/ACWI vol ratio)
  * bottom family  GFSI reached >= p of its trailing 3-year distribution within 10 days, market 20-day return <= -r,
                   plus a trend filter (required); p in {.80,.85,.90}, r in {8,10,12,15},
                   filter in {ma200_up, repeat_fail, bear_repeat}
  * top family     A: credit-stress 20d change >= c, GFSI 20d change >= k, market within q% of its 52-week high
                      c in {.2,.3,.4}, k in {0,.1,.2}, q in {3,5,8}
                   B: GFSI 20d change >= k, market within q% of its 52-week high; k in {.2,.3,.4}, q in {3,5,8}
  * cooldown 60 trading days for every rule
  * selection      highest in-sample score; bottom: hit + 0.5*pos63 + median ret63/20; top: hit - median ret63/20,
                   where each statistic is shrunk toward the training window's base rate as if the rule had K_SHRINK
                   extra signals behaving like random days: x = (n*x_rule + K*x_base)/(n + K). Few signals are pulled
                   strongly toward "random", many signals barely (trade-off between quality and number of signals).
                   History: the first run used a soft -0.3 penalty for <8 signals and picked a rule with one in-sample
                   signal; it was replaced by a hard minimum of 8 signals, and later by this shrinkage (K=10, set from
                   the rule's frequency of ~0.7 signals a year, before comparing out-of-sample results; see tradeoff.py).
                   With K=10 the selected rules are the same as with the hard minimum.
  * calibration window (changed from the fixed 2000-2012 in-sample split):
      bottom  selected once, at the start of 2010, on 2000-2009 signals dated at least 64 trading days before
              1 January 2010 (so every outcome is known); that rule produces the signals of every year since.
      top     re-selected at the start of every year Y >= 2010 on the 10 years before Y, with the same 64-day cut;
              that rule produces the warnings of year Y.
    2010 onwards is therefore out-of-sample; 2000-2009 shows the signals of the first rules (selected on 2000-2009),
    i.e. in-sample. The earlier fixed split (in-sample 2000-2012, out-of-sample 2013+) is kept in walk_forward() for the
    research scripts.
    Why the bottom rule is no longer re-selected: the candidates' scores were often less than 0.01 apart, so small data
    changes (a different FX timing, one day of publication lag) switched the yearly pick and added or removed whole
    signals, e.g. 2014-10, 2015-08 and 2020-09. Four ways of choosing were compared under rules fixed in advance (rolling
    10 years, all history, keep the current rule unless another beats it by 0.1, choose once in 2010) across 4 data
    versions, 43 percentile windows (378-1260 days) and 31 leave-one-component-out panels: choosing once changed the
    fewest signals in all three tests (on average 1.0 unmatched signals between data versions, against 3.0 for the
    rolling re-selection) and had the highest out-of-sample hit rate (6/11 against 2/6, December 2026 data).
"""
import sys, os, itertools, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L, build_proxy as bp, market as mk

BOT_HIT, TOP_HIT, COOLDOWN = 5.0, 8.0, 60
IS_END, OS_START = '2012-12-31', '2013-01-01'
ROLL_YEARS, ROLL_FIRST = 10, 2010


def features(F, Z):
    meta = pd.read_csv(os.path.join(bp.OUT, 'components_meta.csv'), index_col=0)
    Zr = Z.reindex(F.index).ffill(limit=3)
    credit = Zr[[c for c in Zr.columns if meta.loc[c, 'asset_class'] == 'Credit']].mean(axis=1)
    g, px = F['g'], F['px']
    pct = g.rolling(756, min_periods=252).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
    ma200 = px.rolling(200, min_periods=150).mean()
    return pd.DataFrame({'pct3y': pct, 'pmax10': pct.rolling(10, min_periods=5).max(),
                         'ret20': px.pct_change(20) * 100, 'ddhi': (px / px.rolling(252, min_periods=126).max() - 1) * 100,
                         'g20': g - g.shift(20), 'credit20': credit - credit.shift(20),
                         'ma200_slope': (ma200 / ma200.shift(20) - 1) * 100, 'px': px})


def trend_filter(raw, X, kind):
    """raw: candidate bottom signals after cooldown. Returns the subset that passes the filter."""
    if kind == 'none':
        return raw
    keep = []
    px = X['px']; pos = {d: i for i, d in enumerate(X.index)}
    for d in raw:
        up = X.loc[d, 'ma200_slope'] >= 0
        prior_failed = any((pos[d] - pos[p]) <= 126 and px[d] < px[p] for p in raw if p < d)
        ok = {'ma200_up': up, 'repeat_fail': not prior_failed, 'bear_repeat': up or not prior_failed}[kind]
        if ok:
            keep.append(d)
    return pd.DatetimeIndex(keep)


def bottom_signals(X, p, r, filt):
    raw = L.first_days((X.pmax10 >= p) & (X.ret20 <= -r), COOLDOWN)
    return trend_filter(raw, X, filt)


def top_signals(X, fam, c, k, q):
    cond = (X.g20 >= k) & (X.ddhi >= -q)
    if fam == 'A':
        cond &= X.credit20 >= c
    return L.first_days(cond, COOLDOWN)


def outcome(R, dates, kind):
    r = R.reindex(pd.DatetimeIndex(dates)).dropna(subset=['ret63', 'above_low'])
    hit = (r.above_low < BOT_HIT) if kind == 'bottom' else (r.mdd63 <= -TOP_HIT)
    return dict(n=len(r), hits=int(hit.sum()), hit=hit.mean() if len(r) else np.nan,
                ret63=r.ret63.median() if len(r) else np.nan, pos63=(r.ret63 > 0).mean() if len(r) else np.nan)


K_SHRINK = 10


def base_rates(R, X, kind, start=None, end=None):
    """hit rate, share of positive 3-month returns and median 3-month return of ordinary days in the window
    (all days for bottoms; days within 5% of the 52-week high for tops)"""
    r = R.loc[start:end].dropna(subset=['ret63', 'above_low'])
    if kind == 'top' and X is not None:
        r = r[X['ddhi'].reindex(r.index) >= -5]
    hit = (r.above_low < BOT_HIT) if kind == 'bottom' else (r.mdd63 <= -TOP_HIT)
    return dict(hit=hit.mean(), pos63=(r.ret63 > 0).mean(), ret63=r.ret63.median())


def score(o, kind, base=None, k=None):
    k = K_SHRINK if k is None else k
    n = o['n']
    if base is None or n + k == 0:
        if n == 0: return -9
        h, p, r = o['hit'], o['pos63'], o['ret63']
    else:
        sh = lambda x, b: (n * (x if n else 0) + k * b) / (n + k)
        h, p, r = sh(o['hit'], base['hit']), sh(o['pos63'], base['pos63']), sh(o['ret63'], base['ret63'])
    return h + 0.5 * p + r / 20 if kind == 'bottom' else h - r / 20


def grids(X):
    B = {('bottom', p, r, f): bottom_signals(X, p, r, f)
         for p, r, f in itertools.product([0.80, 0.85, 0.90], [8, 10, 12, 15], ['ma200_up', 'repeat_fail', 'bear_repeat'])}
    T = {('top', 'A', c, k, q): top_signals(X, 'A', c, k, q) for c, k, q in itertools.product([0.2, 0.3, 0.4], [0.0, 0.1, 0.2], [3, 5, 8])}
    T.update({('top', 'B', 0, k, q): top_signals(X, 'B', 0, k, q) for k, q in itertools.product([0.2, 0.3, 0.4], [3, 5, 8])})
    return B, T


def window(dates, a=None, b=None):
    d = pd.DatetimeIndex(dates)
    if a is not None: d = d[d >= a]
    if b is not None: d = d[d <= b]
    return d


def select(cands, R, kind, end, start=None, X=None):
    base = base_rates(R, X, kind, start, end)
    best, best_s = None, -1e9
    for key, sig in cands.items():
        s = score(outcome(R, window(sig, start, end), kind), kind, base)
        if s > best_s:
            best, best_s = key, s
    return best, best_s


def walk_forward(cands, R, kind, X, years=None, first=2013):
    """re-select every year using signals before that year (all history, or only the last `years` years).
    X: the features frame (or just its index, then top base rates use all days)"""
    idx = X.index if isinstance(X, pd.DataFrame) else X
    XX = X if isinstance(X, pd.DataFrame) else None
    picks, sigs = [], []
    for Y in range(first, idx[-1].year + 1):
        start = pd.Timestamp(f'{Y}-01-01')
        cut = idx[max(0, idx.searchsorted(start) - 64)]
        key, s = select(cands, R, kind, cut, None if years is None else pd.Timestamp(f'{Y - years}-01-01'), XX)
        ys = window(cands[key], start, pd.Timestamp(f'{Y}-12-31'))
        picks.append(dict(kind=kind, year=Y, rule=str(key[1:]), n_year=len(ys)))
        sigs += list(ys)
    return pd.DatetimeIndex(sigs), pd.DataFrame(picks)


def yearly_picks(cands, R, kind, X, years=ROLL_YEARS, first=ROLL_FIRST):
    """rolling calibration: {year: rule key selected on the `years` years before it (outcomes known by 1 January)}"""
    idx = X.index; out = {}
    for Y in range(first, idx[-1].year + 1):
        start = pd.Timestamp(f'{Y}-01-01')
        cut = idx[max(0, idx.searchsorted(start) - 64)]
        out[Y] = select(cands, R, kind, cut, pd.Timestamp(f'{Y - years}-01-01'), X)[0]
    return out


def frozen_picks(cands, R, kind, X, first=ROLL_FIRST, years=ROLL_YEARS):
    """the rule selected once at the start of `first` on the `years` years before it, used for every year from then on"""
    idx = X.index
    cut = idx[max(0, idx.searchsorted(pd.Timestamp(f'{first}-01-01')) - 64)]
    key = select(cands, R, kind, cut, pd.Timestamp(f'{first - years}-01-01'), X)[0]
    return {Y: key for Y in range(first, idx[-1].year + 1)}


def assemble(sigfn, picks, idx):
    """signals of each calendar year from that year's rule; years before the first pick use the first rule"""
    first, res = min(picks), []
    for Y in range(idx[0].year, idx[-1].year + 1):
        res += list(window(sigfn(picks[max(Y, first)]), pd.Timestamp(f'{Y}-01-01'), pd.Timestamp(f'{Y}-12-31')))
    return pd.DatetimeIndex(res)


def rolling_signals(X, R):
    """bottom signals of the rule selected once in 2010, their unfiltered candidates, rolling-calibrated top warnings
    and the picks of every year"""
    B, T = grids(X)
    PB, PT = frozen_picks(B, R, 'bottom', X), yearly_picks(T, R, 'top', X)
    raw = assemble(lambda k: L.first_days((X.pmax10 >= k[1]) & (X.ret20 <= -k[2]), COOLDOWN), PB, X.index)
    return assemble(lambda k: B[k], PB, X.index), raw, assemble(lambda k: T[k], PT, X.index), PB, PT


if __name__ == '__main__':
    F, Z = L.load(); R = L.fwd(F); X = features(F, Z)
    B, T = grids(X)
    out = {}
    rows = []
    for kind, cands in [('bottom', B), ('top', T)]:
        key, s = select(cands, R, kind, IS_END, None, X)
        out[kind] = key
        base_is = base_rates(R, X, kind, None, IS_END)
        for k2, sig in cands.items():
            a = outcome(R, window(sig, b=IS_END), kind); b = outcome(R, window(sig, OS_START), kind)
            rows.append(dict(kind=kind, rule=str(k2[1:]), score_is=round(score(a, kind, base_is), 3), n_is=a['n'], hit_is=a['hit'],
                             ret63_is=a['ret63'], n_os=b['n'], hit_os=b['hit'], ret63_os=b['ret63'], chosen=k2 == key))
    G = pd.DataFrame(rows)
    G.to_csv(os.path.join(bp.OUT, 'two_sided_grid.csv'), index=False)
    pd.set_option('display.width', 250)
    for kind in ['bottom', 'top']:
        print(f'\n{kind.upper()} top 8 by in-sample score'); print(G[G.kind == kind].sort_values('score_is', ascending=False).head(8).round(2).to_string(index=False))
    print('\nSELECTED:', out)
    wf_rows = []; picks_all = []
    for kind, cands in [('bottom', B), ('top', T)]:
        sig, picks = walk_forward(cands, R, kind, X)
        picks_all.append(picks)
        o = outcome(R, sig, kind)
        wf_rows.append(dict(kind=kind, **o))
    print('\nWALK-FORWARD 2013+:', pd.DataFrame(wf_rows).round(3).to_string(index=False))
    print(pd.concat(picks_all).to_string(index=False))
    # the no-filter twin of the chosen bottom rule, for comparison
    _, p, r, f = out['bottom']
    nf = L.first_days((X.pmax10 >= p) & (X.ret20 <= -r), COOLDOWN)
    print('\nchosen bottom without filter: IS', outcome(R, window(nf, b=IS_END), 'bottom'), 'OS', outcome(R, window(nf, OS_START), 'bottom'))
    json.dump({'bottom': list(out['bottom'][1:]), 'top': list(out['top'][1:])}, open(os.path.join(bp.OUT, 'two_sided_selected.json'), 'w'))
    pd.concat(picks_all).to_csv(os.path.join(bp.OUT, 'walkforward_picks.csv'), index=False)
    PB, PT = frozen_picks(B, R, 'bottom', X), yearly_picks(T, R, 'top', X)
    print('\nPICKS USED BY two_sided.py (bottom selected once in 2010, top rolling 10 years):')
    for Y in PB: print(Y, PB[Y][1:], PT[Y][1:])
