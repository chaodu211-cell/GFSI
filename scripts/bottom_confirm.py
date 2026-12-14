"""Pre-registered test (output/bottom_confirm/预注册.md, 2026-12-14): bottom signals that wait for a turn.

The candidates keep the bottom rule selected once in 2010 (GFSI >= 80% of its trailing 3-year history within 10 days,
Nasdaq 20-day return <= -8%, 200-day average not falling on the candidate day, 60-day cooldown) and only delay the entry
to the first day t on which a turn condition holds while the candidate condition held on some day in the last 10:
  Tp   Nasdaq close above its 10-day average
  Tb   stress breadth turning down: share of components >= 0.5 below their 10-day max exceeds the share >= 0.5 above
       their 10-day min (the CSS convention)
  Tpb  both
Baselines: B0 the rule re-selected every year on the previous 10 years (main), B1 the rule selected once in 2010.

Signal-level output (output/bottom_confirm/): every rule's signals on 4 data versions, 43 percentile windows and
31 leave-one-component-out panels (signals_all.json), their stability against the main version (stability.csv) and
the outcome of every main-version signal (events.csv). The strategy-level tests are in bottom_confirm_strategy.mjs.
"""
import sys, os, json, itertools, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
import build_proxy as bp, signals_lab as L, calibrate_two_sided as C, market as mk

warnings.filterwarnings('ignore')
OUT = os.path.join(bp.OUT, 'bottom_confirm'); os.makedirs(OUT, exist_ok=True)
RULES = ('B0', 'B1', 'Tp', 'Tb', 'Tpb')
DATA = {'main': ('asof', True), 'mixedFX': ('mixed', True), 'noLate': ('asof', False), 'mixedFX_noLate': ('mixed', False)}


def variant(d, fx='asof', late=True):
    """point-in-time z scores of one data version (main = what two_sided.py uses: FX as of the previous day, the six
    late-published components read a day later)"""
    Cm = bp.build_components(d, fx=fx)
    cal = pd.bdate_range(bp.START, d['VIX'].index.max())
    cal = cal[cal.isin(d['VIX'].index) | cal.isin(d['y1']['SPX'].dropna().index)]
    P = bp.to_panel(Cm, cal)
    if late:
        P = bp.asof(P)
    meta = pd.DataFrame({k: dict(asset_class=v[2]) for k, v in Cm.items()}).T
    px = mk.series(d)
    return dict(Z=bp.zscores(P, 'pit'), meta=meta, px=px[px.index >= '2000-01-03'])


def pct_rank(g, win, minp=252):
    """trailing percentile of today's reading, identical to calibrate_two_sided.features for any window"""
    v = g.values.astype(float); N = len(v); out = np.full(N, np.nan)
    W = sliding_window_view(np.concatenate([np.full(win - 1, np.nan), v]), win)
    last, prev = W[:, -1], W[:, :-1]
    cnt = (~np.isnan(prev)).sum(axis=1) + (~np.isnan(last))
    with np.errstate(invalid='ignore', divide='ignore'):
        res = (prev < last[:, None]).sum(axis=1) / (np.minimum(np.arange(1, N + 1), win) - 1)
    ok = (cnt >= min(minp, win)) & ~np.isnan(last)
    out[ok] = res[ok]
    return pd.Series(out, index=g.index)


def features(V, drop=None, win=756):
    """calibrate_two_sided.features with a percentile window and an optional component left out"""
    Z = V['Z'] if drop is None else V['Z'].drop(columns=[drop])
    g = Z.mean(axis=1).where(Z.notna().sum(axis=1) >= 8)
    credit = Z[[c for c in Z.columns if V['meta'].loc[c, 'asset_class'] == 'Credit']].mean(axis=1)
    px = V['px']
    g = g.reindex(px.index).ffill(limit=3); credit = credit.reindex(px.index).ffill(limit=3)
    pct = pct_rank(g, win)
    ma200 = px.rolling(200, min_periods=150).mean()
    return pd.DataFrame({'g': g, 'pct3y': pct, 'pmax10': pct.rolling(10, min_periods=5).max(),
                         'ret20': px.pct_change(20) * 100, 'ddhi': (px / px.rolling(252, min_periods=126).max() - 1) * 100,
                         'g20': g - g.shift(20), 'credit20': credit - credit.shift(20),
                         'ma200_slope': (ma200 / ma200.shift(20) - 1) * 100, 'px': px})


def breadth_turn(Z, idx):
    up = Z - Z.rolling(11, min_periods=10).min(); dn = Z - Z.rolling(11, min_periods=10).max()
    n = up.notna().sum(axis=1)
    b = pd.DataFrame({'up': (up > 0.5).sum(axis=1) / n, 'dn': (dn < -0.5).sum(axis=1) / n}).reindex(idx).ffill(limit=3)
    return b.dn > b.up


def confirmed(X, turn, p=0.80, r=8.0, cooldown=60, arm=10, gap=60):
    """candidate days of the 2010 rule (trend filter judged on the candidate day); signal = first day t from there with
    turn(t) while the candidate condition held on some day in [t-arm+1, t]; none before that lapses -> no signal"""
    cond = ((X.pmax10 >= p) & (X.ret20 <= -r)).fillna(False)
    cands = C.trend_filter(L.first_days(cond, cooldown), X, 'ma200_up')
    armed = cond.rolling(arm, min_periods=1).max().astype(bool).values
    tv = turn.reindex(X.index).fillna(False).values
    pos = {d: i for i, d in enumerate(X.index)}
    out, last = [], -10 ** 9
    for c in cands:
        i = pos[c]
        while i < len(X) and armed[i]:
            if tv[i]:
                if i - last > gap:
                    out.append(X.index[i]); last = i
                break
            i += 1
    return pd.DatetimeIndex(out)


def rules(V, X, R, which=RULES, drop=None, p=0.80, r=8.0, ma=10, arm=10, cooldown=60):
    out = {}
    if 'B0' in which: out['B0'] = C.rolling_signals(X, R)[0]
    if 'B1' in which:
        out['B1'] = C.trend_filter(L.first_days((X.pmax10 >= p) & (X.ret20 <= -r), cooldown), X, 'ma200_up')
    pt = X.px > X.px.rolling(ma, min_periods=ma).mean()
    bt = breadth_turn(V['Z'] if drop is None else V['Z'].drop(columns=[drop]), X.index) if {'Tb', 'Tpb'} & set(which) else None
    kw = dict(p=p, r=r, cooldown=cooldown, arm=arm, gap=cooldown)
    if 'Tp' in which: out['Tp'] = confirmed(X, pt, **kw)
    if 'Tb' in which: out['Tb'] = confirmed(X, bt, **kw)
    if 'Tpb' in which: out['Tpb'] = confirmed(X, pt & bt, **kw)
    return out


def oos(dates):
    return [d for d in dates if d >= '2010']


if __name__ == '__main__':
    d = bp.load_all()
    Vs = {k: variant(d, *v) for k, v in DATA.items()}
    V = Vs['main']; X = features(V); R = L.fwd(pd.DataFrame({'px': V['px']}))
    sets = []
    def add(fam, var, S):
        sets.extend(dict(family=fam, variant=str(var), rule=k, dates=[f'{x:%Y-%m-%d}' for x in s]) for k, s in S.items())
    main = rules(V, X, R); add('main', 'main', main)
    for k in list(DATA)[1:]:
        add('data', k, rules(Vs[k], features(Vs[k]), R))
    for w in range(378, 1261, 21):
        add('win', w, main if w == 756 else rules(V, features(V, win=w), R))
    for c in V['Z'].columns:
        add('loo', c, rules(V, features(V, drop=c), R, drop=c))
    nb = {'p': [.64, .68, .72, .76, .84, .88, .92, .96], 'r': [6.4, 6.8, 7.2, 7.6, 8.4, 8.8, 9.2, 9.6],
          'ma': [8, 9, 11, 12], 'arm': [8, 9, 11, 12], 'cooldown': [48, 54, 66, 72]}
    for par, vals in nb.items():
        which = {'ma': ('Tp', 'Tpb'), 'arm': ('Tp', 'Tb', 'Tpb')}.get(par, ('B1', 'Tp', 'Tb', 'Tpb'))
        for v in vals:
            add('param', f'{par}={v}', rules(V, X, R, which=which, **{par: v}))
    json.dump(sets, open(os.path.join(OUT, 'signals_all.json'), 'w'))

    # G1 stability against the main version (2010+): episodes (no signal of the other set within 10 trading days)
    # and exact dates; adjacent percentile windows as well
    pos = {f'{x:%Y-%m-%d}': i for i, x in enumerate(X.index)}
    def unmatched(a, b, tol=10):
        pa, pb = [pos[x] for x in oos(a)], [pos[x] for x in oos(b)]
        return sum(not any(abs(x - y) <= tol for y in pb) for x in pa) + sum(not any(abs(x - y) <= tol for x in pa) for y in pb)
    S = {(s['family'], s['variant'], s['rule']): s['dates'] for s in sets}
    rows = []
    for fam in ['data', 'win', 'loo']:
        vs = sorted({v for (f, v, _) in S if f == fam}, key=lambda x: (len(x), x))
        for rule in RULES:
            m = S[('main', 'main', rule)]
            u = [unmatched(S[(fam, v, rule)], m) for v in vs]
            e = [len(set(oos(S[(fam, v, rule)])) ^ set(oos(m))) for v in vs]
            rec = dict(family=fam, rule=rule, n=len(vs), episodes=round(np.mean(u), 2), episodes_max=max(u), exact=round(np.mean(e), 2))
            if fam == 'win':
                ws = sorted(int(v) for v in vs)
                rec['adjacent_episodes'] = round(np.mean([unmatched(S[('win', str(a), rule)], S[('win', str(b), rule)]) for a, b in zip(ws, ws[1:])]), 2)
                rec['adjacent_exact'] = round(np.mean([len(set(oos(S[('win', str(a), rule)])) ^ set(oos(S[('win', str(b), rule)]))) for a, b in zip(ws, ws[1:])]), 2)
            rows.append(rec)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'stability.csv'), index=False)

    # G2 and descriptive outcomes of every main-version signal: entry at the next close (the strategy's timing)
    px = X.px; ev = []
    for rule in RULES:
        for x in S[('main', 'main', rule)]:
            i = pos[x]; ent = px.iloc[i + 1] if i + 1 < len(px) else np.nan
            r4 = px.pct_change().iloc[i + 2:i + 42].values; nav = np.cumprod(1 + 4 * r4) if len(r4) else np.array([np.nan])
            ev.append(dict(rule=rule, date=x, sample='样本外' if x >= '2010' else '样本内', days=len(r4),
                           above_low=round(R.loc[pd.Timestamp(x), 'above_low'], 1),
                           ret63=round(R.loc[pd.Timestamp(x), 'ret63'], 1),
                           fall40=round((px.iloc[i + 1:i + 42].min() / ent - 1) * 100, 1),
                           x4_40=round((nav[-1] - 1) * 100, 1), x4_worst=round(min(0, np.nanmin(nav) - 1) * 100, 1)))
    E = pd.DataFrame(ev); E.to_csv(os.path.join(OUT, 'events.csv'), index=False)
    pd.set_option('display.width', 200)
    print(pd.DataFrame(rows).to_string(index=False))
    o = E[E['sample'] == '样本外']
    for rule in RULES:
        e = o[o.rule == rule]; dn = e.dropna(subset=['above_low'])
        print(f"{rule}: {len(e)} signals 2010+, hit {int((dn.above_low < 5).sum())}/{len(dn)}, "
              f"fell >= 5% after entry {int((e.fall40 <= -5).sum())}/{len(e)}, median 4x 40d {e.x4_40.median()}%")
