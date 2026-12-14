"""Pre-registered test (output/bottom_drawdown/预注册.md, 2026-12-14): bottom rules on the Nasdaq's drawdown from its
recent high instead of its 20-day return.

Candidate condition: GFSI >= p of its trailing 3-year history within 10 days and Nasdaq close / max close of the last
n days - 1 <= -X; 60-day cooldown; trend filter judged on the candidate day.
  RS    p, n, X and the filter selected once on 2000-01 .. 2009-10 with calibrate_two_sided's score (144 rules)
  RST   RS + the T-价 confirmation of bottom_confirm.py (first close above the 10-day average while armed)
  R60   p=80%, n=60, X=12%, ma200_up (proposed after seeing 2026-03 and 2026-11)
  R60T  R60 + T-价
Baseline B0 (main); B1 and Tp from bottom_confirm.py for comparison.
Writes output/bottom_drawdown/{signals_all.json, stability.csv, events.csv, selection.csv}; the strategy-level part is
bottom_confirm_strategy.mjs with BC_OUT=bottom_drawdown.
"""
import sys, os, json, itertools, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import build_proxy as bp, signals_lab as L, calibrate_two_sided as C, bottom_confirm as B

warnings.filterwarnings('ignore')
OUT = os.path.join(bp.OUT, 'bottom_drawdown'); os.makedirs(OUT, exist_ok=True)
RULES = ('B0', 'B1', 'Tp', 'RS', 'RST', 'R60', 'R60T')
GRID = list(itertools.product([0.80, 0.85, 0.90], [40, 60, 120, 252], [8, 10, 12, 15], ['ma200_up', 'repeat_fail', 'bear_repeat']))


def dd(X, n):
    return (X.px / X.px.rolling(n, min_periods=n).max() - 1) * 100


def cands(X, p, n, x, filt, cooldown=60):
    return C.trend_filter(L.first_days((X.pmax10 >= p) & (dd(X, n) <= -x), cooldown), X, filt)


def select(X, R):
    """the rule selected once at the start of 2010, exactly as calibrate_two_sided selects its yearly rules"""
    cut = X.index[X.index.searchsorted(pd.Timestamp('2010-01-01')) - 64]
    sets = {k: cands(X, *k) for k in GRID}
    key, s = C.select(sets, R, 'bottom', cut, pd.Timestamp('2000-01-01'), X)
    return key, s, sets, cut


def confirm(X, cand_dates, cond, ma=10, arm=10, gap=60):
    """T-价 on given candidate days: first day from the candidate with close > ma-day average while cond held in the
    last `arm` days (bottom_confirm.confirmed with the candidate days passed in)"""
    turn = (X.px > X.px.rolling(ma, min_periods=ma).mean()).values
    armed = cond.fillna(False).rolling(arm, min_periods=1).max().astype(bool).values
    pos = {d: i for i, d in enumerate(X.index)}; out, last = [], -10 ** 9
    for c in cand_dates:
        i = pos[c]
        while i < len(X) and armed[i]:
            if turn[i]:
                if i - last > gap: out.append(X.index[i]); last = i
                break
            i += 1
    return pd.DatetimeIndex(out)


def family(X, p, n, x, filt, cooldown=60, ma=10, arm=10):
    c = cands(X, p, n, x, filt, cooldown)
    return c, confirm(X, c, (X.pmax10 >= p) & (dd(X, n) <= -x), ma, arm, cooldown)


def rules(V, X, R, key=None, base=True, which=RULES, **kw):
    out = {}
    if base:
        b = B.rules(V, X, R, which=('B0', 'B1', 'Tp'))
        out.update({k: b[k] for k in ('B0', 'B1', 'Tp') if k in which})
    k = key or select(X, R)[0]
    if {'RS', 'RST'} & set(which):
        prm = dict(zip(('p', 'n', 'x', 'filt'), k)); prm.update({a: kw[a] for a in kw if a in prm})
        rs, rst = family(X, **prm, **{a: kw[a] for a in kw if a not in prm})
        out.update({k2: v for k2, v in (('RS', rs), ('RST', rst)) if k2 in which})
    if {'R60', 'R60T'} & set(which):
        prm = dict(p=0.80, n=60, x=12.0, filt='ma200_up'); prm.update({a: kw[a] for a in kw if a in prm})
        r, rt = family(X, **prm, **{a: kw[a] for a in kw if a not in prm})
        out.update({k2: v for k2, v in (('R60', r), ('R60T', rt)) if k2 in which})
    return out, k


if __name__ == '__main__':
    d = bp.load_all()
    Vs = {k: B.variant(d, *v) for k, v in B.DATA.items()}
    V = Vs['main']; X = B.features(V); R = L.fwd(pd.DataFrame({'px': V['px']}))
    key, score, sets0, cut = select(X, R)
    base = C.base_rates(R, X, 'bottom', pd.Timestamp('2000-01-01'), cut)
    sel = []
    for k, s in sets0.items():
        o = C.outcome(R, C.window(s, pd.Timestamp('2000-01-01'), cut), 'bottom')
        sel.append(dict(p=k[0], n=k[1], x=k[2], filt=k[3], score=round(C.score(o, 'bottom', base), 4), n_sig=o['n'], hits=o['hits'], chosen=k == key))
    pd.DataFrame(sel).sort_values('score', ascending=False).to_csv(os.path.join(OUT, 'selection.csv'), index=False)
    print('RS selected on', cut.date(), key, round(score, 4))

    sets, picks = [], []
    def add(fam, var, S, k=None):
        sets.extend(dict(family=fam, variant=str(var), rule=r, dates=[f'{x:%Y-%m-%d}' for x in s]) for r, s in S.items())
        if k is not None: picks.append(dict(family=fam, variant=str(var), rs=str(k)))
    main, _ = rules(V, X, R, key); add('main', 'main', main, key)
    for k in list(B.DATA)[1:]:
        Xk = B.features(Vs[k]); add('data', k, *rules(Vs[k], Xk, R))
    for w in range(378, 1261, 21):
        if w == 756: add('win', w, main, key); continue
        add('win', w, *rules(V, B.features(V, win=w), R))
    for c in V['Z'].columns:
        add('loo', c, *rules(V, B.features(V, drop=c), R))
    p0, n0, x0, _ = key
    steps = [0.8, 0.85, 0.9, 0.95, 1.05, 1.1, 1.15, 1.2]
    nb = {'p': [round(p0 * s, 4) for s in steps], 'x': [round(x0 * s, 4) for s in steps], 'n': [round(n0 * s) for s in steps],
          'cooldown': [48, 54, 57, 63, 66, 72]}
    nb60 = {'p': [round(0.8 * s, 4) for s in steps], 'x': [round(12 * s, 4) for s in steps], 'n': [round(60 * s) for s in steps],
            'cooldown': [48, 54, 57, 63, 66, 72]}
    for par in nb:
        for v in nb[par]: add('param', f'{par}={v}', rules(V, X, R, key, base=False, which=('RS', 'RST'), **{par: v})[0])
        for v in nb60[par]: add('param', f'{par}={v}', rules(V, X, R, key, base=False, which=('R60', 'R60T'), **{par: v})[0])
    for par, vals in {'ma': [8, 9, 11, 12], 'arm': [8, 9, 11, 12]}.items():
        for v in vals: add('param', f'{par}={v}', rules(V, X, R, key, base=False, which=('RST', 'R60T'), **{par: v})[0])
    json.dump(sets, open(os.path.join(OUT, 'signals_all.json'), 'w'))
    pd.DataFrame(picks).to_csv(os.path.join(OUT, 'rs_picks.csv'), index=False)

    pos = {f'{x:%Y-%m-%d}': i for i, x in enumerate(X.index)}
    oos = lambda a: [x for x in a if x >= '2010']
    def unmatched(a, b, tol=10):
        pa, pb = [pos[x] for x in oos(a)], [pos[x] for x in oos(b)]
        return sum(not any(abs(x - y) <= tol for y in pb) for x in pa) + sum(not any(abs(x - y) <= tol for x in pa) for y in pb)
    S = {(s['family'], s['variant'], s['rule']): s['dates'] for s in sets}
    rows = []
    for fam in ['data', 'win', 'loo']:
        vs = sorted({v for (f, v, _) in S if f == fam})
        for rule in RULES:
            m = S[('main', 'main', rule)]
            rows.append(dict(family=fam, rule=rule, n=len(vs), episodes=round(np.mean([unmatched(S[(fam, v, rule)], m) for v in vs]), 2),
                             exact=round(np.mean([len(set(oos(S[(fam, v, rule)])) ^ set(oos(m))) for v in vs]), 2)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'stability.csv'), index=False)

    px = X.px; ev = []
    for rule in RULES:
        for x in S[('main', 'main', rule)]:
            i = pos[x]; ent = px.iloc[i + 1] if i + 1 < len(px) else np.nan
            r4 = px.pct_change().iloc[i + 2:i + 42].values; nav = np.cumprod(1 + 4 * r4) if len(r4) else np.array([np.nan])
            ev.append(dict(rule=rule, date=x, sample='样本外' if x >= '2010' else '样本内', days=len(r4),
                           above_low=round(R.loc[pd.Timestamp(x), 'above_low'], 1), ret63=round(R.loc[pd.Timestamp(x), 'ret63'], 1),
                           fall40=round((px.iloc[i + 1:i + 42].min() / ent - 1) * 100, 1),
                           x4_40=round((nav[-1] - 1) * 100, 1), x4_worst=round(min(0, np.nanmin(nav) - 1) * 100, 1)))
    E = pd.DataFrame(ev); E.to_csv(os.path.join(OUT, 'events.csv'), index=False)
    pd.set_option('display.width', 200); print(pd.DataFrame(rows).to_string(index=False))
    o = E[E['sample'] == '样本外']
    for rule in RULES:
        e = o[o.rule == rule]; dn = e.dropna(subset=['above_low'])
        print(f"{rule}: {len(e)} signals 2010+ {list(e.date)}, hit {int((dn.above_low < 5).sum())}/{len(dn)}, "
              f"fell >= 5% {int((e.fall40 <= -5).sum())}/{len(e)}, median 4x 40d {e.x4_40.median()}%")
