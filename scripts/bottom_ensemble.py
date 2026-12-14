"""Pre-registered test (output/bottom_ensemble/预注册.md, 2026-12-14): the 36-rule ensemble bottom signal (A).

No rule is selected. Every rule of calibrate_two_sided's bottom grid (p in {80,85,90}%, r in {8,10,12,15}%, three trend
filters) signals on its own; the ensemble level L(t) is the share of the 36 rules that signalled in the last D trading
days (D = the strategy's GFSI holding days, 53 in 设置_12).
  A1-A4  graded: the strategy's GFSI target is 4 x L (A2-A4 only if not lower; A3, A4 ignore L below 1/4, 1/2).
         Written as events with weights (count/36) plus the flags read by scripts/strategy_gfsi_weights.mjs.
  A5-A7  binary: one GFSI signal on the first day L reaches 1/4, 1/2, 3/4 (60-day gap between signals).
B0, B1 and Tp are taken from output/bottom_confirm/signals_all.json (same data and panels).
Writes output/bottom_ensemble/{signals_all.json, stability.csv, entries.csv, levels.csv}; the strategy-level part is
bottom_ensemble_strategy.mjs.
"""
import sys, os, json, itertools, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import build_proxy as bp, signals_lab as L, calibrate_two_sided as C, bottom_confirm as B

warnings.filterwarnings('ignore')
OUT = os.path.join(bp.OUT, 'bottom_ensemble'); os.makedirs(OUT, exist_ok=True)
D0, GAP, START = 53, 60, '2010-01-01'
GRADED = {'A1': dict(minLevel=0, onlyIfNotLower=False), 'A2': dict(minLevel=0, onlyIfNotLower=True),
          'A3': dict(minLevel=0.25, onlyIfNotLower=True), 'A4': dict(minLevel=0.5, onlyIfNotLower=True)}
BINARY = {'A5': 0.25, 'A6': 0.5, 'A7': 0.75}
BASE = ('B0', 'B1', 'Tp')
RULES = BASE + tuple(GRADED) + tuple(BINARY)


def grid(X, dp=0.0, rs=1.0):
    """the 36 bottom rules' signals; dp shifts every percentile threshold, rs scales every drop threshold"""
    return {(p, r, f): C.trend_filter(L.first_days((X.pmax10 >= min(0.98, p + dp)) & (X.ret20 <= -r * rs), C.COOLDOWN), X, f)
            for p, r, f in itertools.product([0.80, 0.85, 0.90], [8, 10, 12, 15], ['ma200_up', 'repeat_fail', 'bear_repeat'])}


def counts(G, idx):
    """number of rules signalling on each day"""
    c = pd.Series(0, index=idx)
    for s in G.values():
        c.loc[s] += 1
    return c


def level(c, D):
    return c.rolling(D, min_periods=1).sum() / 36


def binary(lv, theta, gap=GAP):
    """first day the level reaches theta, at least `gap` trading days after the previous signal"""
    v, out, last = lv.values, [], -10 ** 9
    for i in range(1, len(v)):
        if v[i] >= theta - 1e-12 and v[i - 1] < theta - 1e-12 and i - last > gap:
            out.append(lv.index[i]); last = i
    return pd.DatetimeIndex(out)


def ensemble(X, D=D0, dp=0.0, rs=1.0, thetas=None, which=RULES):
    """{rule: entry} for the A rules; graded entries carry dates, weights and flags"""
    call = counts(grid(X, dp, rs), X.index); c = call[call.index >= START]
    lv = level(call, D)
    out = {}
    for k, flags in GRADED.items():
        if k not in which: continue
        f = dict(flags)
        if thetas and k in thetas: f['minLevel'] = thetas[k]
        nz = c[c > 0]
        out[k] = dict(dates=[f'{d:%Y-%m-%d}' for d in nz.index], weights=[round(x / 36, 6) for x in nz.values], **f)
    for k, th in BINARY.items():
        if k not in which: continue
        th = thetas.get(k, th) if thetas else th
        out[k] = dict(dates=[f'{d:%Y-%m-%d}' for d in binary(lv, th) if d >= pd.Timestamp(START)])
    return out


def daily_level(entry, idx, D=D0):
    """the GFSI target share per day (graded: L; binary: 1 for D days after each signal)"""
    w = pd.Series(0.0, index=idx)
    if 'weights' in entry:
        for d, x in zip(entry['dates'], entry['weights']): w.loc[pd.Timestamp(d)] += x
    else:
        for d in entry['dates']: w.loc[pd.Timestamp(d)] += 1
    lv = w.rolling(D, min_periods=1).sum().clip(upper=1)
    if 'minLevel' in entry and entry['minLevel'] > 0: lv = lv.where(lv >= entry['minLevel'] - 1e-12, 0.0)
    return lv[lv.index >= START]


if __name__ == '__main__':
    d = bp.load_all()
    Vs = {k: B.variant(d, *v) for k, v in B.DATA.items()}
    V = Vs['main']; X = B.features(V)
    prev = json.load(open(os.path.join(bp.OUT, 'bottom_confirm', 'signals_all.json')))
    sets = []
    def add(fam, var, S, extra=None):
        for r, e in S.items():
            sets.append(dict(family=fam, variant=str(var), rule=r, **(e if isinstance(e, dict) else dict(dates=e)), **(extra or {})))
    for s in prev:
        if s['rule'] in BASE and s['family'] in ('main', 'data', 'win', 'loo', 'param'):
            sets.append(dict(family=s['family'], variant=s['variant'], rule=s['rule'], dates=[x for x in s['dates'] if x >= START]))
    add('main', 'main', ensemble(X))
    for k in list(B.DATA)[1:]:
        add('data', k, ensemble(B.features(Vs[k])))
    for w in range(378, 1261, 21):
        add('win', w, ensemble(X if w == 756 else B.features(V, win=w)))
    for c in V['Z'].columns:
        add('loo', c, ensemble(B.features(V, drop=c)))
    for m in (0.8, 0.9, 1.1, 1.2):
        add('param', f'r×{m}', ensemble(X, rs=m))
        D = round(D0 * m); add('param', f'D={D}', ensemble(X, D=D), dict(days=D))
        add('param', f'θ×{m}', ensemble(X, thetas={'A3': 0.25 * m, 'A4': 0.5 * m, **{k: v * m for k, v in BINARY.items()}},
                                         which=('A3', 'A4') + tuple(BINARY)))
    for dp in (-0.08, -0.04, 0.04, 0.08):
        add('param', f'p{dp:+.2f}', ensemble(X, dp=dp))
    json.dump(sets, open(os.path.join(OUT, 'signals_all.json'), 'w'))

    # G1: mean absolute daily difference of the GFSI share against the main version, 2010+
    S = {(s['family'], s['variant'], s['rule']): s for s in sets}
    idx = X.index; lv_main = {r: daily_level(S[('main', 'main', r)], idx) for r in RULES}
    rows = []
    for fam in ('data', 'win', 'loo'):
        vs = sorted({v for (f, v, _) in S if f == fam})
        for r in RULES:
            diffs = [float((daily_level(S[(fam, v, r)], idx) - lv_main[r]).abs().mean()) for v in vs]
            rows.append(dict(family=fam, rule=r, n=len(vs), mean_abs_diff=round(np.mean(diffs), 4), max_abs_diff=round(max(diffs), 4)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'stability.csv'), index=False)

    # G2: every rise of the share is an entry (weight = the rise) at the next close; fell >= 5% within 40 days?
    px = X.px; ent = []
    for r in RULES:
        lv = lv_main[r]; rise = lv.diff().clip(lower=0); rise.iloc[0] = lv.iloc[0]
        for day, w in rise[rise > 1e-9].items():
            i = idx.get_loc(day)
            if i + 1 >= len(px): continue
            e = px.iloc[i + 1]; fut = px.iloc[i + 1:i + 42]
            ent.append(dict(rule=r, date=f'{day:%Y-%m-%d}', weight=round(w, 4), level=round(lv.loc[day], 4), days=len(fut) - 1,
                            fall40=round((fut.min() / e - 1) * 100, 1), early=bool(fut.min() / e - 1 <= -0.05)))
    E = pd.DataFrame(ent); E.to_csv(os.path.join(OUT, 'entries.csv'), index=False)
    g2 = E.groupby('rule').apply(lambda g: (g.weight * g.early).sum() / g.weight.sum()).round(3)
    pd.DataFrame({r: lv_main[r] for r in RULES}).round(4).to_csv(os.path.join(OUT, 'levels.csv'))
    pd.set_option('display.width', 200)
    print(pd.DataFrame(rows).pivot(index='rule', columns='family', values='mean_abs_diff').loc[list(RULES)])
    print('G2 weighted early share:'); print(g2.loc[list(RULES)].to_string())
