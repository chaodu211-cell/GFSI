"""Trade-off between warning quality and number of signals in rule selection.
Instead of a hard minimum number of in-sample signals, shrink each rule's statistics toward the base rate of the
training window, as if every rule had k extra signals that behave like random days:
    x_shrunk = (n * x_rule + k * x_base) / (n + k)      for hit rate, share of positive 3-month returns, median return
Few signals -> pulled strongly toward "random"; many signals -> barely affected. k = 0 is no penalty at all.
Compared with hard minimums (4/6/8/10 signals) on: in-sample pick, its 2013+ results, and walk-forward (all history
and rolling 10 years)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L, calibrate_two_sided as C, build_proxy as bp

F, Z = L.load(); R = L.fwd(F); X = C.features(F, Z)
B, T = C.grids(X)
idx = X.index


def base_rates(kind, start, end):
    r = R.loc[(start or idx[0]):end].dropna(subset=['ret63', 'above_low'])
    if kind == 'top':
        r = r[(X.ddhi.reindex(r.index) >= -5)]
        return dict(hit=(r.mdd63 <= -C.TOP_HIT).mean(), pos63=(r.ret63 > 0).mean(), ret63=r.ret63.median())
    return dict(hit=(r.above_low < C.BOT_HIT).mean(), pos63=(r.ret63 > 0).mean(), ret63=r.ret63.median())


def score(o, kind, base, mode, par):
    n = o['n']
    if mode == 'min':
        if n < par: return -9 + n / 100
        h, p, r = o['hit'], o['pos63'], o['ret63']
    else:
        k = par
        if n + k == 0: return -9
        sh = lambda x, b: (n * (0 if n == 0 else x) + k * b) / (n + k)
        h, p, r = sh(o['hit'], base['hit']), sh(o['pos63'], base['pos63']), sh(o['ret63'], base['ret63'])
    return h + 0.5 * p + r / 20 if kind == 'bottom' else h - r / 20


def select(cands, kind, start, end, mode, par):
    base = base_rates(kind, start, end)
    best = max(cands, key=lambda key: score(C.outcome(R, C.window(cands[key], start, end), kind), kind, base, mode, par))
    return best


def walk_forward(cands, kind, mode, par, years=None):
    sigs, picks = [], []
    for Y in range(2013, idx[-1].year + 1):
        s0 = pd.Timestamp(f'{Y}-01-01'); cut = idx[max(0, idx.searchsorted(s0) - 64)]
        key = select(cands, kind, None if years is None else pd.Timestamp(f'{Y - years}-01-01'), cut, mode, par)
        picks.append(key); sigs += list(C.window(cands[key], s0, pd.Timestamp(f'{Y}-12-31')))
    return pd.DatetimeIndex(sigs), picks


def fmt(o):
    return f"{o['hits']}/{o['n']}" + (f" ({o['hit']*100:.0f}%)" if o['n'] else '')


if __name__ == '__main__':
    pd.set_option('display.width', 260); pd.set_option('display.max_colwidth', 60)
    yrs_is = 13; yrs_os = (idx[-64] - pd.Timestamp('2013-01-01')).days / 365.25
    # frontier (in-sample 2000-2012)
    for kind, cands in [('bottom', B), ('top', T)]:
        rows = []
        for key, sig in cands.items():
            o = C.outcome(R, C.window(sig, None, C.IS_END), kind)
            rows.append(dict(rule=str(key[1:]), n=o['n'], hit=o['hit'], ret63=o['ret63']))
        D = pd.DataFrame(rows).dropna()
        # Pareto frontier: no other rule with >= n and >= hit (one strictly)
        fr = D[[not ((D.n >= r.n) & (D.hit >= r.hit) & ((D.n > r.n) | (D.hit > r.hit))).any() for r in D.itertuples()]]
        print(f'\n{kind.upper()} in-sample frontier (more signals vs higher hit rate):')
        print(fr.sort_values('n').assign(hit=lambda d: (d.hit * 100).round(0), ret63=lambda d: d.ret63.round(1)).to_string(index=False))
    # selection procedures
    procs = [('min', 4), ('min', 6), ('min', 8), ('min', 10), ('shrink', 0), ('shrink', 3), ('shrink', 5), ('shrink', 10), ('shrink', 20)]
    for kind, cands in [('bottom', B), ('top', T)]:
        rows = []
        for mode, par in procs:
            key = select(cands, kind, None, pd.Timestamp(C.IS_END), mode, par)
            a = C.outcome(R, C.window(cands[key], None, C.IS_END), kind); b = C.outcome(R, C.window(cands[key], C.OS_START), kind)
            we, _ = walk_forward(cands, kind, mode, par); wr, _ = walk_forward(cands, kind, mode, par, years=10)
            o_we, o_wr = C.outcome(R, we, kind), C.outcome(R, wr, kind)
            dep = select(cands, kind, pd.Timestamp('2016-12-03'), idx[-64], mode, par)
            rows.append({'规则': ('硬门槛 ≥%d 次' % par) if mode == 'min' else ('收缩 k=%d' % par),
                         '样本内选中': str(key[1:]), '样本内': fmt(a), '2013年后': fmt(b), '每年信号': round(b['n'] / yrs_os, 1),
                         '前推(全部历史)': fmt(o_we), '前推(滚动10年)': fmt(o_wr),
                         '前推收益中位数': round(np.nanmean([o_we['ret63'], o_wr['ret63']]), 1),
                         '最近10年会选': str(dep[1:])})
        print(f'\n{kind.upper()}  (base rate: {"11% within 5% of low" if kind == "bottom" else "22% fall >= 8%"})')
        print(pd.DataFrame(rows).to_string(index=False))
