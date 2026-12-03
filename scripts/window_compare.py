"""Which training window works better in walk-forward: all history (expanding) or only the last 10 years (rolling)?
Same candidate grids and scores as calibrate_two_sided.py / zones.py; test years 2013 onwards for both."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L, calibrate_two_sided as C, zones as Zn, two_sided as TS, build_proxy as bp

def zone_walk_forward(rets, expos, bh_ret, bh_e, rf, years, first=2013, last=None):
    picks = []
    for Y in range(first, last + 1):
        a = Zn.START if years is None else f'{Y - years}-01-01'
        a = max(a, Zn.START); b = f'{Y - 1}-12-31'
        bh = Zn.metrics(bh_ret, rf, bh_e, a, b)['sharpe']
        sc = {n: Zn.metrics(rets[n], rf, expos[n], a, b)['sharpe'] - bh for n in rets
              if Zn.eligible(Zn.metrics(rets[n], rf, expos[n], a, b))}
        picks.append((Y, max(sc, key=sc.get)))
    ret = pd.concat([rets[p].loc[f'{Y}-01-01':f'{Y}-12-31'] for Y, p in picks])
    e = pd.concat([expos[p].loc[f'{Y}-01-01':f'{Y}-12-31'] for Y, p in picks])
    return ret, e, picks

if __name__ == '__main__':
    out = []
    # ---- two-sided signals
    F, Z = L.load(); R = L.fwd(F); X = C.features(F, Z)
    B, T = C.grids(X)
    for kind, cands in [('bottom', B), ('top', T)]:
        for lab, yrs in [('全部历史（扩展窗口）', None), ('最近 10 年（滚动窗口）', 10)]:
            sig, picks = C.walk_forward(cands, R, kind, X.index, years=yrs)
            o = C.outcome(R, sig, kind)
            out.append(dict(item='底部信号' if kind == 'bottom' else '顶部预警', window=lab, n=o['n'], hit=f"{o['hits']}/{o['n']}",
                            hit_pct=round(o['hit'] * 100) if o['n'] else None, ret63=round(o['ret63'], 1) if o['n'] else None,
                            picks=' | '.join(sorted(set(p for p in picks['rule'])))))
    # ---- zones (candidates = all zone rules, each also with the bottom-signal add-back)
    Fz, Xz, credit, rf = Zn.inputs()
    _, _, _, _, raw, bot, top, css = TS.build()
    Fz = Fz.loc[Zn.START:]; Xz = Xz.loc[Zn.START:]; credit = credit.loc[Zn.START:]; rf = rf.loc[Zn.START:]
    base = Zn.zone_rules(Fz, Xz, credit)
    after = pd.Series(0.0, index=Fz.index); after.loc[after.index.intersection(bot)] = 1
    after = after.rolling(40, min_periods=1).max() > 0
    cands = {}
    for n, rule in base.items():
        e = Zn.exposure(rule)
        cands[n] = e
        cands[n + ' + 底部加回'] = e.where(~after, 1.0)
    rets, expos = {}, {}
    for n, e in cands.items():
        rets[n], expos[n] = Zn.backtest(Fz, rf, e)
    bh_ret, bh_e = Zn.backtest(Fz, rf, pd.Series(1.0, index=Fz.index))
    last = Fz.index[-1].year
    Zrows = [dict(window='纳指买入持有', **Zn.metrics(bh_ret, rf, bh_e, Zn.OS_START, None), picks='')]
    for lab, yrs in [('全部历史（扩展窗口）', None), ('最近 10 年（滚动窗口）', 10)]:
        ret, e, picks = zone_walk_forward(rets, expos, bh_ret, bh_e, rf, yrs, last=last)
        Zrows.append(dict(window=lab, **Zn.metrics(ret, rf, e), picks=' | '.join(f'{Y}:{p}' for Y, p in picks)))
    for n in ['Z6 只看价格 纳指<MA200', 'Z6 只看价格 纳指<MA200 + 底部加回', 'Z1 压力趋势 MA20-MA100>0.0 + 底部加回']:
        Zrows.append(dict(window='固定规则：' + n, **Zn.metrics(rets[n], rf, expos[n], Zn.OS_START, None), picks=''))
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 400)
    S = pd.DataFrame(out); print(S.to_string(index=False))
    ZZ = pd.DataFrame(Zrows); print(ZZ[['window', 'cagr', 'vol', 'sharpe', 'maxdd', 'in_zone']].round(2).to_string(index=False))
    for r in Zrows[1:3]: print('\n', r['window'], 'picks:\n ', r['picks'])
    S.to_csv(os.path.join(bp.OUT, 'window_compare_signals.csv'), index=False); ZZ.to_csv(os.path.join(bp.OUT, 'window_compare_zones.csv'), index=False)
