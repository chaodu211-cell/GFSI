"""Risk zones ("减仓区间"): instead of calling the top, flag periods when risk is elevated and hold a reduced position.

Pre-specified before the first run:
  * a zone state z_t is computed from data up to the close of day t; it sets the exposure for day t+1
  * exposure = 1 outside the zone, 1 - CUT inside (CUT = 0.5, i.e. half position); tiered rules set it directly
  * the uninvested part earns the 3-month T-bill rate; every change of exposure costs 0.1% of the amount traded
  * candidate families (market = Nasdaq Composite, g = proxy GFSI):
      Z1 stress trend        MA(g,a) - MA(g,b) > m                 (a,b) in {(10,50),(20,100)}, m in {0, .1}
      Z2 stress pct + price  GFSI 3y percentile >= q and index < MA(index,n)        q in {.6,.7}, n in {50,100}
      Z3 credit trend        MA(credit,20) - MA(credit,100) > m                      m in {0, .1, .2}
      Z4 stress jump, hold   GFSI 20d change >= k, zone for the next H days          k in {.2,.3}, H in {20,40}
      Z5 double confirm      MA(g,20) > MA(g,100) and index < MA(index,100)
      Z7 stress volatility   20d std of daily GFSI change above its trailing 1y q-quantile, q in {.8,.9}
      Z8 tiered              yellow = MA(g,20) > MA(g,100) -> 70%; red = yellow and index < MA(index,100) -> 40%
      Z6 price only          index < MA(index,200)  (benchmark without any stress data)
  * selection: highest in-sample (2001-2012) Sharpe minus buy-and-hold Sharpe, among rules spending 10-50% of days
    in the zone; out of sample = 2013+; walk-forward: each year re-select using only earlier years.
"""
import sys, os, itertools, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L, build_proxy as bp, calibrate_two_sided as C

CUT, COST = 0.5, 0.001
START, IS_END, OS_START = '2001-01-02', '2012-12-31', '2013-01-01'
WEB = os.path.join(bp.OUT, 'web')


def inputs():
    F, Z = L.load(); X = C.features(F, Z)
    meta = pd.read_csv(os.path.join(bp.OUT, 'components_meta.csv'), index_col=0)
    Zr = Z.reindex(F.index).ffill(limit=3)
    credit = Zr[[c for c in Zr.columns if meta.loc[c, 'asset_class'] == 'Credit']].mean(axis=1)
    d = bp.load_all()
    rf = (d['fred']['DTB3'].reindex(F.index).ffill() / 100 / 252).fillna(0)
    return F, X, credit, rf


def zone_rules(F, X, credit):
    g, px = F['g'], F['px']
    ma = lambda s, n: s.rolling(n, min_periods=int(n * 0.8)).mean()
    R = {}
    for (a, b), m in itertools.product([(10, 50), (20, 100)], [0.0, 0.1]):
        R[f'Z1 压力趋势 MA{a}-MA{b}>{m}'] = (ma(g, a) - ma(g, b) > m)
    for q, n in itertools.product([0.6, 0.7], [50, 100]):
        R[f'Z2 压力分位≥{int(q*100)}% 且纳指<MA{n}'] = (X.pct3y >= q) & (px < ma(px, n))
    for m in [0.0, 0.1, 0.2]:
        R[f'Z3 信用压力 MA20-MA100>{m}'] = (ma(credit, 20) - ma(credit, 100) > m)
    for k, H in itertools.product([0.2, 0.3], [20, 40]):
        trig = (X.g20 >= k).astype(float)
        R[f'Z4 压力20日升≥{k} 持续{H}天'] = trig.rolling(H, min_periods=1).max() > 0
    R['Z5 压力趋势上行 且纳指<MA100'] = (ma(g, 20) > ma(g, 100)) & (px < ma(px, 100))
    dg = g.diff(); vol = dg.rolling(20, min_periods=15).std()
    for q in [0.8, 0.9]:
        R[f'Z7 压力波动率>1年{int(q*100)}%分位'] = vol > vol.rolling(252, min_periods=126).quantile(q)
    yellow = (ma(g, 20) > ma(g, 100)); red = yellow & (px < ma(px, 100))
    R['Z8 分档 黄灯70%/红灯40%'] = (1.0 - 0.3 * yellow.astype(float) - 0.3 * red.astype(float)).rename('expo')
    R['Z6 只看价格 纳指<MA200'] = (px < ma(px, 200))
    return R


def exposure(rule):
    if rule.dtype == float and rule.name == 'expo':
        return rule.fillna(1.0)
    return 1.0 - CUT * rule.fillna(False).astype(float)


def backtest(F, rf, expo):
    r = F['px'].pct_change().fillna(0)
    e = expo.shift(1).fillna(1.0)                     # decided at t, applied to t+1
    ret = e * r + (1 - e) * rf - COST * e.diff().abs().fillna(0)
    return ret, e


def metrics(ret, rf, e, a=None, b=None):
    s = slice(a, b); x = ret.loc[s]; f = rf.loc[s]; ee = e.loc[s]
    if len(x) < 50: return {}
    yrs = len(x) / 252; eq = (1 + x).cumprod()
    ex = x - f
    entries = ((ee < 1) & (ee.shift(1) >= 1)).sum()
    return dict(cagr=(eq.iloc[-1] ** (1 / yrs) - 1) * 100, vol=x.std() * np.sqrt(252) * 100,
                sharpe=ex.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan,
                maxdd=(eq / eq.cummax() - 1).min() * 100, in_zone=(ee < 1).mean() * 100, entries_per_yr=entries / yrs)


def eligible(m):
    return m and 10 <= m['in_zone'] <= 50


if __name__ == '__main__':
    F, X, credit, rf = inputs()
    F = F.loc[START:]; X = X.loc[START:]; credit = credit.loc[START:]; rf = rf.loc[START:]
    rules = zone_rules(F, X, credit)
    bh_ret, bh_e = backtest(F, rf, pd.Series(1.0, index=F.index))
    BH = {p: metrics(bh_ret, rf, bh_e, *ab) for p, ab in [('is', (START, IS_END)), ('os', (OS_START, None)), ('all', (START, None))]}
    rows, rets, expos = [], {}, {}
    for name, rule in rules.items():
        ret, e = backtest(F, rf, exposure(rule)); rets[name], expos[name] = ret, e
        row = dict(rule=name)
        for p, ab in [('is', (START, IS_END)), ('os', (OS_START, None))]:
            m = metrics(ret, rf, e, *ab)
            for k, v in m.items(): row[f'{k}_{p}'] = v
            row[f'dsharpe_{p}'] = m['sharpe'] - BH[p]['sharpe']
        rows.append(row)
    G = pd.DataFrame(rows)
    elig = G.apply(lambda r: 10 <= r['in_zone_is'] <= 50, axis=1) & ~G.rule.str.startswith('Z6')
    best = G[elig].sort_values('dsharpe_is', ascending=False).iloc[0]['rule']
    G['chosen'] = G.rule == best
    G.to_csv(os.path.join(bp.OUT, 'zone_grid.csv'), index=False)
    pd.set_option('display.width', 260)
    cols = ['rule', 'in_zone_is', 'cagr_is', 'sharpe_is', 'maxdd_is', 'dsharpe_is', 'in_zone_os', 'cagr_os', 'sharpe_os', 'maxdd_os', 'dsharpe_os']
    print('BUY & HOLD  IS:', {k: round(v, 2) for k, v in BH['is'].items()}, '\n            OS:', {k: round(v, 2) for k, v in BH['os'].items()})
    print(G.sort_values('dsharpe_is', ascending=False)[cols].round(2).to_string(index=False))
    print('\nCHOSEN:', best)
    # walk-forward: re-select each year on earlier years only
    wf = []
    names = [n for n in rules if not n.startswith('Z6')]
    for Y in range(2013, F.index[-1].year + 1):
        end = f'{Y - 1}-12-31'
        bh_s = metrics(bh_ret, rf, bh_e, START, end)['sharpe']
        sc = {}
        for n in names:
            m = metrics(rets[n], rf, expos[n], START, end)
            if eligible(m): sc[n] = m['sharpe'] - bh_s
        pick = max(sc, key=sc.get)
        wf.append((Y, pick))
    wf_ret = pd.concat([rets[p].loc[f'{Y}-01-01':f'{Y}-12-31'] for Y, p in wf])
    wf_e = pd.concat([expos[p].loc[f'{Y}-01-01':f'{Y}-12-31'] for Y, p in wf])
    print('walk-forward picks:', wf)
    print('walk-forward OS:', {k: round(v, 2) for k, v in metrics(wf_ret, rf, wf_e).items()})
    json.dump({'chosen': best, 'walk_forward': wf}, open(os.path.join(bp.OUT, 'zone_selected.json'), 'w'), ensure_ascii=False)
