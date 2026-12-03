"""Back-test the proxy CSS like BofA reports it, and compare the proxy GFSI with published BofA readings."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import build_proxy as bp, calibrate as cb, market as mk

RULE = dict(mode='win', on=0.40, K=40)

def global_equity(y1):
    """MSCI ACWI proxy: ACWI ETF (total return) from 2008-03; before that 55% SPY / 35% EFA / 10% EEM daily-rebalanced."""
    # returns per series on its own trading days (the Yahoo frame also holds weekend rows from BTC)
    r = pd.DataFrame({k: np.log(y1[k].dropna()).diff() for k in ['SPY', 'EFA', 'EEM', 'ACWI']})
    blend = (0.55 * r['SPY'] + 0.35 * r['EFA'].fillna(r['SPY']) + 0.10 * r['EEM'].fillna(r['SPY']))
    rr = r['ACWI'].where(r['ACWI'].notna() & (r.index >= '2008-04-01'), blend)
    return np.exp(rr.fillna(0).cumsum()).rename('global_equity')

def css(Z, mode='win', on=0.40, K=40):
    br = cb.breadth_window(Z, mode=mode)
    trig = cb.triggers_quiet(br, on, K)
    hit = (br['up_share'] >= on) & (br['n'] >= 10)
    # risk-off state: from a trigger until K days pass without another >= on day
    last_hit = pd.Series(np.where(hit, np.arange(len(hit)), np.nan), index=hit.index).ffill()
    state = (np.arange(len(hit)) - last_hit < K).fillna(False).astype(int)
    return br, trig, state.rename('css_riskoff')

def fwd_stats(px, dates, horizons=(10, 21, 63, 126)):
    rows = []
    idx = px.index
    for t in dates:
        i = idx.get_indexer([t], method='pad')[0]
        p0 = px.iloc[i]
        row = {'date': idx[i].date()}
        for h in horizons:
            w = px.iloc[i:i + h + 1]
            row[f'maxdd_{h}d_%'] = (w.min() / p0 - 1) * 100 if len(w) == h + 1 else np.nan
            row[f'ret_{h}d_%'] = (w.iloc[-1] / p0 - 1) * 100 if len(w) == h + 1 else np.nan
        # distance from the local low: lowest close from 63d before to 63d after
        w2 = px.iloc[max(0, i - 63): i + 64]
        row['pct_above_local_low_%'] = (p0 / w2.min() - 1) * 100 if i + 64 <= len(px) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

if __name__ == '__main__':
    d, C, P, Z, meta, gfsi, sub, br0, dz = bp.main()
    br, trig, state = css(Z, **RULE)
    geq = mk.series(d)
    spx = d['y1']['SPX'].dropna()
    g = fwd_stats(geq, trig); s = fwd_stats(spx, trig)
    tab = g[['date', 'pct_above_local_low_%', 'maxdd_63d_%', 'ret_21d_%', 'ret_63d_%']].copy()
    tab.columns = ['date', 'MKT_above_local_low_%', 'MKT_maxdd_3m_%', 'MKT_ret_1m_%', 'MKT_ret_3m_%']
    tab['SPX_maxdd_10d_%'] = s['maxdd_10d_%'].values
    tab['SPX_ret_1m_%'] = s['ret_21d_%'].values
    tab['breadth'] = [f"{int(br.loc[pd.Timestamp(t), 'up'])}/{int(br.loc[pd.Timestamp(t), 'n'])}" for t in tab['date']]
    tab['gfsi_proxy'] = [gfsi.loc[pd.Timestamp(t)] for t in tab['date']]
    tab.to_csv(os.path.join(bp.OUT, 'css_proxy_triggers.csv'), index=False)
    pd.set_option('display.width', 200)
    print(tab.round(2).to_string(index=False))
    for lab, sel in [('2000-2012', tab['date'] < pd.Timestamp('2013-01-01').date()),
                     ('2013-2026', tab['date'] >= pd.Timestamp('2013-01-01').date()),
                     ('2013-2019', (tab['date'] >= pd.Timestamp('2013-01-01').date()) & (tab['date'] < pd.Timestamp('2020-01-01').date())),
                     ('2021-11..', tab['date'] >= pd.Timestamp('2021-11-01').date())]:
        t = tab[sel]
        print(f"\n{lab}: n={len(t)} | within 5% of market 3m low (maxdd_3m > -5%): {(t['MKT_maxdd_3m_%'] > -5).sum()}"
              f" | within 2.5%: {(t['MKT_maxdd_3m_%'] > -2.5).sum()} | followed by >5% market decline: {(t['MKT_maxdd_3m_%'] <= -5).sum()}"
              f" | SPX 10d maxDD median {t['SPX_maxdd_10d_%'].median():.1f}%, worst {t['SPX_maxdd_10d_%'].min():.1f}%"
              f" | market 3m ret median {t['MKT_ret_3m_%'].median():.1f}%, hit {(t['MKT_ret_3m_%']>0).mean()*100:.0f}%")
    # risk-off state periods
    chg = state.diff().fillna(state.iloc[0])
    starts = state.index[chg == 1]; ends = state.index[chg == -1]
    print('\nrisk-off episodes (start -> end):')
    for a in starts:
        e = ends[ends > a]
        print(f"  {a.date()} -> {e[0].date() if len(e) else 'ongoing'}")
    # BofA published GFSI readings
    print('\nGFSI proxy vs BofA readings:')
    for t, v in [('2008-10-10', '>3 (briefly, post-Lehman)'), ('2010-05-07', '~1.2 (Greek crisis peak)'),
                 ('2010-11-26', '0.26'), ('2010-11-30', '0.44'), ('2024-05-17', '-0.25'), ('2024-05-24', '-0.22 (21st pct since 2000)')]:
        tt = gfsi.index[gfsi.index.get_indexer([pd.Timestamp(t)], method='pad')[0]]
        print(f"  {t}: proxy {gfsi.loc[tt]:+.2f}  pct-since-2000 {(gfsi.loc[:tt].dropna() <= gfsi.loc[tt]).mean()*100 if False else (gfsi.dropna() <= gfsi.loc[tt]).mean()*100:.0f}%   BofA {v}")
    print('  max proxy 2008-2009:', round(gfsi.loc['2008':'2009'].max(), 2), 'on', gfsi.loc['2008':'2009'].idxmax().date())
    print('  max proxy Apr-May 2010:', round(gfsi.loc['2010-04':'2010-06'].max(), 2))
    risk = sub['pillar:Risk']
    print('\nRisk pillar (vol+spreads) vs BofA cross-asset risk indicator:')
    print('  Apr-2025 peak proxy', round(risk.loc['2025-04'].max(), 2), 'on', risk.loc['2025-04'].idxmax().date(), '(BofA 0.89)')
    print('  2026-03-12 proxy', round(risk.loc['2026-03-12'], 2), '(BofA 0.79)')
    print('  2026-11 peak proxy', round(risk.loc['2026-11'].max(), 2), 'on', risk.loc['2026-11'].idxmax().date())
    pd.concat([gfsi.rename('gfsi_proxy'), sub, br, state, geq.rename('market')], axis=1).loc[bp.START:].to_csv(os.path.join(bp.OUT, 'gfsi_proxy_daily.csv'))
