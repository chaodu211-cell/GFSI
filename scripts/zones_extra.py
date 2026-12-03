"""Supplementary checks reported alongside zones.py (not part of its pre-specified grid):
  (a) pure stress-level zones: GFSI > 0, GFSI 3-year percentile >= 60/70/80%
  (b) combining a zone with the bottom signal: after a bottom signal, hold a full position for 40 trading days."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import zones as Zn, two_sided as TS

if __name__ == '__main__':
    F, X, credit, rf = Zn.inputs()
    _, _, _, _, raw, bot, top, css = TS.build()
    F = F.loc[Zn.START:]; X = X.loc[Zn.START:]; credit = credit.loc[Zn.START:]; rf = rf.loc[Zn.START:]
    rules = Zn.zone_rules(F, X, credit)
    g = F['g']
    extra = {'水平区间 GFSI>0': g > 0}
    for q in (0.6, 0.7, 0.8):
        extra[f'水平区间 3年分位≥{int(q*100)}%'] = X.pct3y >= q
    after_bot = pd.Series(0.0, index=F.index); after_bot.loc[after_bot.index.intersection(bot)] = 1
    after_bot = after_bot.rolling(40, min_periods=1).max() > 0
    for base in ['Z6 只看价格 纳指<MA200', 'Z7 压力波动率>1年80%分位', 'Z1 压力趋势 MA20-MA100>0.0']:
        extra[base + ' + 底部信号后40天满仓'] = rules[base].fillna(False) & ~after_bot
        extra[base] = rules[base]
    bh_ret, bh_e = Zn.backtest(F, rf, pd.Series(1.0, index=F.index))
    rows = [dict(rule='买入持有', **{f'{k}_{p}': v for p, ab in [('is', (Zn.START, Zn.IS_END)), ('os', (Zn.OS_START, None))] for k, v in Zn.metrics(bh_ret, rf, bh_e, *ab).items()})]
    for name, rule in extra.items():
        ret, e = Zn.backtest(F, rf, Zn.exposure(rule))
        row = dict(rule=name)
        for p, ab in [('is', (Zn.START, Zn.IS_END)), ('os', (Zn.OS_START, None))]:
            for k, v in Zn.metrics(ret, rf, e, *ab).items(): row[f'{k}_{p}'] = v
        rows.append(row)
    T = pd.DataFrame(rows)
    pd.set_option('display.width', 260)
    print(T[['rule', 'in_zone_is', 'cagr_is', 'sharpe_is', 'maxdd_is', 'in_zone_os', 'cagr_os', 'sharpe_os', 'maxdd_os']].round(2).to_string(index=False))
