"""
Free-data approximation of BofA's Global Financial Stress Index (GFSI) and its
Critical Stress Signal (CSS).

What is publicly known (news coverage of BofA's 26-Nov-2026 note, BofA weekly
"GFSI X-Asset Risk Landscape" pages, CNBC 2012, Fortune 2010):
  * GFSI = 41-42 sub-components across equities, rates, credit, FX, commodities,
    grouped as Risk (implied vols / spreads), Skew (hedging demand) and Flow.
  * Each component's "stress" is measured against history since 3-Jan-2000;
    0 = average stress, >0 = above-average stress.
  * CSS = breadth signal: it fires "risk-off" when enough components (11 of 41
    on 25-Nov-2026, the narrowest trigger in years; 10 of 40 in 2012) have
    risen by more than 0.5 standard deviations within a 10-day window.
    The state then persists (e.g. risk-off 12-Jul-2011 .. 4-Jan-2012).

This script maps each BofA component to the closest free proxy, standardises
everything against its own history (since 2000 where available), builds an
equal-weighted composite and the CSS breadth series.
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw')
OUT = os.path.join(ROOT, 'output')
os.makedirs(OUT, exist_ok=True)
START = '2000-01-03'


# --------------------------------------------------------------------------- loaders
def cboe(sym, col='CLOSE'):
    df = pd.read_csv(os.path.join(RAW, f'cboe_{sym}.csv'))
    df.columns = [c.strip().upper() for c in df.columns]
    c = col if col in df.columns else df.columns[-1]
    s = pd.Series(pd.to_numeric(df[c], errors='coerce').values,
                  index=pd.to_datetime(df['DATE'], format='%m/%d/%Y'), name=sym)
    return s[s > 0].sort_index()


def ecb(fname):
    df = pd.read_csv(os.path.join(RAW, fname), usecols=['TIME_PERIOD', 'OBS_VALUE'])
    return pd.Series(pd.to_numeric(df['OBS_VALUE'], errors='coerce').values,
                     index=pd.to_datetime(df['TIME_PERIOD'])).sort_index().dropna()


def load_all():
    fred = pd.read_csv(os.path.join(ROOT, 'data', 'fred.csv'), index_col=0, parse_dates=True)
    y1 = pd.read_csv(os.path.join(ROOT, 'data', 'yahoo.csv'), index_col=0, parse_dates=True)
    y2 = pd.read_csv(os.path.join(ROOT, 'data', 'yahoo2.csv'), index_col=0, parse_dates=True)
    pc = pd.read_csv(os.path.join(ROOT, 'data', 'cboe_putcall.csv'), index_col=0, parse_dates=True)
    v2 = pd.read_csv(os.path.join(RAW, 'stoxx_h_v2tx.txt'), sep=';')
    vstoxx = pd.Series(v2['Indexvalue'].values, index=pd.to_datetime(v2['Date'], format='%d.%m.%Y')).sort_index()
    d = dict(fred=fred, y1=y1, y2=y2, pc=pc, vstoxx=vstoxx)
    for s in ['VIX', 'SKEW', 'OVX', 'GVZ', 'VXEFA', 'VXEEM', 'VIX3M']:
        d[s] = cboe(s)
    d['aaa10'] = ecb('ecb_YC_B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y.csv')
    d['all10'] = ecb('ecb_YC_B.U2.EUR.4F.G_N_C.SV_C_YM.SR_10Y.csv')
    d['aaa3m'] = ecb('ecb_YC_B.U2.EUR.4F.G_N_A.SV_C_YM.SR_3M.csv')
    eonia = ecb('ecb_EON_D.EONIA_TO.RATE.csv')
    estr = ecb('ecb_EST_B.EU000A2X2A25.WT.csv')
    # EONIA = ESTR + 8.5bp after Oct-2019 (official recalibration)
    d['eur_on'] = pd.concat([eonia[eonia.index < estr.index.min()], estr + 0.085]).sort_index()
    return d


# --------------------------------------------------------------------------- transforms
def rvol(px, n=21):
    """annualised realised vol (%) of log returns"""
    r = np.log(px.dropna()).diff()
    return r.rolling(n, min_periods=int(n * 0.8)).std() * np.sqrt(252) * 100


def yvol(y, n=21):
    """annualised realised vol (bp) of daily yield changes (y in %)"""
    dy = y.dropna().diff() * 100
    return dy.rolling(n, min_periods=int(n * 0.8)).std() * np.sqrt(252)


def drawdown(px, n=63):
    """% below rolling n-day high (positive = stress)"""
    lp = np.log(px.dropna())
    return -(lp - lp.rolling(n, min_periods=5).max()) * 100


def excess_drawdown(asset, hedge, beta_n=252, n=252):
    """duration-hedged excess-return index of `asset` vs `hedge`, then drawdown"""
    df = pd.concat([asset, hedge], axis=1, sort=True).dropna()
    r = np.log(df).diff().dropna()
    a, h = r.iloc[:, 0], r.iloc[:, 1]
    beta = (a.rolling(beta_n, min_periods=63).cov(h) / h.rolling(beta_n, min_periods=63).var()).shift(1)
    beta = beta.clip(0, 2).fillna(1.0)
    ex = (a - beta * h).cumsum()
    return -(ex - ex.rolling(n, min_periods=21).max()) * 100


def vol_spike(v, short=5, long=252):
    v = v.replace(0, np.nan).dropna()
    return np.log(v.rolling(short, min_periods=3).mean() / v.rolling(long, min_periods=126).mean())


# --------------------------------------------------------------------------- components
# Yahoo's daily FX close labelled D is the level of the evening before from 2010-08-04 on (all pairs switched
# that day; before it the close was same-day). The nightly run reading day D gets exactly that value.
YAHOO_FX_SWITCH = pd.Timestamp('2010-08-04')


def next_bday(s):
    """relabel each observation with the next business day (the observations and their spacing stay)"""
    s = s.dropna()
    s = pd.Series(s.values, index=s.index + pd.offsets.BDay(1))
    return s[~s.index.duplicated(keep='last')].sort_index()


def yahoo_fx(y):
    """Yahoo FX on today's convention throughout: same-day closes before the switch move to the next business day"""
    y = y.dropna()
    s = pd.concat([next_bday(y[y.index < YAHOO_FX_SWITCH]), y[y.index >= YAHOO_FX_SWITCH]])
    return s[~s.index.duplicated(keep='last')].sort_index()


def h10_fx(h10, y):
    """Fed H.10 noon rate of the previous business day; Yahoo for the days after the latest published H.10 week"""
    h, t = next_bday(h10), yahoo_fx(y)
    return pd.concat([h, t[t.index > h.index[-1]]])


def build_components(d, fx='mixed'):
    """fx='mixed' (dashboard): H.10 noon rates, the latest week (not yet published) filled from Yahoo, Yahoo crosses as is.
    fx='asof' (trading signals): every FX series reads the previous day's level, which is what the run has each morning."""
    f, y1, y2, pc = d['fred'], d['y1'], d['y2'], d['pc']
    if fx == 'mixed':
        usd_eur = f['DEXUSEU'].combine_first(y1['EURUSD'])
        usd_jpy = f['DEXJPUS'].combine_first(y1['USDJPY'])
        gbp, aud_jpy, eur_jpy = y2['GBPUSD'], y1['AUDJPY'], y2['EURJPY']
    elif fx == 'asof':
        usd_eur, usd_jpy = h10_fx(f['DEXUSEU'], y1['EURUSD']), h10_fx(f['DEXJPUS'], y1['USDJPY'])
        gbp, aud_jpy, eur_jpy = yahoo_fx(y2['GBPUSD']), yahoo_fx(y1['AUDJPY']), yahoo_fx(y2['EURJPY'])
    else:
        raise ValueError(fx)
    C = {}   # name -> (series, pillar, asset class, region, BofA counterpart, proxy description, quality)
    def add(name, s, pillar, ac, region, bofa, desc, q):
        C[name] = (s, pillar, ac, region, bofa, desc, q)

    # ---------------- Equities
    add('SPX implied vol', d['VIX'], 'Risk', 'Equities', 'US', 'SP500 Imp Vol', 'Cboe VIX', 'direct')
    add('SX5E implied vol', d['vstoxx'], 'Risk', 'Equities', 'Europe', 'ESTX50 Imp Vol', 'STOXX VSTOXX', 'direct')
    add('FTSE vol', rvol(y2['FTSE']), 'Risk', 'Equities', 'Europe', 'FTSE Imp Vol', 'FTSE 100 21d realised vol', 'approx')
    add('Nikkei vol', rvol(y1['N225']), 'Risk', 'Equities', 'Japan', 'Nikkei Imp Vol', 'Nikkei 225 21d realised vol', 'approx')
    add('HSI vol', rvol(y1['HSI']), 'Risk', 'Equities', 'EM', 'HSI Imp Vol', 'Hang Seng 21d realised vol', 'approx')
    add('SPX skew', d['SKEW'], 'Skew', 'Equities', 'US', 'SP500 Skew', 'Cboe SKEW index', 'approx')
    eq_pc = (pc['equity_put'].replace(0, np.nan).rolling(5, min_periods=3).sum() /
             pc['equity_call'].replace(0, np.nan).rolling(5, min_periods=3).sum())
    add('US equity put/call', eq_pc, 'Flow', 'Equities', 'US', 'Volume Flow',
        'Cboe equity put/call volume ratio, 5d', 'approx')
    add('US equity put volume', vol_spike(pc['equity_put']), 'Flow', 'Equities', 'US',
        '(US equity put volume)', 'Cboe equity put volume, 5d avg vs 1y avg (log)', 'approx')
    em_rel = -(np.log(y1['EEM'].dropna()).diff(21) - np.log(y1['SPY'].dropna()).diff(21)) * 100
    add('EM equity relative perf', em_rel, 'Flow', 'Equities', 'EM', 'Equity Fund Flow EM',
        'EEM vs SPY 21d relative return (inverted)', 'weak')

    # ---------------- Rates
    add('USD rates implied vol', y1['MOVE'], 'Risk', 'Rates', 'US', 'Int Rate Imp Vol USD', 'ICE BofA MOVE', 'direct')
    add('EUR rates vol', yvol(d['aaa10']), 'Risk', 'Rates', 'Europe', 'Int Rate Imp Vol EUR',
        'Euro AAA 10y yield 21d realised vol (ECB)', 'approx')
    add('USD bills vs policy rate', (f['DFF'] - f['DTB4WK']), 'Risk', 'Rates', 'US', 'Govt-OIS USD',
        'Fed funds minus 4w T-bill', 'approx')
    add('USD funding spread', (f['DCPF3M'] - f['DTB3']), 'Risk', 'Rates', 'US', 'Libor-OIS USD',
        '3m AA financial CP minus 3m T-bill (TED-like)', 'approx')
    add('EUR bills vs policy rate', (d['eur_on'] - d['aaa3m']), 'Risk', 'Rates', 'Europe', 'Govt-OIS EUR',
        'EONIA/ESTR minus euro AAA 3m yield (ECB)', 'approx')

    # ---------------- Credit
    add('US IG credit spread', f['BAA10Y'], 'Risk', 'Credit', 'US', 'IG Corp CDS USD', 'Moody\'s Baa - 10y UST', 'approx')
    add('US HY credit', excess_drawdown(y1['HYG'], y1['IEF']), 'Risk', 'Credit', 'US', 'HY Corp CDS USD',
        'HYG vs IEF duration-hedged excess-return drawdown', 'approx')
    add('EUR IG credit', excess_drawdown(y2['IEAC_L'], y2['IBGM_L']), 'Risk', 'Credit', 'Europe', 'IG Corp CDS EUR',
        'IEAC vs IBGM duration-hedged excess-return drawdown', 'approx')
    add('EUR HY credit', excess_drawdown(y2['IHYG_L'], y2['IBGM_L']), 'Risk', 'Credit', 'Europe', 'HY Corp CDS EUR',
        'IHYG vs IBGM duration-hedged excess-return drawdown', 'approx')
    add('EM sovereign IG', excess_drawdown(y1['EMB'], y1['IEF']), 'Risk', 'Credit', 'EM', 'IG Foreign Sovrn Bond Spread',
        'EMB vs IEF duration-hedged excess-return drawdown', 'approx')
    add('EM sovereign HY', excess_drawdown(y2['EMHY'], y1['IEF']), 'Risk', 'Credit', 'EM', 'Sub IG Foreign Sovrn Bond Spread',
        'EMHY vs IEF duration-hedged excess-return drawdown', 'approx')
    add('Euro periphery spread', (d['all10'] - d['aaa10']), 'Risk', 'Credit', 'Europe', 'Euro member Bond Spread',
        'Euro area all-issuer minus AAA 10y yield (ECB)', 'direct')

    # ---------------- FX
    add('EURUSD vol', rvol(usd_eur), 'Risk', 'FX', 'Europe', 'EURUSD Imp Vol', 'EURUSD 21d realised vol', 'approx')
    add('GBPUSD vol', rvol(gbp), 'Risk', 'FX', 'Europe', 'GBPUSD Imp Vol', 'GBPUSD 21d realised vol', 'approx')
    add('USDJPY vol', rvol(usd_jpy), 'Risk', 'FX', 'Japan', 'USDJPY Imp Vol', 'USDJPY 21d realised vol', 'approx')
    add('USDJPY yen-call demand', drawdown(usd_jpy), 'Skew', 'FX', 'Japan', 'USDJPY Skew',
        'USDJPY % below 63d high (yen strength)', 'weak')
    add('AUDJPY yen-call demand', drawdown(aud_jpy), 'Skew', 'FX', 'Japan', 'AUDJPY Skew',
        'AUDJPY % below 63d high', 'weak')
    add('EURJPY yen-call demand', drawdown(eur_jpy), 'Skew', 'FX', 'Japan', 'EURJPY Skew',
        'EURJPY % below 63d high', 'weak')

    # ---------------- Commodities
    add('Crude implied vol', d['OVX'].combine_first(f['OVXCLS'].dropna()), 'Risk', 'Commodities', 'Global', 'Comdty Imp Vol Crude', 'Cboe OVX', 'direct')
    add('Gold implied vol', d['GVZ'].combine_first(f['GVZCLS'].dropna()), 'Risk', 'Commodities', 'Global', 'Comdty Imp Vol Gold', 'Cboe GVZ', 'direct')
    add('Copper vol', rvol(y1['COPPER']), 'Risk', 'Commodities', 'Global', 'Comdty Imp Vol Copper',
        'COMEX copper 21d realised vol', 'approx')

    # ---------------- Flows
    hy_dv = (y2['HYG_close'] * y2['HYG_vol']).add(y2['JNK_close'] * y2['JNK_vol'], fill_value=0)
    add('HY ETF turnover', vol_spike(hy_dv), 'Flow', 'Credit', 'US', 'HY Bond Flow',
        'HYG+JNK $ volume, 5d avg vs 1y avg (log)', 'weak')
    return C


def to_panel(C, cal):
    """align every component to one business-day calendar (ffill <= 5 days for foreign holidays)"""
    cols = {}
    for k, v in C.items():
        s = v[0].dropna()
        s = s[~s.index.duplicated(keep='last')].sort_index()
        s = s.reindex(cal.union(s.index)).ffill(limit=5).reindex(cal)
        # do not extrapolate past the last real observation by more than 5 days
        cols[k] = s
    P = pd.DataFrame(cols)
    return P[P.index >= START]


# Publication lags. The nightly run starts the next morning (UTC), before these are out for the day it reads:
# FRED H.15 / CP / Baa and the ECB yield-curve and ESTR series for day D appear on D+1.
LATE_1D = ['USD bills vs policy rate', 'USD funding spread', 'US IG credit spread',
           'EUR rates vol', 'EUR bills vs policy rate', 'Euro periphery spread']


def asof(P):
    """align the panel to what the run reading each day could have had, so history and live readings agree
    (trading signals only; FX is aligned when the components are built, fx='asof')"""
    P = P.copy()
    for c in LATE_1D:
        P[c] = P[c].shift(1)
    return P


def zscores(P, mode='full', window=None):
    """'full' (default, dashboard level): BofA measures stress 'vs history since 2000', so the displayed GFSI uses the
    full-sample z. It changes history with every update, so the trading signals use 'pit' instead (signals_lab.load)."""
    if mode == 'full':
        return (P - P.mean()) / P.std()
    if mode == 'expanding':
        m = P.expanding(min_periods=504).mean(); s = P.expanding(min_periods=504).std()
        return (P - m) / s
    if mode == 'pit':
        # point in time: mean and sample std of each component up to the previous trading day (>= 504 observations),
        # so a day's z never uses later data and later updates never rewrite it
        m = P.expanding(min_periods=504).mean().shift(1); s = P.expanding(min_periods=504).std().shift(1)
        return (P - m) / s
    if mode == 'rolling':
        m = P.rolling(window, min_periods=window // 2).mean(); s = P.rolling(window, min_periods=window // 2).std()
        return (P - m) / s
    raise ValueError(mode)


def breadth(Z, h=10, thr=0.5):
    dz = Z - Z.shift(h)
    valid = dz.notna()
    n = valid.sum(axis=1)
    up = (dz > thr).sum(axis=1)
    dn = (dz < -thr).sum(axis=1)
    return pd.DataFrame({'n': n, 'up': up, 'down': dn, 'up_share': up / n, 'down_share': dn / n}), dz


def css_state(br, on=0.25, off=0.25, min_n=10, rule='symmetric'):
    """risk-off when up_share >= on; back to risk-on when down_share >= off (symmetric rule)."""
    state, out, trig = 0, [], []
    for t, r in br.iterrows():
        if r['n'] < min_n:
            out.append(state); continue
        if state == 0 and r['up_share'] >= on:
            state = 1; trig.append(t)
        elif state == 1:
            if rule == 'symmetric' and r['down_share'] >= off:
                state = 0
        out.append(state)
    return pd.Series(out, index=br.index, name='css_riskoff'), pd.DatetimeIndex(trig)


def main(zmode='full'):
    d = load_all()
    signals = zmode == 'pit'          # trading signals: one FX source, readings as of publication
    C = build_components(d, fx='asof' if signals else 'mixed')
    cal = pd.bdate_range(START, d['VIX'].index.max())
    cal = cal[cal.isin(d['VIX'].index) | cal.isin(d['y1']['SPX'].dropna().index)]   # US trading days
    P = to_panel(C, cal)
    if signals:
        P = asof(P)
    Z = zscores(P, zmode)
    meta = pd.DataFrame({k: dict(pillar=v[1], asset_class=v[2], region=v[3], bofa_component=v[4],
                                 proxy=v[5], quality=v[6], start=P[k].first_valid_index().date())
                         for k, v in C.items()}).T
    gfsi = Z.mean(axis=1).where(Z.notna().sum(axis=1) >= 8)
    sub = {}
    for key in ['pillar', 'asset_class', 'region']:
        for g, idx in meta.groupby(key).groups.items():
            sub[f'{key}:{g}'] = Z[list(idx)].mean(axis=1)
    sub = pd.DataFrame(sub)
    br, dz = breadth(Z)
    return d, C, P, Z, meta, gfsi, sub, br, dz


if __name__ == '__main__':
    d, C, P, Z, meta, gfsi, sub, br, dz = main()
    meta.to_csv(os.path.join(OUT, 'components_meta.csv'))
    P.to_csv(os.path.join(OUT, 'components_raw.csv'))
    Z.to_csv(os.path.join(OUT, 'components_z.csv'))
    pd.concat([gfsi.rename('gfsi_proxy'), sub, br], axis=1).to_csv(os.path.join(OUT, 'gfsi_proxy_daily.csv'))
    print(meta[['pillar', 'asset_class', 'bofa_component', 'quality', 'start']].to_string())
    print('\nGFSI proxy last 15 days:\n', pd.concat([gfsi.rename('gfsi'), br], axis=1).tail(15).round(3).to_string())
