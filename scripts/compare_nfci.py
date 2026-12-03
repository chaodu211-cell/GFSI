"""Head-to-head: proxy GFSI vs the Chicago Fed NFCI (and ANFCI) as the stress input of the Nasdaq warnings.

Fixed before the first run:
  * Only the stress index changes. Rule families, candidate grids, the rolling 10-year calibration, hit definitions,
    cooldown and trend filters are those of calibrate_two_sided.py / two_sided.py.
  * NFCI is weekly (reference week ending Friday) and is published the following Wednesday at 8:30 ET, so a value is
    usable from the close of the first trading day >= reference Friday + 5 calendar days and is carried forward until
    the next release. A no-lag variant (usable on the reference Friday) shows what the publication lag costs.
  * Top-warning thresholds are in GFSI units. For another index its 20-day change is rescaled by the ratio of the
    standard deviations of 20-day changes (2000 onwards), so the same grid means the same number of typical moves.
    The credit condition of family A uses the NFCI credit subindex (NFCICREDIT), rescaled the same way.
  * Threshold-free check: AUC of each rule's own feature for its own target, inside the rule's setting:
      bottom: days when the Nasdaq fell >= 8% over 20 days; feature = highest 3-year percentile over the last 10 days;
              target = close within 5% of the lowest close in the +-63 trading days
      top:    days when the Nasdaq is within 5% of its 52-week high; feature = 20-day change of the index;
              target = a fall of >= 8% within the next 63 trading days
    Uncertainty of the difference (GFSI - NFCI) from a bootstrap that resamples calendar years.
  * Real-time check: FRED holds only the latest NFCI vintage and the whole history is re-estimated every week.
    For every Wednesday since NFCI publication began (May 2011) the vintage in effect that day is read from ALFRED;
    the features are computed on that vintage alone, and the rules picked on revised data are re-run on them.
"""
import sys, os, io, time, json, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, requests
import signals_lab as L, calibrate_two_sided as C, build_proxy as bp, dl_fred

LAG_DAYS = 5
RAW = os.path.join(bp.ROOT, 'data', 'raw')
OUT = os.path.join(bp.OUT, 'nfci_compare')
PERIODS = [('2000–2009', None, '2009-12-31'), ('2010 起', '2010-01-01', None), ('2000 起', None, None)]


def fred_weekly(sid):
    path = os.path.join(RAW, f'fred_{sid}.csv')
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 86400:
        return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    _, s = dl_fred.get(sid)
    s = s.dropna(); s.to_frame().to_csv(path)
    return s


def to_daily(s, idx, lag=LAG_DAYS):
    """weekly series indexed by reference Friday -> value usable on each trading day"""
    a = s.dropna().copy(); a.index = a.index + pd.Timedelta(days=lag)
    return a.reindex(a.index.union(idx)).ffill().reindex(idx)


def pct3y(s):
    return s.rolling(756, min_periods=252).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)


def swap(X, stress, credit, ref):
    """features frame with the stress input replaced; 20-day changes rescaled to the GFSI's typical move"""
    Y = X.copy()
    p = pct3y(stress)
    Y['pct3y'] = p; Y['pmax10'] = p.rolling(10, min_periods=5).max()
    ch = stress - stress.shift(20); cc = credit - credit.shift(20)
    Y['g20'] = ch * ref['g20'] / ch.loc['2000':].std()
    Y['credit20'] = cc * ref['credit20'] / cc.loc['2000':].std()
    return Y


def auc(score, label):
    s = pd.Series(score).rank().values; y = np.asarray(label, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0: return np.nan
    return (s[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_table(feats, label, mask, rng, B=2000):
    """AUC of each feature on the same days, plus a year-block bootstrap CI of (first feature - each other)"""
    d = pd.concat(feats, axis=1)[mask & label.notna()].dropna()
    y = label.reindex(d.index).astype(bool)
    years = d.index.year.values; uy = np.unique(years)
    pos = {u: np.where(years == u)[0] for u in uy}
    res = {k: auc(d[k], y) for k in d.columns}
    names = list(d.columns); diffs = {k: [] for k in names[1:]}
    for _ in range(B):
        ii = np.concatenate([pos[u] for u in rng.choice(uy, len(uy))])
        yy = y.values[ii]
        a0 = auc(d[names[0]].values[ii], yy)
        for k in names[1:]:
            diffs[k].append(a0 - auc(d[k].values[ii], yy))
    ci = {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in diffs.items()}
    return res, ci, len(d), int(y.sum())


# ---------------------------------------------------------------- real-time NFCI from ALFRED
def alfred(sid, vdate):
    url = f'https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={sid}&vintage_date={vdate:%Y-%m-%d}'
    for k in range(4):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200 and r.text.startswith('observation_date'):
                df = pd.read_csv(io.StringIO(r.text), index_col=0, parse_dates=True)
                return vdate, pd.to_numeric(df.iloc[:, 0], errors='coerce').dropna()
        except Exception:
            pass
        time.sleep(2 + 3 * k)
    return vdate, None


def realtime_features(sid, idx, first='2011-05-25'):
    """for each Wednesday: the vintage in effect that day -> latest value's 3-year percentile and 4-week change,
    computed on that vintage only. Cached in data/raw/alfred_<sid>.json"""
    path = os.path.join(RAW, f'alfred_{sid}.json')
    cache = json.load(open(path)) if os.path.exists(path) else {}
    weds = pd.date_range(first, idx[-1], freq='W-WED')
    todo = [w for w in weds if f'{w:%Y-%m-%d}' not in cache]
    with cf.ThreadPoolExecutor(8) as ex:
        for w, s in ex.map(lambda w: alfred(sid, w), todo):
            if s is None or len(s) < 200: continue
            last = s.index[-1]
            win = s.iloc[-157:]                      # the latest value and the 156 weeks (3 years) before it
            cache[f'{w:%Y-%m-%d}'] = dict(ref=f'{last:%Y-%m-%d}', v=float(s.iloc[-1]),
                                         pct=float((win.iloc[:-1] < win.iloc[-1]).mean()),
                                         ch4=float(s.iloc[-1] - s.iloc[-5]),
                                         hist=[float(x) for x in s.iloc[-20:]])
    json.dump(cache, open(path, 'w'))
    rows = pd.DataFrame(cache).T; rows.index = pd.to_datetime(rows.index); rows = rows.sort_index()
    rows = rows[rows.index >= first]
    for c in ['v', 'pct', 'ch4']: rows[c] = rows[c].astype(float)
    return rows


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    F, Z = L.load(); R = L.fwd(F); X = C.features(F, Z)
    idx = F.index
    fred = pd.read_csv(os.path.join(bp.ROOT, 'data', 'fred.csv'), index_col=0, parse_dates=True)
    nfci_w, anfci_w = fred['NFCI'].dropna(), fred['ANFCI'].dropna()
    credit_w = fred_weekly('NFCICREDIT')
    ref = {'g20': X.g20.loc['2000':].std(), 'credit20': X.credit20.loc['2000':].std()}
    V = {'代理 GFSI': X,
         'NFCI': swap(X, to_daily(nfci_w, idx), to_daily(credit_w, idx), ref),
         'ANFCI': swap(X, to_daily(anfci_w, idx), to_daily(credit_w, idx), ref),
         'NFCI（假设无发布时滞）': swap(X, to_daily(nfci_w, idx, 0), to_daily(credit_w, idx, 0), ref)}
    g_d, n_d = F['g'], to_daily(nfci_w, idx)
    print('correlation, daily level GFSI vs NFCI (2000+):', round(g_d.corr(n_d), 2),
          '| 20-day changes:', round((g_d - g_d.shift(20)).corr(n_d - n_d.shift(20)), 2))

    # ---- 1. same rules, same rolling calibration, only the stress index swapped
    rows, sigs, picks = [], {}, {}
    for name, Xv in V.items():
        bot, raw, top, PB, PT = C.rolling_signals(Xv, R)
        sigs[name] = (bot, top); picks[name] = (PB, PT)
        for kind, dates in [('bottom', bot), ('top', top)]:
            for lab, a, b in PERIODS:
                o = C.outcome(R, C.window(dates, a, b), kind)
                bs = C.base_rates(R, X, kind, a, b)
                rows.append(dict(index=name, kind='底部信号' if kind == 'bottom' else '顶部预警', period=lab,
                                 hit=f"{o['hits']}/{o['n']}", hit_pct=round(o['hit'] * 100) if o['n'] else None,
                                 base_pct=round(bs['hit'] * 100), ret63=round(o['ret63'], 1) if o['n'] else None,
                                 base_ret63=round(bs['ret63'], 1)))
    T1 = pd.DataFrame(rows)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
    print('\n1) SAME RULES, ROLLING 10-YEAR CALIBRATION, ONLY THE STRESS INDEX SWAPPED'); print(T1.to_string(index=False))
    T1.to_csv(os.path.join(OUT, 'rules_compare.csv'), index=False)
    for name in ['代理 GFSI', 'NFCI']:
        PB, PT = picks[name]
        print(f'\n{name} picks:', ' | '.join(f'{y}:{PB[y][1:]}' for y in [2010, 2015, 2020, 2026]))
        print(f'{name} top picks:', ' | '.join(f'{y}:{PT[y][1:]}' for y in [2010, 2015, 2020, 2026]))
    # overlap of bottom signals
    pos = {d: i for i, d in enumerate(idx)}
    gb, nb = sigs['代理 GFSI'][0], sigs['NFCI'][0]
    near = lambda d, other: min((abs(pos[d] - pos[o]) for o in other), default=999)
    det = []
    for name, (b, _) in [('代理 GFSI', sigs['代理 GFSI']), ('NFCI', sigs['NFCI'])]:
        other = nb if name == '代理 GFSI' else gb
        for d in b:
            r = R.loc[d]
            det.append(dict(index=name, date=f'{d:%Y-%m-%d}', other_within=near(d, other),
                            above_low=round(r.above_low, 1) if not np.isnan(r.above_low) else None,
                            ret63=round(r.ret63, 1) if not np.isnan(r.ret63) else None))
    DET = pd.DataFrame(det).sort_values(['date', 'index'])
    print('\nbottom signals (other_within = trading days to the nearest signal of the other index)'); print(DET.to_string(index=False))
    DET.to_csv(os.path.join(OUT, 'bottom_signals.csv'), index=False)

    for name in ['代理 GFSI', 'NFCI', 'ANFCI']:
        t = sigs[name][1]
        print(f'{name} top warnings:', ' '.join(f"{d:%Y-%m-%d}{'✓' if R.loc[d, 'mdd63'] <= -C.TOP_HIT else ('?' if np.isnan(R.loc[d, 'mdd63']) else '✗')}" for d in t))

    # ---- 2. threshold-free: AUC of the rule features
    lab_b = (R.above_low < C.BOT_HIT).where(R.above_low.notna())
    lab_t = (R.mdd63 <= -C.TOP_HIT).where(R.mdd63.notna())
    auc_rows = []
    for lab, a, b in PERIODS:
        sl = slice(a, b)
        for kind, feat, mask, label in [('底部（纳指 20 日跌 ≥8% 的日子，特征 = 3 年分位）', 'pmax10', X.ret20 <= -8, lab_b),
                                        ('顶部（纳指距高点 5% 内的日子，特征 = 20 日变化）', 'g20', X.ddhi >= -5, lab_t)]:
            feats = [V[k][feat].loc[sl].rename(k) for k in ['代理 GFSI', 'NFCI', 'ANFCI', 'NFCI（假设无发布时滞）']]
            res, ci, n, n1 = auc_table(feats, label.loc[sl], mask.loc[sl], rng)
            auc_rows.append(dict(setting=kind, period=lab, days=n, positives=n1,
                                 **{f'AUC {k}': round(v, 3) for k, v in res.items()},
                                 **{f'差 GFSI−{k} 95%区间': f'{lo:+.2f} ~ {hi:+.2f}' for k, (lo, hi) in ci.items()}))
    T2 = pd.DataFrame(auc_rows)
    print('\n2) THRESHOLD-FREE: AUC OF EACH RULE FEATURE (0.5 = no information)'); print(T2.to_string(index=False))
    T2.to_csv(os.path.join(OUT, 'auc_compare.csv'), index=False)

    # ---- 3. real-time NFCI (ALFRED vintages) vs the revised history
    rt = realtime_features('NFCI', idx)
    print(f'\n3) REAL-TIME NFCI: {len(rt)} weekly vintages, {rt.index[0]:%Y-%m-%d} -> {rt.index[-1]:%Y-%m-%d}')
    rev = nfci_w.reindex(pd.to_datetime(rt.ref)).values - rt.v.values
    print('revision of the latest value (latest vintage minus real time): median abs', round(np.nanmedian(np.abs(rev)), 3),
          '| 90th pct abs', round(np.nanpercentile(np.abs(rev), 90), 3), '| NFCI std 2000+', round(nfci_w.loc['2000':].std(), 2))
    rd = lambda s: s.reindex(s.index.union(idx)).ffill().reindex(idx)
    Xrt = V['NFCI'].copy()
    Xrt['pct3y'] = rd(rt.pct); Xrt['pmax10'] = Xrt['pct3y'].rolling(10, min_periods=1).max()
    ch_rev = (n_d - n_d.shift(20)).loc['2000':].std()
    Xrt['g20'] = rd(rt.ch4) * ref['g20'] / ch_rev
    first = rt.index[0]
    Xrt.loc[:first, ['pct3y', 'pmax10', 'g20']] = np.nan
    PB, PT = picks['NFCI']
    s_rt_b = C.assemble(lambda k: C.bottom_signals(Xrt, k[1], k[2], k[3]), PB, idx)
    rt_rows = []
    vb, vt = sigs['NFCI']
    for nm, b in [('NFCI 修订后数据', vb), ('NFCI 实时数据', s_rt_b), ('代理 GFSI', sigs['代理 GFSI'][0])]:
        o = C.outcome(R, C.window(b, '2012-01-01'), 'bottom')
        rt_rows.append(dict(series=nm, kind='底部信号', period='2012 起', hit=f"{o['hits']}/{o['n']}",
                            ret63=round(o['ret63'], 1) if o['n'] else None, dates=' '.join(f'{d:%Y-%m-%d}' for d in C.window(b, '2012-01-01'))))
    # family A also needs the credit subindex in real time
    rtc = realtime_features('NFCICREDIT', idx)
    cd = to_daily(credit_w, idx)
    Xrt['credit20'] = rd(rtc.ch4) * ref['credit20'] / (cd - cd.shift(20)).loc['2000':].std()
    Xrt.loc[:first, 'credit20'] = np.nan
    def top_rt(k):
        fam, c, kk, q = k[1:]
        cond = (Xrt.g20 >= kk) & (Xrt.ddhi >= -q)
        if fam == 'A': cond &= Xrt.credit20 >= c
        return L.first_days(cond, C.COOLDOWN)
    s_rt_t = C.assemble(top_rt, PT, idx)
    for nm, t in [('NFCI 修订后数据', vt), ('NFCI 实时数据', s_rt_t), ('代理 GFSI', sigs['代理 GFSI'][1])]:
        o = C.outcome(R, C.window(t, '2012-01-01'), 'top')
        w = C.window(t, '2012-01-01')
        rt_rows.append(dict(series=nm, kind='顶部预警', period='2012 起', hit=f"{o['hits']}/{o['n']}",
                            ret63=round(o['ret63'], 1) if o['n'] else None,
                            dates=' '.join(f"{d:%Y-%m-%d}{'✓' if R.loc[d, 'mdd63'] <= -C.TOP_HIT else ('?' if np.isnan(R.loc[d, 'mdd63']) else '✗')}" for d in w)))
    T3 = pd.DataFrame(rt_rows)
    print(T3.to_string(index=False))
    T3.to_csv(os.path.join(OUT, 'realtime_check.csv'), index=False)
    # AUC with real-time features, 2012+
    sl = slice('2012-01-01', None)
    for kind, feat, mask, label in [('bottom', 'pmax10', X.ret20 <= -8, lab_b), ('top', 'g20', X.ddhi >= -5, lab_t)]:
        feats = [V['代理 GFSI'][feat].loc[sl].rename('代理 GFSI'), V['NFCI'][feat].loc[sl].rename('NFCI 修订后'), Xrt[feat].loc[sl].rename('NFCI 实时')]
        res, ci, n, n1 = auc_table(feats, label.loc[sl], mask.loc[sl], rng)
        print(f'AUC 2012+ {kind}: days={n} positives={n1}', {k: round(v, 3) for k, v in res.items()},
              {k: f'{lo:+.2f}~{hi:+.2f}' for k, (lo, hi) in ci.items()})

    # ---- 4. the extreme tail: among near-high days, how often did the days with the largest 20-day rises
    #         (top 2 / 5 / 10 % of each index's own values in the period) precede a >= 8% fall?
    sl = slice('2012-01-01', None)
    m = (X.ddhi >= -5).loc[sl] & lab_t.loc[sl].notna()
    base = lab_t.loc[sl][m].mean()
    tail = []
    for nm, f in [('代理 GFSI', V['代理 GFSI'].g20), ('NFCI 修订后', V['NFCI'].g20), ('NFCI 实时', Xrt.g20)]:
        v = f.loc[sl][m].dropna(); y = lab_t.loc[sl].reindex(v.index).astype(bool)
        row = dict(series=nm, days=len(v), base_pct=round(base * 100))
        for q in (0.02, 0.05, 0.10):
            top = v >= v.quantile(1 - q)
            row[f'top{int(q*100)}%'] = f"{y[top].mean()*100:.0f}% ({int(y[top].sum())}/{int(top.sum())}, {top[top].index.year.nunique()} 年)"
        tail.append(row)
    print('\n4) TAIL PRECISION 2012+ (near-high days ranked by 20-day rise; share followed by a >= 8% fall)')
    print(pd.DataFrame(tail).to_string(index=False))
