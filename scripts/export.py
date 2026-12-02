"""Export tidy CSVs for the report page (output/web/)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import build_proxy as bp, calibrate as cb, evaluate as ev

WEB = os.path.join(bp.OUT, 'web'); os.makedirs(WEB, exist_ok=True)
SNAP = '2026-11-25'
# BofA-published CSS triggers (news coverage of the 26-Nov-2026 note; CNBC 2012; ZeroHedge 2018 via search snippet)
BOFA = [
    ('2011-07', '2011-07-12', '', '', 'CNBC 2012：风险规避状态持续到 2012-01-04'),
    ('2018-02', '2018-02-08', '13/40', '', 'ZeroHedge 2018：10 天内 13 个成分上升超过 0.5σ'),
    ('2020-02', '', '', '', '出现在新冠暴跌之前，是 2013 年以来唯一一次失手'),
    ('2021-11', '', '', '1.3', '美银：触发后 10 个交易日标普最大回撤'),
    ('2022-02', '', '', '3.9', ''),
    ('2022-06', '', '', '2.2', ''),
    ('2022-09', '', '', '3.1', ''),
    ('2023-03', '', '15/41', '0.3', ''),
    ('2024-08', '', '12/41', '3.2', ''),
    ('2025-04', '', '17/41', '2.8', ''),
    ('2026-11', '2026-11-25', '11/41', '', '近年来最窄的一次，美股看跌期权成交量与偏度领涨'),
]

def zfull(s):
    s = s.astype(float); return (s - s.mean()) / s.std()

if __name__ == '__main__':
    d, C, P, Z, meta, gfsi, sub, br0, dz = bp.main()
    br, trig, state = ev.css(Z, **ev.RULE)
    geq = ev.global_equity(d['y1'])
    spx = d['y1']['SPX']
    iv_cols = ['SPX implied vol', 'SX5E implied vol', 'USD rates implied vol', 'Crude implied vol', 'Gold implied vol']
    ivol = Z[iv_cols].mean(axis=1)
    ofr = pd.read_csv(os.path.join(bp.RAW, 'ofr_fsi.csv'), index_col=0, parse_dates=True)['OFR FSI']
    ciss = bp.ecb('ecb_CISS_D.U2.Z0Z.4F.EC.SS_CIN.IDX.csv')
    stl = d['fred']['STLFSI4'].dropna()
    cal = Z.index
    al = lambda s: s.reindex(cal.union(s.index)).ffill(limit=7).reindex(cal)
    daily = pd.DataFrame({
        'gfsi': gfsi, 'ivol': ivol,
        'risk': sub['pillar:Risk'], 'skew': sub['pillar:Skew'], 'flow': sub['pillar:Flow'],
        'share': br['up_share'], 'up': br['up'], 'n': br['n'], 'riskoff': state,
        'acwi': al(geq) / al(geq).loc['2000-01-03':].dropna().iloc[0] * 100, 'spx': al(spx.dropna()),
        'gfsi_z': zfull(gfsi), 'ofr_z': zfull(al(ofr)), 'ciss_z': zfull(al(ciss)), 'stl_z': zfull(al(stl)),
    }).loc[bp.START:]
    daily.index.name = 'date'
    r = daily.copy()
    for c in ['gfsi', 'ivol', 'risk', 'skew', 'flow', 'gfsi_z', 'ofr_z', 'ciss_z', 'stl_z']: r[c] = r[c].round(2)
    r['share'] = (r['share'] * 100).round(1); r['acwi'] = r['acwi'].round(1); r['spx'] = r['spx'].round(0)
    r = r.rename(columns={'share': 'share_pct'})
    r[['up', 'n', 'riskoff']] = r[['up', 'n', 'riskoff']].astype('Int64')
    r.to_csv(os.path.join(WEB, 'daily.csv'), date_format='%Y-%m-%d')

    # proxy triggers + forward stats
    g = ev.fwd_stats(geq.dropna(), trig); s = ev.fwd_stats(spx.dropna(), trig)
    known = {m for m, *_ in BOFA}
    def match(t):
        p = pd.Period(t, 'M')
        for k in (p, p + 1):
            if str(k) in known: return str(k)
        return ''
    T = pd.DataFrame({'date': [t.strftime('%Y-%m-%d') for t in trig],
                      'breadth': [f"{int(br.loc[t, 'up'])}/{int(br.loc[t, 'n'])}" for t in trig],
                      'share_pct': [round(br.loc[t, 'up_share'] * 100, 1) for t in trig],
                      'gfsi': [round(gfsi.loc[t], 2) for t in trig],
                      'bofa_month': [match(t) for t in trig],
                      'acwi_dd_3m': g['maxdd_63d_%'].round(1).values,
                      'acwi_ret_3m': g['ret_63d_%'].round(1).values,
                      'spx_dd_10d': s['maxdd_10d_%'].round(1).values,
                      'spx_ret_1m': s['ret_21d_%'].round(1).values})
    T['near_low'] = np.where(T['acwi_dd_3m'].isna(), '未满 3 个月', np.where(T['acwi_dd_3m'] > -5, '是', '否'))
    def ftxt(v, d):
        if pd.isna(v): return ''
        t = f'{v:.{d}f}'
        return t[1:] if t.startswith('-') and float(t) == 0 else t
    Tout = T.copy()
    for c, dd in [('share_pct', 1), ('gfsi', 2), ('acwi_dd_3m', 1), ('acwi_ret_3m', 1), ('spx_dd_10d', 1), ('spx_ret_1m', 1)]:
        Tout[c] = T[c].map(lambda v: ftxt(v, dd))
    Tout.to_csv(os.path.join(WEB, 'triggers.csv'), index=False)

    # summary stats by period
    rows = []
    for lab, a, b in [('2000–2012', '2000', '2012-12-31'), ('2013–2026', '2013', '2026-12-31'), ('2021-11 以来', '2021-11', '2026-12-31')]:
        t = T[(T['date'] >= a) & (T['date'] <= b)]
        done = t[t['acwi_dd_3m'].notna()]
        rows.append(dict(period=lab, n=len(t), within5=int((done['acwi_dd_3m'] > -5).sum()),
                         within2_5=int((done['acwi_dd_3m'] > -2.5).sum()), fell5=int((done['acwi_dd_3m'] <= -5).sum()),
                         spx_dd10_median=round(t['spx_dd_10d'].median(), 1), spx_dd10_worst=round(t['spx_dd_10d'].min(), 1),
                         acwi_ret3m_median=round(done['acwi_ret_3m'].median(), 1),
                         acwi_ret3m_pos=int((done['acwi_ret_3m'] > 0).sum()), n_done=len(done)))
    pd.DataFrame(rows).to_csv(os.path.join(WEB, 'stats.csv'), index=False)

    # BofA published triggers vs proxy
    B = []
    for m, dt, cnt, dd, note in BOFA:
        p = pd.Period(m, 'M')
        cand = [t for t in trig if pd.Period(t, 'M') in (p, p - 1)]
        bm = br.loc[m]
        B.append(dict(month=m, bofa_date=dt, bofa_count=cnt, bofa_spx_dd10=dd, note=note,
                      proxy_trigger=cand[0].strftime('%Y-%m-%d') if cand else '',
                      proxy_peak_breadth=f"{int(bm['up'].max())}/{int(bm.loc[bm['up'].idxmax(), 'n'])}",
                      proxy_peak_date=bm['up_share'].idxmax().strftime('%Y-%m-%d')))
    pd.DataFrame(B).to_csv(os.path.join(WEB, 'bofa_triggers.csv'), index=False)

    # component snapshot on the trigger day and today
    win = Z - Z.rolling(11, min_periods=10).min()
    last = Z.index[-1]
    M = meta.copy()
    M['z_1125'] = Z.loc[SNAP].round(2); M['rise_1125'] = win.loc[SNAP].round(2)
    M['hit_1125'] = np.where(win.loc[SNAP] > 0.5, '是', '')
    M['z_latest'] = Z.loc[last].round(2)
    M.index.name = 'component'
    M = M.reset_index()[['component', 'bofa_component', 'proxy', 'quality', 'pillar', 'asset_class', 'region', 'start',
                         'z_1125', 'rise_1125', 'hit_1125', 'z_latest']]
    ZH = {'SPX implied vol': '标普500 隐含波动率', 'SX5E implied vol': '欧洲斯托克50 隐含波动率', 'FTSE vol': '富时100 波动率',
          'Nikkei vol': '日经225 波动率', 'HSI vol': '恒生指数 波动率', 'SPX skew': '标普500 偏度',
          'US equity put/call': '美股期权 看跌/看涨比', 'US equity put volume': '美股期权 看跌成交量',
          'EM equity relative perf': '新兴市场股票 相对表现', 'USD rates implied vol': '美元利率 隐含波动率',
          'EUR rates vol': '欧元利率 波动率', 'USD bills vs policy rate': '美国短债 vs 政策利率',
          'USD funding spread': '美元融资利差', 'EUR bills vs policy rate': '欧元短债 vs 隔夜利率',
          'US IG credit spread': '美国投资级信用利差', 'US HY credit': '美国高收益债', 'EUR IG credit': '欧元投资级信用',
          'EUR HY credit': '欧元高收益债', 'EM sovereign IG': '新兴市场主权债 投资级', 'EM sovereign HY': '新兴市场主权债 高收益',
          'Euro periphery spread': '欧元区外围国债利差', 'EURUSD vol': '欧元/美元 波动率', 'GBPUSD vol': '英镑/美元 波动率',
          'USDJPY vol': '美元/日元 波动率', 'USDJPY yen-call demand': '美元/日元 回撤（日元避险）',
          'AUDJPY yen-call demand': '澳元/日元 回撤（套息平仓）', 'EURJPY yen-call demand': '欧元/日元 回撤',
          'Crude implied vol': '原油 隐含波动率', 'Gold implied vol': '黄金 隐含波动率', 'Copper vol': '铜 波动率',
          'HY ETF turnover': '高收益债 ETF 成交额'}
    PRX = {'Cboe VIX': 'Cboe VIX', 'STOXX VSTOXX': 'STOXX VSTOXX', 'FTSE 100 21d realised vol': '富时100 21日已实现波动率',
           'Nikkei 225 21d realised vol': '日经225 21日已实现波动率', 'Hang Seng 21d realised vol': '恒指 21日已实现波动率',
           'Cboe SKEW index': 'Cboe SKEW 指数', 'Cboe equity put/call volume ratio, 5d': 'Cboe 个股期权看跌/看涨成交量比（5日）',
           'Cboe equity put volume, 5d avg vs 1y avg (log)': 'Cboe 个股期权看跌成交量（5日均/1年均，取对数）',
           'EEM vs SPY 21d relative return (inverted)': 'EEM 相对 SPY 的 21 日收益（取反）', 'ICE BofA MOVE': 'ICE BofA MOVE 指数',
           'Euro AAA 10y yield 21d realised vol (ECB)': '欧元区 AAA 10年收益率 21日波动（欧央行）',
           'Fed funds minus 4w T-bill': '联邦基金利率 − 4周国库券', '3m AA financial CP minus 3m T-bill (TED-like)': '3个月金融商业票据 − 3个月国库券（类 TED）',
           'EONIA/ESTR minus euro AAA 3m yield (ECB)': 'EONIA/€STR − 欧元区 AAA 3个月收益率', "Moody's Baa - 10y UST": '穆迪 Baa − 10年美债',
           'HYG vs IEF duration-hedged excess-return drawdown': 'HYG 对 IEF 久期对冲后的超额回撤',
           'IEAC vs IBGM duration-hedged excess-return drawdown': 'IEAC 对 IBGM 久期对冲后的超额回撤',
           'IHYG vs IBGM duration-hedged excess-return drawdown': 'IHYG 对 IBGM 久期对冲后的超额回撤',
           'EMB vs IEF duration-hedged excess-return drawdown': 'EMB 对 IEF 久期对冲后的超额回撤',
           'EMHY vs IEF duration-hedged excess-return drawdown': 'EMHY 对 IEF 久期对冲后的超额回撤',
           'Euro area all-issuer minus AAA 10y yield (ECB)': '欧元区全体 − AAA 10年收益率（欧央行）',
           'EURUSD 21d realised vol': '欧元/美元 21日已实现波动率', 'GBPUSD 21d realised vol': '英镑/美元 21日已实现波动率',
           'USDJPY 21d realised vol': '美元/日元 21日已实现波动率', 'USDJPY % below 63d high (yen strength)': '美元/日元 距 63 日高点跌幅',
           'AUDJPY % below 63d high': '澳元/日元 距 63 日高点跌幅', 'EURJPY % below 63d high': '欧元/日元 距 63 日高点跌幅',
           'Cboe OVX': 'Cboe OVX', 'Cboe GVZ': 'Cboe GVZ', 'COMEX copper 21d realised vol': 'COMEX 铜 21日已实现波动率',
           'HYG+JNK $ volume, 5d avg vs 1y avg (log)': 'HYG+JNK 成交额（5日均/1年均，取对数）'}
    Q = {'direct': '同一指标', 'approx': '近似', 'weak': '弱近似'}
    PIL = {'Risk': '风险', 'Skew': '偏度/对冲', 'Flow': '资金流'}
    AC = {'Equities': '股票', 'Rates': '利率', 'Credit': '信用', 'FX': '外汇', 'Commodities': '大宗商品'}
    M['label'] = M['component'].map(ZH); M['proxy'] = M['proxy'].map(PRX).fillna(M['proxy'])
    M['quality'] = M['quality'].map(Q); M['pillar'] = M['pillar'].map(PIL); M['asset_class'] = M['asset_class'].map(AC)
    NOPROXY = [('Nikkei Skew', '日经225 偏度', '偏度/对冲', '股票'), ('ESTX50 Skew', '欧洲斯托克50 偏度', '偏度/对冲', '股票'),
               ('CDS Index Skew USD', '美元 CDS 指数期权偏度', '偏度/对冲', '信用'), ('CDS Index Skew EUR', '欧元 CDS 指数期权偏度', '偏度/对冲', '信用'),
               ('3Y/5Y Credit Curve EUR', '欧元信用曲线 3Y/5Y', '风险', '信用'), ('Bond Basis USD', '美元债券基差', '风险', '利率'),
               ('Bond Basis EUR', '欧元债券基差', '风险', '利率'), ('Tibor-OIS', 'Tibor−OIS', '风险', '利率'),
               ('Euribor-OIS', 'Euribor−OIS', '风险', '利率'), ('Basis Swap EURUSD', '欧元/美元 交叉货币基差', '风险', '外汇'),
               ('Basis Swap USDJPY', '美元/日元 交叉货币基差', '风险', '外汇'), ('Money Mkt Flow', '货币基金资金流', '资金流', '利率')]
    extra = pd.DataFrame([dict(component=b, bofa_component=b, label=zh, proxy='无免费数据', quality='缺失', pillar=pl, asset_class=ac)
                          for b, zh, pl, ac in NOPROXY])
    M = pd.concat([M, extra], ignore_index=True)
    M = M[['component', 'label', 'bofa_component', 'proxy', 'quality', 'pillar', 'asset_class', 'start',
           'z_1125', 'rise_1125', 'hit_1125', 'z_latest']]
    for c in ['z_1125', 'rise_1125', 'z_latest']:
        M[c] = M[c].map(lambda v: '' if pd.isna(v) else ('0.00' if abs(v) < 0.005 else f'{v:.2f}'))
    M.to_csv(os.path.join(WEB, 'components.csv'), index=False)

    # robustness of the CSS rule (hits among BofA's 9 known 2020-26 triggers)
    R = []
    for lab, Zx in [('全样本 z（主方案）', Z), ('扩展窗口 z（只用当时可得数据）', bp.zscores(P, 'expanding')),
                    ('滚动 5 年窗口 z', bp.zscores(P, 'rolling', window=1260))]:
        h, fp, n13, npre = cb.score(cb.triggers_quiet(cb.breadth_window(Zx, mode='win'), 0.40, 40))
        R.append(dict(variant=lab, hits=f'{h}/9', false_pos=fp, n_since2013=n13, n_2000_12=npre))
    h, fp, n13, npre = cb.score(cb.triggers_quiet(cb.breadth_window(Z, mode='win'), 0.38, 40))
    R.append(dict(variant='门槛降到 38%（即 ≥12/31）', hits=f'{h}/9', false_pos=fp, n_since2013=n13, n_2000_12=npre))
    drops = [cb.score(cb.triggers_quiet(cb.breadth_window(Z.drop(columns=c), mode='win'), 0.40, 40)) for c in Z.columns]
    R.append(dict(variant='逐一剔除任一成分（31 种）', hits=f"{min(x[0] for x in drops)}–{max(x[0] for x in drops)}/9",
                  false_pos=f"{min(x[1] for x in drops)}–{max(x[1] for x in drops)}",
                  n_since2013=f"{min(x[2] for x in drops)}–{max(x[2] for x in drops)}",
                  n_2000_12=f"{min(x[3] for x in drops)}–{max(x[3] for x in drops)}"))
    pd.DataFrame(R).to_csv(os.path.join(WEB, 'robustness.csv'), index=False)

    # validation vs BofA published readings
    def at(s, t):
        i = s.index.get_indexer([pd.Timestamp(t)], method='pad')[0]; return s.iloc[i]
    pct = lambda t: round((gfsi.dropna() <= at(gfsi, t)).mean() * 100)
    V = [
        ('GFSI', '2008 年雷曼之后', '“短暂超过 3”', f"{gfsi.loc['2008-09':'2008-12'].max():.2f}（峰值 {gfsi.loc['2008-09':'2008-12'].idxmax():%Y-%m-%d}）", 'Fortune 2010'),
        ('GFSI', '2010 年春 希腊危机', '约 1.2', f"{gfsi.loc['2010-04':'2010-06'].max():.2f}（峰值）", 'Fortune 2010'),
        ('GFSI', '2010-11-30', '0.44', f"{at(gfsi, '2010-11-30'):.2f}", 'Fortune 2010（当时 23 个成分）'),
        ('GFSI', '2024-05-24', '-0.22，2000 年以来第 21 百分位', f"{at(gfsi, '2024-05-24'):.2f}，第 {pct('2024-05-24')} 百分位", '美银周报 2024-05-29'),
        ('跨资产隐含波动率', '2025 年 4 月峰值', '0.89', f"{ivol.loc['2025-04'].max():.2f}", '华尔街见闻 2026-03-14'),
        ('跨资产隐含波动率', '2026-03-12', '0.79（≈4 月峰值的 89%）', f"{at(ivol, '2026-03-12'):.2f}（≈4 月峰值的 {at(ivol, '2026-03-12') / ivol.loc['2025-04'].max() * 100:.0f}%）", '华尔街见闻 2026-03-14'),
        ('CSS 风险规避区间', '2011 年', '2011-07-12 → 2012-01-04', '2011-07-14 → 2012-01-20', 'CNBC 2012'),
    ]
    pd.DataFrame(V, columns=['measure', 'when', 'bofa', 'proxy', 'source']).to_csv(os.path.join(WEB, 'validation.csv'), index=False)

    # correlation with official free indices (weekly, 2000+)
    w = daily[['gfsi', 'ofr_z', 'ciss_z', 'stl_z']].resample('W-FRI').last().dropna()
    print('weekly corr with GFSI proxy:\n', w.corr()['gfsi'].round(2))
    for f in os.listdir(WEB): print(f, os.path.getsize(os.path.join(WEB, f)))
    print(T.tail(12).to_string(index=False))
    print(M[M['hit_1125'] == '是'][['component', 'bofa_component', 'rise_1125', 'z_1125']].to_string(index=False))
