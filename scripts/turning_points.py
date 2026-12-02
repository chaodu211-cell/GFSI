import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import signals_lab as L

def zigzag(px, pct):
    """alternating swing highs/lows where each swing is at least pct%"""
    p = px.values; idx = px.index
    piv = []; trend = 0; ext_i = 0
    for i in range(1, len(p)):
        if trend >= 0:
            if p[i] > p[ext_i] or trend == 0 and p[i] > p[ext_i]: ext_i = i
            if p[i] <= p[ext_i] * (1 - pct / 100):
                piv.append((idx[ext_i], 'top')); trend = -1; ext_i = i
        if trend < 0:
            if p[i] < p[ext_i]: ext_i = i
            if p[i] >= p[ext_i] * (1 + pct / 100):
                piv.append((idx[ext_i], 'bottom')); trend = 1; ext_i = i
    return pd.DataFrame(piv, columns=['date', 'kind']).set_index('date')

if __name__ == '__main__':
    F, Z = L.load()
    zz = zigzag(F['px'], 8)
    print(len(zz), zz['kind'].value_counts().to_dict())
    print(' '.join(f"{d:%Y-%m-%d}{'↑' if k=='top' else '↓'}" for d, k in zz['kind'].items()))
    g = F['g']
    feats = pd.DataFrame({
        'g': g, 'g_ch10': g - g.shift(10), 'g_ch20': g - g.shift(20), 'up': F['up'], 'dn': F['dn'],
        'skew': F['skew'], 'risk': F['risk'], 'flow': F['flow'],
        'g_pct3y': g.rolling(756, min_periods=252).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True),
        'g_minus_min60': g - g.rolling(60).min(), 'g_from_max15': g - g.rolling(15).max(),
        'px_vs_hi252': (F['px'] / F['px'].rolling(252, min_periods=126).max() - 1) * 100})
    pd.set_option('display.width', 250)
    for kind in ['top', 'bottom']:
        ds = zz.index[zz['kind'] == kind]
        rows = []
        for off in [-40, -20, -10, -5, 0, 5, 10, 20]:
            pos = [feats.index.get_loc(d) + off for d in ds if 0 <= feats.index.get_loc(d) + off < len(feats)]
            rows.append(feats.iloc[pos].median().rename(off))
        print(f'\n{kind.upper()}S: median feature values at offset (trading days) around turning points')
        print(pd.DataFrame(rows).round(2).to_string())
    feats.to_pickle('output/feats.pkl'); zz.to_csv('output/zigzag8.csv')
    # unconditional medians for reference
    print('\nALL DAYS median:'); print(feats.median().round(2).to_string())
