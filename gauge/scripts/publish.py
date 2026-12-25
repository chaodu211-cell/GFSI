"""GFSI 三年分位：底部信号三个量表之一，也是 strategy- 读的日度表 output/web/daily.csv。
算法和 2026-12-25 以前这个仓库用的完全一样（build_proxy.py 原样保留），换掉它会改变历史信号，所以没有并进 gfsi2。

gfsi       全样本标准化的读数，方便和美银对照；每次更新都会改写历史，不用来发信号
pct3y      用当时能看到的数据算的读数，在过去 756 个交易日里的分位；只有它参与信号
share_pct  10 天内上升超过 0.5 个标准差的成分占比；up/n 是个数；riskoff 是 CSS 状态"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import build_proxy as bp
import market as mk

OUT = os.path.join(os.path.dirname(bp.ROOT), 'output', 'web', 'daily.csv')
CSS_ON, CSS_QUIET = 0.40, 40


def css(Z):
    dz = Z - Z.rolling(11, min_periods=10).min()          # 比窗口内最低点高出多少
    n = dz.notna().sum(axis=1)
    up = (dz > 0.5).sum(axis=1)
    hit = (up / n >= CSS_ON) & (n >= 10)
    last = pd.Series(np.where(hit, np.arange(len(hit)), np.nan), index=hit.index).ffill()
    return up, n, (np.arange(len(hit)) - last < CSS_QUIET).fillna(False).astype(int)


def percentile():
    d, *_, Z, meta, g, sub, br, dz = bp.main('pit')
    px = mk.series(d)
    px = px[px.index >= '2000-01-03']
    g = g.reindex(px.index).ffill(limit=3)
    return g.rolling(756, min_periods=252).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)


def main():
    d, C, P, Z, meta, gfsi, sub, br, dz = bp.main()
    up, n, state = css(Z)
    px, cal = mk.series(d), Z.index
    D = pd.DataFrame({'gfsi': gfsi.round(2), 'share_pct': (up / n * 100).round(1), 'up': up, 'n': n, 'riskoff': state,
                      'mkt': px.reindex(cal.union(px.index)).ffill(limit=7).reindex(cal).round(1)}).loc[bp.START:]
    D[['up', 'n', 'riskoff']] = D[['up', 'n', 'riskoff']].astype('Int64')
    D['pct3y'] = (percentile() * 100).reindex(D.index).round(0).astype('Int64')
    D.index.name = 'date'
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    D.to_csv(OUT, date_format='%Y-%m-%d')
    print(D.tail(3).to_string())


if __name__ == '__main__':
    main()
