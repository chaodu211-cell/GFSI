"""GFSI 代理和 CSS 代理。"""
from .config import CSS_QUIET, CSS_RISE, CSS_SHARE, CSS_WINDOW, G_START, Z_MIN, Z_WARMUP


def zscore(X):
    """每天只用当天为止的历史：（读数 − 扩展中位数）/ 扩展标准差。
    用中位数而不是均值：压力类数据右偏，用均值做中心会让平静期的读数整体偏低约 0.2。"""
    W = X[X.index >= Z_WARMUP]
    return ((W - W.expanding(Z_MIN).median()) / W.expanding(Z_MIN).std()).loc[G_START:]


def gfsi(Z):
    return Z.mean(axis=1)


def css_share(Z, up=True):
    """10 个交易日里 z 上升（或下降）超过 0.5 的成分占比（%）。"""
    d = Z - Z.shift(CSS_WINDOW)
    n = Z.notna().sum(axis=1)
    return ((d if up else -d) > CSS_RISE).sum(axis=1) / n * 100


def css_triggers(share, T=CSS_SHARE, quiet=CSS_QUIET):
    """占比首次达到门槛的日子；之后要连续 quiet 天低于门槛才重新布防。"""
    out, since = [], 10 ** 6
    for d, v in share.items():
        if v >= T:
            if since >= quiet:
                out.append(d)
            since = 0
        else:
            since += 1
    return out


def rank_since_2000(s):
    v = s.dropna()
    return v.expanding(Z_MIN).apply(lambda a: (a[:-1] < a[-1]).mean() * 100, raw=True)

