"""自检：把所有原始数据截断到过去某一天，整套重算，那天的结果必须和用全部数据算出来的一致。不一致就说明偷看了未来。
查的是每一次底、每一次利率急升、每一段宽度背离的头一天和最后一天，外加几个没报的日子。
顶、底、宽度背离分和底部量表不许有任何差别。脆弱度到没到门槛也不许变。下面三个是几十项拼起来的综合读数，允许差一点：有些指数刚上市时，和旧序列的拼接比例要等重叠期
（一到三年）走完才定；官方汇率当天还没公布时先用 Yahoo 的价，事后换成官方的。"""
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from . import config as C
from . import loaders, pipeline
from .signals import segments

LOOSE = {"GFSI": .12, "CSS": 4, "脆弱度": 1}
EXTRA = ["2008-10-10", "2013-06-24", "2018-12-24", "2022-06-16", "2024-08-05", "2026-10-07"]


def last(d=None):
    """截断到 d 这天重算，取那一行；不给 d 就用全部数据，返回每一天。"""
    loaders.CUTOFF = None if d is None else pd.Timestamp(d)
    b = pipeline.compute()
    T = b["T"]
    A = pd.DataFrame({"GFSI": b["G"], "CSS": b["share"], "脆弱度": T.fragility, "2 年期": T.y2_63, "GFSI 分位": T.gfsi, "跌破 20 日线": T.below20, "隐含相关性": T.cor3m, "票数": T.votes, "200 日线": T.rising,
                      "QQQ 离高点": T.qqq_dd, "脆弱度到门槛": T.fragile, "宽度背离分": T.weak, "宽度背离": T.wide, "顶": T.top, "底": T.bottom, "再报底": T.again})
    return (A if d is None else A.loc[[d]]).astype(float)


def run():
    S = pd.read_csv(pipeline.SIGNALS)
    S = S[S.date >= "2003"]
    wide = segments(S.date[S.why.str.contains("宽度")], loaders.yh("IXIC").index)
    days = sorted({*S.date[~S.why.eq("宽度")], *(g[i] for g in wide for i in (0, -1)), *EXTRA})
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex:
        full, *cut = ex.map(last, [None, *days])
    bad, soft = 0, {}
    for d, c in zip(days, cut):
        a, b = c.iloc[0], full.loc[d]
        gap = (a - b).abs()
        diff = {k: (round(a[k], 3), round(b[k], 3)) for k in a.index if gap[k] > 1e-6 or (a[k] != a[k]) != (b[k] != b[k])}
        hard = {k: v for k, v in diff.items() if not gap[k] <= LOOSE.get(k, 0)}
        bad += bool(hard)
        soft.update({d: {k: round(float(gap[k]), 3) for k in diff}} if diff and not hard else {})
        print(d, f"不一致（截断, 全样本）：{hard}" if hard else "一致" + (f"（综合读数有出入：{soft[d]}）" if diff else ""))
    print(f"没通过：{bad} 天不一致" if bad else f"通过：{len(days)} 天的顶、底、宽度背离分和底部量表都没有用到未来数据" + (f"；{len(soft)} 天的综合读数因拼接或补值有小出入，不影响信号" if soft else ""))
    return bad
