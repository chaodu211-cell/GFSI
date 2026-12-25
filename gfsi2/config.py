"""路径和全部固定参数。门槛都写在这里，别处不再出现魔法数字。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"        # 下载的原始文件（不入库）
CACHE = ROOT / "data" / "cache"    # 只含算出来的广度历史，可入库
SEED = ROOT / "data" / "seed"      # 系数、公布读数、已知 CSS 日期
OUT = ROOT / "output"

GAUGE_CSV = ROOT / "output" / "web" / "daily.csv"   # gauge/ 每天算的 GFSI 三年分位；strategy- 也读这个文件
SITE = ROOT / "_site"              # 网页（不入库）

# 另外两个仓库：CCC/BB 利差长历史、标普 500 历史成分。按顺序找，找到就用
SIBLINGS = [Path(p) for p in os.environ.get("GFSI_SIBLINGS", "").split(os.pathsep) if p] + [
    ROOT / "siblings", ROOT.parent]

# ---- 指数 ----
Z_WARMUP = "1998-01-02"     # z 分数从这天开始积累
G_START = "2000-01-03"      # 指数起点，与美银一致
Z_MIN = 252                 # 至少一年数据才给分
CSS_WINDOW = 10             # CSS：10 个交易日窗口
CSS_RISE = 0.5              # 单项 z 上升超过 0.5 才算异动
CSS_SHARE = 100 / 3         # 异动占比达到三分之一触发
CSS_QUIET = 20              # 连续 20 个交易日低于门槛后才重新布防

# ---- 顶：下面两种情况，有一种就报 ----
# 宽度背离：指数在高点，多数股票却掉队
WEAK_NEAR = 0.02            # 纳指 100（QQQ）距一年最高收盘 2% 以内
WEAK_WIN, WEAK_MIN = 1260, 120  # 只和过去五年里同样在高点附近的日子比，至少要有 120 天
WEAK = 70                   # 六项宽度的平均分位门槛
WEAK_DAYS = 4               # 连续 4 个交易日；之后每个还成立的日子都算亮灯
WEAK_FROM = "2006-01-01"
# 利率急升：指数在高点，市场脆弱，短端利率又升得快
NEAR_HIGH = 0.03            # 纳指距一年最高收盘 3% 以内
RANK_GATE = 0.05            # 脆弱度排分位时只和「离高点 5% 以内」的历史日子比
FRAGILE = 80                # 脆弱度分位门槛
RATE_RISE = 0.40            # 2 年期美债收益率 63 个交易日升幅（百分点）
RATE_DAYS = 3               # 三个条件连续 3 个交易日同时成立
RATE_COOL = 42              # 两次之间至少隔 42 个交易日
SEG_GAP = 30                # 相隔不超过 30 个交易日的亮灯算同一段
TOP_HOLD = 14               # 给策略用的空仓天数：每个亮灯日都重新数（鲁棒性文档里的规则 R 选出来的）

# ---- 底 ----
GAUGE = 80                  # 三个量表共用的门槛（0–100）
VOTES = 2                   # 三个里至少两个到过门槛
LOOK = 10                   # 量表看最近 10 个交易日里的最高值
FALL = 0.07                 # 纳指 20 个交易日跌幅
MA, MA_SLOPE = 200, 20      # 200 日线不低于 20 个交易日前
BOTTOM_COOL = 50            # 条件成立过一次后，50 个交易日内不再报
# 再报底：上次报底后又跌得更深，而且 GFSI 自己也到了高位
AGAIN_DROP = 0.03           # 比上次报底（含再报）的收盘再跌 3% 以上
AGAIN_GFSI = 85             # 当天 GFSI 三年分位
AGAIN_GAP = (5, 21)         # 离上次报底 5 到 21 个交易日；原来的报底条件当天仍要成立。再报后冷却从再报那天重新数
BOTTOM_FROM = "2009-01-01"  # 隐含相关性 2006 年才有数据，三年分位攒满三年才算数

# ---- 实盘记录 ----
PAGE_FROM = "2007-01-01"    # 网页和 model.csv 从这天开始
FROZEN = "2026-12-24"       # 这天及以前的信号是回算，已冻结在 data/signals.csv；之后只追加
