#!/usr/bin/env bash
# 一键更新：下载全部免费数据 → 计算代理 GFSI / CSS → 导出页面用的 CSV
set -e
cd "$(dirname "$0")"
python3 scripts/dl_misc.py        # Cboe 指数、Cboe 旧版看跌/看涨 CSV、VSTOXX、欧央行、OFR
python3 scripts/dl_fred.py        # FRED
python3 scripts/dl_yahoo.py       # Yahoo（MOVE、股指、ETF、汇率）
python3 scripts/dl_yahoo2.py      # Yahoo（富时、欧元/日元、欧洲信用 ETF、成交量）
python3 scripts/dl_cboe_pc.py     # Cboe 每日期权成交统计（2019-10 起逐日抓取，有缓存）
python3 scripts/build_proxy.py    # 成分与 GFSI 代理（写出 components_meta.csv 等）
python3 scripts/evaluate.py       # 构建代理、触发记录、回测统计
python3 scripts/export.py         # 导出 output/web/*.csv
python3 scripts/two_sided.py      # 底部信号 / 顶部预警（追加 signals.csv、sigstats.csv 和 daily.csv 的分位列）
