#!/usr/bin/env bash
# 一键更新：下载全部免费数据 → 计算代理 GFSI / CSS / 底部信号与顶部预警 → 导出结果到 output/
set -e
cd "$(dirname "$0")"
exec python3 update.py
