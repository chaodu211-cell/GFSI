#!/usr/bin/env bash
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python)
[ -z "$PY" ] && { echo "未找到 Python 3，请先安装 https://www.python.org/downloads/"; read -r; exit 1; }
"$PY" -m pip install -q -r requirements.txt || echo "依赖安装失败，可手动运行：$PY -m pip install -r requirements.txt"
"$PY" server.py
