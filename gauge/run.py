"""下载并重算 GFSI 三年分位（output/web/daily.csv）。步骤和顺序不能变，任何一步失败就停。"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ['dl_misc.py', 'dl_fred.py', 'dl_yahoo.py', 'dl_yahoo2.py', 'dl_cboe_pc.py', 'publish.py']


def run(steps=STEPS):
    for s in steps:
        print(f'[gauge] {s}', flush=True)
        subprocess.run([sys.executable, '-u', str(HERE / 'scripts' / s)], cwd=HERE, check=True)


if __name__ == '__main__':
    run(sys.argv[1:] or STEPS)
