"""Run the whole pipeline: download free data -> rebuild proxy GFSI / CSS / two-sided signals.
Usage: python update.py   (the dashboard's "更新数据" button runs the same thing)"""
import os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ('下载 Cboe / STOXX / 欧央行 / OFR', 'dl_misc.py'),
    ('下载 FRED', 'dl_fred.py'),
    ('下载 Yahoo（指数、ETF、汇率）', 'dl_yahoo.py'),
    ('下载 Yahoo（欧洲、成交量）', 'dl_yahoo2.py'),
    ('下载 Cboe 每日期权成交', 'dl_cboe_pc.py'),
    ('计算 GFSI 代理', 'build_proxy.py'),
    ('计算 CSS 触发与回测', 'evaluate.py'),
    ('导出面板数据', 'export.py'),
    ('计算底部信号 / 顶部预警', 'two_sided.py'),
]

def run(log=print, on_step=None):
    t0 = time.time()
    for i, (label, script) in enumerate(STEPS, 1):
        if on_step: on_step(i, len(STEPS), label)
        log(f'[{i}/{len(STEPS)}] {label}')
        p = subprocess.Popen([sys.executable, '-u', os.path.join(ROOT, 'scripts', script)], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in p.stdout:
            line = line.rstrip()
            if line and 'Warning' not in line: log('    ' + line[:300])
        if p.wait() != 0:
            raise RuntimeError(f'{script} 失败（退出码 {p.returncode}）')
    log(f'完成，用时 {time.time() - t0:.0f} 秒')

if __name__ == '__main__':
    try:
        run()
    except RuntimeError as e:
        print('出错：', e); sys.exit(1)
