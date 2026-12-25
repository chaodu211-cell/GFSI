"""入口。
python run.py daily      下载全部数据、重算、写信号和网页（收盘后跑，约 3 分钟）
python run.py page       只用已下载的数据重算并重画网页（约 5 秒）
python run.py site       不重算，用仓库里已有的结果画网页（GitHub 推送代码时用）
python run.py check      自检：把数据截断到每个信号当天重算，确认没有用到未来数据
"""
import subprocess
import sys
import time

from gfsi2.config import ROOT


def compute(daily=False):
    """重算、落盘。daily：把新信号和当天读数写进只追加的记录。"""
    from gfsi2 import pipeline
    b = pipeline.compute(write_breadth=daily)
    new = pipeline.log(b) if daily else []
    if daily:
        pipeline.record(b)
    pipeline.write(b)
    for x in new:
        print(f"  新记下：{x['date']} {x['kind']}（{x['how']}）")


def main(cmd):
    from gfsi2 import report
    t = time.time()
    if cmd == "daily":
        from gfsi2 import download
        # 三年分位是底部信号的一票，也是 strategy- 判断数据到哪天的依据：算不出来就整次失败，不写半套结果
        subprocess.run([sys.executable, str(ROOT / "gauge" / "run.py")], check=True)
        download.run()
        compute(daily=True)
    elif cmd == "page":
        compute()
    elif cmd == "check":
        from gfsi2 import check
        sys.exit(1 if check.run() else 0)
    elif cmd != "site":
        sys.exit(__doc__)
    s = report.build()
    print(f"数据到 {s['date']}：{report.headline(s)}。信号在 output/web/signals.csv，网页在 _site/index.html，用时 {time.time() - t:.0f} 秒")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "daily")
