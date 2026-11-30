"""
Wait until every P6-2 run (vig.cao_bench.experiments) has its predictions.npz, then write the Cao report and rebuild
the paper assets / PDFs. Meant to run detached next to the queues:  python scripts/cao_finish.py --date 2026-11-23
Progress: runs/cao_finish.status
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', default='2026-11-23')
    a = ap.parse_args()
    from vig.cao_bench import experiments
    cdir = ROOT / 'runs' / a.date / 'cao'
    st = ROOT / 'runs' / 'cao_finish.status'
    while True:
        left = [e.name for e in experiments() if not (cdir / e.name / 'predictions.npz').exists()]
        st.write_text(f'{time.strftime("%Y-%m-%d %H:%M")} waiting for {len(left)} runs: {", ".join(left)}\n')
        if not left:
            break
        time.sleep(300)
    py = sys.executable
    r1 = subprocess.run([py, '-W', 'ignore', '-c',
                         f"from vig.cao_report import cao_bench_report; cao_bench_report(r'{ROOT / 'runs' / a.date}')"],
                        cwd=ROOT)
    r2 = subprocess.run([py, '-W', 'ignore', 'run_all.py', 'paper', '--date', a.date], cwd=ROOT)
    st.write_text(f'{time.strftime("%Y-%m-%d %H:%M")} ALL DONE (report exit {r1.returncode}, paper exit {r2.returncode})\n')


if __name__ == '__main__':
    main()
