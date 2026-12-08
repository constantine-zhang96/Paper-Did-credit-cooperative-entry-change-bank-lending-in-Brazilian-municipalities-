"""Run the whole pipeline, or any subset of steps.

    python run.py                    # fetch, build, estimate
    python run.py --steps build      # rebuild from raw files already on disk
    python run.py --steps estimate
    python run.py --steps report     # tables and figures
    python run.py --steps robust     # pre-trend, anticipation and branch checks
    python run.py --force-download   # re-download everything
"""
import argparse
import time

import config as C

STEPS = ["fetch", "estban", "coops", "panel", "estimate", "report", "robust"]
ALIASES = {"build": ["estban", "coops", "panel"], "all": STEPS}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", nargs="+", default=["all"], help=f"any of {STEPS} or 'build' / 'all'")
    p.add_argument("--force-download", action="store_true")
    p.add_argument("--start", type=int, default=C.START)
    p.add_argument("--end", type=int, default=C.END)
    a = p.parse_args()
    steps = [s for x in a.steps for s in ALIASES.get(x, [x])]

    for s in STEPS:
        if s not in steps:
            continue
        t0 = time.time()
        print(f"\n== {s} ==")
        if s == "fetch":
            import fetch
            fetch.run(force=a.force_download, start=a.start, end=a.end)
        elif s == "estban":
            import build_estban
            build_estban.build(a.start, a.end)
        elif s == "coops":
            import build_coops
            build_coops.build(a.start, a.end)
        elif s == "panel":
            import build_panel
            build_panel.build(a.start, a.end)
        elif s == "estimate":
            import estimate
            estimate.run()
        elif s == "report":
            import report
            report.run()
        elif s == "robust":
            import robustness
            robustness.run()
        print(f"   ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()