"""Run the numbered scripts for a selected analysis stage."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

STAGES = {
    "fc": (4, 5, 6),
    "eeg-fc": (5, 6),
    "similarity": tuple(range(7, 15)),
    "figures": tuple(range(15, 22)) + (25,),
    "supplement-matrices": (22, 23, 24),
    "tables": (27, 28, 29),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=STAGES, help="Run stages in the order supplied")
    args = parser.parse_args()
    scripts = Path(__file__).resolve().parent
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    for stage in args.stages:
        for number in STAGES[stage]:
            script, = scripts.glob(f"{number:02}_*.py")
            print(f"Running {script.name}", flush=True)
            subprocess.run([sys.executable, str(script)], check=True, env=env)


if __name__ == "__main__":
    main()
