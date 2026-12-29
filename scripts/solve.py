"""Solve the reduced problem for the parameter sets of the paper and write data/<case>.npz.

Usage: python scripts/solve.py [--workers N] [case ...]      (all the cases of oe/cases.py by default)
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oe.cases import CASES
from oe.solution import compute

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="*", metavar="case", help=", ".join(CASES))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    unknown = set(args.cases) - set(CASES)
    if unknown:
        parser.error(f"unknown case {', '.join(sorted(unknown))}; choose from {', '.join(CASES)}")
    for name in args.cases or CASES:
        start = time.time()
        compute(name, args.workers)
        print(f"{name:15s} {time.time() - start:6.0f} s", flush=True)
