"""Reproduce all the numerical results: solutions, tables, figures and simulation check.

Usage: python scripts/run_all.py
"""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    for script in ("solve.py", "solve_order_sizes.py", "make_tables.py", "make_figures.py", "filter_path.py", "check_full_model.py"):
        print(f"\n--- {script}", flush=True)
        subprocess.run([sys.executable, Path(__file__).with_name(script)], check=True)
