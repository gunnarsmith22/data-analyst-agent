"""Runs one snippet of analysis code in its own process.

Called by tools.run_python as:
    python runner.py <csv_path> <output_dir> <chart_prefix>
with the code on stdin. The CSV is loaded into `df`, the code runs with
pd / np / plt available, and every open matplotlib figure is saved as a PNG.
Printed output goes to stdout; errors go to stderr with a non-zero exit code.
"""
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> int:
    csv_path, output_dir, chart_prefix = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    code = sys.stdin.read()

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    namespace = {"pd": pd, "np": np, "plt": plt, "df": pd.read_csv(csv_path)}

    try:
        exec(compile(code, "<analysis>", "exec"), namespace)
    except Exception:
        # Show only the part of the traceback inside the agent's code.
        traceback.print_exc(limit=-3)
        return 1

    for i, number in enumerate(plt.get_fignums(), start=1):
        path = output_dir / f"{chart_prefix}_{i}.png"
        plt.figure(number).savefig(path, dpi=110, bbox_inches="tight")
        print(f"[chart saved: {path.name}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
