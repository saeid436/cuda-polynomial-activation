"""Plot supplied historical results or a new summary.csv; never mix the two."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("results/historical/benchmark.csv"))
    p.add_argument("--output", type=Path, default=Path("figures"))
    a = p.parse_args()
    with a.input.open() as f:
        rows = list(csv.DictReader(f))
    historical = "experiment" in rows[0]
    if historical:
        rows = [r for r in rows if r["experiment"] == "unprofiled"]
    a.output.mkdir(parents=True, exist_ok=True)
    for key in sorted({(int(r["elements"]), r["dtype"]) for r in rows}):
        n, dtype = key
        subset = [r for r in rows if (int(r["elements"]), r["dtype"]) == key]
        labels = [r.get("name") or ("PyTorch eager" if r["implementation"] == "eager"
                  else f"CUDA scalar · {r['threads']} threads") for r in subset]
        times = [float(r["event_us"]) for r in subset]
        colors = ["#62768a" if s.startswith(("eager", "PyTorch")) else "#007e78" for s in labels]
        fig, ax = plt.subplots(figsize=(8.2, max(3.7, .36*len(labels)+1.7)))
        bars = ax.barh(labels, times, color=colors, height=.58)
        ax.invert_yaxis()
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set_xlim(0, max(times)*1.23)
        ax.set_xlabel("CUDA event time per invocation (µs) · lower is better")
        ax.set_title(f"Polynomial activation | {n:,} {dtype} elements", loc="left", weight="bold")
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        fig.tight_layout()
        prefix = "historical" if historical else "measured"
        fig.savefig(a.output / f"{prefix}_{n}_{dtype}.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
