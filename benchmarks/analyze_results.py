"""Validate frozen benchmark data, summarize repeat variability, and plot results.

No GPU or PyTorch required. Run from the repository root.
"""
from pathlib import Path
import csv
import json
import math
import statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results/measured")
OUT = Path("figures")
GROUPS = ("01_block_size", "02_grid_cap", "03_framework_comparison")
PALETTE = {"eager": "#64748b", "baseline": "#6481ac", "scalar": "#007f79",
           "vector4": "#2369ad", "compiled": "#a16a43", "triton": "#8065ab"}


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def values(samples, name, metric="event_us"):
    return [float(r[metric]) for r in samples if r["name"] == name]


def setup():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.dpi": 150,
                         "savefig.facecolor": "white"})
    OUT.mkdir(exist_ok=True)


def main():
    setup()
    data, stats = {}, []
    for group in GROUPS:
        root = ROOT / group
        meta = json.loads((root / "metadata.json").read_text())
        samples, summary = read(root / "samples.csv"), read(root / "summary.csv")
        data[group] = samples, summary
        assert len(samples) == len(summary) * meta["config"]["repeats"]
        for r in summary:
            vs = values(samples, r["name"])
            wall = values(samples, r["name"], "wall_us")
            median = st.median(vs)
            assert math.isclose(median, float(r["event_us"]), rel_tol=1e-10)
            assert math.isclose(st.median(wall), float(r["wall_us"]), rel_tol=1e-10)
            assert math.isclose(min(vs), float(r["min_event_us"]), rel_tol=1e-10)
            assert math.isclose(max(vs), float(r["max_event_us"]), rel_tol=1e-10)
            q1, _, q3 = st.quantiles(vs, n=4, method="inclusive")
            stats.append({"run": group, "name": r["name"],
                          "variant": r["variant"], "threads": r["threads"],
                          "blocks_per_sm": r["blocks_per_sm"], "repeats": len(vs),
                          "median_event_us": median, "min_event_us": min(vs),
                          "max_event_us": max(vs), "q1_event_us": q1,
                          "q3_event_us": q3, "stdev_event_us": st.stdev(vs),
                          "max_abs_error": r["max_abs_error"]})
    write(ROOT / "repeat_statistics.csv", stats)

    # Framework comparison: each point is one batch of 1,000 invocations.
    samples, summary = data["03_framework_comparison"]
    variants = ["eager", "compiled", "triton", "scalar", "vector4"]
    best = [min((r for r in summary if r["variant"] == v),
                key=lambda r: float(r["event_us"])) for v in variants]
    labels = ["PyTorch eager", "torch.compile", "Triton (block 256)",
              "CUDA scalar (64 threads)", "CUDA float4 (64 threads)"]
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    for i, (r, label) in enumerate(zip(best, labels)):
        v = values(samples, r["name"]); med = st.median(v); color = PALETTE[r["variant"]]
        ax.barh(i, med, color=color, alpha=.78, height=.55)
        ax.scatter(v, np.full(len(v), i), s=18, marker="o", fc="white", ec="#24364a",
                   linewidth=.75, zorder=3)
        ax.text(med + 1, i-.26, f"{med:.2f} µs", fontsize=9, va="bottom")
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 76)
    ax.set_xlabel("CUDA-event time / invocation (µs) • median + seven batch observations")
    ax.set_title("Framework comparison | 1M FP32 elements", loc="left", pad=12)
    ax.grid(axis="x", alpha=.15); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "framework_comparison.png", dpi=180); plt.close(fig)

    # Block-size sweep: medians with full observed range.
    samples, summary = data["01_block_size"]
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    for variant in ("baseline", "scalar", "vector4"):
        rr = sorted((r for r in summary if r["variant"] == variant), key=lambda r: int(r["threads"]))
        x = np.arange(len(rr)); m = np.array([float(r["event_us"]) for r in rr])
        pmin = np.array([float(r["min_event_us"]) for r in rr]); pmax = np.array([float(r["max_event_us"]) for r in rr])
        ax.errorbar(x, m, yerr=[m-pmin, pmax-m], marker="o", capsize=3,
                    label=variant, color=PALETTE[variant], linewidth=1.8)
    eager = next(float(r["event_us"]) for r in summary if r["variant"] == "eager")
    ax.axhline(eager, color=PALETTE["eager"], linestyle="--", label="eager median")
    ax.set_xticks(range(5), [64,128,256,512,1024])
    ax.set_ylabel("Event time / invocation (µs)"); ax.set_xlabel("Threads per block")
    ax.set_title("Block-size sweep | cap 32 for grid-stride variants", loc="left")
    ax.legend(ncols=2, frameon=False); ax.grid(axis="y", alpha=.18)
    fig.tight_layout(); fig.savefig(OUT / "block_size_sweep.png", dpi=180); plt.close(fig)

    # Same scale across the two heatmaps; darker is faster.
    _, summary = data["02_grid_cap"]; threads = [64,128,256,512]; caps = [0,6,12,24,32,48]
    fig, axes = plt.subplots(1,2,figsize=(10,3.9),layout="constrained",sharey=True)
    for ax, variant in zip(axes, ["scalar","vector4"]):
        m = np.array([[next(float(r["event_us"]) for r in summary
                            if r["variant"]==variant and int(r["threads"])==t
                            and int(r["blocks_per_sm"])==b) for b in caps] for t in threads])
        im = ax.imshow(m, cmap="YlGnBu_r", vmin=10,vmax=25,aspect="auto")
        for i in range(len(threads)):
            for j in range(len(caps)):
                ax.text(j,i,f"{m[i,j]:.2f}",ha="center",va="center",
                        color="white" if m[i,j]<16 else "#10243b",fontsize=9)
        ax.set_xticks(range(len(caps)),["None",6,12,24,32,48])
        ax.set_yticks(range(len(threads)),threads)
        ax.set_title("Scalar" if variant=="scalar" else "Vectorized float4")
        ax.set_xlabel("Grid cap (blocks per SM)")
    axes[0].set_ylabel("Threads per block")
    fig.colorbar(im, ax=axes, shrink=.8, label="Median event time (µs)")
    fig.savefig(OUT / "grid_cap_sweep.png",dpi=180); plt.close(fig)

    # Matched profiler comparisons. Replay timings separate from event timing.
    profiles = {r["report"]:r for r in read(ROOT/"profiles/metrics.csv")}
    pairs = [("scalar_t64_b0_n1000000","scalar_t64_b32_n1000000"),
             ("scalar_t128_b32_n1000000","vector4_t128_b32_n1000000"),
             ("scalar_t1024_b32_n1000000","vector4_t1024_b32_n1000000")]
    lab = ["64 threads\nuncapped / capped", "128 threads\nscalar / vector4",
           "1024 threads\nscalar / vector4"]
    fig, axes = plt.subplots(1,2,figsize=(9.6,4.1),layout="constrained")
    for ax,mult,key,ylabel in [(axes[0],1,"duration_us","Profiled kernel duration (µs)"),
                               (axes[1],1e-6,"warp_instructions","Executed warp instructions (millions)")]:
        x=np.arange(3); width=.36
        for i,col,legend in [(0,"#64748b","Before / scalar"),(1,"#007f79","After / vector4")]:
            vals=[float(profiles[p[i]][key])*mult for p in pairs]
            bars=ax.bar(x+(i-.5)*width,vals,width,color=col,label=legend)
            ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=8)
        ax.set_xticks(x,lab); ax.set_ylabel(ylabel); ax.set_ylim(0,ax.get_ylim()[1]*1.15)
        ax.grid(axis="y",alpha=.15); ax.set_axisbelow(True)
    axes[0].legend(frameon=False,fontsize=8,loc="upper left")
    fig.suptitle("Nsight Compute | one selected kernel launch per configuration",fontweight="bold")
    fig.savefig(OUT/"ncu_comparison.png",dpi=180); plt.close(fig)
    print(f"Validated {len(stats)} configurations and {sum(r['repeats'] for r in stats)} repeat batches")


if __name__ == "__main__":
    main()
