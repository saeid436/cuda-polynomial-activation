"""Export aggregate CUDA API statistics without hostnames, paths or raw traces."""
import argparse
import csv
from pathlib import Path
import sqlite3


def summarize(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        count = lambda t: db.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] if t in tables else 0
        summary = {
            "report": path.stem,
            "runtime_rows": count("CUPTI_ACTIVITY_KIND_RUNTIME"),
            "kernel_rows": sum(count(t) for t in (
                "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL")),
            "memcpy_rows": count("CUPTI_ACTIVITY_KIND_MEMCPY"),
            "nvtx_rows": count("NVTX_EVENTS"),
            "launch_calls": 0, "launch_total_us": 0, "launch_mean_us": 0,
        }
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
            n, ns = db.execute("""
                SELECT COUNT(*), COALESCE(SUM(r.end-r.start),0)
                FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId=s.id
                WHERE s.value='cudaLaunchKernel' OR s.value LIKE 'cudaLaunchKernel_v%'
            """).fetchone()
            summary.update(launch_calls=n, launch_total_us=ns/1000,
                           launch_mean_us=ns/1000/n if n else 0)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    rows = [summarize(path) for path in a.inputs]
    with a.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
