"""Extract selected, non-identifying counters from raw Nsight Compute CSVs.

Usage: python profiling/export_ncu_metrics.py profiling/output/*.csv \
    --output results/measured/profiles/metrics.csv
"""
import argparse
import csv
from pathlib import Path

# Units are preserved in counters.csv; metrics.csv normalizes only named bytes.
METRICS = {
    "duration_us": "gpu__time_duration.sum",
    "grid_blocks": "launch__grid_size",
    "block_threads": "launch__block_size",
    "registers_per_thread": "launch__registers_per_thread",
    "waves_per_sm": "launch__waves_per_multiprocessor",
    "occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "dram_throughput_pct": "dram__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "dram_read_gbps": "dram__bytes_op_read.sum.per_second",
    "dram_read_bytes": "dram__bytes_op_read.sum",
    "dram_write_bytes": "dram__bytes_op_write.sum",
    "sm_throughput_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "eligible_warps": "smsp__warps_eligible.avg.per_cycle_active",
    "active_warps": "smsp__warps_active.avg.per_cycle_active",
    "issued_warps": "smsp__issue_active.avg.per_cycle_active",
    "issue_latency_cycles": "smsp__average_warp_latency_per_inst_issued.ratio",
    "long_scoreboard_cycles": "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "warp_instructions": "smsp__inst_executed.sum",
    "global_load_instructions": "smsp__sass_inst_executed_op_global_ld.sum",
    "global_store_instructions": "smsp__sass_inst_executed_op_global_st.sum",
    "load_requests": "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "store_requests": "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
    "load_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "store_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "load_bytes_per_sector": "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio",
    "store_bytes_per_sector": "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "l2_capacity_bytes": "device__attribute_l2_cache_size",
    "spill_requests": "derived__local_spilling_requests",
}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    summary, counters = [], []
    for file in sorted(a.files):
        with file.open(newline="") as f:
            rows = list(csv.reader(f))
        if len(rows) != 3:
            raise ValueError(f"{file.name}: expected header, units, one launch")
        header, units, values = rows
        lookup = dict(zip(header, zip(units, values)))
        report = file.stem
        row = {"report": report}
        for label, metric in METRICS.items():
            unit, original = lookup[metric]
            number = float(original.replace(",", ""))
            if label in ("dram_read_bytes", "dram_write_bytes"):
                number *= {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6,
                           "Gbyte": 1e9}[unit]
            elif label == "dram_read_gbps":
                number *= {"byte/s": 1e-9, "Kbyte/s": 1e-6,
                           "Mbyte/s": 1e-3, "Gbyte/s": 1}[unit]
            counters.append({"report": report, "metric": metric,
                             "value": original, "unit": unit})
            row[label] = number
        row["long_scoreboard_pct"] = (100 * row["long_scoreboard_cycles"]
                                      / row["issue_latency_cycles"])
        # Device supports 48 resident warps / SM in the recorded environment.
        # Read occupancy calculation constraints rather than assume a device.
        warp_limit = float(lookup["device__attribute_max_warps_per_multiprocessor"][1])
        max_blocks = min(float(lookup["launch__occupancy_limit_" + suffix][1])
                         for suffix in ("barriers", "blocks", "registers",
                                        "shared_mem", "warps"))
        row["theoretical_occupancy_pct"] = (
            100 * max_blocks * row["block_threads"] / 32 / warp_limit)
        summary.append(row)
    write_csv(a.output, summary)
    write_csv(a.output.with_name("counters.csv"), counters)


if __name__ == "__main__":
    main()
