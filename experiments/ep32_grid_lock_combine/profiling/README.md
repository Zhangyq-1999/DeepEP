# Compact grid-lock profiling

This directory contains compact profiling extracts for H4096/E640.

- `small/grid-node0.json.gz` covers BS1 and BS32 in balanced and trace workloads.
- `large/grid-node0.json.gz` covers BS512 in balanced and trace workloads.
- Each BS and workload keeps rank00 `rank.json`, `op_statistic.csv`, `operator_details.csv`, `task_time.csv`, and `step_trace_time.csv`.

The `grid-node0.json.gz` files contain the cross-rank summary, including Combine and Dispatch distributions, route counts, version hashes, and validation fields. The CSV files contain the selected rank's operator and task details.

No raw cache dump, profiler database, device binary trace, or multi-gigabyte temporary directory is included.
