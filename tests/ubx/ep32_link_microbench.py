#!/usr/bin/env python3
"""Summarize EP32 link windows from the stage profile emitted by test_combine_l2.

This is intentionally post-processing only.  It does not invent a bandwidth
window from the total kernel duration.  The window starts at the first payload
submission and ends at the last receiver observation.  If a profile contains
explicit FM/Clos/RDMA windows they are used.  Otherwise the byte counters are
reported with their source field so that an experiment cannot silently mix a
kernel interval with a transport interval.
"""

import argparse
import csv
import json
from pathlib import Path


BYTE_FIELDS = (
    "fm_bytes", "clos_bytes", "rdma_bytes", "cross_host_rdma_bytes",
    "same_host_rdma_bytes", "same_host_peer_mte_bytes", "local_mte_bytes",
)
WINDOW_FIELDS = (
    "fm_link_window_us", "clos_link_window_us", "rdma_link_window_us",
    "cross_host_rdma_window_us", "same_host_rdma_window_us",
)


def mean(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def load_stage(path):
    payload = json.loads(path.read_text())
    rows = payload.get("per_rank") or []
    if not rows and payload.get("all_rank_mean"):
        rows = [payload["all_rank_mean"]]
    return payload, rows


def first_value(row, names):
    for name in names:
        value = row.get(name)
        if value is not None:
            return value, name
    return None, None


def summarize(path, payload, rows):
    out = {"file": str(path), "bs": payload.get("bs")}
    for field in BYTE_FIELDS:
        values = [row.get(field) for row in rows]
        value = mean(values)
        if value is not None:
            out[field] = value

    for field in WINDOW_FIELDS:
        value = mean([row.get(field) for row in rows])
        if value is not None:
            out[field] = value

    starts, ends = [], []
    for row in rows:
        start, _ = first_value(row, ("first_payload_submission_us", "first_submit_us"))
        end, _ = first_value(row, ("last_receiver_observation_us", "last_receiver_ready_us"))
        if start is not None:
            starts.append(float(start))
        if end is not None:
            ends.append(float(end))
    if starts and ends:
        out["first_payload_submission_us"] = min(starts)
        out["last_receiver_observation_us"] = max(ends)
        out["link_window_us"] = max(ends) - min(starts)

    out["code_revision"] = payload.get("code_revision")
    out["schema"] = payload.get("layout", {}).get("schema")
    return out


def find_stage_files(inputs):
    files = []
    for item in inputs:
        path = Path(item)
        if path.is_file() and path.name.endswith("-stages.json"):
            files.append(path)
        elif path.is_dir():
            files.extend(path.rglob("bs-*-stages.json"))
    return sorted(set(files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="stage JSON files or result directories")
    parser.add_argument("--output", type=Path, required=True, help="CSV output path")
    parser.add_argument("--markdown", type=Path, help="optional Markdown output path")
    args = parser.parse_args()

    files = find_stage_files(args.inputs)
    if not files:
        raise SystemExit("no bs-*-stages.json found")
    rows = []
    for path in files:
        payload, per_rank = load_stage(path)
        rows.append(summarize(path, payload, per_rank))
    fields = sorted({key for row in rows for key in row})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        display = ["bs", "link_window_us", "first_payload_submission_us",
                   "last_receiver_observation_us", "fm_bytes", "clos_bytes",
                   "cross_host_rdma_bytes", "same_host_rdma_bytes",
                   "same_host_peer_mte_bytes", "code_revision"]
        display = [field for field in display if field in fields]
        lines = ["| " + " | ".join(display) + " |",
                 "|" + "|".join("---:" if field != "code_revision" else "---" for field in display) + "|"]
        for row in rows:
            lines.append("| " + " | ".join("-" if row.get(field) is None else str(row[field])
                                             for field in display) + " |")
        args.markdown.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(rows)} stage summaries to {args.output}")


if __name__ == "__main__":
    main()
