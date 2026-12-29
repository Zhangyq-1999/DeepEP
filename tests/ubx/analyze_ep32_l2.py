"""Aggregate control vs acceptance EP32 L2 diagnostic outputs and apply the gate.

Reads <control-dir>/h4096-e640/bs-*-rank-mean.json and the matching acceptance
directory produced by tests/ubx/test_combine_l2.py and writes l2-gate.json plus
a Markdown table. Each rank-mean.json already carries all 32 ranks' tail means
and per-rank preparation timings gathered to rank 0.
"""

import argparse
import json
from pathlib import Path

GATE_ABS_US = 5.0
GATE_RATIO = 1.20
SMALL_BS = (1, 32)
SMALL_BS_ABS_US = 3.0


def first_row(directory: Path, bs: int):
    matches = sorted(directory.glob(f"**/bs-{bs}-rank-mean.json"))
    if not matches:
        raise FileNotFoundError(f"missing bs-{bs}-rank-mean.json under {directory}")
    return json.loads(matches[0].read_text())


STAGE_RANK_KEYS = (
    "expert_input_first_read_us", "expert_input_last_read_us",
    "member_receive_first_ready_us", "member_receive_last_ready_us",
    "direct_receive_first_ready_us", "direct_receive_last_ready_us",
    "partial_reduction_first_token_us", "partial_reduction_last_token_us",
    "final_reduction_first_token_us", "final_reduction_last_token_us",
    "completion_flag_polling_mean_us", "completion_flag_polling_max_us",
    "final_output_completion_us", "last_finishing_core", "kernel_span_us",
    "expert_read_bytes", "local_mte_bytes", "cross_host_rdma_bytes",
    "same_host_rdma_bytes", "same_host_peer_mte_bytes", "rdma_packets",
    "members_pushed", "direct_rows_sent", "partial_tokens", "final_tokens",
    "member_polls_total", "final_polls_total",
    "first_payload_submission_us", "last_receiver_observation_us", "link_window_us",
)


def load_stage(directory: Path, bs: int):
    matches = sorted(directory.glob(f"**/bs-{bs}-stages.json"))
    if not matches:
        return None
    payload = json.loads(matches[0].read_text())
    per_rank = []
    for item in payload.get("per_rank", []):
        row = {"rank": item.get("rank")}
        for key in STAGE_RANK_KEYS:
            row[key] = item.get(key)
        row["prep_summary"] = item.get("prep_summary")
        row["checks"] = item.get("checks")
        per_rank.append(row)
    return dict(
        file=str(matches[0]),
        code_revision=payload.get("code_revision"),
        schema=payload.get("layout", {}).get("schema"),
        stage_iters=payload.get("stage_iters"),
        all_rank_mean=payload.get("all_rank_mean"),
        spread=payload.get("spread"),
        checks=payload.get("checks"),
        per_rank=per_rank,
        compression_scratch="N/A (public base BF16 kernel has no compression scratch)",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("control", type=Path)
    parser.add_argument("acceptance", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    control_summary = sorted((args.control / "h4096-e640").glob("summary.csv"))
    rows = []
    control_bs = sorted(int(path.name.split("-")[1]) for path in args.control.glob("**/bs-*-rank-mean.json"))
    stage_files = []
    for bs in control_bs:
        control = first_row(args.control, bs)
        accept = first_row(args.acceptance, bs)
        ctrl_means = control["rank_tail_means_us"]
        acc_means = accept["rank_tail_means_us"]
        if len(ctrl_means) != len(acc_means):
            raise ValueError("rank count differs between variants")
        per_rank = []
        crossed = []
        for rank, (c_us, a_us) in enumerate(zip(ctrl_means, acc_means)):
            delta = a_us - c_us
            ratio = a_us / c_us if c_us else float("inf")
            crossed_gate = ((delta > GATE_ABS_US and ratio > GATE_RATIO)
                            or (bs in SMALL_BS and delta > SMALL_BS_ABS_US))
            per_rank.append(dict(rank=rank, control_us=c_us, acceptance_us=a_us,
                                 delta_us=delta, ratio=ratio, crossed=crossed_gate))
            if crossed_gate:
                crossed.append(rank)
        worst = max(per_rank, key=lambda item: item["delta_us"])
        value = dict(
            bs=bs,
            variant_control=control["variant"],
            variant_acceptance=accept["variant"],
            clock_quality_control=control["clock_quality"],
            clock_quality_acceptance=accept["clock_quality"],
            control_mean_us=control["mean_us"],
            acceptance_mean_us=accept["mean_us"],
            control_max_rank_us=max(ctrl_means),
            acceptance_max_rank_us=max(acc_means),
            control_min_rank_us=min(ctrl_means),
            acceptance_min_rank_us=min(acc_means),
            control_spread_us=control["spread_us"],
            acceptance_spread_us=accept["spread_us"],
            delta_mean_us=accept["mean_us"] - control["mean_us"],
            ratio_mean=accept["mean_us"] / control["mean_us"],
            worst_rank=worst["rank"],
            worst_rank_delta_us=worst["delta_us"],
            crossed_ranks=crossed,
            first_crossing_rank=crossed[0] if crossed else None,
            crossed_rank_count=len(crossed),
            gate=bool(crossed),
            control_prep_mean_us={key: control.get(f"{key}_us") for key in
                                  ("flush", "prefetch", "icache", "align", "replay_sync")},
            acceptance_prep_mean_us={key: accept.get(f"{key}_us") for key in
                                     ("flush", "prefetch", "icache", "align", "replay_sync")},
            stage_control=load_stage(args.control, bs),
            stage_acceptance=load_stage(args.acceptance, bs),
            per_rank=per_rank,
        )
        for tag in ("stage_control", "stage_acceptance"):
            if value.get(tag) is not None:
                stage_files.append(value[tag]["file"])
        rows.append(value)

    report = dict(
        gate_rule=dict(abs_us=GATE_ABS_US, ratio=GATE_RATIO, small_bs=list(SMALL_BS),
                       small_bs_abs_us=SMALL_BS_ABS_US),
        summary=rows,
        gate_crossed_bs=[row["bs"] for row in rows if row["gate"]],
        control_dir=str(args.control),
        acceptance_dir=str(args.acceptance),
        control_code_revision=first_row(args.control, control_bs[0]).get("code_revision"),
        acceptance_code_revision=first_row(args.acceptance, control_bs[0]).get("code_revision"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "| BS | control mean (us) | acceptance mean (us) | delta (us) | ratio | control max-rank | acceptance max-rank | "
        "control spread | acceptance spread | first crossing rank | gate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['bs']} | {row['control_mean_us']:.2f} | {row['acceptance_mean_us']:.2f} | "
            f"{row['delta_mean_us']:+.2f} | {row['ratio_mean']:.3f}x | {row['control_max_rank_us']:.2f} | "
            f"{row['acceptance_max_rank_us']:.2f} | {row['control_spread_us']:.2f} | "
            f"{row['acceptance_spread_us']:.2f} | {row['first_crossing_rank']} | "
            f"{'CROSSED' if row['gate'] else 'clear'} |")
    lines += ["", "| BS | flush (us) | prefetch (us) | icache (us) | align (us) |",
              "|---:|---:|---:|---:|---:|"]
    for row in rows:
        prep = row["acceptance_prep_mean_us"]
        def fmt(value):
            return "-" if value is None else f"{value:.2f}"
        lines.append(f"| {row['bs']} | {fmt(prep['flush'])} | {fmt(prep['prefetch'])} | "
                     f"{fmt(prep['icache'])} | {fmt(prep['align'])} |")
    for label, tag in (("control", "stage_control"), ("acceptance", "stage_acceptance")):
        if not any(row.get(tag) for row in rows):
            continue
        lines += ["", f"### {label} stage profile (all-rank mean over ranks, us unless bytes)",
                  "| BS | expert first/last read | member ready first/last | DIRECT ready first/last | "
                  "partial first/last token | final first/last token | flag poll max | output completion | "
                  "link window | last core | local MTE bytes | cross-host RDMA bytes | same-host RDMA bytes |",
                  "|---:|:---:|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            stage = row.get(tag)
            if stage is None:
                lines.append(f"| {row['bs']} | - | - | - | - | - | - | - | - | - | - | - | - |")
                continue
            mean = stage.get("all_rank_mean", {})
            def pair(first, last):
                a, b = mean.get(first), mean.get(last)
                return "-" if a is None or b is None else f"{a:.2f}/{b:.2f}"
            def fmt1(value, digits=2):
                return "-" if value is None else f"{value:.{digits}f}"
            lines.append(
                f"| {row['bs']} | {pair('expert_input_first_read_us', 'expert_input_last_read_us')} | "
                f"{pair('member_receive_first_ready_us', 'member_receive_last_ready_us')} | "
                f"{pair('direct_receive_first_ready_us', 'direct_receive_last_ready_us')} | "
                f"{pair('partial_reduction_first_token_us', 'partial_reduction_last_token_us')} | "
                f"{pair('final_reduction_first_token_us', 'final_reduction_last_token_us')} | "
                f"{fmt1(mean.get('completion_flag_polling_max_us'))} | "
                f"{fmt1(mean.get('final_output_completion_us'))} | "
                f"{fmt1(mean.get('link_window_us'))} | "
                f"{mean.get('last_finishing_core')} | "
                f"{mean.get('local_mte_bytes')} | {mean.get('cross_host_rdma_bytes')} | "
                f"{mean.get('same_host_rdma_bytes')} |")
            checks = stage.get("checks") or {}
            lines.append("")
            lines.append(f"BS {row['bs']} {label} stage checks: {json.dumps(checks)}")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
