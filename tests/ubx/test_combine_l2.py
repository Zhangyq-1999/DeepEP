"""EP32 L2 diagnostic external runner for tests/ubx/test_combine.py.

Uses the round1 legacy per-iteration ClockSync re-arm gate (synchronize +
all-rank barrier, rank0 probes a fresh clock, broadcasts a common target
lead_us ahead, each rank sleeps on its stream to the converted local deadline)
instead of an in-graph per-core clock_wait_table. The acceptance cache step is
also the round1 strategy: 8 GB reusable device buffer zero-fill followed by a
live expert.sum() prefetch on the comm stream; it does not run the 64 KiB
ICache NOP kernel. The unflushed diagnostic control omits both steps.
Cache preparation and rank synchronization durations are logged separately and
never enter the combine_put_jit kernel timing window.
"""

import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import sys
import time
from datetime import timedelta

HERE = Path(__file__).resolve().parent
__test__ = False


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load_module("ubx_test_combine_base", HERE / "test_combine.py")
cache_lib = _load_module("ubx_ep32_l2_cache", HERE / "ep32_l2_cache.py")

CACHE_VARIANTS = ("control", "acceptance")


class LegacyL2Flush:
    """Round1 cache preparation: zero-fill an 8 GB buffer, then prefetch expert."""

    def __init__(self, torch, stream, size_bytes):
        if size_bytes <= 0 or size_bytes % 4:
            raise ValueError("Legacy flush size must be a positive multiple of 4")
        self.torch, self.stream, self.size = torch, stream, size_bytes
        self.buffer = None
        self.prefetch_fn = None

    def flush(self):
        with self.torch.npu.stream(self.stream):
            if self.buffer is None:
                self.buffer = self.torch.empty(self.size // 4, dtype=self.torch.int32, device="npu")
            self.buffer.zero_()
        self.stream.synchronize()

    def load(self):
        if self.prefetch_fn is None:
            raise RuntimeError("Legacy cache prefetch target is not set")
        with self.torch.npu.stream(self.stream):
            self.prefetch_fn()
        self.stream.synchronize()


def parser():
    result = base.parser()
    result.add_argument("--cache-variant", choices=CACHE_VARIANTS, default="acceptance",
                        help="control: unflushed normal cache; acceptance: fixed L2/ICache sequence")
    result.add_argument("--cache-lib", default="/data00/zyq/ep32-l2-libs/libspot_cache_flush.so")
    result.add_argument("--legacy-flush-bytes", type=int, default=8_000_000_000,
                        help="Legacy round1 reusable buffer zero-fill size")
    result.add_argument("--stage-profile", action="store_true",
                        help="also capture observational per-core stage profile from combine_put_jit")
    result.add_argument("--stage-iters", type=int, default=3,
                        help="instrumented stage-profile iterations after the clean measured loop")
    result.add_argument("--legacy-acl-timer", action="store_true",
                        help="diagnostic: use ACL events around replay instead of torch_npu.profiler")
    result.add_argument("--legacy-random-route", action="store_true",
                        help="diagnostic: old round1 uniform rng.sample(range(E), K) routes")
    result.add_argument("--legacy-eager", action="store_true",
                        help="diagnostic: eager invoke replay like round1 instead of captured graph")
    result.set_defaults(clock_lead_us=200000, clock_interval_us=50000, warmup=5, iters=10, perf_tail=5,
                        route="normal")
    return result


def _mean(values):
    return statistics.mean(values) if values else None


def _minopt(values):
    values = [value for value in values if value is not None]
    return min(values) if values else None


def _maxopt(values):
    values = [value for value in values if value is not None]
    return max(values) if values else None


def _meanopt(values):
    values = [value for value in values if value is not None]
    return round(statistics.mean(values), 3) if values else None


def _sumopt(values):
    values = [value for value in values if value is not None]
    return sum(values) if values else None


def _decode_stage_sample(core_rows, layout, rank, bs, cores, world):
    words = layout["fields"]
    index = {name: i for i, name in enumerate(words)}
    if len(core_rows) != cores:
        raise RuntimeError(f"Stage profile expected {cores} core records, got {len(core_rows)}")
    entries = []
    for core, row in enumerate(core_rows):
        if len(row) != layout["words"]:
            raise RuntimeError("Stage profile word count mismatch")
        if row[index["magic"]] != layout["magic"] or row[index["schema"]] != layout["schema"]:
            raise RuntimeError(f"Stage profile metadata mismatch on rank {rank} core {core}")
        if row[index["rank"]] != rank or row[index["bs"]] != bs or row[index["world"]] != world:
            raise RuntimeError(f"Stage profile identity mismatch on rank {rank} core {core}: "
                               f"rank={row[index['rank']]} bs={row[index['bs']]} world={row[index['world']]}")
        if row[index["clock_hz"]] != layout["clock_hz"]:
            raise RuntimeError("Stage profile clock rate mismatch")
        entries.append(row)
    origin = min(row[index["entry"]] for row in entries)
    if origin <= 0:
        raise RuntimeError("Stage profile missing kernel entry timestamp")

    def us(value):
        return None if not value else round((value - origin) / 1000.0, 3)

    def tick_us(value):
        return round(value / 1000.0, 3)

    per_core = []
    for core, row in enumerate(entries):
        member_poll = tick_us(row[index["member_poll_ticks"]])
        final_poll = tick_us(row[index["final_poll_ticks"]])
        per_core.append(dict(
            core=core, role="sender" if row[index["role"]] == 0 else "receiver",
            entry_us=us(row[index["entry"]]), init_done_us=us(row[index["init_done"]]),
            push_begin_us=us(row[index["push_begin"]]), push_end_us=us(row[index["push_end"]]),
            direct_begin_us=us(row[index["direct_begin"]]), direct_end_us=us(row[index["direct_end"]]),
            partial_begin_us=us(row[index["partial_begin"]]),
            partial_plan_done_us=us(row[index["partial_plan_done"]]),
            partial_end_us=us(row[index["partial_end"]]),
            source_begin_us=us(row[index["source_begin"]]), source_end_us=us(row[index["source_end"]]),
            drain_end_us=us(row[index["drain_end"]]), output_done_us=us(row[index["output_done"]]),
            end_us=us(row[index["end"]]),
            expert_first_read_us=us(row[index["expert_first_read"]]),
            expert_last_read_us=us(row[index["expert_last_read"]]),
            member_ready_first_us=us(row[index["member_ready_first"]]),
            member_ready_last_us=us(row[index["member_ready_last"]]),
            direct_ready_first_us=us(row[index["direct_ready_first"]]),
            direct_ready_last_us=us(row[index["direct_ready_last"]]),
            partial_first_token_us=us(row[index["partial_first_token"]]),
            partial_last_token_us=us(row[index["partial_last_token"]]),
            final_first_token_us=us(row[index["final_first_token"]]),
            final_last_token_us=us(row[index["final_last_token"]]),
            partial_send_first_us=us(row[index["partial_send_first"]]),
            partial_send_last_us=us(row[index["partial_send_last"]]),
            member_flag_polling_us=member_poll, final_flag_polling_us=final_poll,
            completion_flag_polling_us=round(member_poll + final_poll, 3),
            member_clear_us=tick_us(row[index["member_clear_ticks"]]),
            final_clear_us=tick_us(row[index["final_clear_ticks"]]),
            member_polls=row[index["member_polls"]], final_polls=row[index["final_polls"]],
            expert_read_bytes=row[index["expert_read_bytes"]],
            local_mte_bytes=row[index["local_mte_bytes"]],
            cross_host_rdma_bytes=row[index["cross_host_rdma_bytes"]],
            same_host_rdma_bytes=row[index["same_host_rdma_bytes"]],
            same_host_peer_mte_bytes=row[index["same_host_peer_mte_bytes"]],
            rdma_packets=row[index["rdma_packets"]],
            members_pushed=row[index["members_pushed"]],
            direct_rows_sent=row[index["direct_rows_sent"]],
            partial_tokens=row[index["partial_tokens"]],
            final_tokens=row[index["final_tokens"]],
        ))

    last_core = max(per_core, key=lambda item: item["end_us"] if item["end_us"] is not None else -1.0)
    first_submit = _minopt([c["push_begin_us"] for c in per_core] +
                           [c["partial_send_first_us"] for c in per_core] +
                           [c["direct_begin_us"] for c in per_core])
    last_receiver = _maxopt([c["member_ready_last_us"] for c in per_core] +
                            [c["direct_ready_last_us"] for c in per_core])
    link_window = (round(last_receiver - first_submit, 3)
                   if first_submit is not None and last_receiver is not None else None)
    summary = dict(
        rank=rank, bs=bs, role_counts=dict(
            senders=sum(1 for item in per_core if item["role"] == "sender"),
            receivers=sum(1 for item in per_core if item["role"] == "receiver")),
        expert_input_first_read_us=_minopt([c["expert_first_read_us"] for c in per_core]),
        expert_input_last_read_us=_maxopt([c["expert_last_read_us"] for c in per_core]),
        compression_scratch_first_access_us=None,
        compression_scratch_last_access_us=None,
        compression_scratch="N/A (public base BF16 kernel has no compression scratch)",
        member_receive_first_ready_us=_minopt([c["member_ready_first_us"] for c in per_core]),
        member_receive_last_ready_us=_maxopt([c["member_ready_last_us"] for c in per_core]),
        direct_receive_first_ready_us=_minopt([c["direct_ready_first_us"] for c in per_core]),
        direct_receive_last_ready_us=_maxopt([c["direct_ready_last_us"] for c in per_core]),
        partial_reduction_first_token_us=_minopt([c["partial_first_token_us"] for c in per_core]),
        partial_reduction_last_token_us=_maxopt([c["partial_last_token_us"] for c in per_core]),
        final_reduction_first_token_us=_minopt([c["final_first_token_us"] for c in per_core]),
        final_reduction_last_token_us=_maxopt([c["final_last_token_us"] for c in per_core]),
        completion_flag_polling_mean_us=_meanopt([c["completion_flag_polling_us"] for c in per_core]),
        completion_flag_polling_max_us=_maxopt([c["completion_flag_polling_us"] for c in per_core]),
        member_flag_polling_mean_us=_meanopt([c["member_flag_polling_us"] for c in per_core]),
        member_flag_polling_max_us=_maxopt([c["member_flag_polling_us"] for c in per_core]),
        final_flag_polling_mean_us=_meanopt([c["final_flag_polling_us"] for c in per_core]),
        final_flag_polling_max_us=_maxopt([c["final_flag_polling_us"] for c in per_core]),
        member_clear_mean_us=_meanopt([c["member_clear_us"] for c in per_core]),
        final_clear_mean_us=_meanopt([c["final_clear_us"] for c in per_core]),
        member_polls_total=sum(c["member_polls"] for c in per_core),
        final_polls_total=sum(c["final_polls"] for c in per_core),
        final_output_completion_us=_maxopt([c["output_done_us"] for c in per_core]),
        last_finishing_core=last_core["core"],
        last_finishing_core_end_us=last_core["end_us"],
        kernel_span_us=_maxopt([c["end_us"] for c in per_core]),
        expert_read_bytes=sum(c["expert_read_bytes"] for c in per_core),
        local_mte_bytes=sum(c["local_mte_bytes"] for c in per_core),
        cross_host_rdma_bytes=sum(c["cross_host_rdma_bytes"] for c in per_core),
        same_host_rdma_bytes=sum(c["same_host_rdma_bytes"] for c in per_core),
        same_host_peer_mte_bytes=sum(c["same_host_peer_mte_bytes"] for c in per_core),
        rdma_packets=sum(c["rdma_packets"] for c in per_core),
        members_pushed=sum(c["members_pushed"] for c in per_core),
        direct_rows_sent=sum(c["direct_rows_sent"] for c in per_core),
        partial_tokens=sum(c["partial_tokens"] for c in per_core),
        final_tokens=sum(c["final_tokens"] for c in per_core),
        first_payload_submission_us=first_submit,
        last_receiver_observation_us=last_receiver,
        link_window_us=link_window,
        cores=per_core,
    )
    return summary


def benchmark_l2(buffer, expert, handle, expected, args, reference, rank, directory, legacy_cache):
    import torch
    import torch.distributed as dist
    import torch_npu

    stream = buffer.get_comm_stream()

    def boundary():
        torch.npu.synchronize()
        dist.barrier()

    tolerance = dict(rtol=0, atol=0) if handle.world_size == 16 else dict(rtol=0.01, atol=0.03125)

    def invoke():
        return buffer.combine(expert, handle, allocate_on_comm_stream=True, async_with_compute_stream=True)

    # Compile before capture. Keep the completion events and borrowed output alive.
    boundary()
    with torch.npu.stream(stream):
        eager, _, done = invoke()
        done.current_stream_wait(release_handle=True)
    boundary()
    plain_graph = torch.npu.NPUGraph()
    with torch.npu.graph(plain_graph, stream=stream):
        output, _, captured_event = invoke()
    reference.agree_check(lambda: torch.testing.assert_close(eager.cpu(), expected, **tolerance), args, rank)
    # Change actual expert values across both inbox banks. Every rank finishes
    # the preceding replay before any rank reuses its symmetric workspace.
    for sign in (-1, 1, -1, 1):
        boundary()
        with torch.npu.stream(stream):
            expert.neg_()
            plain_graph.replay()
        stream.synchronize()
        reference.agree_check(lambda: torch.testing.assert_close(output.cpu(), expected * sign,
                              **tolerance), args, rank)
    if args.check_only:
        return None, None, None

    state = reference.clock_alignment_state(buffer)
    native, session = state["native"], state["runtime"].native
    model, _, _ = reference.calibrate_clock_model(state, args, "combine")
    ll_clock = reference.ll_clock_model
    record = torch.empty(1, dtype=torch.int64, device=expert.device)

    def probe_cycle():
        with torch.npu.stream(stream):
            native.low_latency_clock_sleep_at(session, 0, record, stream.npu_stream)
        stream.synchronize()
        return int(record.item())

    def arm():
        # Round1 ClockSync.arm(): join completion before picking a fresh deadline.
        torch.npu.synchronize()
        dist.barrier()
        local = probe_cycle()
        payload = [local + args.clock_lead_us * 1000 if rank == 0 else None]
        dist.broadcast_object_list(payload, src=0)
        target = payload[0]
        return target, ll_clock.local_deadline(model, target)

    def empty_prep():
        return {"flush_us": [], "prefetch_us": [], "icache_us": [], "align_us": [],
                "replay_sync_us": [], "release_rel_us": []}

    def prepare_cache(prep, timed):
        if legacy_cache is None:
            return
        if not timed:
            legacy_cache.flush()
            legacy_cache.load()
            return
        start = time.perf_counter()
        legacy_cache.flush()
        prep["flush_us"].append((time.perf_counter() - start) * 1e6)
        start = time.perf_counter()
        legacy_cache.load()
        prep["prefetch_us"].append((time.perf_counter() - start) * 1e6)

    def gated_replay(graph, prep, acl_timer=False, eager=False, eager_slot=None):
        start = time.perf_counter()
        target, deadline = arm()
        prep["align_us"].append((time.perf_counter() - start) * 1e6)
        start = time.perf_counter()
        elapsed_us = None
        if acl_timer:
            start_event = torch.npu.Event(enable_timing=True)
            end_event = torch.npu.Event(enable_timing=True)
            with torch.npu.stream(stream):
                native.low_latency_clock_sleep_at(session, deadline, record, stream.npu_stream)
                start_event.record(stream)
                if eager:
                    out = invoke()
                    if eager_slot is not None:
                        eager_slot.append(out)
                else:
                    graph.replay()
                end_event.record(stream)
            stream.synchronize()
            if eager and eager_slot is None:
                del out
            elapsed_us = start_event.elapsed_time(end_event) * 1000.0
        else:
            with torch.npu.stream(stream):
                native.low_latency_clock_sleep_at(session, deadline, record, stream.npu_stream)
                if eager:
                    out = invoke()
                    if eager_slot is not None:
                        eager_slot.append(out)
                else:
                    graph.replay()
            stream.synchronize()
            if eager and eager_slot is None:
                del out
        prep["replay_sync_us"].append((time.perf_counter() - start) * 1e6)
        release = int(record.item())
        prep["release_rel_us"].append((ll_clock.forward_reference(model, release) - target) / 1000.0)
        return elapsed_us

    # Warmup uses the same legacy cache + legacy per-iteration gate sequence.
    for _ in range(args.warmup):
        prepare_cache(None, timed=False)
        gated_replay(plain_graph, empty_prep(), eager=args.legacy_eager)

    # Capture one plain Combine graph per measured iteration; the legacy gate is
    # a separate sleep_at kernel immediately before each replay on the same stream.
    boundary()
    measured = []
    captured = []
    if args.legacy_eager:
        measured = [None] * args.iters
        captured = [None] * args.iters
    else:
        for index in range(args.iters):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                captured.append(invoke())
            measured.append(graph)
            stream.synchronize()
    boundary()

    prep = empty_prep()
    if args.legacy_acl_timer:
        args.timer = "acl-event"
        args.clock_quality = "legacy-rearm-sleep-at-acl-event"
        samples = []
        for index in range(args.iters):
            prepare_cache(prep, timed=True)
            slot = []
            samples.append(gated_replay(measured[index], prep, acl_timer=True,
                                        eager=args.legacy_eager, eager_slot=slot if args.legacy_eager else None))
            if args.legacy_eager:
                captured[index] = slot[-1]
    else:
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(directory)),
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                export_type=torch_npu.profiler.ExportType.Text, data_simplification=False),
        ):
            for index in range(args.iters):
                prepare_cache(prep, timed=True)
                slot = []
                gated_replay(measured[index], prep, eager=args.legacy_eager,
                             eager_slot=slot if args.legacy_eager else None)
                if args.legacy_eager:
                    captured[index] = slot[-1]
        stream.synchronize()

        rows = reference.profiler_kernel_records(directory, ("combine_put_jit",))
        if len(rows) != args.iters:
            raise ValueError(f"Expected {args.iters} combine_put_jit records, got {len(rows)}")
        samples = [row["duration"] for row in rows]
        args.clock_quality = "legacy-rearm-sleep-at"
    for index in range(args.iters):
        reference.agree_check(
            lambda out=captured[index]: torch.testing.assert_close(out[0].cpu(), expected, **tolerance),
            args, rank)

    stage = None
    if args.stage_profile:
        layout = native.ubx_combine_profile_layout()
        words, field_names = layout["words"], layout["fields"]
        cores = native.low_latency_core_config()["active_aiv"]
        if args.stage_iters < 1 or args.stage_iters > args.iters:
            raise ValueError("--stage-iters must be in [1, --iters]")
        flat_buf = torch.zeros(args.stage_iters * cores * words + 64, dtype=torch.int64, device=expert.device)
        align_offset = (-flat_buf.data_ptr()) % 512 // 8
        stage_buf = flat_buf[align_offset: align_offset + args.stage_iters * cores * words].view(
            args.stage_iters, cores, words)
        if stage_buf.data_ptr() % 512 != 0:
            raise RuntimeError("Stage profile buffer is not 512-byte aligned")
        original_launch = native.combine_low_latency
        capture_state = {"target": None, "captures": 0}

        def wrapped_launch(session_arg, tensors, *rest):
            if rest and rest[-1] == stream.npu_stream:
                injected = dict(tensors)
                injected["ubx_profile"] = capture_state["target"]
                capture_state["captures"] += 1
                return original_launch(session_arg, injected, *rest)
            return original_launch(session_arg, tensors, *rest)

        native.combine_low_latency = wrapped_launch
        stage_graphs, stage_outputs = [], []
        try:
            boundary()
            for index in range(args.stage_iters):
                capture_state["target"] = stage_buf[index]
                before = capture_state["captures"]
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    stage_outputs.append(invoke())
                if capture_state["captures"] != before + 1:
                    raise RuntimeError("Stage profile launch was not injected")
                stage_graphs.append(graph)
                stream.synchronize()
        finally:
            native.combine_low_latency = original_launch

        boundary()
        stage_prep = empty_prep()
        for index, graph in enumerate(stage_graphs):
            prepare_cache(stage_prep, timed=True)
            gated_replay(graph, stage_prep)
            reference.agree_check(
                lambda out=stage_outputs[index]: torch.testing.assert_close(out[0].cpu(), expected, **tolerance),
                args, rank)

        rows = stage_buf.cpu().tolist()
        decoded = [_decode_stage_sample(sample, layout, rank, args.num_tokens, cores, handle.world_size)
                   for sample in rows]

        def aggregate(iterations):
            merged = {}
            keys = [key for key in iterations[0]
                    if key not in ("cores", "compression_scratch", "role_counts", "last_finishing_core")]
            for key in keys:
                merged[key] = _meanopt([item[key] for item in iterations])
            merged["last_finishing_core"] = iterations[-1]["last_finishing_core"]
            merged["role_counts"] = iterations[-1]["role_counts"]
            merged["compression_scratch"] = iterations[0]["compression_scratch"]
            merged["same_host_rdma_bytes"] = sum(item["same_host_rdma_bytes"] for item in iterations)
            return merged

        stage = {
            "layout": {key: layout[key] for key in ("schema", "magic", "words", "clock_hz", "fields")},
            "stage_iters": args.stage_iters,
            "iterations": [{key: value for key, value in item.items() if key != "cores"}
                           for item in decoded],
            "mean": aggregate(decoded),
            "cores": decoded[-1]["cores"],
            "core_detail_iteration": args.stage_iters - 1,
            "prep": stage_prep,
            "prep_summary": {key: _mean(values) for key, values in stage_prep.items()},
            "checks": {
                "same_host_rdma_bytes_zero": all(item["same_host_rdma_bytes"] == 0 for item in decoded),
                "all_cores_records_valid": True,
                "output_matches_expected": True,
            },
        }
    return samples, prep, stage


def write_case_l2(args, reference, rank, world, bs, rows, storage_rows, route_hash, samples, prep, sizes=None,
                  stage=None):
    rank_dir = args.output / f"rank-{rank}"
    capacity = args.capacity if args.capacity is not None else max(256, bs)
    correctness = dict(
        correctness="PASS", rank=rank, world=world, bs=bs, route=args.route, route_sha256=route_hash,
        handle_format=args.handle_format, capacity=capacity,
        received_rows=rows, expert_storage_rows=storage_rows, dtype=args.dtype, exact_rows=args.exact_rows,
    )
    if sizes is not None:
        correctness.update(rank_lengths=sizes, local_output_rows=sizes[rank])
    (rank_dir / f"bs-{bs}-correctness.json").write_text(json.dumps(correctness) + "\n")
    if args.check_only:
        return
    tail = samples[-args.perf_tail:]
    per_rank = dict(
        rank=rank, world=world, bs=bs, variant=args.cache_variant, capacity=capacity,
        route=args.route, route_sha256=route_hash, handle_format=args.handle_format, dtype=args.dtype,
        clock_quality=args.clock_quality, timer=args.timer, iterations_us=samples,
        clock_sync="legacy-per-iteration-rearm-sleep-at",
        gate_release_relative_us=prep.get("release_rel_us"),
        mean_us=statistics.mean(tail), p50_us=statistics.median(tail),
        min_us=min(tail), max_us=max(tail), perf_tail=args.perf_tail,
        prep=prep,
        prep_summary={key: _mean(values) for key, values in prep.items()},
        cache=args.cache_metadata,
        code_revision=os.environ.get("DEEPEP_L2_CODE_REVISION", "unknown"),
        clock_lead_us=args.clock_lead_us, clock_interval_us=args.clock_interval_us,
    )
    (rank_dir / f"bs-{bs}-l2.json").write_text(json.dumps(per_rank, indent=2) + "\n")
    if stage is not None:
        (rank_dir / f"bs-{bs}-stages-rank.json").write_text(json.dumps(stage, indent=2) + "\n")
        rank_stage = dict(stage["mean"], prep_summary=stage["prep_summary"], checks=stage["checks"])
        gathered_stage = reference.host_gather(args, rank_stage, f"combine.bs{bs}.stages")
        if rank == 0:
            keys = [key for key in gathered_stage[0]
                    if key not in ("rank", "bs", "role_counts", "compression_scratch", "prep_summary", "checks",
                                   "last_finishing_core")]
            all_rank_mean, spread = {}, {}
            for key in keys:
                values = [item[key] for item in gathered_stage if item.get(key) is not None]
                if values:
                    all_rank_mean[key] = round(statistics.mean(values), 3)
                    spread[key] = round(max(values) - min(values), 3)
            world_stage = dict(
                bs=bs, variant=args.cache_variant, world=world, route=args.route, route_sha256=route_hash,
                handle_format=args.handle_format, code_revision=os.environ.get("DEEPEP_L2_CODE_REVISION", "unknown"),
                layout=stage["layout"], stage_iters=args.stage_iters, per_rank=gathered_stage,
                all_rank_mean=all_rank_mean, spread=spread,
                checks=dict(
                    same_host_rdma_bytes_zero_for_all_ranks=all(
                        item["checks"]["same_host_rdma_bytes_zero"] for item in gathered_stage),
                    all_cores_records_valid_for_all_ranks=all(
                        item["checks"]["all_cores_records_valid"] for item in gathered_stage),
                    output_matches_expected_for_all_ranks=all(
                        item["checks"]["output_matches_expected"] for item in gathered_stage),
                ),
            )
            (args.output / f"bs-{bs}-stages.json").write_text(json.dumps(world_stage, indent=2) + "\n")
            print(f"STAGES BS={bs} variant={args.cache_variant} "
                  f"expert={all_rank_mean.get('expert_input_first_read_us')}.."
                  f"{all_rank_mean.get('expert_input_last_read_us')}us "
                  f"member_ready={all_rank_mean.get('member_receive_first_ready_us')}.."
                  f"{all_rank_mean.get('member_receive_last_ready_us')}us "
                  f"direct_ready={all_rank_mean.get('direct_receive_first_ready_us')}.."
                  f"{all_rank_mean.get('direct_receive_last_ready_us')}us "
                  f"partial={all_rank_mean.get('partial_reduction_first_token_us')}.."
                  f"{all_rank_mean.get('partial_reduction_last_token_us')}us "
                  f"final={all_rank_mean.get('final_reduction_first_token_us')}.."
                  f"{all_rank_mean.get('final_reduction_last_token_us')}us "
                  f"poll={all_rank_mean.get('completion_flag_polling_max_us')}us "
                  f"output_done={all_rank_mean.get('final_output_completion_us')}us "
                  f"rdma_bytes={all_rank_mean.get('cross_host_rdma_bytes')} "
                  f"same_host_rdma={all_rank_mean.get('same_host_rdma_bytes')}", flush=True)

    gathered = reference.host_gather(args, samples, f"combine.bs{bs}.samples")
    gathered_prep = reference.host_gather(args, prep, f"combine.bs{bs}.prep")
    if rank == 0:
        report = base.rank_mean_report(gathered, args.perf_tail)
        rank_tail_means = [statistics.mean(row[-args.perf_tail:]) for row in gathered]
        prep_rank_means = {
            key: [statistics.mean(row[key]) for row in gathered_prep if row.get(key)]
            for key in ("flush_us", "prefetch_us", "icache_us", "align_us", "replay_sync_us")
        }
        row = dict(
            bs=bs, capacity=capacity, variant=args.cache_variant, timer=args.timer, route=args.route,
            handle_format=args.handle_format, world=world, route_sha256=route_hash,
            clock_quality=args.clock_quality,
            clock_sync="legacy-per-iteration-rearm-sleep-at",
            **{key: value for key, value in report.items() if key != "iterations_us"},
            min_rank_mean_us=min(rank_tail_means),
            max_rank_mean_us=max(rank_tail_means),
            spread_us=max(rank_tail_means) - min(rank_tail_means),
            flush_us=_mean(prep_rank_means["flush_us"]),
            prefetch_us=_mean(prep_rank_means["prefetch_us"]),
            icache_us=_mean(prep_rank_means["icache_us"]),
            align_us=_mean(prep_rank_means["align_us"]),
            replay_sync_us=_mean(prep_rank_means["replay_sync_us"]),
        )
        if sizes is not None:
            row["rank_lengths"] = sizes
        (args.output / f"bs-{bs}-rank-mean.json").write_text(
            json.dumps(dict(row, iterations_us=report["iterations_us"], samples_by_rank=gathered,
                            rank_tail_means_us=rank_tail_means, prep_by_rank=gathered_prep,
                            prep_by_rank_mean=prep_rank_means,
                            cache=args.cache_metadata, code_revision=os.environ.get("DEEPEP_L2_CODE_REVISION", "unknown")),
                       indent=2))
        summary = args.output / "summary.csv"
        new = not summary.exists()
        with summary.open("a", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(f"BS={bs} variant={args.cache_variant} mean={row['mean_us']:.3f} us "
              f"spread={row['spread_us']:.3f} us prep(flush/prefetch/icache/align)="
              f"{row['flush_us']}/{row['prefetch_us']}/{row['icache_us']}/{row['align_us']} us", flush=True)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.warmup < 0 or min(args.iters, args.perf_tail, args.clock_lead_us, args.clock_interval_us) < 1:
        raise ValueError("Invalid warmup/iteration count")
    if os.environ.get("DEEPEP_LL_BACKEND", "rdma") != "rdma":
        raise ValueError("This benchmark tests the RDMA V2 Combine path")
    os.environ["DEEPEP_LL_BACKEND"] = "rdma"
    world, rank, local = (int(os.environ[key]) for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"))
    if int(os.environ["LOCAL_WORLD_SIZE"]) != 16 or world not in (16, 32, 64, 128, 256):
        raise ValueError("Use the Dispatch topology: 16 participating ranks per host")
    if args.tokens is None:
        args.tokens = [1, 32, 128, 256, 448, 512] if world == 32 else None
    if args.shape is None and world == 32:
        args.hidden = args.hidden or 4096
        args.experts = args.experts or 640
    lengths = args.rank_lengths or []
    equal_tokens = args.tokens
    if lengths:
        if world != 16 or any(n < 0 or n > 512 for sizes in lengths for n in sizes):
            raise ValueError("--rank-lengths requires EP16 and lengths in [0,512]")
        if len({tuple(sizes) for sizes in lengths}) != len(lengths):
            raise ValueError("Duplicate rank-length distribution")
        args.tokens = sorted(set(equal_tokens or []) | {max(1, max(sizes)) for sizes in lengths})
    base.set_workload_defaults(args, world)
    limit = 512 if world in (16, 32) else 256
    session_capacity = args.capacity if args.capacity is not None else max(256, max(args.tokens))
    if min(args.tokens) < 1 or not max(args.tokens) <= session_capacity <= limit:
        raise ValueError(f"Require 1 <= tokens <= capacity <= {limit}")
    if world == 16 and (args.dtype != "bf16" or not 1 <= args.topk <= 8):
        raise ValueError("EP16 uses FP8 Dispatch and BF16 Combine with K in [1,8]")
    cases = []
    for h, e, out, bs in base.benchmark_cases(args, world):
        if not lengths or bs in (equal_tokens or []):
            cases.append((h, e, out, bs, None))
        for sizes in lengths:
            if bs == max(1, max(sizes)):
                label = "lengths-" + "-".join(map(str, sizes))
                cases.append((h, e, out / label, bs, sizes))
    if not os.environ.get("DEEPEP_SHMEM_ENDPOINT"):
        raise ValueError("Set DEEPEP_SHMEM_ENDPOINT to this job's bootstrap endpoint")

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    torch.npu.set_device(local)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    elastic_dir = HERE.parent / "elastic"
    reference = _load_module("ll_combine_reference", elastic_dir / "test_ep_low_latency.py")
    deep_ep = runpy.run_path(str(elastic_dir / "test_dispatch.py"))["_import_installed_deep_ep"]()
    from deep_ep._native import require_native
    native = require_native("Combine benchmark")
    args.handle_format = "put1-dispatch"
    options = dict(vars(args), output=str(args.output), cases=[(h, e, bs, sizes) for h, e, _, bs, sizes in cases])
    peer_options = [None] * world
    dist.all_gather_object(peer_options, options)
    if any(value != options for value in peer_options):
        raise ValueError("All ranks must use the same Combine benchmark options")
    args.group_backend = "gloo"
    from deep_ep._store import StoreGroup

    args.store_group = StoreGroup.from_env(timeout=180)
    clock_options = reference.make_parser()
    for key in ("clock_align_samples", "clock_align_warmup_samples", "clock_align_timeout_secs",
                "clock_align_calibration_windows", "clock_align_calibration_gap_secs"):
        setattr(args, key, clock_options.get_default(key))
    for output in dict.fromkeys(out for _, _, out, _, _ in cases):
        (output / f"rank-{rank}").mkdir(parents=True, exist_ok=False)

    cache_metadata = {"variant": args.cache_variant,
                      "sync": "legacy-per-iteration-rearm-sleep-at"}
    if args.cache_variant == "acceptance":
        cache_metadata.update(
            l2={"mode": "legacy_tensor_zero_fill", "bytes": args.legacy_flush_bytes,
                "stream": "comm_stream", "implementation": "torch.Tensor.zero_"},
            activation={"mode": "legacy_expert_sum_prefetch", "implementation": "expert.sum()"},
            icache={"mode": "off_legacy_strategy"})
    else:
        cache_metadata.update(l2={"mode": "off"}, activation={"mode": "off"}, icache={"mode": "off"})
    args.cache_metadata = cache_metadata

    buffer = deep_ep.ElasticBuffer(
        group=args.store_group,
        num_bytes=8 << 30,
        num_max_tokens_per_rank=session_capacity,
        hidden=0,
        num_topk=0,
        explicitly_destroy=True,
        machine_type="mesh_clos",
    )
    legacy_cache = None
    if args.cache_variant == "acceptance":
        legacy_cache = LegacyL2Flush(torch, buffer.get_comm_stream(), args.legacy_flush_bytes)
    if rank == 0:
        print(
            f"V2 UBX Combine EP={world} BS={args.tokens} warmup={args.warmup} iters={args.iters} "
            f"timer={args.timer} gate=device-clock graph=ACLGraph variant={args.cache_variant} "
            f"stats=per-iteration-rank-mean tail={args.perf_tail}",
            flush=True,
        )
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    with torch.no_grad():
        for args.case_id, (args.hidden, args.experts, args.output, bs, sizes) in enumerate(cases):
            rank_dir = args.output / f"rank-{rank}"
            if args.shape and rank == 0 and bs == args.tokens[0]:
                print(f"H={args.hidden} E={args.experts}", flush=True)
            args.num_tokens = bs
            capacity = args.capacity if args.capacity is not None else max(256, bs)
            if args.legacy_random_route:
                import random
                rng = random.Random(args.seed)
                routes = [[rng.sample(range(args.experts), args.topk) for _ in range(bs)]
                          for _ in range(world)]
            elif args.route == "rank-hot":
                routes = [[list(range(args.topk)) for _ in range(bs)] for _ in range(world)]
            else:
                routes = reference.make_routes(world, bs, args.topk, args.experts, args.seed)
            if sizes is not None:
                routes = [rows[:length] for rows, length in zip(routes, sizes)]
            route_hash = base.route_digest(routes)
            local_bs = len(routes[rank])
            entries = reference.expert_entries(routes, args.experts, world, rank)
            if local_bs:
                x = reference.payload([rank] * local_bs, range(local_bs), args.hidden, torch.bfloat16).npu()
            else:
                x = torch.empty((0, args.hidden), dtype=torch.bfloat16, device="npu")
            indices = torch.tensor(routes[rank], dtype=torch.int64, device="npu").reshape(local_bs, args.topk)
            weights = (torch.arange(1, args.topk + 1, dtype=torch.float32, device="npu") / 32).repeat(local_bs, 1)
            if world == 16:
                x = (x.to(torch.float8_e4m3fn),
                     reference.fp8_scales([rank] * local_bs, range(local_bs), args.hidden, "int32").npu())
            recv, _, _, handle, dispatched = buffer.dispatch(
                x,
                topk_idx=indices,
                topk_weights=weights,
                num_experts=args.experts,
                num_max_tokens_per_rank=capacity,
                do_expand=True,
                do_cpu_sync=args.exact_rows,
            )
            dispatched.current_stream_wait()
            prefix = handle.send_counts.tolist()
            rows = prefix[-1]

            pair8 = world == 16
            put_tag = native.low_latency_pair8_tag if pair8 else native.low_latency_put_route_tag
            args.handle_format = "pair8-dispatch" if pair8 else "put1-dispatch"

            def check_dispatch():
                if getattr(handle, "_put_route_tag", None) != put_tag:
                    raise ValueError("Expected a matching native handle from the installed Dispatch")
                if not handle.is_low_latency or prefix != reference.expected_send_counts(entries, world):
                    raise AssertionError("Dispatch receive prefix differs from the input routes")
                payload = recv[0] if isinstance(recv, tuple) else recv
                if args.exact_rows and payload.shape[0] != rows:
                    raise AssertionError(f"Expected {rows} expert rows, got {payload.shape[0]}")
                if args.check_only and world > 16:
                    base.check_put_destinations(entries, handle.token_type[:rows].tolist(),
                                                handle.destination_index[:rows].tolist(), rank, world,
                                                bs, capacity, args.topk)

            reference.agree_check(check_dispatch, args, rank)
            expert = reference.prepare_experts(recv, [len(rows) for rows in entries], rank, args.experts, world, dtype)
            if world == 16:
                expected = base.reference_output(torch, reference, routes[rank], rank, args.hidden, args.experts, weights.cpu())
            else:
                expected = reference.expected_combine(routes, rank, args.hidden, dtype)
            torch.npu.synchronize()

            if legacy_cache is not None:
                legacy_cache.prefetch_fn = lambda: expert.sum()
            args.cache_metadata = cache_metadata
            samples, prep, stage = benchmark_l2(buffer, expert, handle, expected, args, reference, rank,
                                                rank_dir / f"bs-{bs}-profile", legacy_cache)
            write_case_l2(args, reference, rank, world, bs, rows, expert.shape[0], route_hash, samples, prep,
                          sizes, stage)
    buffer.destroy()
    buffer = None
    import gc
    gc.collect()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
