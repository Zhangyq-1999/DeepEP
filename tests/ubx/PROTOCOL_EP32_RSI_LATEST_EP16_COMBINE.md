# EP32 latest EP16 full Dispatch/Combine path migration

## Purpose

This protocol uses the latest `Ascend/DeepEP` `feat/roce-support` EP16
implementation as the migration baseline. The baseline head used for the
comparison is `3b526c9` and includes the merged EP16 Dispatch/Combine changes
through PR45, PR47, PR62 and PR67.

The EP32 changes are limited to the generic world32 path. The EP16 path keeps
the latest Group4, packed-row, RoCE split, source-weight and SQ-credit
implementation from the baseline.

## Code under test

- Public repository `https://github.com/Zhangyq-1999/DeepEP-Ascend`
- Branch `agent1/ep32-rsi-latest-ep16-combine`
- Protocol commit will be the branch head at test start
- Result branch `agent1/ep32-rsi-latest-ep16-combine-results`
- Result report `tests/ubx/RESULT_EP32_RSI_LATEST_EP16_COMBINE.md`
- Logs and case metadata `tests/ubx/results/ep32-rsi-latest-ep16-combine/`

## Required run

Use one initialization for all cases with H4096, E640, K8, INT8 Dispatch and
BF16 Combine when the harness provides that entry point.

- BS 1, 32, 128, 256, 448 and 512
- Balanced normal route
- StaticKernel on, SuperKernel off, ACLGraph on
- Flush L2 and prefetch the live activation back into L2
- Execute the 64 KiB NOP ICache flush
- Clock-align ranks before each measured invocation
- Warmup 5, run 10, average the last 5 iterations across all ranks
- Return clean timing and stage-profile timing

Run the full path with `--smooth shared` and without `--dispatch-only`. The
harness now dequantizes the INT8 Dispatch payload into the BF16 expert fixture
and measures both Dispatch and Combine. Use graph clock alignment with
`--do-cpu-sync 0`. If the installed wheel cannot capture Combine in the graph,
report the exact limitation and run the stream-aligned fallback, without
calling Dispatch-only data a Combine result.

## Required correctness checks

The current branch extends the harness so Smooth INT8 Dispatch may be followed
by BF16 Combine. The CPU oracle uses the same dequantization and expert fixture
path, so a passed Combine check validates the full route rather than only the
Dispatch payload.

1. EP32 `source_mask` contains one bit per valid TopK slot.
2. EP32 `source_weights` preserves the original FP32 route weights.
3. EP32 row metadata remains direct `[source_rank, source_token, topk_slot]`.
4. Large-B same-card relay is keyed by `(source_token, topk_slot)` and does
   not change the logical handle metadata.
5. BS1 and BS32 do not wait on a relay marker.
6. EP16 Group4/PUT1, packed rows, RoCE split and SQ-credit checks remain
   unchanged and pass their existing tests.
7. Check masks, empty routes, unequal BS, repeated SQ/bank reuse and numerical
   precision.

## Required profiling

Return per BS and per rank:

- clean Dispatch, Combine and end-to-end timing
- FM, Clos and cross-host RDMA bytes
- first and last WQE submission and arrival
- relay marker publish/consume time for BS greater than 32
- partial reduction, subtotal, DIRECT arrival and final aggregation end
- rank spread and last finishing core
- L2/ICache flush and activation prefetch timing

Do not add `pair8_plan`, D2H route decisions, extra barriers or duplicate
copies to the EP32 path.


## Required invocation

Use the public branch `agent1/ep32-rsi-latest-ep16-combine` and commit the
results to `agent1/ep32-rsi-latest-ep16-combine-results`, updating
`tests/ubx/RESULT_EP32_RSI_LATEST_EP16_COMBINE.md` and
`tests/ubx/results/ep32-rsi-latest-ep16-combine/`.

Use one initialization and one process sequence for all six BS values. The
minimum command shape is:

```text
--smooth shared --dtype bf16 --backend rdma --num-tokens 1 32 128 256 448 512
--num-max-tokens-per-rank 512 --hidden 4096 --num-topk 8 --num-experts 640
--clock-align --clock-align-mode graph --do-cpu-sync 0
--static-kernel --acl-graph --warmup 5 --num-iters 10 --perf-tail 5
```

Use the acceptance cache sequence required by the DC harness. Record the L2
flush, live activation prefetch and 64 KiB ICache NOP durations separately from
the measured kernels. Return clean Dispatch, clean Combine, full-path precision
and per-stage profile. Do not report a Dispatch-only run as a Combine result.
