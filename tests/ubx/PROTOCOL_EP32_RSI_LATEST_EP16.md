# EP32 RSI latest EP16 baseline migration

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
- Branch `agent1/ep32-rsi-latest-ep16`
- Protocol commit will be the branch head at test start
- Result branch `agent1/ep32-rsi-latest-ep16-results`
- Result report `tests/ubx/RESULT_EP32_RSI_LATEST_EP16.md`
- Logs and case metadata `tests/ubx/results/ep32-rsi-latest-ep16/`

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

If the harness only exposes Dispatch admission, report that limitation and
still run all six BS points through the admission and precision checks.

## Required correctness checks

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
