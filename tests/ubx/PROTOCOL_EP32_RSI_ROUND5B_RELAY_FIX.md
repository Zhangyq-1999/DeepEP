# EP32 RSI Round5B relay correctness fix

## Code under test

- Branch `agent1/ep32-rsi-round5-full-ep16-port`
- Commit `64c38ba`
- Public repo `https://github.com/Zhangyq-1999/DeepEP-Ascend`

This is a follow-up to `PROTOCOL_EP32_RSI_ROUND5_FULL_EP16_PORT.md`.
The previous run hung at BS1 during `dispatch.check`. The fix keeps the proven
remote-direct path for BS<=32 and enables the EP32 2x8 same-card relay only when
`BS>32` and `ranks_per_host==16`.

The EP32 2x8 handle has no FIRST_HOP metadata. `source_mask` contains one bit
for every valid TopK route and `source_weights` keeps the original route weights.
The relay staging area is indexed by `(source_token, topk_slot)` instead of
only `source_token`. This prevents one token's multiple remote TopK packets from
overwriting each other before the paired card forwards them. The relay worker
checks source rank, source token, TopK slot and epoch tag before forwarding.

## Required run

Use one initialization for all points, with EP32 INT8 Dispatch followed by BF16
Combine where the harness supports the full path. Run H4096, E640, K8, normal
balanced routing, BS 1, 32, 128, 256, 448 and 512.

Keep the acceptance口径 unchanged:

- StaticKernel on, SuperKernel off, ACLGraph on
- flush L2, prefetch the live activation back into L2
- issue the 64 KiB ICache NOP flush
- clock-align ranks before each measured invocation
- warmup 5, run 10, average the last 5 across all ranks
- return both clean latency and stage-profiled latency

For the first diagnostic batch, it is acceptable to run Dispatch-only first at
BS1 and BS32, then the complete Dispatch→Combine path at all six points. Do not
initialize once per BS.

## Required result location

Commit the report to the public repo branch
`agent1/ep32-rsi-round5b-results` under
`tests/ubx/RESULT_EP32_RSI_ROUND5B_RELAY_FIX.md`.
If the complete harness is unavailable, still commit the Dispatch-only diagnostic
and logs to `tests/ubx/results/ep32-rsi-round5b/` and explain the missing entry
point in the report.

## Return data

1. Whether BS1 and BS32 pass `dispatch.check` without a timeout.
2. Clean and stage latency for all six BS points.
3. FM, Clos and RDMA first/last submission and arrival times, bytes and effective
   bandwidth measured from first submission to last observed arrival.
4. Partial reduction start/end, subtotal return, DIRECT arrival and final
   aggregation end, including tail core and per-rank spread.
5. Dispatch→Combine precision, mask, empty-route, unequal-BS and repeated SQ/
   buffer-wrap correctness.
6. For BS>32, report the number of relayed TopK packets and verify that repeated
   TopK destinations do not overwrite the relay slots.
