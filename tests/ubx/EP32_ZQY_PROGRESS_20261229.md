# EP32 progress snapshot (zyq, 2026-12-29)

## Scope and baseline

This branch archives the current EP32 investigation and implementation snapshot.
It is based on public `origin/feat/roce-support` commit `3b526c9`. It does not
contain private-repository commits or private test data.

EP32 uses the two-node, 16-rank-per-node layout with 2x8 groups. The target is
INT8 quantization for Dispatch and lossless BF16 compression for Combine, while
using same-card relay (`rank ^ 8` inside a 16-rank host, `rank ^ 16` across the
two hosts) instead of the generic `feat/roce-support` EP32 path.

A separate standalone reference branch `ref/zq8-pair8-a5-roce` (commit
`f9d61e0`) carries the two Huawei A5 RoCE headers from the `zq8`/Pair8 work:
`moe_distribute_dispatch_v2_a5_roce.h` and
`moe_distribute_combine_v2_a5_roce.h`. They are kept separate from this
in-progress DeepEP branch.

## Dispatch status (stable on two-node EP32, B64)

The current Dispatch path on this branch is the stable, deployed version:

- B64 correctness passed on two-node EP32.
- Mean latency: `104.62 us` (p99 `109.55 us`).
- Previous generic version was around `144 us`; the optimized dispatch reached
  ~`103.65-104.62 us` across repeated B64 runs.
- The 8-QP global barrier stripe experiment reached `120.93 us` and was
  reverted.
- Merging the remote done marker into the payload twice hung and was reverted.
- Latest profile breakdown on the ~`103 us` build:
  - quant/prepare `0.14 us` + pack `2.12 us` + direct `1.45 us` +
    carrier `2.55 us` (about `6.3 us` before flush);
  - flush Put+Quiet mean `33.6 us`, max `41.2 us`;
  - relay wait/local/remote about `20.5 us`;
  - receiver count wait about `27.5 us`.

Remaining Dispatch optimization ideas are listed in "Next steps" below; they
are not enabled in this snapshot.

## Combine status (world32 B1 deadlock diagnosis in progress)

The Combine path implements the EP32 Group8 same-card relay:

- 56 cores: `sendCores_ = 36`, `recvCores_ = 20` with 10 partial receivers
  and 10 final receivers; `returnCores_ = 46`; `relayWorkers = 8`;
  `relayPeerStride_ = 16`.
- Sender cores first push direct rows to the same-card peer relay payload and
  write a relay marker, then mark send done.
- Relay workers read ready payloads, compress them with the lossless codec,
  send compressed rows to the source rank `rank ^ 16`, and send a sentinel
  packet carrying a tag plus a 512-bit slot presence bitmap.
- Source sender cores decode the sentinels and compressed rows, reconstruct
  the raw row in the source rank window, and set the per-block result flag.
- Final receivers probe result flags and aggregate source tokens.

### Current reproduced result (world32, BS=1)

Test: `--combine-only --backend rdma --num-processes 16 --num-nodes 2
--num-tokens 1 --hidden 4096 --num-topk 8 --clock-align
--clock-align-mode graph`.

Observed in the latest completed diagnostic run (`dbg9`):

- All ranks return from the kernel. Sender cores are state `6`, partial
  receivers state `13`, and 9/10 final receivers state `22`.
- The final receiver core `46` on every rank times out with state `43`
  (`AggregateSourceTokens` probe timeout):
  - rank 0: `probeSum = 108`, `expected = 144` (6 of 8*18 flags present);
  - rank 16: `probeSum = 90`, `expected = 144` (5 of 8*18 flags present).
- The missing flags are exactly the cross-host relayed slots, while direct
  local slots arrive. This isolates the failure to the same-card relay
  sentinel/compressed-row delivery or decoding path, not the local direct or
  source aggregation math.
- Relay worker local sentinel writes are correct at the point of send:
  - rank 0 worker 0: `present=0x1`, `sentinel word1=0x1`;
  - rank 0 worker 6: `present=0x40`, `sentinel word1=0x40`;
  - rank 16 worker 3: `present=0x8`, `sentinel word1=0x8`;
  - rank 16 worker 7: `present=0x80`, `sentinel word1=0x80`.
- The remote decoder reads the correct sentinel tag in word0, but reads
  bitmap word1 as stale/garbage: `0xbe00be00` or `0x0` instead of the expected
  bitmap, e.g. rank 0 decode core 4 reads `0xbe00be00`.

### Diagnostic experiments already tried

1. Explicit uncached `sentBitsGm` global tensor with
   `CACHE_MODE_DISABLE` for the bitmap read instead of slicing the cached-hint
   tensor (no change).
2. Added `V_MTE2` / `S_V` synchronization around reuse of `payloadUb_` for
   bitmap reads and decode writes (no change).
3. Current diagnostic in `combine_server_dedup_kernel.h`: for small bitmap
   ranges read bitmap directly from `markerUb_` words already fetched by the
   sentinel tag `DataCopy` (avoids a second UB read). A verification run was
   not completed because the external container environment killed the test
   process/container with SIGKILL (137) during startup; this remains
   unverified.

### Important warning about the Combine code in this snapshot

The Combine headers in this branch are still an instrumented diagnostic build,
not a correctness-ready release:

- `DebugState`/`DebugExtra` write diagnostic state words into the output
  buffer and additional offset area;
- wait spin limits are raised to `50000`;
- some timeout paths return early;
- `ReturnPartialTokens` currently skips output event seeding;
- `combine_server_dedup_source_aggregate.h` timeout path skips real output
  writeback / MTE3_V synchronization;
- the B1 debug harness adds dump instrumentation and skips some synchronization.

Therefore the Combine kernel must not be used for correctness or performance
claims yet. The local normal-path backups exist outside the public repository;
they need to be reconciled with the sentinel fixes, all debug writes/timeout
early-returns removed, and real output/event synchronization restored before a
formal rebuild and validation.

## Files changed relative to `feat/roce-support` (`3b526c9`)

The branch carries the current EP32 migration changes across:

- DeepEP generic EP32 Dispatch/Combine include and host launch paths:
  `deep_ep/include/deep_ep/impls/ep/dispatch.hpp`, `csrc/kernels/ep/dispatch.hpp`,
  `csrc/ubx/launch.hpp`, `csrc/ops/low_latency.cpp`,
  `deep_ep/backends/mesh_clos/elastic.py`, and related config/layout headers.
- UBX Combine kernel headers:
  `combine_server_dedup_kernel.h`, `combine_server_dedup_partial.h`,
  `combine_server_dedup_source_aggregate.h`, `combine_return_schedule.h`,
  `combine_layout.h`, `combine_transfer_batch.h`, `combine_entry.h`,
  `combine_partial_plan.h`, plus profiling/codec headers.
- Dispatch server dedup magic/layout configuration:
  `dispatch_server_dedup_magic.h`, `ep_memory_server_dedup_combine_config.h`.
- EP32 protocol/diagnostic notes and helpers under `tests/ubx/`, including
  `PROTOCOL_EP32_*.md`, L2/link microbench helpers and
  `tests/elastic/test_ep_debug.py` (B1 Combine state dump harness).

## Next steps when resuming

1. Verify the diagnostic bitmap read from the already-fetched `markerUb_`
   words; compare local vs remote sentinel word1 and locate whether corruption
   happens in the sentinel source UB, RDMA staging, destination memory, or
   decoder read.
2. Fix sentinel/bitmap delivery and confirm all ranks have
   `probeSum == expected` for world32 B1.
3. Restore real Combine output writeback and event synchronization from the
   normal-path backup, remove `DebugState`/`DebugExtra` and timeout bypasses,
   rebuild the wheel, and rerun world32 B1 correctness.
4. Run larger-B correctness and performance sweeps against the
   `feat/roce-support` EP32 baseline.
5. Resume Dispatch improvements: avoid the extra cross-host Put+Quiet for the
   relay marker (~27 us), batch 8 QP index computation, own-group direct
   dedup/self-relay, input double-buffer prefetch, and relay task collection
   double buffering; then run the B64/B128/B256/B512 sweep.
