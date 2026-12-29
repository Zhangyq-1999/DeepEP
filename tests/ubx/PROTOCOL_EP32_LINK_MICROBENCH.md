# EP32 link microbench and same-card relay candidate

This branch contains runnable code.  It is the companion to
`PROTOCOL_EP32_RSI_ROUND2.md`, which previously specified the measurements
without providing the runner or the EP32 implementation candidate.

## Code in this branch

- `csrc/kernels/ep/dispatch.hpp` and the UBX combine files contain the
  same-card relay candidate from `agent1/process1-same-card` (`46d02f5`).
  The relay is enabled only for world size 32 and does not change EP16.
- `tests/ubx/test_combine_l2.py` runs the real Dispatch -> Combine path with
  the fixed cache preparation and stage-profile capture.
- `tests/ubx/run_ep32_link_microbench.sh` is the executable entry point.
- `tests/ubx/ep32_link_microbench.py` computes link windows from the captured
  stage JSON.  It never divides bytes by total kernel time.

The public result branch for this run is
`agent1/ep32-rsi-round2-link-microbench`, under
`tests/ubx/results/EP32_LINK_MICROBENCH/<run-id>/`.

## Run

```bash
export OUTPUT=/data00/zyq/ep32-link-microbench/<run-id>
bash tests/ubx/run_ep32_link_microbench.sh
```

The multi-host launcher must invoke this wrapper through the existing
`torchrun` harness.  Do not run a separate process for each BS.  One process
initializes the buffers once and sweeps all six BS values.

The runner uses EP32, H4096, E640, K8, BF16 Combine, `put1-dispatch`, normal
routing, StaticKernel and ACLGraph.  Each measured iteration is ordered as
L2 flush, activation CMO prefetch, 64 KiB ICache NOP, clock alignment, then
the graph replay.  Warmup is 5 and the reported mean is the last 5 of 10
iterations.  The cache and clock preparation times are written separately.

## Required link cases

The stage profile is the real end-to-end kernel, but the report must separate
these traffic classes.

1. FM, four-card intra-host traffic, with one SQ owner per sender.
2. Clos, the two 8-card halves, with same-host peer MTE traffic reported
   separately from any same-host RDMA.
3. Cross-host RDMA, using eight QPs per card.  Report the first payload
   submission to the last receiver observation window.
4. The same-card relay candidate, where the cross-host owner is `rank ^ 16`.
5. A direct-return control using the same input and handle, so only routing
   changes between control and relay.

For every case report payload bytes, packet/WQE count, QP count, first and last
submission, last receiver observation, computed window bandwidth, and the
earliest member, partial-reduction, DIRECT, and final-reduction events.  Do
not use total combine duration as link bandwidth.  If a stage schema lacks an
explicit FM or Clos counter, leave that field empty and report the available
counter name instead of relabeling RDMA bytes.

## Acceptance matrix

Run H4096, E640, BS `1 32 128 256 448 512`, world size 32.  Keep the same
Dispatch handle for each control/relay pair and record both code revisions and
the metadata shape.  Correctness must cover output values, counts, relay tags,
multi-round workspace reuse, and all ranks reaching the final barrier.

Small BS direct or UBMem paths must remain available.  The relay must not be
forced for BS1 or BS32.  Large BS may use the two-layer same-card route, but
there must be no EP16-only intra-host RDMA diversion in the EP32 path.

## Decision rules

- First compare link windows and bandwidth, then compare clean Combine time.
- A relay is useful only if it removes the 16x16 cross-host microburst without
  moving the bottleneck to the same-card staging scan or final reduction.
- Any small-BS regression over 3 us versus the direct control is a failure for
  the relay default.
- Do not add a new handle field or a host D2H fallback solely for this test.
- If a stage profile does not expose a required counter, extend the device
  stage record and parser in this branch before drawing a bandwidth conclusion.
