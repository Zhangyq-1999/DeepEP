# EP32 and EP16 intra-host migration audit

Branch `agent1/ep32-rsi-round5-full-ep16-port` keeps the EP32 cross-host path separate and audits the EP16 intra-host ideas against the generic EP32 layout.

## Migrated in code

- 2x8 host grouping for world size 32.
- Same-card relay inside each host and `rank ^ 16` for the cross-host peer.
- First-hop dispatch is disabled on the EP32 2x8 path.
- Per-core server-order rotation for FM and Clos work.
- Eight dedicated cross-host relay workers for large-B traffic. Remaining sender cores remain available for FM and Clos.
- Relay staging is indexed by `(source_token, topk_slot)` so multiple remote TopK routes from one token cannot overwrite one another.
- The per-core relay marker carries source BS and a relay-enabled bit, so unequal paired BS values fall back safely without a stale wait.
- The EP32 receiver pool is split into a member-reduction half and a source-token aggregation half. The two halves can poll and compute concurrently. EP16 and non-2x8 paths retain the original shared receiver pool.
- Partial receiver ownership now uses an explicit local receiver index and active receiver count. It no longer reconstructs ownership from the physical block index.

## Deliberately generic

The code keeps the EP32 fixed-slot wire layout. `destination_index` remains the source of truth and no `pair8_plan` is copied or required. Cross-host QP ownership remains one-writer-per-QP through the dedicated relay-worker mapping.

## Items that cannot be copied verbatim

The EP16 codec and mailbox implementation use fixed EP16 assumptions. They hard-code 16 ranks, eight 64-token waves, 32 reducers, and an EP16 packet layout. EP32 currently uses runtime hidden size, world size and destination-index rows. Copying those files would make H3840/H4096 or unequal BS unsafe because the current EP32 fixed result stride and relay offsets would no longer match the receiver.

Likewise, an EP16 row chunk cannot be treated as a token wave. Dispatch rows are expert/source-prefix ordered. A correct EP32 wave port must first build a source-token wave index and then reuse it for members, DIRECT, partial reduction and final reduction. This is a separate layout change and is not silently approximated by slicing rows.

## Verification required from the remote runner

Run clean and stage-profiled EP32 with one initialization, StaticKernel on, SuperKernel off, ACLGraph, L2 flush plus active-input prefetch, 64 KiB ICache NOP, clock alignment, warmup 5 and 10 iterations with the tail 5 average. Required points are H4096, BS 1/32/128/256/448/512. Also cover empty routes, masks, unequal BS and repeated SQ/buffer reuse. Return per-role start/end times, FM/Clos/RDMA bytes and effective bandwidth, partial-reduction start/end, DIRECT arrival, final aggregation end, and correctness.
