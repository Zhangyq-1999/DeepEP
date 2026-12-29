# EP16 to EP32 migration diff

This file is the post-edit audit for
`agent1/ep32-rsi-round5-full-ep16-port`. It records which EP16 ideas are
present in the EP32 code and which fixed-layout mechanisms were intentionally
not copied.

## Migrated applicable items

| EP16 idea | EP32 implementation | Audit result |
| --- | --- | --- |
| 2x8 intra-host grouping | `DispatchUBLayoutWithBuffer::kEp32TwoByEight`, Group8 receiver schedule | Migrated |
| Same-card cross-host relay | `dispatch.hpp` uses `rank ^ physical_ranks_per_host` for 2x8, with runtime `ranks_per_host==16` guard | Migrated |
| FM/Clos server-order rotation | `LlDirectGroupOrder` and `combine_return_schedule.h` | Migrated |
| Dedicated cross-host relay workers | `CombineRemoteRelayWorkers` and the Dispatch relay path | Migrated |
| Partial/final receiver separation | `combine_server_dedup_kernel.h` splits active receivers and sizes the UB pool from the active split | Migrated |
| Explicit local receiver ownership | `ServerDedupPartial::Init` receives `localCore` and `activeRecvCores` | Migrated |
| Per-token readiness before local reduction | `ServerDedupPartial::MembersArrived` probes the source/token member flags before `Aggregate` | Already present and retained |
| Per-route relay storage | Dispatch relay slots use `(source_token, topk_slot)` and validate source/token/slot/tag | Migrated and fixed after Round5 hang |
| Unequal paired BS safety | Relay marker carries source BS and relay-enabled state. A short source stays direct and its paired worker returns without waiting for payload slots | Migrated |

## EP32 2x8 handle contract

EP32 2x8 does not emit the legacy FIRST_HOP mask. Every valid TopK route remains
a direct source-mask bit and keeps its original weight. Large-B same-card relay
is transport-only and does not alter this handle contract.

## Deliberately generic replacements

EP32 keeps `destination_index` and the runtime `source/token/topk` row mapping as
the source of truth. EP16's fixed wave mailbox is not used. The EP32 receiver
still processes rows by source-token ownership and probes the existing packet
flags. This avoids reconstructing an EP16-only plan in the handle.

## Items that must not be copied verbatim

1. The EP16 fixed codec assumes 16 ranks, eight 64-token waves and a fixed
   32-reducer mailbox. EP32 supports runtime hidden sizes, world size 32 and
   generic destination-index rows. Copying it would break H3840 or unequal BS.
2. EP16's fixed compression frame count and packet stride do not match the EP32
   result stride. Compression requires a separate generic codec and a matching
   probe/load/WQE contract before it can be enabled.
3. EP16 intra-host RDMA diversion is intentionally excluded from EP32. EP32
   uses cross-host RDMA for the outer layer and keeps intra-host FM/Clos traffic
   on the local path.
4. EP16 helper-direct and fixed two-row token aggregation depend on its row
   ordering and fixed QP layout. They are not enabled until the EP32 row and QP
   contracts are proven equivalent.

## Code review checkpoints

- `dispatch.hpp`: relay peer, relay slot, marker and short-B fallback paths were
  reviewed together. No `rank ^ 8` remains in the EP32 2x8 relay path.
- `combine_return_schedule.h`: Group8 rotation is isolated behind the world/group
  check and the EP16 schedule remains unchanged.
- `combine_server_dedup_kernel.h` and `combine_server_dedup_partial.h`: split
  receiver ownership is explicit and the UB layout is sized for the active split
  pool.
- No `pair8_plan` copy, host D2H route branch or new public interface was added.

Hardware validation is still required for the Round5B protocol. Static review
cannot replace the BS1/32 dispatch admission and the full Dispatch-to-Combine
run on the target machine.
