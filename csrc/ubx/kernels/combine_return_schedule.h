// Copyright (c) 2026, Lu Lu

#pragma once
#include <ubx/kernels/ep_server_order.h>
#include <ubx/kernels/ll_group_policy.h>

namespace UbxCombine {
#if defined(__CCE__) && defined(__CCE_IS_AICORE__)
#define COMBINE_RETURN_INLINE __aicore__ inline
#else
#define COMBINE_RETURN_INLINE inline
#endif
// Preserve the tested half-order traversal and per-core task ownership.
template <uint32_t Group>
COMBINE_RETURN_INLINE uint32_t CombineReturnServer(uint32_t servers, uint32_t own, uint32_t ordinal)
{
    return EpServerOrder::ServerDedupHalfOrder(servers, own, ordinal);
}

// Spread the first server visited by the EP32 receiver/sender workers.  The
// generic Group=8 path otherwise makes every worker issue the same peer first,
// which creates a short queue burst on one Clos destination.  Keep the tested
// EP16 order unchanged and rotate only the 2x8 schedule.
template <uint32_t Group>
COMBINE_RETURN_INLINE uint32_t CombineReturnServerForCore(uint32_t servers, uint32_t own, uint32_t ordinal,
                                                          uint32_t core, uint32_t cores)
{
    if constexpr (Group == 8U) {
        (void)cores;
        return CombineReturnServer<Group>(servers, own, (ordinal + core) % servers);
    }
    return CombineReturnServer<Group>(servers, own, ordinal);
}

template <uint32_t Group, bool RemoteFirst>
COMBINE_RETURN_INLINE uint32_t CombineDirectServer(uint32_t servers, uint32_t own, uint32_t visit)
{
    if constexpr (RemoteFirst) {
        const uint32_t split = servers / 2U;
        const uint32_t ownLength = own < split ? split : servers - split;
        const uint32_t ownStep = (ownLength - 1U) * (servers >= 16U ? 2U : 1U);
        visit = visit + 1U == servers ? ownStep : visit + uint32_t(visit >= ownStep);
    }
    return CombineReturnServer<Group>(servers, own, visit);
}

template <uint32_t Group, bool RemoteFirst>
COMBINE_RETURN_INLINE uint32_t CombineDirectServerForCore(uint32_t servers, uint32_t own, uint32_t visit,
                                                          uint32_t core, uint32_t cores)
{
    if constexpr (Group == 8U) {
        (void)cores;
        return CombineDirectServer<Group, RemoteFirst>(servers, own, (visit + core) % servers);
    }
    return CombineDirectServer<Group, RemoteFirst>(servers, own, visit);
}

COMBINE_RETURN_INLINE bool CombineSameCardRelay(uint32_t rankSize, uint32_t group)
{
    return rankSize == 2U * UbxDispatch::kLlPhysicalRanksPerHost &&
           (group == UbxDispatch::kLlPhysicalRanksPerHost || group * 2U == UbxDispatch::kLlPhysicalRanksPerHost);
}
COMBINE_RETURN_INLINE uint64_t CombineSameCardPayloadBytes(uint64_t bs, uint64_t k, uint64_t stride)
{
    return bs * k * stride;
}
COMBINE_RETURN_INLINE constexpr uint32_t CombineSameCardSlotBytes()
{
    return 32U;
}
COMBINE_RETURN_INLINE uint64_t CombineSameCardMarkerBytes(uint64_t bs, uint64_t k)
{
    return (bs * k * CombineSameCardSlotBytes() + 511U) / 512U * 512U;
}
COMBINE_RETURN_INLINE uint64_t CombineSameCardDoneBytes(uint32_t group, uint32_t cores)
{
    const uint32_t hostGroup = group * 2U == UbxDispatch::kLlPhysicalRanksPerHost
                                   ? UbxDispatch::kLlPhysicalRanksPerHost
                                   : group;
    return uint64_t(hostGroup) * cores * CombineSameCardSlotBytes();
}
COMBINE_RETURN_INLINE uint64_t CombineSameCardInboundBytes(uint64_t bs, uint64_t k, uint64_t stride)
{
    return bs * k * stride + 8ULL * stride;
}
COMBINE_RETURN_INLINE uint64_t CombineSameCardRelayBytes(uint64_t bs, uint64_t k, uint64_t stride, uint32_t group,
                                                         uint32_t cores)
{
    return CombineSameCardPayloadBytes(bs, k, stride) + CombineSameCardMarkerBytes(bs, k) +
           CombineSameCardDoneBytes(group, cores) + CombineSameCardInboundBytes(bs, k, stride);
}

COMBINE_RETURN_INLINE uint32_t CombineRelayPeerStride(uint32_t rankSize, uint32_t group)
{
    return rankSize == 2U * UbxDispatch::kLlPhysicalRanksPerHost &&
                   group * 2U == UbxDispatch::kLlPhysicalRanksPerHost
               ? UbxDispatch::kLlPhysicalRanksPerHost
               : group;
}

// Cross-host same-card relay has eight independent physical lanes on EP32.
// Keep the remaining sender cores available for FM/Clos and final reduction.
// EP16 and non-relay worlds retain the generic sender count.
COMBINE_RETURN_INLINE uint32_t CombineRemoteRelayWorkers(uint32_t rankSize, uint32_t group, uint32_t sendCores)
{
    return rankSize == 32U && group == 8U && sendCores >= 8U ? 8U : sendCores;
}

// EP32 has enough receive cores to keep member reduction and source-token
// aggregation live at the same time.  EP16 and all non-Group8 layouts retain
// the original shared receiver pool and therefore the original ordering.
COMBINE_RETURN_INLINE uint32_t CombinePartialReceiverCount(uint32_t rankSize, uint32_t group,
                                                            uint32_t recvCores)
{
    return rankSize == 32U && group == 8U && recvCores >= 2U ? recvCores / 2U : recvCores;
}

COMBINE_RETURN_INLINE uint32_t CombineFinalReceiverCount(uint32_t rankSize, uint32_t group,
                                                          uint32_t recvCores)
{
    return CombinePartialReceiverCount(rankSize, group, recvCores) == recvCores
               ? recvCores
               : recvCores - CombinePartialReceiverCount(rankSize, group, recvCores);
}
COMBINE_RETURN_INLINE uint32_t CombineSameCardTag(uint32_t magic)
{
    const uint32_t sub = magic & 0x00FFFFFFU;
    return 0xA5000000U | (sub ? sub : 1U);
}
#undef COMBINE_RETURN_INLINE
}  // namespace UbxCombine
