// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <simt_api/device_warp_functions.h>
#include <shmem.h>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include <ubx/kernels/combine_pair8_reduce.h>
#include <ubx/kernels/combine_payload_probe.h>
#include <ubx/kernels/dispatch_server_dedup_magic.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/reg_compute/store/storealign.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <ubx/kernels/combine_ep16_codec.h>
#include <ubx/kernels/combine_ep16_mailbox.h>
#include <simt_api/device_atomic_functions.h>
namespace UbxCombine::Pair8Urma {
using namespace AscendC;
constexpr uint32_t kRowHidden = DEEPEP_PAIR8_ROW_HIDDEN;
constexpr uint32_t kHidden = PayloadProbe::tileWidth;
static_assert(kRowHidden == kHidden, "Direct SGE needs a single unpadded hidden tile");
static_assert(kRowBytes == WaveCodec::rawBytes && !DEEPEP_PAIR8_FP16);
// One compression helper for each native sender. The row-count
// prefetch and the two selection sites must agree on the producer set.
__aicore__ inline constexpr bool FmTailProducer(uint32_t core)
{
    return core == 9U || core - 42U < 6U;
}
// Core 9 is free only on the local-index path. One producer per native SQ,
// but the sole SQ owner remains the original sender.
__aicore__ inline constexpr uint32_t ProducerOwner(uint32_t core)
{
    return core == 9U ? 6U : core - 42U;
}
__aicore__ inline constexpr uint32_t ProducerWaves(uint32_t owner)
{
    // Keep D0 on the SQ owner when the shorter relay prefix leaves it
    // enough encoding capacity. Never delegate an offloaded NIC bucket.
    return owner < 3U ? 0xfeU : 0xffU;
}
// Two writers per Clos peer split both offloaded DIRECT waves.
__aicore__ inline bool RoceWriter(uint32_t core)
{
    return core >= 48U;
}
constexpr uint32_t kSecondNic = kMaxWaves - 2U;
inline constexpr aclshmemx_udma_op_config_t kRoDefer{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kRoSubmit{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kSoSubmit{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_SO};
__simd_vf__ inline void WeightedAdd(__ubuf__ float* dst, __ubuf__ Pair8Reduce::Element* src, float weight)
{
    const auto mask = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < kHidden / 64U; ++i) {
        Pair8Reduce::VectorElement packed;
        vector_float x, sum, product, result;
        asc_loadalign_unpack(packed, src + 64U * i);
        Pair8Reduce::ToFloat(x, packed, mask);
        asc_loadalign(sum, dst + 64U * i);
        asc_mul_scalar(product, x, weight, mask);
        asc_add(result, sum, product, mask);
        asc_storealign(dst + 64U * i, result, mask);
    }
}
template <class T>
__aicore__ inline GlobalTensor<T> Gm(uint64_t address, bool bypassL2 = true)
{
    GlobalTensor<T> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    if (bypassL2) t.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    return t;
}
template <HardEvent E>
__aicore__ inline void Fence(event_t ev = EVENT_ID6)
{
    SetFlag<E>(ev);
    WaitFlag<E>(ev);
}
template <class T>
__aicore__ inline void ReadGm(LocalTensor<T> dst, uint64_t src, uint32_t bytes, bool bypassL2 = true)
{
    Fence<HardEvent::S_MTE2>(EVENT_ID6);
    DataCopy(dst, Gm<T>(src, bypassL2), bytes / sizeof(T));
    Fence<HardEvent::MTE2_S>(EVENT_ID6);
}
__aicore__ inline void WriteMarker(LocalTensor<uint64_t> scratch, uint64_t dst, uint64_t epoch)
{
    for (uint32_t i = 0; i < 4U; ++i) scratch.SetValue(i, epoch);
    Fence<HardEvent::S_MTE3>(EVENT_ID6);
    DataCopy(Gm<uint64_t>(dst, true), scratch, 4U);
    Fence<HardEvent::MTE3_S>(EVENT_ID6);
}
class UrmaBatch {
public:
    __aicore__ inline void Init(uint64_t base, uint32_t rank, uint32_t core, uint32_t qp, LocalTensor<uint8_t> scratch)
    {
        base_ = base;
        rank_ = rank;
        core_ = core;
        qp_ = qp;
        scratch_ = scratch;
    }
    __aicore__ inline void EnqueuePut(uint32_t peer, uint64_t offset, uint64_t source, uint32_t bytes)
    {
        if (peer >= kRanks || peer == rank_) { Trap(); return; }
        if (held_ && peer != peer_) FlushBatch();
        if (held_) PostDefer();
        peer_ = peer;
        offset_ = offset;
        source_ = source;
        bytes_ = bytes;
        held_ = true;
        if (state_.pending_count + 1U == kUrmaBatch) FlushBatch();
    }
    __aicore__ inline void FlushBatch()
    {
        if (!held_) return;
        PostSubmit();
        used_[peer_] = true;
        held_ = false;
    }
    __aicore__ inline void PublishWave(uint32_t peer, uint64_t offset)
    {
        FlushBatch();
        aclshmemx_udma_qp_put_nbi<uint64_t, PIPE_MTE3, kSoSubmit>(
            reinterpret_cast<__gm__ uint64_t*>(base_ + offset),
            reinterpret_cast<__gm__ uint64_t*>(base_ + kControlOffset + kEpochSrcCtrl + uint64_t(core_) * kLine),
            reinterpret_cast<__ubuf__ uint64_t*>(scratch_.GetPhyAddr()),
            1U, peer, qp_, EVENT_ID5);
        used_[peer] = true;
    }
    __aicore__ inline void QuietAll()
    {
        FlushBatch();
        for (uint32_t p = 0; p < kRanks; ++p) {
            if (used_[p]) {
                aclshmemx_udma_qp_quiet(p, qp_);
                used_[p] = false;
            }
        }
    }
private:
    __aicore__ inline void PostDefer()
    {
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kRoDefer>(
            reinterpret_cast<__gm__ uint8_t*>(base_ + offset_),
            reinterpret_cast<__gm__ uint8_t*>(source_),
            reinterpret_cast<__ubuf__ uint8_t*>(scratch_.GetPhyAddr()),
            bytes_, peer_, qp_, EVENT_ID5, aclshmemx_defer_t(state_));
    }
    __aicore__ inline void PostSubmit()
    {
        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kRoSubmit>(
            reinterpret_cast<__gm__ uint8_t*>(base_ + offset_),
            reinterpret_cast<__gm__ uint8_t*>(source_),
            reinterpret_cast<__ubuf__ uint8_t*>(scratch_.GetPhyAddr()),
            bytes_, peer_, qp_, EVENT_ID5, aclshmemx_submit_t(state_));
    }
    aclshmemx_submit_state_t state_{};
    uint64_t base_ = 0ULL;
    uint32_t rank_ = 0U, core_ = 0U, qp_ = 0U;
    uint32_t peer_ = 0U, bytes_ = 0U;
    uint64_t offset_ = 0ULL, source_ = 0ULL;
    bool held_ = false;
    bool used_[kRanks]{};
    LocalTensor<uint8_t> scratch_;
};
// One warp, one owner. Both sources preserve the original expert row order
// within a wave so the sender and the independent URMA stager agree on slots.
static_assert(kReducers == 32U && kScanCompactStride == 32U && kMaxWaves == 8U && kWaveTokens == 64U);
template <bool local>
__simt_vf__ __launch_bounds__(32) inline void BucketOwner(
    __ubuf__ const uint32_t* input, __ubuf__ uint32_t* compact,
    __ubuf__ uint32_t* out, __ubuf__ uint32_t* sizes, uint32_t owner, uint32_t rows)
{
    const uint32_t lane = threadIdx.x;
    uint32_t n = 0U;
    __ubuf__ uint32_t* src;
    if constexpr (local) {
        // Avoid a power-of-two lane stride for the common 4096-row table.
        // Each lane accesses only its own contiguous range and private scratch.
        const uint32_t stride = ((rows + 31U) >> 5U) | 1U;
        const uint32_t begin = lane * stride;
        const uint32_t end = begin + stride < rows ? begin + stride : rows;
        src = compact + begin;
        for (uint32_t i = begin; i < end; ++i) {
            if (input[3U * i] == owner) {
                src[n++] = (i << 12U) | (input[3U * i + 1U] << 3U) | input[3U * i + 2U];
            }
        }
    } else {
        n = reinterpret_cast<__ubuf__ const uint16_t*>(input)[lane * 32U + owner];
        if (asc_ballot(n > kScanCompactStride)) {
            if (lane == 0U) sizes[0] = 0xFFFFFFFFU;
            return;
        }
        src = compact + lane * kScanCompactStride;
    }
    // Four 16-bit counters per register. A valid owner has at most 512 * 8 rows.
    uint64_t lo = 0, hi = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t w = (src[i] >> 9U) & 7U;
        const uint64_t unit = 1ULL << (16U * (w & 3U));
        lo += w < 4U ? unit : 0ULL;
        hi += w < 4U ? 0ULL : unit;
    }
    uint64_t scanLo = lo, scanHi = hi;
    for (uint32_t d = 1U; d < 32U; d <<= 1U) {
        const uint64_t a = asc_shfl_up(scanLo, d, 32);
        const uint64_t b = asc_shfl_up(scanHi, d, 32);
        if (lane >= d) {
            scanLo += a;
            scanHi += b;
        }
    }
    const uint64_t allLo = asc_shfl(scanLo, 31, 32);
    const uint64_t allHi = asc_shfl(scanHi, 31, 32);
    if (lane < 8U) sizes[lane] = uint32_t(((lane < 4U ? allLo : allHi) >> (16U * (lane & 3U))) & 65535ULL);
    // Exclusive wave base + number of entries of that wave on earlier lanes.
    // Multiplication by [1,1,1,0] sums the preceding fields modulo 2^64.
    constexpr uint64_t ones = 0x0001000100010001ULL;
    constexpr uint64_t prior = ones - 1ULL;
    uint64_t posLo = allLo * prior + (scanLo - lo);
    uint64_t posHi = allHi * prior + ((allLo * ones) >> 48U) * ones + (scanHi - hi);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t packed = src[i];
        const uint32_t w = (packed >> 9U) & 7U;
        const uint32_t shift = 16U * (w & 3U);
        out[((w < 4U ? posLo : posHi) >> shift) & 65535ULL] = packed;
        const uint64_t unit = 1ULL << shift;
        posLo += w < 4U ? unit : 0ULL;
        posHi += w < 4U ? 0ULL : unit;
    }
}
// Eight warps read disjoint contiguous slices of the original route triples.
// The two RoCE writers for each peer select complementary halves of each
// wave each, counting the full peer and D3 to match the sender's fallback.
constexpr uint32_t kSliceRows = 640U;
static_assert(kMaxWaves == 8U && kSlots == 8U && kWaveTokens == 64U);
// Both writers scan once. A 32-token slice owns exactly four 64-bit
// format words. Counts include the other slice for the native fallback.
static_assert(kSecondNic == 6U);
__simt_vf__ __launch_bounds__(256) inline void SelectOrderedRows(
    __ubuf__ const uint32_t* routes, __ubuf__ uint32_t* slices, __ubuf__ uint32_t* out,
    __ubuf__ uint32_t* sizes, uint32_t peer, uint32_t rows, uint32_t half)
{
    const uint32_t warp = threadIdx.x >> 5U, lane = threadIdx.x & 31U;
    const uint32_t span = ((rows + 255U) >> 8U) * 32U;
    uint32_t total = 0, both = 0, mine = 0;
    for (uint32_t off = 0; off < span; off += 32U) {
        const uint32_t i = warp * span + off + lane;
        const uint32_t owner = i < rows ? routes[3U*i] : kRanks;
        const uint32_t t = i < rows ? routes[3U*i+1U] : 0U;
        const uint32_t a = asc_ballot(owner == peer && (t >> 6U) == 3);
        const uint32_t b = asc_ballot(owner == peer && (t >> 6U) == kSecondNic);
        const uint32_t selected = asc_ballot(((t >> 5U) & 1U) == half);
        total += __popc(asc_ballot((owner & ~8U) == (peer & ~8U)));
        both += __popc(a) + (__popc(b) << 16U);
        if ((((a | b) & selected) >> lane) & 1U) {
            const bool later = (t >> 6U) == kSecondNic;
            const uint32_t prior = ((later ? b : a) & selected) & ((1U << lane) - 1U);
            const uint32_t pos = (later ? mine >> 16U : mine & 65535U) + __popc(prior);
            slices[(8U * uint32_t(later) + warp) * kSliceRows + pos] =
                (i << 12U) | (t << 3U) | routes[3U*i+2U];
        }
        mine += __popc(a & selected) + (__popc(b & selected) << 16U);
    }
    if (!lane) {
        sizes[16U + warp] = total;
        sizes[24U + warp] = both;
        sizes[32U + warp] = mine;
    }
    asc_threadfence();
    asc_syncthreads();
    uint32_t matched = 0, counts = 0, owned = 0, prefix = 0;
#pragma unroll
    for (uint32_t j = 0; j < 8U; ++j) {
        matched += sizes[16U+j];
        counts += sizes[24U+j];
        owned += sizes[32U+j];
        prefix += j < warp ? sizes[32U+j] : 0U;
    }
    const uint32_t offset = half ? counts - owned : 0U;
    if (!threadIdx.x) {
        sizes[0] = matched;
        sizes[1] = counts;
        sizes[2] = owned;
        sizes[3] = offset;
    }
#pragma unroll
    for (uint32_t w = 0; w < 2U; ++w) {
        const uint32_t shift = w * 16U;
        if (((counts >> shift) & 65535U) > kWaveTokens) continue;
        const uint32_t dst = w * kWaveTokens + (((offset + prefix) >> shift) & 65535U);
        for (uint32_t j = lane; j < ((mine >> shift) & 65535U); j += 32U)
            out[dst+j] = slices[(8U*w + warp) * kSliceRows + j];
    }
}
// Each reducer owns token % 32 on both planes. Row+1 leaves zero for inbox inputs.
__simt_vf__ __launch_bounds__(256) inline void IndexLocalRows(
    __ubuf__ const uint32_t* routes, __ubuf__ uint16_t* index, uint32_t rank, uint32_t lane, uint32_t rows)
{
    for (uint32_t i = threadIdx.x; i < rows; i += 256U) {
        const uint32_t owner = routes[3U * i];
        const uint32_t t = routes[3U * i + 1U];
        if ((owner & ~8U) == (rank & ~8U) && t % kReducers == lane) {
            const uint32_t plane = uint32_t(owner == rank) * (kMaxTokens / kReducers);
            index[(plane + t / kReducers) * kSlots + routes[3U * i + 2U]] = uint16_t(i + 1U);
        }
    }
}
// A valid route has a unique (owner, token, K) even if experts repeat.
// Store row+1 in a private 16 KiB index. Zero denotes a masked-out slot.
__simt_vf__ __launch_bounds__(256) inline void IndexPeerSlots(
    __ubuf__ const uint32_t* routes, __ubuf__ uint16_t* index, __ubuf__ uint32_t* out,
    __ubuf__ uint32_t* sizes, uint32_t peer, uint32_t rows)
{
    constexpr uint32_t slots = kWaveTokens * kSlots;
    for (uint32_t i = threadIdx.x; i < rows; i += 256U) {
        const uint32_t owner = routes[3U * i];
        if ((owner & ~8U) == (peer & ~8U)) {
            const uint32_t t = routes[3U * i + 1U];
            const uint32_t k = routes[3U * i + 2U];
            const uint32_t b = 2U * (t / kWaveTokens) + uint32_t(owner == peer);
            index[b * slots + (t % kWaveTokens) * kSlots + k] = uint16_t(i + 1U);
        }
    }
    asc_threadfence();
    asc_syncthreads();
    // One warp per wave. Only the order within one bucket changes.
    const uint32_t w = threadIdx.x >> 5U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t before = (1U << lane) - 1U;
    const uint32_t start = 2U * w * slots;
    uint32_t n = 0U, m = 0U;
#pragma unroll 4
    for (uint32_t off = 0; off < slots; off += 32U) {
        const uint32_t pos = off + lane;
        const uint32_t r = index[start + pos];
        const uint32_t d = index[start + slots + pos];
        const uint32_t rm = asc_ballot(r != 0U);
        const uint32_t dm = asc_ballot(d != 0U);
        const uint32_t dest = w * slots + pos;
        if (r) out[start + n + __popc(rm & before)] = ((r - 1U) << 12U) | dest;
        if (d) out[start + slots + m + __popc(dm & before)] = ((d - 1U) << 12U) | dest;
        n += __popc(rm);
        m += __popc(dm);
    }
    if (lane == 0U) sizes[w] = n | (m << 16U);
}
// For a single tile, lane j keeps the running length for owner j. A
// rank selection mask and a prefix within each group of 32 preserve row
// order even if every row targets one owner. Inactive lanes still vote.
static_assert(kRanks == 16U && kScanChunkRows == 256U);
__simt_vf__ __launch_bounds__(32) inline void PartitionRoutes(
    __ubuf__ const int32_t* routes, __ubuf__ uint32_t* out, __ubuf__ uint16_t* counts,
    uint32_t first, uint32_t rows)
{
    const uint32_t lane = threadIdx.x;
    uint32_t running = 0U;
    for (uint32_t off = 0U; off < rows; off += 32U) {
        const uint32_t i = off + lane;
        const uint32_t owner = i < rows ? uint32_t(routes[3U * i]) : 0U;
        uint32_t mask = asc_ballot(i < rows);
        for (uint32_t bit = 1U; bit < kRanks; bit <<= 1U) {
            const uint32_t set = asc_ballot((owner & bit) != 0U);
            mask &= (lane & bit) ? set : ~set;
        }
        const uint32_t matching = asc_shfl(mask, int32_t(owner), 32);
        const uint32_t start = asc_shfl(running, int32_t(owner), 32);
        if (i < rows) {
            const uint32_t index = start + __popc(matching & ((1U << lane) - 1U));
            const uint32_t token = uint32_t(routes[3U * i + 1U]);
            const uint32_t slot = uint32_t(routes[3U * i + 2U]);
            out[owner * kScanChunkRows + index] = ((first + i) << 12U) | (token << 3U) | slot;
        }
        running += __popc(mask);
    }
    if (lane < kRanks) counts[lane] = uint16_t(running);
    // The epoch replaces this temporary mask before publication.
    const uint32_t wide = asc_ballot(lane < kRanks && running > kScanCompactStride);
    if (lane == 0U) counts[kRanks] = uint16_t(wide);
}
// A single snapshot supplies both the stager and sender offsets. Neither
// 16-bit sum can carry into the other (at most 512 tokens x 8 slots).
static_assert(kMaxTokens * kSlots < 65535U);
__simt_vf__ __launch_bounds__(32) inline void ReadDirectory(
    __ubuf__ const uint64_t* meta, __ubuf__ uint32_t* totals, uint64_t epoch, uint32_t peer)
{
    const uint32_t lane = threadIdx.x;
    if (asc_ballot(meta[lane * 8U + 4U] < epoch)) {
        if (lane == 0U) totals[0] = 0xFFFFFFFFU;
        return;
    }
    auto* row = reinterpret_cast<__ubuf__ const uint16_t*>(meta) + lane * 32U;
    uint32_t packed = uint32_t(row[peer]) | (uint32_t(row[peer ^ 8U]) << 16U);
    for (uint32_t d = 1U; d < 32U; d <<= 1U) {
        const uint32_t prior = asc_shfl_up(packed, d, 32);
        if (lane >= d) packed += prior;
    }
    if (lane == 31U) totals[0] = packed;
}
// The return plan is immutable. Prepare the addresses before the partial
// wave is ready, but submit payload WQEs only after observing the ready marker.
constexpr uint32_t kWriteBytes = 64U;
constexpr uint32_t kReturnScratchBytes = (kWaveTokens + 2U) * kWriteBytes + kLine;
static_assert(kWaveTokens == 64U);
#include <ubx/kernels/combine_ep16_queue.h>
// SHMEM writes the first unsignaled descriptor and the last signaled one.
// Only the interior descriptors differ by sequence, owner and addresses.
static_assert(ACLSHMEMI_K_RDMA_BACKEND == aclshmemi_rdma_backend_t::HNS_1825);
static_assert(sizeof(aclshmemi_hns_1825_wqe_ctrl_seg_t) == 16U &&
              sizeof(aclshmemi_hns_1825_wqe_rdma_task_seg_t) == 32U &&
              sizeof(aclshmemi_hns_1825_wqe_data_seg_t) == 16U);
__simt_vf__ __launch_bounds__(32) inline void FillDeferredWrites(
    __ubuf__ uint64_t* wqes, __ubuf__ const uint32_t* rows, uint32_t pending,
    uint32_t head, uint32_t depth, uint64_t src, uint64_t dst)
{
    // On the little-endian AIV, owner_sl is byte 0 and the two sequence
    // bits occupy the high nibble of byte 2 in network-order wf_bdsl.
    constexpr uint64_t variable = 0x00300080ULL;
    const uint64_t fixed = wqes[0] & ~variable;
    for (uint32_t i = 1U + threadIdx.x; i < pending; i += 32U) {
        auto* out = wqes + i * 8U;
        const uint32_t index = head + i;
        out[0] = fixed | ((index & depth) ? 0x80U : 0U) | ((index & 3U) << 20U);
        out[1] = wqes[1];
        out[2] = wqes[2];
        out[3] = wqes[3];
        out[4] = __builtin_bswap64(dst + uint64_t(rows[i] & 4095U) * kRowBytes);
        out[5] = wqes[5];
        out[6] = __builtin_bswap64(src + uint64_t(i) * kRowBytes);
        out[7] = wqes[7];
    }
}
// Each relay needs only the K bits belonging to its half, not
// the individual expert IDs. The source keeps its original ids and weights.
__simt_vf__ __launch_bounds__(32) inline void DecodeOwnerSlots(
    __ubuf__ const uint32_t* ids, __ubuf__ uint32_t* masks, uint32_t rank, uint32_t count)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t j = lane & 15U;
    if (j >= count) { masks[lane * 16U] = 0U; return; }
    uint32_t peers = 0;
    const uint32_t ownerHalf = (rank >> 3U) ^ (lane >> 4U);
    uint32_t bits = 0;
#pragma unroll
    for (uint32_t k = 0; k < kSlots; ++k) {
        const uint32_t id = ids[lane * 16U + 2U * k];
        const uint32_t remote = uint32_t(id >= EP16_EXPERTS / 2U) ^ ownerHalf;
        bits |= uint32_t(id < EP16_EXPERTS) << (k + remote * 8U);
        // The paired owner's opposite half is this reducer's half.
        const uint32_t producer = id / (EP16_EXPERTS / 16U);
        peers |= uint32_t(id < EP16_EXPERTS && remote) << (producer & 7U);
    }
    masks[lane * 16U] = bits;
    // Word 1 is unused padding. Only the uncompressed prefix reads it.
    if (lane >= 16U && j < 6U) masks[lane * 16U + 1U] = peers;
}
__simt_vf__ __launch_bounds__(32) inline void FillPeerReplicas(
    __ubuf__ uint64_t* lines, uint64_t epoch, uint32_t ready)
{
    const uint32_t slot = threadIdx.x * 4U;
    lines[slot] = epoch;
    lines[slot + 1U] = ready;
    lines[slot + 2U] = 0ULL;
    lines[slot + 3U] = 0ULL;
}
class Kernel : private Mailbox {
    // Shared control UB offsets (for senders / stagers / coordinator)
    static constexpr uint32_t kMarkerUb = 0U;
    static constexpr uint32_t kStatusUb = 64U; // up to 2048 B
    static constexpr uint32_t kWqeScratchUb = 2560U; // 2048 B (32 * 64), 512B-aligned
    static constexpr uint32_t kPayloadUb = 4608U; // 2 ping-pong banks * 4 * kRowBytes (<= 65536 B)
    static constexpr uint32_t kRouteTileUb = 70144U; // compact slices
    static constexpr uint32_t kSizesUb = kRouteTileUb + kReducers * kScanCompactStride * 4U;
    static constexpr uint32_t kMatchedUb = 76288U; // 8192 * 4 = 32768 B
    static constexpr uint32_t kSkewUb = kMatchedUb + kMaxMatched * 4U; // one owner on overflow
    static_assert(kSizesUb + kScanChunkRows * 4U <= kMatchedUb);
    static_assert(kMaxWaves <= kScanChunkRows);
    static constexpr uint32_t kStage1PlanUb = 4608U;
    static constexpr uint32_t kReturnWqeUb = kStage1PlanUb + kWaveTokens * 64U;
    // On senders 0..2 the first mesh wave finishes before descriptor construction.
    // The immutable header stays below the mesh payload scratch throughout.
    static_assert(kWqeScratchUb + kQueuePrefix <= kPayloadUb);
    static_assert(kWqeScratchUb + kQueuePrefix + (kMaxWaveWrites + 1U) * kWriteBytes <= kRouteTileUb);
    static_assert(kReturnWqeUb + kQueuePrefix + (kWaveTokens + 1U) * kWriteBytes <= kRouteTileUb);
    static_assert(kReturnWqeUb % 512U == 0 && kReturnWqeUb + kReturnScratchBytes <= kRouteTileUb);
    static_assert(kSkewUb + kMaxTokens * kSlots * 4U <= kUbBytes);
    // Reuse the payload area before the first transfer, with no extra arena.
    static constexpr uint32_t kLocalRows = 5120U;
    static_assert(kPayloadUb + 12U * kLocalRows <= kRouteTileUb);
    static_assert(kSkewUb + 4U * (kLocalRows + kReducers) <= kUbBytes - 512U);
    // The two outputs occupy the low input scratch and the dedicated output row.
    static constexpr uint32_t kRedAccumUb = 0U; // kHidden * 4 (<= 16384 B)
    static constexpr uint32_t kRedInputsUb = kHidden * 4U; // 2 * kHidden * 2 (<= 16384 B)
    static constexpr uint32_t kRedOutUb = kRedInputsUb + 2U * kRowBytes; // kRowBytes (<= 8192 B)
    // Two free lines immediately before the marker hold the peer poll and immutable epoch.
    static constexpr uint32_t kRedMarkerUb = kRedOutUb + kRowBytes + 2U * kLine;
    // Both strided plan slices fit between the marker and the input banks.
    static constexpr uint32_t kPlanWords = 16U;
    static constexpr uint32_t kPlanBytes = kPlanWords * sizeof(int32_t);
    static constexpr uint32_t kLocalPlanUb = kRedMarkerUb + kLine;
    static constexpr uint32_t kPlanSliceBytes = ((kMaxTokens + kReducers - 1U) / kReducers) * kPlanBytes;
    static constexpr uint32_t kPeerPlanUb = kLocalPlanUb + kPlanSliceBytes;
    static constexpr uint32_t kRedScanOutUb = 45056U; // 16 * 32 * 4 = 2048 B
    static constexpr uint32_t kRedScanCntUb = kRedScanOutUb + kRanks * kScanCompactStride * 4U; // 64 B
    // Live only before reduction. Share storage with the later final inputs.
    static constexpr uint32_t kPartitionUb = kRedScanCntUb + 64U;
    static_assert(kPartitionUb + kRanks * kScanChunkRows * 4U <= kUbBytes);
    // The reducer's owner-scan scratch is dead before any wave can be consumed.
    static constexpr uint32_t kFinalInputsUb = kRedScanOutUb;
    static constexpr uint32_t kFinalBankBytes = (kSlots + 1U) * kRowBytes;
    static constexpr uint32_t kFinalInputsEnd = kFinalInputsUb + kFinalBanks * kFinalBankBytes;
    static_assert(kPeerPlanUb + kPlanSliceBytes <= kFinalInputsUb && kFinalInputsEnd <= kUbBytes);
    __aicore__ inline uint32_t MemberWaves() const
    {
        return waves_;
    }
    // The stager has finished partitioning before it uses this scratch.
    static constexpr uint32_t kNicUb = kSkewUb;
    static constexpr uint32_t kNicWorkspace = 64U + kWaveTokens * 128U;
    // When different cores own the two waves, their UBs are already separate.
    static constexpr uint32_t kPreviousUb = kNicUb;
    static_assert(kPreviousUb + kNicWorkspace <= kUbBytes - 512U);
    // The stager and sender both have this owner's counts. Keep empty and
    // unusually dense waves on URMA, including their ready notifications.
    __aicore__ inline uint32_t SecondNicWave() const
    {
        return kSecondNic;
    }
    __aicore__ inline uint32_t FirstNicWave() const
    {
        return 3U;
    }
    __aicore__ inline bool OffloadFirst(uint32_t peer, uint32_t rows) const
    {
        return (rank_ ^ peer) - 4U < 8 && rows && rows <= kWaveTokens;
    }
    // A peer can have two waves in flight, each on its own SQ.
    __aicore__ inline bool OffloadPrevious(uint32_t peer, uint32_t rows) const
    {
        constexpr uint32_t peers = 4U;
        return (rank_ ^ peer) - 4U < peers && rows && rows <= kWaveTokens;
    }
    template <bool Previous>
    __aicore__ inline uint32_t DirectQp(uint32_t peer) const
    {
        return 1U + (((rank_ ^ peer) - 4U) ^ (Previous ? 2U : 0U));
    }
    static constexpr uint32_t kCodecSlots = 3U;
    static constexpr uint32_t kCodecSlotBytes = kRowBytes + WaveCodec::scratch;
    static constexpr uint32_t kNicMapUb = kPayloadUb + kCodecSlots * kCodecSlotBytes;
    static constexpr uint32_t kNicMapBytes = 96U;
    static constexpr uint64_t kNicMapCtrl = 384U * 1024U;
    static_assert(kNicMapUb + kNicMapBytes <= kRouteTileUb);
    // A fixed stride across both policies. Slots 0..3 are indexed by
    // remote quad lane, 4..6 by the unique same-quad sender rotation.
    static constexpr uint32_t kMapStride = 7U;

    // A separate pair of map banks. Members and DIRECT can have the same
    // token and K on different owners and both can be live at the same time.

    static_assert(kControlOffset + kNicMapCtrl + 4U * kMaxWaves * kMapStride * kNicMapBytes <= kScanDataOffset);
    static constexpr uint32_t kRelayFirst = 3U;
    __aicore__ static constexpr bool PackRelay(uint32_t w)
    {
        return w >= kRelayFirst;
    }
    static_assert(kWaveTokens == 64U);
    uint64_t packedRows_ = 0;
    uint32_t packedBase_ = 0;
    bool allPacked_ = true;
    __aicore__ static constexpr uint64_t NicMapOff(uint32_t bank, uint32_t wave, uint32_t producer)
    {
        return kControlOffset + kNicMapCtrl +
               ((bank * kMaxWaves + wave) * kMapStride + (producer & 3U)) * kNicMapBytes;
    }
    __aicore__ inline uint32_t NicBytes(uint32_t slot) const
    {
        return (packedRows_ >> (slot - packedBase_)) & 1ULL ? WaveCodec::wireBytes : kRowBytes;
    }
    template<bool Native = false>
    __aicore__ inline void StagePacked(GlobalTensor<uint16_t>& expert, uint32_t start, uint32_t n,
                                       uint32_t sender, uint32_t stage = 0U, bool append = false,
                                       uint32_t bucket = 0U)
    {
        // The native sender retains its SQ image at low UB addresses. Its
        // peer scan is finished, so reuse only the scan scratch above the list.
        constexpr uint32_t scratch = Native ? kSkewUb : kPayloadUb;
        auto* table = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr()) + start;
        auto map = ub_[scratch + kCodecSlots * kCodecSlotBytes].ReinterpretCast<uint64_t>();
        if (!append) {
            map.SetValue(0U, epoch_);
            for (uint32_t i = 1; i < 12U; ++i) map.SetValue(i, 0ULL);
            packedBase_ = start;
            packedRows_ = 0;
            allPacked_ = true;
        }
        // Issue a second row before consuming the first vector completion.
        // A slot may be reused only after its raw or encoded store has retired.
        for (uint32_t i = 0; i <= n; ++i) {
            if (i < n) {
                const auto slot = i % kCodecSlots;
                const auto ev = static_cast<event_t>(slot);
                auto raw = ub_[scratch + slot * kCodecSlotBytes];
                if (i >= kCodecSlots) WaitFlag<HardEvent::MTE3_MTE2>(ev);
                ReadExpert(raw.ReinterpretCast<uint16_t>(), expert, table[i] >> 12U);
                Fence<HardEvent::MTE2_V>(ev);
                WaveCodec::Encode(reinterpret_cast<__ubuf__ uint8_t*>(raw.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ uint8_t*>(raw[kRowBytes].GetPhyAddr()));
                SetFlag<HardEvent::V_S>(ev);
                SetFlag<HardEvent::V_MTE3>(ev);
            }
            if (i == 0U) continue;
            const uint32_t j = i - 1U;
            const auto slot = j % kCodecSlots;
            const auto ev = static_cast<event_t>(slot);
            auto raw = ub_[scratch + slot * kCodecSlotBytes];
            auto packet = raw[kRowBytes];
            WaitFlag<HardEvent::V_S>(ev);
            const bool packed = WaveCodec::Fits(packet.ReinterpretCast<uint32_t>().GetValue(WaveCodec::body / 4U - 1U));
            const uint32_t key = table[j] & 511U;
            auto bits = map.ReinterpretCast<uint32_t>();
            const uint32_t word = 8U + (key >> 5U);
            bits.SetValue(word, bits.GetValue(word) | (uint32_t(packed) << (key & 31U)));
            if constexpr (!Native) {
                packedRows_ |= uint64_t(packed) << j;
                allPacked_ &= packed;
            }
            auto dst = Gm<uint8_t>(base_ + ExpertStageOff(bank_, sender, (Native ? stage : start) + j), true);
            WaitFlag<HardEvent::V_MTE3>(ev);
            if (packed) DataCopy(dst, packet, WaveCodec::wireBytes);
            else DataCopy(dst, raw, kRowBytes);
            if (j + kCodecSlots < n) SetFlag<HardEvent::MTE3_MTE2>(ev);
        }

    }
    // Freeze W3's producer index before W6 reuses the SQ and UB cache.
    uint32_t firstHead_ = 0;
    __aicore__ inline uint32_t SliceQp(uint32_t peer) const
    {
        return core_ & 1U ? DirectQp<true>(peer) : DirectQp<false>(peer);
    }
    __aicore__ inline void CompleteFirst(uint32_t peer, uint32_t qp)
    {
        static_assert(ACLSHMEMI_K_RDMA_BACKEND == aclshmemi_rdma_backend_t::HNS_1825);
        auto buf32 = ub_[kNicUb].ReinterpretCast<uint32_t>();
        auto buf64 = ub_[kNicUb + UB_ALIGN_SIZE].ReinterpretCast<uint64_t>();
        if (aclshmemi_roce_poll_cq<ACLSHMEMI_K_RDMA_BACKEND>(peer, qp, firstHead_, buf64, buf32, 6U))
            Trap();
    }
    template <bool Previous, bool Ordered = false>
    __aicore__ inline void PostDirect(uint32_t peer, uint32_t sender, uint32_t first,
                                     uint32_t n, uint32_t slot)
    {
        const uint32_t qp = Ordered ? SliceQp(peer) : DirectQp<Previous>(peer);
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(ub_[Previous ? kPreviousUb : kNicUb].GetPhyAddr());
        auto* tasks = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr()) + first;
        aclshmemx_submit_state_t state{};
        // Local symmetric offsets are identical to the original URMA writes.
        // The SIMT builder clones the first length. A mixed bucket uses
        // individual descriptors, still one submit and terminal CQE per SQ.
        if (allPacked_) {
            if (n > 1U) {
                const uint64_t src = base_ + ExpertStageOff(bank_, sender, slot);
                const uint32_t firstRow = tasks[0];
                aclshmemx_roce_qp_put_nbi(
                    reinterpret_cast<__gm__ uint8_t*>(base_ + DirectOff(bank_, (firstRow >> 3U) & 511U, firstRow & 7U)),
                    reinterpret_cast<__gm__ uint8_t*>(src), scratch,
                    NicBytes(slot),
                    peer, qp, 6U, aclshmemx_defer_t(state));
                if (n > 2U) {
                    auto* buf = scratch + 2U * UB_ALIGN_SIZE;
                    auto* cache = aclshmemi_roce_aggregate_cache(buf);
                    const uint64_t dst = reinterpret_cast<uint64_t>(aclshmemi_remote_mr_addr(
                        reinterpret_cast<__gm__ uint8_t*>(base_ + DirectOff(bank_, 0U, 0U)),
                        aclshmemi_get_state()->heap_base, cache->remote_mr_base));
                    Fence<HardEvent::S_V>(EVENT_ID5);
                    asc_vf_call<FillDeferredWrites>(dim3(32), reinterpret_cast<__ubuf__ uint64_t*>(buf),
                                                   tasks, n - 1U, cache->base_head, cache->sq_depth, src, dst);
                    state.pending_count = n - 1U;
                    Fence<HardEvent::V_S>(EVENT_ID5);
                }
            }
        } else {
            for (uint32_t j = 0; j + 1U < n; ++j) {
                const uint32_t row = tasks[j];
                aclshmemx_roce_qp_put_nbi(
                    reinterpret_cast<__gm__ uint8_t*>(base_ + DirectOff(bank_, (row >> 3U) & 511U, row & 7U)),
                    reinterpret_cast<__gm__ uint8_t*>(base_ + ExpertStageOff(bank_, sender, slot + j)),
                    scratch,
                    NicBytes(slot + j),
                    peer, qp, 6U, aclshmemx_defer_t(state));
            }
        }
        // Use the same credit and the existing staging completion fence.
        // All stripes for this writer share one map and one ready signal.
        const uint32_t mapWave = Previous ? SecondNicWave() : FirstNicWave();
        Fence<HardEvent::S_MTE3>(EVENT_ID6);
        if constexpr (Ordered) {
            // Epoch and the low 32 tokens belong to writer 0. Writer 1
            // writes only the high 32 tokens. No bitmap merge or extra copy.
            const uint32_t skip = (core_ & 1U) * 64U;
            DataCopy(Gm<uint64_t>(PeerUrmaBase(peer) + NicMapOff(bank_, mapWave, rank_) + skip, true),
                     ub_[kNicMapUb + skip].ReinterpretCast<uint64_t>(), (skip ? 4U : 8U));
        } else
        DataCopy(Gm<uint64_t>(PeerUrmaBase(peer) + NicMapOff(bank_, mapWave, rank_), true),
                 ub_[kNicMapUb].ReinterpretCast<uint64_t>(), kNicMapBytes / 8U);
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        if constexpr (!Previous && Ordered) {
            if (n > 1U) {
                firstHead_ = aclshmemi_roce_aggregate_cache(scratch + 2U*UB_ALIGN_SIZE)->base_head + n;
            } else {
                auto* info = aclshmemi_qp_info_fetch();
                auto* sq = reinterpret_cast<__gm__ aclshmemi_rdma_sq_ctx*>(
                    info->sq_ptr + (uint64_t(peer)*info->qp_num + qp)*sizeof(aclshmemi_rdma_sq_ctx));
                firstHead_ = aclshmemi_hns_1825_read_u32_gm(sq->head_addr) + 1U;
            }
        }
        const uint32_t last = tasks[n - 1U];
        aclshmemx_roce_qp_put_nbi(
            reinterpret_cast<__gm__ uint8_t*>(base_ + DirectOff(bank_, (last >> 3U) & 511U, last & 7U)),
            reinterpret_cast<__gm__ uint8_t*>(base_ + ExpertStageOff(bank_, sender, slot + n - 1U)),
            scratch,
            NicBytes(slot + n - 1U),
            peer, qp, 6U, aclshmemx_submit_t(state));
    }
    template <bool Previous>
    __aicore__ inline void FinishDirect(uint32_t peer, LocalTensor<uint64_t> marker)
    {
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(ub_[Previous ? kPreviousUb : kNicUb].GetPhyAddr());
        aclshmemx_roce_qp_quiet(peer, DirectQp<Previous>(peer), scratch, 6U);
        // Only the terminal CQE releases this wave. Never infer RoCE
        // completion from the marker on an unrelated URMA queue.
        const uint32_t wave = Previous ? SecondNicWave() : FirstNicWave();
        WriteMarker(marker, PeerUrmaBase(peer) + WaveDirectOff(bank_, rank_, wave), epoch_);
    }
    uint64_t expertBase_;
    uint32_t entryRows_;
    bool selfIndex_;
    uint32_t directStage_;
public:
    __aicore__ Kernel(uint64_t previousEpoch, uint32_t rows) : entryRows_(rows), epoch_(previousEpoch) {}
    __aicore__ static inline void PrefetchEpoch(LocalTensor<uint64_t> dst, GM_ADDR local,
                                                uint32_t rank, uint32_t core)
    {
        // The wave control area uses the unbiased symmetric base.
        const uint64_t base = reinterpret_cast<uint64_t>(local) - uint64_t(rank) * 1024ULL + kUrmaBase;
        DataCopy(dst, Gm<uint64_t>(base + EpochOff(core), true), kLine / sizeof(uint64_t));
    }
    __aicore__ inline void Run(GM_ADDR comm, GM_ADDR expert, GM_ADDR destinations, GM_ADDR plan, GM_ADDR weights,
                               GM_ADDR output, uint32_t ownBs, uint32_t peerBs,
                               uint32_t rowLimit)
    {
        args_ = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(comm);
        rank_ = args_->rank;
        util_set_ffts_config(args_->fftsVal);
        core_ = GetBlockIdx();
        if (core_ >= kCores) {
            PipeBarrier<PIPE_ALL>();
            return;
        }
        // Undo peer_buffer_base()'s per-rank 1024B bias to recover the exact symmetric SHMEM heap base.
        base_ = PeerUrmaBase(rank_);
        ownBs_ = ownBs;
        peerBs_ = peerBs;
        waves_ = Pair8Layout::WaveCount(ownBs);
        directStage_ = (1U << waves_) - 1U;
        rawWeights_ = reinterpret_cast<uint64_t>(weights);
        ub_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, kUbBytes);
        for (uint32_t tile = 0; tile < Pair8Layout::Tiles(kRowHidden); ++tile) {
            column_ = tile * kHidden;
            RunTile(expert, destinations, plan, output, rowLimit);
        }
    }
private:
    __aicore__ inline uint32_t ValidWidth() const
    {
        if constexpr (kRowHidden % kHidden == 0U) return kHidden;
        return kRowHidden - column_ < kHidden ? kRowHidden - column_ : kHidden;
    }
    __aicore__ inline void ReadExpert(LocalTensor<uint16_t> dst, GlobalTensor<uint16_t>& src, uint32_t row)
    {
        DataCopy(dst, src[uint64_t(row) * kRowHidden + column_], ValidWidth());
        if constexpr (kRowHidden % kHidden != 0) {
            if (ValidWidth() < kHidden) {
                Fence<HardEvent::MTE2_V>(EVENT_ID6);
                Duplicate(dst[ValidWidth()].ReinterpretCast<float>(), 0.0f, (kHidden - ValidWidth()) / 2U);
                Fence<HardEvent::V_MTE3>(EVENT_ID6);
            }
        }
    }
    __aicore__ inline void RunTile(GM_ADDR expert, GM_ADDR destinations, GM_ADDR plan,
                                   GM_ADDR output, uint32_t rowLimit)
    {
        selfIndex_ = LocalScanFits(rowLimit);
        expertBase_ = reinterpret_cast<uint64_t>(expert);
        const bool isReducer = (core_ >= 10U && core_ < 42U);
        constexpr uint32_t epochUb = kRedMarkerUb;
        auto m = ub_[isReducer ? epochUb : kMarkerUb].ReinterpretCast<uint64_t>();
        // Each AIV advances its own generation once per launch.
        ++epoch_;
        if (!epoch_) { Trap(); return; }
        bank_ = uint32_t(epoch_ & 1ULL);
        // The row selector uses high UB only. Its V->S event is consumed
        // by the matching writer before the first count read.
        if (selfIndex_) {
            if (core_ < 7U) {
                ScanPeer<0U>(destinations, PeerForSender(core_));
            } else if (FmTailProducer(core_)) {
                ScanPeer<0U>(destinations, PeerForSender(ProducerOwner(core_)));
            } else if (RoceWriter(core_)) {
                const uint32_t peer = PeerForSender((core_ - 42U) >> 1U);
                ScanPeer<3U>(destinations, peer);
            }
        }
        WriteMarker(m, base_ + EpochOff(core_), epoch_);
        if (selfIndex_ && FmTailProducer(core_)) {
            PrepareDirect();
        } else if (core_ >= 42U) {
            RunStage0Stager(expert, destinations, rowLimit);
        } else if (core_ < 7U || core_ == 9U) {
            RunStage0Sender(expert, destinations, rowLimit);
        } else if (core_ == 7U) {
            RunStage1Sender(plan);
        } else if (core_ == 8U) {
            RunCoordinator();
        } else {
            RunReducer(destinations, rowLimit, plan, output);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline uint64_t PeerUrmaBase(uint32_t peer) const
    {
        return reinterpret_cast<uint64_t>(args_->peerMems[peer]) - uint64_t(peer) * 1024ULL + kUrmaBase;
    }
    __aicore__ inline uint32_t SenderQp(uint32_t sender, uint32_t peer) const
    {
        // Distinct indices even on a shared jetty. QP4 returns subtotals.
        return sender < 3U ? 4U + (rank_ ^ peer) : sender - 3U;
    }
    __aicore__ inline uint32_t PeerForSender(uint32_t senderCore) const
    {
        const uint32_t quadBase = rank_ & ~3U;
        const uint32_t quadPos = rank_ & 3U;
        const uint32_t otherQuadBase = quadBase ^ 4U;
        if (senderCore < 3U) return quadBase + ((quadPos + senderCore + 1U) & 3U);
        if (senderCore < 7U) return otherQuadBase + (senderCore - 3U);
        return rank_;
    }
    __aicore__ inline void WaitScanDoneAndReadCounts()
    {
        // Each 64-byte record holds 16 owner counts followed by the epoch at byte 32.
        auto meta = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        const uint64_t metaAddr = base_ + ScanMetaOff(bank_, 0U);
        while (true) {
            ReadGm(meta, metaAddr, kReducers * 64U, true);
            bool ok = true;
            for (uint32_t r = 0; r < kReducers; ++r) {
                if (meta.GetValue(r * 8U + 4U) < epoch_) {
                    ok = false;
                    break;
                }
            }
            if (ok) return;
        }
    }
    __aicore__ inline uint32_t WaitClosCounts(uint32_t peer)
    {
        constexpr uint32_t tmp = kStatusUb + kReducers * 64U;
        static_assert(tmp + kLine <= kWqeScratchUb);
        auto meta = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        auto totals = ub_[tmp].ReinterpretCast<uint32_t>();
        const uint64_t addr = base_ + ScanMetaOff(bank_, 0U);
        uint32_t packed;
        do {
            Fence<HardEvent::S_MTE2>(EVENT_ID6);
            DataCopy(meta, Gm<uint64_t>(addr, true), kReducers * 8U);
            Fence<HardEvent::MTE2_V>(EVENT_ID6);
            asc_vf_call<ReadDirectory>(dim3(32), reinterpret_cast<__ubuf__ const uint64_t*>(meta.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ uint32_t*>(totals.GetPhyAddr()), epoch_, peer);
            Fence<HardEvent::V_S>(EVENT_ID6);
            packed = totals.GetValue(0U);
        } while (packed == 0xFFFFFFFFU);
        return packed;
    }
    __aicore__ inline uint32_t SumOwnerCount(uint32_t owner) const
    {
        auto* meta16 = reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kStatusUb].GetPhyAddr());
        uint32_t sum = 0U;
        for (uint32_t r = 0; r < kReducers; ++r) {
            sum += uint32_t(meta16[r * 32U + owner]);
        }
        return sum;
    }
    // A slice larger than 32 entries exists only in the full directory.
    // Gather each row once in reducer order, then scatter the UB copy.
    __aicore__ inline uint32_t CollectSkewedOwner(
        uint32_t owner, uint32_t phase, uint16_t* head, uint16_t* count, uint32_t totalIn)
    {
        auto* meta = reinterpret_cast<__ubuf__ const uint16_t*>(ub_[kStatusUb].GetPhyAddr());
        auto* compact = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kRouteTileUb].GetPhyAddr());
        auto* scratch = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kSkewUb].GetPhyAddr());
        auto* out = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto tile = ub_[kSizesUb].ReinterpretCast<uint32_t>();
        uint32_t sizes[kMaxWaves]{};
        uint32_t n = 0U;
        for (uint32_t r = 0U; r < kReducers; ++r) {
            const uint32_t c = meta[r * 32U + owner];
            if (n + c > kMaxTokens * kSlots) { Trap(); return 0U; }
            for (uint32_t off = 0U; off < c; off += kScanChunkRows) {
                const uint32_t chunk = c - off < kScanChunkRows ? c - off : kScanChunkRows;
                const __ubuf__ uint32_t* src = compact + r * kScanCompactStride;
                if (c > kScanCompactStride) {
                    ReadGm(tile, base_ + ScanDataOff(bank_, owner, r) + uint64_t(off) * sizeof(uint32_t),
                           ((chunk + 7U) & ~7U) * sizeof(uint32_t), true);
                    src = reinterpret_cast<__ubuf__ const uint32_t*>(tile.GetPhyAddr());
                }
                for (uint32_t i = 0; i < chunk; ++i) {
                    const uint32_t packed = src[i];
                    scratch[n++] = packed;
                    ++sizes[(packed >> 9U) & 7U];
                }
            }
        }
        uint32_t pos[kMaxWaves];
        uint32_t total = totalIn;
        for (uint32_t w = 0; w < kMaxWaves; ++w) {
            pos[w] = total;
            head[2U * w + phase] = uint16_t(total);
            count[2U * w + phase] = uint16_t(sizes[w]);
            total += sizes[w];
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t packed = scratch[i];
            out[pos[(packed >> 9U) & 7U]++] = packed;
        }
        Fence<HardEvent::S_V>(EVENT_ID5);
        return total;
    }
    __aicore__ inline uint32_t WaveOffsets(LocalTensor<uint32_t> sizes, uint32_t phase,
                                          uint16_t* head, uint16_t* count, uint32_t total)
    {
        for (uint32_t w = 0U; w < waves_; ++w) {
            const uint32_t n = sizes.GetValue(w);
            head[2U * w + phase] = uint16_t(total);
            count[2U * w + phase] = uint16_t(n);
            total += n;
        }
        return total;
    }
    __aicore__ inline uint32_t CollectOwnerBuckets(
        uint32_t owner, uint32_t phase, uint16_t* head, uint16_t* count, uint32_t totalIn)
    {
        auto compact = ub_[kRouteTileUb].ReinterpretCast<uint32_t>();
        auto sizes = ub_[kSizesUb].ReinterpretCast<uint32_t>();
        auto* out = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        Fence<HardEvent::S_MTE2>(EVENT_ID6);
        DataCopy(compact, Gm<uint32_t>(base_ + ScanCompactOff(bank_, owner, 0U), true),
                 kReducers * kScanCompactStride);
        Fence<HardEvent::MTE2_V>(EVENT_ID6);
        asc_vf_call<BucketOwner<false>>(dim3(32),
            reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kStatusUb].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(compact.GetPhyAddr()), out + totalIn,
            reinterpret_cast<__ubuf__ uint32_t*>(sizes.GetPhyAddr()), owner, 0U);
        Fence<HardEvent::V_S>(EVENT_ID6);
        if (sizes.GetValue(0U) == 0xFFFFFFFFU) return CollectSkewedOwner(owner, phase, head, count, totalIn);
        return WaveOffsets(sizes, phase, head, count, totalIn);
    }
    __aicore__ inline bool LocalScanFits(uint32_t rowLimit) const
    {
        return entryRows_ && entryRows_ <= kLocalRows && entryRows_ <= rowLimit;
    }
    template <uint32_t Path>
    __aicore__ inline void ScanPeer(GM_ADDR routes, uint32_t peer)
    {
        constexpr uint32_t input = 128U * 1024U;
        constexpr uint32_t slots = 2U * kWaveTokens;
        constexpr uint32_t temp = Path ? kMatchedUb + slots * 4U : kSkewUb;
        static_assert(kLocalRows == 8U * kSliceRows && temp + 4U * kLocalRows <= input);
        static_assert(input + 12U * kLocalRows <= kUbBytes - 512U);
        auto triples = ub_[input].ReinterpretCast<uint32_t>();
        GlobalTensor<uint32_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(routes));
        DataCopyPad(triples, gm, {1U, entryRows_ * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
        if constexpr (Path == 0U) {
            static_assert(kSkewUb + 2U * kMaxMatched <= input && kLocalRows < 65536U);
            // Independent of the input read, no GM clear or remote notification.
            auto slots = ub_[kSkewUb].ReinterpretCast<uint16_t>();
            Duplicate(slots, uint16_t(0), kMaxMatched);
            PipeBarrier<PIPE_V>();
        }
        Fence<HardEvent::MTE2_V>(EVENT_ID6);
        auto* src = reinterpret_cast<__ubuf__ const uint32_t*>(triples.GetPhyAddr());
        auto* output = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        auto* sizes = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kSizesUb].GetPhyAddr());
        if constexpr (Path == 0U) {
            asc_vf_call<IndexPeerSlots>(dim3(256), src,
                reinterpret_cast<__ubuf__ uint16_t*>(ub_[kSkewUb].GetPhyAddr()), output, sizes, peer, entryRows_);
        } else {
                static_assert(temp + 8U*kLocalRows <= input && kScanChunkRows >= 40U);
                asc_vf_call<SelectOrderedRows>(dim3(256), src,
                    reinterpret_cast<__ubuf__ uint32_t*>(ub_[temp].GetPhyAddr()), output, sizes,
                    peer, entryRows_, core_ & 1U);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID6);
    }
    template <bool direct, uint32_t slots = 2U, uint32_t chunkRows = 8U / slots, uint32_t span = 0U>
    __aicore__ inline void CopyMeshWave(GlobalTensor<uint16_t>& expertGm, uint32_t cur, uint32_t end, uint64_t inbox, uint32_t w)
    {
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        static_assert(slots == 2U || slots == 4U);
        // A packed span owns both wave buckets until the final drain.
        static_assert(span <= 2U && (!span || direct));
        static_assert(chunkRows > 0U && slots * chunkRows <= 8U);
        static_assert(kPayloadUb + slots * chunkRows * kRowBytes <= kRouteTileUb);
        uint32_t ping = 0U;
        bool inFlight[slots]{};
        while (cur < end) {
            if (inFlight[ping]) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                inFlight[ping] = false;
            }
            uint32_t expRows[chunkRows];
            uint64_t dsts[chunkRows];
            uint32_t chunk = 0U;
            while (cur < end && chunk < chunkRows) {
                const uint32_t packed = mp[cur];
                expRows[chunk] = packed >> 12U;
                const uint32_t tok = (packed >> 3U) & 511U;
                const uint32_t k = packed & 7U;
                dsts[chunk] = inbox + (direct ? DirectOff(bank_, tok, k) : RelayOff(bank_, tok, k));
                ++chunk;
                ++cur;
            }
            const uint32_t ubBase = kPayloadUb + ping * chunkRows * kRowBytes;
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                ReadExpert(buf, expertGm, expRows[c]);
            }
            SetFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
            WaitFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
            for (uint32_t c = 0; c < chunk; ++c) {
                auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                DataCopy(Gm<uint16_t>(dsts[c], true), buf, kHidden);
            }
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
            inFlight[ping] = true;
            ping = (ping + 1U) & (slots - 1U);
        }
        for (uint32_t p = 0; p < slots; ++p) {
            if (inFlight[p]) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(p));
        }
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        const uint64_t done = direct ? WaveDirectOff(bank_, rank_, w) : WaveRelayOff(bank_, rank_, w);
        if constexpr (span == 2U) {
            // Both buckets have drained, including the case of an empty bucket.
            // Keep the epoch line immutable until both marker writes finish.
            for (uint32_t i = 0; i < 4U; ++i) m.SetValue(i, epoch_);
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            DataCopy(Gm<uint64_t>(inbox + done, true), m, 4U);
            DataCopy(Gm<uint64_t>(inbox + WaveDirectOff(bank_, rank_, w + 1U), true), m, 4U);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
        } else {
            WriteMarker(m, inbox + done, epoch_);
        }
    }
    __aicore__ inline void CopyOddLocalWaves(GM_ADDR expertAddr)
    {
        uint16_t lhead[2U * kMaxWaves], lcount[2U * kMaxWaves];
        CollectOwnerBuckets(rank_, 1U, lhead, lcount, 0U);
        GlobalTensor<uint16_t> expertGm;
        expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
        for (uint32_t w = 1U; w < waves_; w += 2U) {
            const uint32_t b = 2U * w + 1U;
            CopyMeshWave<true, 2U>(expertGm, lhead[b], lhead[b] + lcount[b], base_, w);
        }
    }
    // One producer per RoCE SQ. Source staging slots are private to the
    // producer. The target always uses the original token and top-k position.
    template <bool Later>
    __aicore__ inline void PostSlice(GlobalTensor<uint16_t>& expert, uint32_t peer, uint32_t sender,
                                     uint32_t start, uint32_t n)
    {
        if (n) {
            StagePacked(expert, start, n, sender);
            PostDirect<Later, true>(peer, sender, start, n, start);
        } else {
            // A selected wave can have one empty half. Clear just its own
            // format fragment before publishing the empty completion.
            const uint32_t skip = (core_ & 1U) * 64U;
            auto map = ub_[kNicMapUb + skip].ReinterpretCast<uint64_t>();
            if (!skip) map.SetValue(0U, epoch_);
            for (uint32_t j = 0; j < 4U; ++j) map.SetValue((skip ? 0U : 4U)+j, 0ULL);
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            DataCopy(Gm<uint64_t>(PeerUrmaBase(peer) + NicMapOff(bank_, Later ? kSecondNic : 3,
                     rank_) + skip, true), map, skip ? 4U : 8U);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
        }
    }
    template <bool Later>
    __aicore__ inline void RetireSlice(uint32_t peer, uint32_t qp, uint32_t n, LocalTensor<uint64_t> marker)
    {
        if (n) {
            if constexpr (Later) {
                auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(ub_[kNicUb].GetPhyAddr());
                aclshmemx_roce_qp_quiet(peer, qp, scratch, 6U);
            } else {
                CompleteFirst(peer, qp);
            }
        }
        const uint32_t wave = Later ? kSecondNic : 3;
        const uint64_t flags = PeerUrmaBase(peer) + WaveDirectOff(bank_, 0U, wave);
        const uint32_t line = core_ & 1U ? 8U + (rank_ & 3U) : rank_ & 7U;
        WriteMarker(marker, flags + kLine * line, core_ & 1U ? epoch_ : ~epoch_);
    }
    __aicore__ inline void OrderedRoce(GM_ADDR expertAddr, uint32_t sender, LocalTensor<uint64_t> marker)
    {
        const uint32_t peer = PeerForSender(sender);
        WaitFlag<HardEvent::V_S>(EVENT_ID6);
        auto sizes = ub_[kSizesUb].ReinterpretCast<uint32_t>();
        const uint32_t total = sizes.GetValue(0), both = sizes.GetValue(1);
        if (total > kStageRingRows || !OffloadFirst(peer, both & 65535U)) return;
        const uint32_t owned = sizes.GetValue(2), offset = sizes.GetValue(3);
        const bool second = OffloadPrevious(peer, both >> 16U);
        const uint32_t n3 = owned & 65535U, n6 = second ? owned >> 16U : 0U;
        const uint32_t qp = SliceQp(peer);
        GlobalTensor<uint16_t> expert;
        expert.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
        PostSlice<false>(expert, peer, sender, offset & 65535U, n3);
        if (second) PostSlice<true>(expert, peer, sender, kWaveTokens + (offset >> 16U), n6);
        RetireSlice<false>(peer, qp, n3, marker);
        if (second) RetireSlice<true>(peer, qp, n6, marker);
    }
    template <bool Second>
    __aicore__ inline void RunOffload(GM_ADDR expertAddr, uint32_t sender, LocalTensor<uint64_t> marker,
                                      GM_ADDR routes, uint32_t rowLimit)
    {
        const uint32_t peer = PeerForSender(sender);
        uint32_t start, n;
        if (LocalScanFits(rowLimit)) {
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            auto sizes = ub_[kSizesUb].ReinterpretCast<uint32_t>();
            const uint32_t totals = sizes.GetValue(0U);
            start = Second ? kWaveTokens : 0U;
            n = sizes.GetValue(1U);
            if ((totals & 65535U) > kStageRingRows || !OffloadFirst(peer, totals >> 16U)) return;
            if constexpr (Second) {
                if (!OffloadPrevious(peer, n)) return;
            }
        } else {
            const uint32_t totals = WaitClosCounts(peer);
            const uint32_t relay = totals >> 16U;
            if (relay + (totals & 65535U) > kStageRingRows) return;
            uint16_t head[2U * kMaxWaves], count[2U * kMaxWaves];
            CollectOwnerBuckets(peer, 1U, head, count, relay);
            const uint32_t first = 2U * FirstNicWave() + 1U;
            if (!OffloadFirst(peer, count[first])) return;
            const uint32_t b = Second ? 2U * SecondNicWave() + 1U : first;
            start = head[b];
            n = count[b];
            if constexpr (Second) {
                if (!OffloadPrevious(peer, n)) return;
            }
        }
        GlobalTensor<uint16_t> expert;
        expert.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
        // RoCE has its own scratch. Only doorbell submission consumes the
        // staged GM payload, so deferred descriptor construction can overlap.
        StagePacked(expert, start, n, sender);
        PostDirect<Second>(peer, sender, start, n, start);
        FinishDirect<Second>(peer, marker);
    }
    __aicore__ inline void RunStage0Stager(GM_ADDR expertAddr, GM_ADDR routes, uint32_t rowLimit)
    {
        const uint32_t idx = core_ - 42U;
        const uint32_t senderCore = idx >> 1U;
        const uint32_t myPhase = idx & 1U; // 0 = Relay buckets, 1 = Direct buckets
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        if (core_ == 42U) {
            if (selfIndex_) return;
            // Odd self-DIRECT waves still use this core's private count snapshot.
            WaitScanDoneAndReadCounts();
            CopyOddLocalWaves(expertAddr);
        } else if (RoceWriter(core_)) {
            if (LocalScanFits(rowLimit)) {
                OrderedRoce(expertAddr, senderCore, m);
                return;
            }
            // Oversized expert tables retain the existing directory path.
            if (myPhase) RunOffload<false>(expertAddr, senderCore, m, routes, rowLimit);
            else RunOffload<true>(expertAddr, senderCore, m, routes, rowLimit);
        }
    }
    template <bool Direct>
    __aicore__ inline void SubmitExpertWave(WaveQueue& queue, LocalTensor<uint64_t> marker,
                                           __ubuf__ const uint32_t* rows, uint32_t count,
                                           uint32_t slot, uint32_t w, bool last)
    {
        const uint64_t dst = Direct ? DirectOff(bank_, 0U, 0U) : RelayOff(bank_, 0U, 0U);
        const uint64_t ready = Direct ? WaveDirectOff(bank_, rank_, w) : WaveRelayOff(bank_, rank_, w);
        queue.Experts(rows, count, expertBase_, dst, ready, last);
        queue.Submit();
    }
    static constexpr uint32_t kDirectMapUb = kSkewUb + kCodecSlots * kCodecSlotBytes;
    static_assert(kDirectMapUb + kNicMapBytes <= kUbBytes - 512U);
    static_assert(2U * kWaveTokens + 2U * kMaxWaveWrites <= kStageRingRows);
    __aicore__ inline void StageRaw(GlobalTensor<uint16_t>& expert, __ubuf__ const uint32_t* rows,
                                    uint64_t dst, uint32_t n)
    {
        for (uint32_t i = 0; i < n; ++i) {
            const auto slot = i % kCodecSlots;
            const auto ev = static_cast<event_t>(slot);
            auto raw = ub_[kSkewUb + slot * kCodecSlotBytes].ReinterpretCast<uint16_t>();
            if (i >= kCodecSlots) WaitFlag<HardEvent::MTE3_MTE2>(ev);
            ReadExpert(raw, expert, rows[i] >> 12U);
            Fence<HardEvent::MTE2_MTE3>(ev);
            DataCopy(Gm<uint16_t>(dst + uint64_t(i) * kRowBytes, true), raw, kHidden);
            if (i + kCodecSlots < n) SetFlag<HardEvent::MTE3_MTE2>(ev);
        }
    }
    static constexpr uint32_t kSupplyMap = kNicMapBytes;
    static constexpr uint64_t kJoined = kExpertStageOffset + 2ULL*kExpertStageBankBytes;
    static constexpr uint32_t kJoinedRows = 7U*kWaveTokens;
    static_assert(kJoined + 4ULL*kMaxWaves*kJoinedRows*WaveCodec::wireBytes <= kControlOffset);
    // Short rows go straight to an unused plane after both expert banks.
    // Keep the raw plane and the bank/wave strides for mixed-format waves.
    static constexpr uint64_t kShortDelta =
        kJoined + 4ULL*kMaxWaves*kJoinedRows*WaveCodec::wireBytes - kStageOffset;
    static_assert(kRetOffset + 2ULL*kRetBankBytes + kShortDelta <= kControlOffset);
    static_assert(WaveCodec::wireBytes == 6144U && kRowBytes == 8192U);
    __aicore__ static constexpr uint64_t ShortShift(uint32_t tok)
    {
        return kShortDelta - uint64_t(tok % kWaveTokens) * (kRowBytes - WaveCodec::wireBytes);
    }
    __aicore__ static constexpr bool PlainSubtotal(uint32_t w)
    {
        return false;
    }
    static_assert(kMapStride == 7U && kNicMapBytes == 96U && kJoinedRows < 512U);
    __aicore__ static constexpr uint64_t JoinedOff(uint32_t plane, uint32_t w, uint32_t row)
    {
        return kJoined + uint64_t((plane*kMaxWaves + w)*kJoinedRows + row)*WaveCodec::wireBytes;
    }
    static_assert(kDirectMapUb + kSupplyMap + kLine + kMaxWaveWrites * 32U <= kUbBytes - 512U);
    // Private producer/owner lines in the gap after the four format planes.
    static constexpr uint64_t kFmDone = kControlOffset + 416U * 1024U;
    static_assert(kControlOffset + kNicMapCtrl + 4U*kMaxWaves*kMapStride*kNicMapBytes <= kFmDone);
    // Joined receive planes occupy the old helper arena. Give each native
    // bucket a fixed source slot in its SQ owner's bank after both NIC spans.
    // A bucket with more than 64 rows always reads raw expert GM.
    static_assert((2U + 2U*kMaxWaves)*kWaveTokens <= kStageRingRows);
    __aicore__ static constexpr uint32_t JoinedStageRow(bool relay, uint32_t w)
    {
        return (2U + (relay ? kMaxWaves : 0U) + w)*kWaveTokens;
    }
    static constexpr uint32_t kBuckets = 7U * kMaxWaves
        ;
    static_assert(kFmDone + 2U * kBuckets * kLine <= kScanDataOffset);
    __aicore__ inline uint32_t ProducerIndex(uint32_t owner, uint32_t w) const
    {
        return bank_ * kBuckets + owner * kMaxWaves + w;
    }
    __aicore__ inline uint64_t ProducerSrc(uint32_t owner, uint32_t w) const
    {
        return base_ + ExpertStageOff(bank_, owner % 7U, JoinedStageRow(owner >= 7U, w));
    }
    __aicore__ inline uint64_t ProducerDone(uint32_t owner, uint32_t w) const
    {
        return base_ + kFmDone + uint64_t(ProducerIndex(owner, w)) * kLine;
    }
    __aicore__ inline void PrepareDirect()
    {
        const uint32_t owner = ProducerOwner(core_);
        WaitFlag<HardEvent::V_S>(EVENT_ID6);
        auto sizes = ub_[kSizesUb].ReinterpretCast<uint32_t>();
        auto* rows = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        uint32_t todo = ProducerWaves(owner) & directStage_;
        const uint32_t peer = PeerForSender(owner);
        // Match the sender even if an oversized NIC bucket stays on URMA.
        const bool first = OffloadFirst(peer, sizes.GetValue(FirstNicWave()) >> 16U);
        const bool second = first && OffloadPrevious(peer, sizes.GetValue(SecondNicWave()) >> 16U);
        todo &= ~((uint32_t(first) << FirstNicWave()) | (uint32_t(second) << SecondNicWave()));
        WaveQueue unused;
        while (todo) {
            const uint32_t w = __builtin_ctz(todo);
            todo &= todo - 1U;
            const uint32_t n = sizes.GetValue(w) >> 16U;
            if (!n || n > kWaveTokens) continue;
            Supply<false, true>(unused, rows + (2U*w + 1U)*kMaxWaveWrites, n,
                                ProducerSrc(owner, w), 0U, 0U, w, false);
        }
    }
    template<bool Relay, bool Produce = false, bool Consume = false>
    __aicore__ inline void Supply(WaveQueue& queue, __ubuf__ const uint32_t* rows, uint32_t n,
                                  uint64_t src, uint64_t dst, uint64_t ready, uint32_t w, bool last)
    {
        GlobalTensor<uint16_t> expert;
        expert.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertBase_));
        auto map = ub_[kDirectMapUb].ReinterpretCast<uint64_t>();
        auto* words = reinterpret_cast<__ubuf__ uint32_t*>(map.GetPhyAddr()) + 8U;
        auto* status = reinterpret_cast<__ubuf__ uint16_t*>(ub_[kDirectMapUb + kSupplyMap + kLine].GetPhyAddr());
        const auto remote = NicMapOff(bank_ + (Relay ? 2U : 0U), w, core_ < 3U ? core_ : rank_)
                          + (core_ < 3U ? 4U * kNicMapBytes : 0U);
        const uint64_t target = Produce ? 0ULL : PeerUrmaBase(PeerForSender(core_)) + remote;
        // A private ticket per wave prevents a following encode from changing
        // the source of an outstanding marker copy. Producers never touch SQ UB.
        static_assert(kFinalInputsEnd + kMaxWaves*kLine <= kUbBytes - 512U);
        auto ticket = ub_[Produce ? kFinalInputsEnd + w*kLine : kDirectMapUb + kSupplyMap].ReinterpretCast<uint64_t>();
        uint64_t mask = 0;
        if constexpr (!Produce) {
        const uint32_t writer = core_ < 3U ? core_ + 4U : rank_ & 3U;
        queue.Join(n, src, JoinedOff(bank_ + (Relay ? 2U : 0U), w, writer*kWaveTokens), ready, last);
        }
        // The empty-wave case still has one SO descriptor and an empty map.
        uint32_t begin = 0U;
        do {
            const uint32_t end = n;
            if constexpr (Consume) {
                const uint64_t addr = ProducerDone(core_ + (Relay ? 7U : 0U), w);
                do {
                    ReadGm(ticket, addr, kLine);
                } while (ticket.GetValue(0U) != epoch_);
                mask = ticket.GetValue(1U);
            } else if (n <= kWaveTokens)
            for (uint32_t i = begin; i <= end; ++i) {
                if (i < end) {
                    const auto slot = i % kCodecSlots;
                    const auto ev = static_cast<event_t>(slot);
                    auto raw = ub_[kSkewUb + slot * kCodecSlotBytes];
                    if (i - begin >= kCodecSlots) {
                        WaitFlag<HardEvent::MTE3_MTE2>(ev);
                    }
                    ReadExpert(raw.ReinterpretCast<uint16_t>(), expert, rows[i] >> 12U);
                    Fence<HardEvent::MTE2_V>(ev);
                    auto* in = reinterpret_cast<__ubuf__ uint8_t*>(raw.GetPhyAddr());
                    WaveCodec::Encode<true>(in, in + kRowBytes, reinterpret_cast<__ubuf__ uint32_t*>(status) + 8U*i);
                    SetFlag<HardEvent::V_MTE3>(ev);
                }
                if (i == begin) continue;
                const uint32_t j = i - 1U;
                const auto slot = j % kCodecSlots;
                const auto ev = static_cast<event_t>(slot);
                auto raw = ub_[kSkewUb + slot * kCodecSlotBytes];
                auto packet = raw[kRowBytes];
                auto gm = Gm<uint8_t>(src + uint64_t(j)*WaveCodec::wireBytes, true);
                WaitFlag<HardEvent::V_MTE3>(ev);
                DataCopy(gm, packet, WaveCodec::wireBytes);
                if (j + kCodecSlots < end) SetFlag<HardEvent::MTE3_MTE2>(ev);
            }
            if constexpr (!Produce)
            Duplicate(map.ReinterpretCast<uint32_t>()[8U], 0U, 16U);
            // Status lines, format table and speculative SQ image share V.
            PipeBarrier<PIPE_V>();
            if constexpr (Produce) {
                asc_vf_call<PackFmStatus>(dim3(32), reinterpret_cast<__ubuf__ uint64_t*>(ticket.GetPhyAddr()),
                                          status, n, epoch_);
                // Complete the staged writes before publishing the local mask.
                Fence<HardEvent::V_MTE3>(EVENT_ID6);
                Fence<HardEvent::MTE3_S>(EVENT_ID6);
                if constexpr (Relay) {
                    DataCopy(Gm<uint64_t>(ProducerDone(7U + (core_ - 10U) % 7U, w), true), ticket, 4U);
                    return;
                }
                DataCopy(Gm<uint64_t>(ProducerDone(ProducerOwner(core_), w), true), ticket, 4U);
                return;
            }
            queue.ResolveJoin<Consume>(rows, status, words, expertBase_, dst, ready, n, epoch_, mask);
            Fence<HardEvent::V_MTE3>(EVENT_ID6);
            DataCopy(Gm<uint64_t>(target, true), map, kSupplyMap / 8U);
            // Only the count crosses to S. The map and data copies are
            // already in flight. Post waits for the SQ copy before ringing.
            Fence<HardEvent::V_S>(EVENT_ID5);
            const uint32_t joined = words[16U];
            queue.PostJoined(n, joined);
            begin = end;
        } while (begin < n);
    }
    template<bool Relay = false>
    __aicore__ inline void StageNativeWave(WaveQueue& queue, uint32_t start, uint32_t n,
                                          uint32_t w, uint32_t stage, bool last = false)
    {
        stage = JoinedStageRow(Relay, w);
        const uint64_t src = base_ + ExpertStageOff(bank_, core_, stage);
        const uint64_t dst = Relay ? RelayOff(bank_, 0U, 0U) : DirectOff(bank_, 0U, 0U);
        const uint64_t ready = Relay ? WaveRelayOff(bank_, rank_, w) : WaveDirectOff(bank_, rank_, w);
        auto* rows = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr()) + start;
        Supply<Relay>(queue, rows, n, src, dst, ready, w, last);
    }
    __aicore__ inline void SubmitMemberOrder(WaveQueue& queue, LocalTensor<uint64_t> marker,
                                             __ubuf__ const uint32_t* rows, const uint16_t* head,
                                             const uint16_t* count, bool moved, bool second)
    {
        // Omit just the buckets already submitted by the RoCE writers.
        const uint32_t skip = (uint32_t(moved) << 3) | (uint32_t(second) << kSecondNic);
        // Signal the last native marker, including an empty terminal bucket.
        // Empty or skewed NIC buckets stay native on this peer only.
        const uint32_t lastNative = waves_ - 1U - uint32_t(second && waves_ == kSecondNic + 1U);
        // RoCE owns the first two 64-row spans. Append in SQ order and
        // keep staged rows live until the signalled last DIRECT wave.
        uint32_t stage = 2U * kWaveTokens;
        const uint32_t selected = selfIndex_ ? directStage_ : 0U;
        for (uint32_t w = 1U; w < MemberWaves(); ++w) {
            const uint32_t b = 2U * w;
            auto& memberSq = queue;
            // Leave the two NIC spans untouched. On skew, a whole bucket
            // that would overrun this bank stays raw with no current map.
            if (selfIndex_ && PackRelay(w)
                && stage + count[b] <= kStageRingRows
                ) {
                const uint32_t n = count[b];
                StageNativeWave<true>(memberSq, head[b], n, w, stage);
                stage += n;
                continue;
            }
            SubmitExpertWave<false>(memberSq, marker, rows + head[b], count[b], head[b], w, false);
        }
        for (uint32_t w = 0U; w < waves_; ++w) {
            const uint32_t b = 2U * w;
            if ((skip >> w) & 1U) continue;
            auto& directSq = queue;
            const bool signal = w == lastNative;
            // A skewed bucket can exceed its staging allocation. Use raw GM then.
            // Its map is absent for this epoch, so no stale mask is consumed.
            const uint32_t n = count[b + 1U];
            if (((selected >> w) & 1U) && (stage + n <= kStageRingRows)) {
                if (((ProducerWaves(core_) >> w) & 1U) && n && n <= kWaveTokens) {
                    const auto src = ProducerSrc(core_, w);
                    Supply<false, false, true>(directSq, rows + head[b + 1U], n, src, DirectOff(bank_, 0U, 0U),
                                               WaveDirectOff(bank_, rank_, w), w, signal);
                    continue;
                }
                StageNativeWave(directSq, head[b + 1U], n, w, stage, signal);
                stage += n;
                continue;
            }
            SubmitExpertWave<true>(directSq, marker, rows + head[b + 1U], count[b + 1U], head[b + 1U], w, signal);
        }
    }
    __aicore__ inline void RunStage0Sender(GM_ADDR expertAddr, GM_ADDR routes, uint32_t rowLimit)
    {
        const bool isLocal = (core_ == 9U);
        const uint32_t myPeer = PeerForSender(core_);
        const uint32_t qp = SenderQp(core_, myPeer);
        const uint32_t relayOwner = myPeer ^ 8U;
        const uint32_t directOwner = myPeer;
        uint16_t head[2U * kMaxWaves];
        uint16_t count[2U * kMaxWaves];
        uint32_t relayTotal, directTotal = 0U;
        if (isLocal && selfIndex_) return;
        const bool localPeer = selfIndex_;
        WaveQueue queue;
        uint32_t sqSlot = 0U;
        if (localPeer) {
            // The epoch read (low UB) and header writes (WQE scratch) do
            // not alias the slot index. No post before both gates complete.
            sqSlot = queue.Init<true>(base_, base_ + EpochSrcOff(core_), myPeer, qp, ub_[kWqeScratchUb], 0U);
            WaitFlag<HardEvent::V_S>(EVENT_ID6);
            auto sizes = ub_[kSizesUb].ReinterpretCast<uint32_t>();
            uint32_t totals = 0U;
#pragma unroll
            for (uint32_t w = 0; w < kMaxWaves; ++w) {
                const uint32_t pair = sizes.GetValue(w);
                totals += pair;
                head[2U * w] = uint16_t(2U * w * kWaveTokens * kSlots);
                head[2U * w + 1U] = uint16_t((2U * w + 1U) * kWaveTokens * kSlots);
                count[2U * w] = uint16_t(pair);
                count[2U * w + 1U] = uint16_t(pair >> 16U);
            }
            relayTotal = totals & 65535U;
            directTotal = totals >> 16U;
        } else {
            if (!isLocal) {
                const uint32_t counts = WaitClosCounts(myPeer);
                directTotal = counts & 65535U;
            } else {
                WaitScanDoneAndReadCounts();
                directTotal = SumOwnerCount(directOwner);
            }
            relayTotal = CollectOwnerBuckets(relayOwner, 0U, head, count, 0U);
        }
        const uint32_t total = relayTotal + directTotal;
        auto* mp = reinterpret_cast<__ubuf__ const uint32_t*>(ub_[kMatchedUb].GetPhyAddr());
        GlobalTensor<uint16_t> expertGm;
        expertGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr));
        if (isLocal) {
            auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
            // A private index already contains both phases and all waves.
            const bool split = !selfIndex_;
            constexpr uint32_t phases = 2U;
            for (uint32_t phase = 0; phase < phases; ++phase) {
                if (split && phase == 1U) {
                    CollectOwnerBuckets(directOwner, 1U, head, count, relayTotal);
                }
                const uint32_t wStep = (split && phase == 1U) ? 2U : 1U;
                for (uint32_t w = 0; w < (phase ? waves_ : MemberWaves()); w += wStep) {
                    uint32_t cur = head[2U * w + phase];
                    const uint32_t end = cur + count[2U * w + phase];
                    uint32_t ping = 0U;
                    bool inFlight[2]{false, false};
                    while (cur < end) {
                        if (inFlight[ping]) {
                            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                            inFlight[ping] = false;
                        }
                        uint32_t expRows[4];
                        uint64_t dsts[4];
                        uint32_t chunk = 0U;
                        while (cur < end && chunk < 4U) {
                            const uint32_t packed = mp[cur];
                            expRows[chunk] = packed >> 12U;
                            const uint32_t tok = (packed >> 3U) & 511U;
                            const uint32_t k = packed & 7U;
                            dsts[chunk] = base_ + (phase == 0U ? RelayOff(bank_, tok, k) : DirectOff(bank_, tok, k));
                            ++chunk;
                            ++cur;
                        }
                        const uint32_t ubBase = kPayloadUb + ping * 4U * kRowBytes;
                        for (uint32_t c = 0; c < chunk; ++c) {
                            auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                            ReadExpert(buf, expertGm, expRows[c]);
                        }
                        SetFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
                        WaitFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(ping));
                        for (uint32_t c = 0; c < chunk; ++c) {
                            auto buf = ub_[ubBase + c * kRowBytes].ReinterpretCast<uint16_t>();
                            DataCopy(Gm<uint16_t>(dsts[c], true), buf, kHidden);
                        }
                        SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(ping));
                        inFlight[ping] = true;
                        ping ^= 1U;
                    }
                    for (uint32_t p = 0; p < 2U; ++p) {
                        if (inFlight[p]) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(p));
                    }
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                    const uint64_t wOff = (phase == 0U) ? WaveRelayOff(bank_, rank_, w) : WaveDirectOff(bank_, rank_, w);
                    WriteMarker(m, base_ + wOff, epoch_);
                }
            }
            return;
        }
        // URMA Stage-0 sender (core 0..6)
        expertBase_ = reinterpret_cast<uint64_t>(expertAddr);
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        if (total <= kStageRingRows) {
            if (localPeer) queue.Reserve(sqSlot, total + 2U * waves_);
            else
                queue.Init(base_, base_ + EpochSrcOff(core_), myPeer, qp, ub_[kWqeScratchUb], total + 2U * waves_);
            queue.Experts(mp + head[0], count[0], expertBase_, RelayOff(bank_, 0U, 0U),
                          WaveRelayOff(bank_, rank_, 0U), false);
            queue.Submit();
            if (!localPeer)
                CollectOwnerBuckets(directOwner, 1U, head, count, relayTotal);
            const bool moved = OffloadFirst(myPeer, count[2U * FirstNicWave() + 1U]);
            const bool second = moved && OffloadPrevious(myPeer, count[2U * SecondNicWave() + 1U]);
            const bool sendSecond = second;
            SubmitMemberOrder(queue, m, mp, head, count, moved, sendSecond);
            queue.Complete();
        } else {
            // A skewed owner can exceed the SQ reservation for one wave batch.
            UrmaBatch batch;
            batch.Init(base_, rank_, core_, qp, ub_[kWqeScratchUb]);
            if (!localPeer)
                CollectOwnerBuckets(directOwner, 1U, head, count, relayTotal);
            constexpr uint32_t phases = 2U;
            for (uint32_t phase = 0; phase < phases; ++phase) {
                for (uint32_t w = 0; w < (phase ? waves_ : MemberWaves()); ++w) {
                    uint32_t cur = head[2U * w + phase];
                    const uint32_t end = cur + count[2U * w + phase];
                    while (cur < end) {
                        const uint32_t packed = mp[cur++];
                        const uint32_t tok = (packed >> 3U) & 511U;
                        const uint32_t k = packed & 7U;
                        const uint64_t dst = phase ? DirectOff(bank_, tok, k) : RelayOff(bank_, tok, k);
                        batch.EnqueuePut(myPeer, dst, expertBase_ + uint64_t(packed >> 12U) * kRowBytes, kRowBytes);
                    }
                    const uint64_t wOff = (phase == 0U) ? WaveRelayOff(bank_, rank_, w) : WaveDirectOff(bank_, rank_, w);
                    batch.PublishWave(myPeer, wOff);
                }
            }
            batch.QuietAll();
        }
    }
    uint64_t rawWeights_;
    // Core 7 owns the paired return SQ. Its output staging UB is idle until
    // the first subtotal. Keep both banks independent of D7 and of SQ4.
    static constexpr uint32_t kRouteTokens = kMaxTokens;
    static constexpr uint32_t kRouteIds = kRouteTokens * 16U;
    static constexpr uint32_t kRouteHead = kRouteIds;
    static constexpr uint32_t kRouteWords = kRouteHead + kRouteTokens * kSlots;
    static constexpr uint32_t kRouteUb = 32U << 10U;
    static constexpr uint64_t kRouteBase = kControlOffset + (1536ULL << 10U);
    static constexpr uint64_t kRouteStride = 64U << 10U;
    static constexpr uint64_t kRouteReady = kControlOffset + kWaveStage1Ctrl + 2U*kMaxWaves*kLine;
    static_assert(kRouteBase + 2U*kRouteStride <= kScanDataOffset && kRouteWords*4U <= kRouteStride);
    static_assert(kRouteReady + 2U*kLine <= kControlOffset + kPartialDoneCtrl);
    static_assert(kRouteUb + (kRouteIds + kRouteWords)*4U <= kUbBytes - 512U);
    static_assert(kRedAccumUb + 2048U <= kPayloadUb);
    __aicore__ inline uint64_t RouteOff() const { return kRouteBase + bank_*kRouteStride; }
    __aicore__ inline void PublishRoutes(GM_ADDR ids, LocalTensor<uint64_t> marker)
    {
        const uint64_t dst = PeerUrmaBase(rank_ ^ 8U);
        auto raw = ub_[kRouteUb].ReinterpretCast<uint32_t>();
        const uint32_t head = ownBs_ * 16U;
        DataCopy(raw, Gm<uint32_t>(reinterpret_cast<uint64_t>(ids)), head);
        auto wire = raw;
        DataCopy(wire[head], Gm<uint32_t>(rawWeights_), ownBs_ * kSlots);
        Fence<HardEvent::MTE2_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint32_t>(dst + RouteOff(), true), wire, head + ownBs_ * kSlots);
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
        WriteMarker(marker, dst + kRouteReady + bank_*kLine, epoch_);
    }
    __aicore__ inline void WaitRoutes(LocalTensor<uint64_t> marker)
    {
        do {
            ReadGm(marker, base_ + kRouteReady + bank_*kLine, kLine);
        } while (marker.GetValue(0U) < epoch_);
    }
    static_assert(kRelayFirst <= 3U && kRedOutUb + 8U * kLine <= kRedMarkerUb);
    // At most eight strictly growing updates per raw wave. A new immutable
    // source slice lets MTE3 stream all replicas without a drain on reuse.
    static_assert(kRouteTileUb + 8U*kRelayFirst*kReducers*kLine <= kUbBytes - 512U);
    static_assert(kWaveRelayReadyCtrl + kReducers*kReplicaStride <= kWaveFinalReadyCtrl);
    __aicore__ inline void FanoutPeers(uint32_t w, uint32_t bits, uint32_t update)
    {
        const uint32_t offset = kRouteTileUb + (8U*w + update)*kReducers*kLine;
        auto lines = ub_[offset].ReinterpretCast<uint64_t>();
        asc_vf_call<FillPeerReplicas>(dim3(32), reinterpret_cast<__ubuf__ uint64_t*>(lines.GetPhyAddr()),
                                      epoch_, bits);
        Fence<HardEvent::V_MTE3>(EVENT_ID6);
        DataCopy(Gm<uint64_t>(base_ + WaveRelayReadyOff(bank_, w, 0U), true), lines,
                 DataCopyParams{kReducers, 1U, 0U, uint16_t(kReplicaStride/kLine - 1U)});
    }
    __aicore__ inline uint32_t RequiredPeers(LocalTensor<int32_t> plans, uint32_t w)
    {
        auto pair = plans[2U * w * kPlanWords].ReinterpretCast<uint32_t>();
        const uint32_t need = pair.GetValue(1U) | (pair.GetValue(kPlanWords + 1U) << 8U);
        return selfIndex_ ? need & ~(0x101U << (rank_ & 7U)) : need;
    }
    __aicore__ inline uint32_t ProbePeerPair(uint32_t w, uint32_t pending, uint32_t& missing)
    {
        // One snapshot covers both tokens. Revisit only outstanding senders.
        // No final output aliases the scratch while this core polls.
        if (missing) {
            auto flags = ub_[kRedOutUb].ReinterpretCast<uint64_t>();
            ReadGm(flags, base_ + WaveRelayReadyOff(bank_, w, core_-10U), kLine);
            if (flags.GetValue(0U) == epoch_) missing &= ~(uint32_t(flags.GetValue(1U)) * 0x101U);
        }
        return pending & (uint32_t(!(missing & 255U)) | (uint32_t(!(missing >> 8U)) << 1U));
    }
    __aicore__ inline void ReadRouteSlices(uint32_t r, GM_ADDR ids, LocalTensor<uint64_t> marker)
    {
        // Each side reserves sixteen records. Only read the live prefix.
        const uint16_t count = (ownBs_ + kReducers - 1U - r) / kReducers;
        auto tmp = ub_[kRedAccumUb].ReinterpretCast<uint32_t>();
        auto local = ub_[kLocalPlanUb].ReinterpretCast<uint32_t>();
        auto peer = ub_[kPeerPlanUb].ReinterpretCast<uint32_t>();
        DataCopy(tmp, Gm<uint32_t>(reinterpret_cast<uint64_t>(ids) + r * 64U), DataCopyParams{count, 2, 62, 0});
        DataCopy(local[8U], Gm<uint32_t>(rawWeights_ + r * kLine), DataCopyParams{count, 1, 31, 1});
        WaitRoutes(marker);
        const uint64_t src = base_ + RouteOff();
        DataCopy(tmp[256U], Gm<uint32_t>(src + r * 64U, true), DataCopyParams{count, 2, 62, 0});
        DataCopy(peer[8U], Gm<uint32_t>(src + peerBs_ * 64U + r * kLine, true), DataCopyParams{count, 1, 31, 1});
        Fence<HardEvent::MTE2_V>(EVENT_ID6);
        asc_vf_call<DecodeOwnerSlots>(dim3(32), reinterpret_cast<__ubuf__ const uint32_t*>(tmp.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ uint32_t*>(local.GetPhyAddr()), rank_, count);
        Fence<HardEvent::V_S>(EVENT_ID6);
    }
    __aicore__ inline void RunStage1Sender(GM_ADDR planAddr)
    {
        const uint32_t partner = rank_ ^ 8U;
        PublishRoutes(planAddr, ub_[kMarkerUb].ReinterpretCast<uint64_t>());
        constexpr uint32_t qp = 4U;
        WaveQueue primary;
        primary.Init(base_, base_ + EpochSrcOff(core_), partner, qp, ub_[kReturnWqeUb], peerBs_ + waves_);
        WaitRoutes(ub_[kMarkerUb].ReinterpretCast<uint64_t>());
        auto plansGm = Gm<int32_t>(base_ + RouteOff(), true);
        auto planBuf = ub_[kStage1PlanUb].ReinterpretCast<uint32_t>();
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        for (uint32_t w = 0; w < MemberWaves(); ++w) {
            auto& queue = primary;
            const bool last = w + 1U == MemberWaves();
            const uint32_t t0 = w * kWaveTokens;
            const uint32_t left = peerBs_ - t0;
            const uint32_t n = left < kWaveTokens ? left : kWaveTokens;
            Fence<HardEvent::S_MTE2>(EVENT_ID6);
            DataCopy(planBuf.ReinterpretCast<int32_t>(), plansGm[t0 * 16U], n * 16U);
            const uint32_t active = queue.Returns(planBuf, n, base_ + StageOff(bank_, t0), RetOff(bank_, t0),
                                                  WaveStage1Off(bank_, w), last,
                                                    base_ + PartialWaveReadyOff(bank_, w),
                                                    uint32_t(PlainSubtotal(w)), kShortDelta);
            const uint64_t readyAddr = base_ + PartialWaveReadyOff(bank_, w);
            do {
                ReadGm(m, readyAddr, kLine, true);
            } while (m.GetValue(0U) < epoch_);
            const uint64_t raw = m.GetValue(1U);
            if (!PlainSubtotal(w) && raw)
                queue.RepairReturns(raw, active, base_ + StageOff(bank_, t0), RetOff(bank_, t0), kShortDelta);
            queue.SubmitReturns();
        }
        primary.Complete();
    }
    // The ordered URMA marker already contains epoch and raw-row bits. Give
    // each received wave its own line, separate from the outbound wave masks.
    static constexpr uint32_t kReturnMapUb = kPayloadUb + kMaxWaves * kLine;
    static_assert(kReturnMapUb + kMaxWaves * kLine <= kRouteTileUb);
    // The coordinator publishes a separate line per reducer.
    static constexpr uint32_t kFoldUb = kReturnMapUb + kMaxWaves * kLine;
    static constexpr uint32_t kFoldGroupBytes = kReducers*kLine;
    static_assert(kWaveRelayReadyCtrl + kReducers*kReplicaStride <= kWaveFinalReadyCtrl);
    static_assert(kWaveFinalReadyCtrl + kReducers*kReplicaStride <= kStageReadyCtrl);
    static constexpr uint32_t kFoldReadUb = kFoldUb + 2U * kMaxWaves * kFoldGroupBytes;
    static_assert(kFoldReadUb + kMapStride * kNicMapBytes <= kRouteTileUb);
    static_assert(kReducers == 32U && kSlots == 8U);
    template<bool Relay = false>
    __aicore__ inline void PublishFormatWave(uint32_t w, uint64_t raw)
    {
        // RoCE and native Clos have disjoint writers per source slot.
        // On NIC waves the other Clos and FM producers still own their slots.
        constexpr uint32_t peers = kMapStride;
        const uint32_t first = peers == 2U ? (rank_ & 2U) : 0U;
        const uint32_t index = w + (Relay ? kMaxWaves : 0U);
        // Disjoint input slices avoid an extra V -> MTE2 handshake on reuse.
        constexpr uint32_t bytes = kMapStride*kNicMapBytes;
        constexpr uint32_t keyUb = kFoldReadUb + 2U*kMaxWaves*bytes;
        static_assert(keyUb + kMaxWaveWrites*2U <= kRouteTileUb);
        auto maps = ub_[kFoldReadUb + index*bytes].ReinterpretCast<uint64_t>();
        auto lines = ub_[kFoldUb + index * kFoldGroupBytes].ReinterpretCast<uint64_t>();
        const uint64_t src = base_ + NicMapOff(bank_ + (Relay ? 2U : 0U), w, first);
        DataCopy(maps, Gm<uint64_t>(src, true), bytes/8U);
        Fence<HardEvent::MTE2_V>(EVENT_ID6);
        asc_vf_call<FoldJoined>(dim3(256), reinterpret_cast<__ubuf__ uint16_t*>(ub_[keyUb].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint64_t*>(lines.GetPhyAddr()),
            reinterpret_cast<__ubuf__ const uint64_t*>(maps.GetPhyAddr()), epoch_, raw);
        Fence<HardEvent::V_MTE3>(EVENT_ID6);
        const auto dst = Relay ? WaveRelayReadyOff(bank_, w, 0U) : WaveFinalReadyOff(bank_, w, 0U);
        DataCopy(Gm<uint64_t>(base_ + dst, true), lines,
                 DataCopyParams{kReducers, 1U, 0U, uint16_t(kReplicaStride/kLine - 1U)});
    }
    // URMA and unsplit fallback publish epoch. A split first half publishes
    // its complement so a stale line from either bank cannot release W3/W6.
    __aicore__ inline bool SliceReady(LocalTensor<uint64_t>& snapshot, uint32_t offset, uint32_t i)
    {
        const uint64_t first = snapshot.GetValue(offset + 4U*i);
        return first == epoch_ || (first == ~epoch_ && snapshot.GetValue(offset + 4U*(8U + (i & 3U))) == epoch_);
    }
    __aicore__ inline void PublishFinalWave(uint32_t w)
    {
        auto line = ub_[kReturnMapUb + w * kLine].ReinterpretCast<uint64_t>();
        PublishFormatWave(w, line.GetValue(1U));
    }
    __aicore__ inline void RunCoordinator()
    {
        constexpr uint32_t words = kLine / sizeof(uint64_t);
        constexpr uint32_t direct = (17U + kReducers) * words;
        static_assert(kStatusUb + (29U+kReducers)*kLine <= kWqeScratchUb);
        constexpr uint32_t partial = 17U * words;
        static_assert(kStatusUb + (17U + kReducers) * kLine <= kWqeScratchUb);
        auto st = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        const uint32_t halfBase = rank_ & ~7U;
        uint32_t relayW = 0U, directW = 0U;
        FinalCursor directCursor;
        uint32_t announced = 0U, updates = 0U;
        uint32_t stage1W = 0U, partialW = 0U;
        uint32_t& nativeW = directW;
        while (relayW < MemberWaves() || directW < waves_ || stage1W < waves_ || partialW < MemberWaves()) {
            const uint32_t subtotal = (kReturnMapUb - kStatusUb) / sizeof(uint64_t) + stage1W * words;
            {
                // Read each live cursor once. A later arrival is picked up on
                // retry. No cursor advances before its own epoch is visible.
                Fence<HardEvent::S_MTE2>(EVENT_ID6);
                if (relayW < MemberWaves())
                    DataCopy(st, Gm<uint64_t>(base_ + WaveRelayOff(bank_, halfBase, relayW)), 8U * words);
                if (nativeW < waves_)
                    DataCopy(st[direct], Gm<uint64_t>(base_ + WaveDirectOff(bank_, halfBase, nativeW)),
                             (NicWave(nativeW) ? 12U : 8U) * words);
                if (stage1W < waves_)
                    DataCopy(st[subtotal], Gm<uint64_t>(base_ + WaveStage1Off(bank_, stage1W)), words);
                if (partialW < MemberWaves())
                    DataCopy(st[partial], Gm<uint64_t>(base_ + PartialDoneOff(bank_, 0U, partialW)), kReducers * words);
                Fence<HardEvent::MTE2_S>(EVENT_ID6);
            }
            if (relayW < MemberWaves()) {
                bool ok = true;
                if (relayW < kRelayFirst) {
                    const uint32_t self = uint32_t(selfIndex_) << (rank_ & 7U);
                    uint32_t bits = announced;
#pragma unroll
                    for (uint32_t i = 0; i < 8U; ++i)
                        bits |= uint32_t(st.GetValue(i*4U) == epoch_) << i;
                    bits &= ~self;
                    if (bits != announced) {
                        FanoutPeers(relayW, bits, updates++);
                        announced = bits;
                    }
                    ok = (bits | self) == 255U;
                    if (ok) announced = updates = 0U;
                } else
                // A local row is immutable expert input, never a pending inbox copy.
                for (uint32_t j = uint32_t(selfIndex_); j < 8U; ++j) {
                    const uint32_t i = j ^ (rank_ & 7U);
                    if (st.GetValue(i * (kLine / sizeof(uint64_t))) < epoch_) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    if (PackRelay(relayW)) PublishFormatWave<true>(relayW, 0U);
                    ++relayW;
                }
            }
            if (nativeW < waves_) {
                bool ok = true;
                // A local row is immutable expert input, never a pending inbox copy.
                for (uint32_t j = uint32_t(selfIndex_); j < 8U; ++j) {
                    const uint32_t i = j ^ (rank_ & 7U);
                    if (!SliceReady(st, direct, i)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    if (directW < stage1W) PublishFinalWave(directW);
                    directCursor.Done(directW);
                } else {
                    // Never advance past the subtotal cursor. This keeps the
                    // unchanged stage1W < directW publication test valid.
                    directCursor.Miss(directW, stage1W);
                }
            }
            if (stage1W < waves_) {
                if (st.GetValue(subtotal) >= epoch_) {
                    if (stage1W < directW) PublishFinalWave(stage1W);
                    ++stage1W;
                }
            }
            if (partialW < MemberWaves()) {
                bool ok = true;
                uint64_t exceptions = 0;
                for (uint32_t r = 0; r < kReducers; ++r) {
                    if (st.GetValue(partial + r * words) < epoch_) { ok = false; break; }
                    exceptions |= st.GetValue(partial + r * words + 1U);
                }
                if (ok) {
                    // One distinct UB line per wave. The next iteration can
                    // start without draining this store.
                    auto line = ub_[kPayloadUb + partialW * kLine].ReinterpretCast<uint64_t>();
                    line.SetValue(0U, epoch_);
                    line.SetValue(1U, exceptions);
                    line.SetValue(2U, 0);
                    line.SetValue(3U, 0);
                    Fence<HardEvent::S_MTE3>(EVENT_ID6);
                    DataCopy(Gm<uint64_t>(base_ + PartialWaveReadyOff(bank_, partialW), true), line, 4U);
                    ++partialW;
                }
            }
        }
    }
    static constexpr uint32_t kSelfRowsUb = kPeerPlanUb + kPlanSliceBytes;
    static constexpr uint32_t kPlaneRows = kSlots * (kMaxTokens / kReducers);
    static_assert(kSelfRowsUb + 2U * kPlaneRows * sizeof(uint16_t) <= kFinalInputsUb);
    static_assert(kFinalInputsUb + kLocalRows * 12U <= kUbBytes - 512U);
    __aicore__ inline void PrepareLocalRows(GM_ADDR routes, uint32_t lane)
    {
        auto input = ub_[kFinalInputsUb].ReinterpretCast<uint32_t>();
        auto index = ub_[kSelfRowsUb].ReinterpretCast<uint16_t>();
        GlobalTensor<uint32_t> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(routes));
        DataCopyPad(input, gm, {1U, entryRows_ * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
        Duplicate(index, uint16_t(0), 2U * kPlaneRows);
        PipeBarrier<PIPE_V>();
        Fence<HardEvent::MTE2_V>(EVENT_ID6);
        asc_vf_call<IndexLocalRows>(dim3(256), reinterpret_cast<__ubuf__ const uint32_t*>(input.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()), rank_, lane, entryRows_);
        Fence<HardEvent::V_S>(EVENT_ID6);
    }
    template <bool Partial>
    __aicore__ inline uint64_t LocalOrInbox(uint64_t inbox, uint32_t tok, uint32_t k)
    {
        if (!Partial || PackRelay(tok / kWaveTokens)) {
            const uint32_t halfId = (tok >> 5U) & 1U;
            const uint32_t hi = ub_[kRedMarkerUb].GetValue(8U + halfId);
            const uint32_t lo = ub_[kRedMarkerUb].GetValue(16U + halfId*8U + k);
            const uint32_t key = lo | (((hi >> k) & 1U) << 8U);
            if (key) return base_ + JoinedOff(bank_ + (Partial ? 2U : 0U), tok/kWaveTokens, key-1U);
        }
        if (!selfIndex_) return inbox;
        auto index = ub_[kSelfRowsUb].ReinterpretCast<uint16_t>();
        const uint32_t pos = (Partial ? 0U : kPlaneRows) + (tok / kReducers) * kSlots + k;
        const uint32_t row = index.GetValue(pos);
        return row ? expertBase_ + uint64_t(row - 1U) * kRowBytes : inbox;
    }
    __aicore__ inline void ReduceMask(uint32_t mask, uint64_t rowBase, LocalTensor<float>& weights, uint32_t tok)
    {
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        // The wave gate carries the format byte when the WWN word does not.
        const uint32_t byte = 10U + ((tok >> 5U) & 1U);
        const uint32_t packed = PackRelay(tok / kWaveTokens) ? ub_[kRedMarkerUb].GetValue(byte) : 0U;
        auto* inputs = reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(ub_[kRedInputsUb].GetPhyAddr());
        auto* sum = reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr());
        constexpr uint32_t saved = kHidden - WaveCodec::wireBytes / sizeof(uint16_t);
        while (mask) {
            const uint32_t a = __builtin_ctz(mask);
            mask &= mask - 1U;
            const uint32_t al = queue_.Acquire();
            auto inA = ub_[kRedInputsUb + al * kRowBytes].ReinterpretCast<uint16_t>();
            uint64_t addrA = rowBase + uint64_t(a) * kRowBytes;
            addrA = LocalOrInbox<true>(addrA, tok, a);
            const uint32_t pa = (packed >> a) & 1U;
            DataCopy(inA, Gm<uint16_t>(addrA, true), kHidden - pa * saved);
            queue_.Loaded(al);
            if (!mask) {
                queue_.WaitLoaded(al);
                AddWireOne(sum, inputs, al, weights.GetValue(a), pa << al);
                PipeBarrier<PIPE_V>();
                queue_.Release(al);
                break;
            }
            const uint32_t b = __builtin_ctz(mask);
            mask &= mask - 1U;
            const uint32_t bl = queue_.Acquire();
            auto inB = ub_[kRedInputsUb + bl * kRowBytes].ReinterpretCast<uint16_t>();
            uint64_t addrB = rowBase + uint64_t(b) * kRowBytes;
            addrB = LocalOrInbox<true>(addrB, tok, b);
            const uint32_t pb = (packed >> b) & 1U;
            DataCopy(inB, Gm<uint16_t>(addrB, true), kHidden - pb * saved);
            queue_.Loaded(bl);
            queue_.WaitLoaded(al);
            queue_.WaitLoaded(bl);
            AddWirePair(sum, inputs, al, bl, weights.GetValue(a), weights.GetValue(b), (pa << al) | (pb << bl));
            PipeBarrier<PIPE_V>();
            queue_.Release(al);
            queue_.Release(bl);
        }
    }
    template <bool partial = false>
    __aicore__ inline uint32_t IssueFinalInputs(uint32_t tok, uint32_t masks, uint32_t offset)
    {
        auto inputs = ub_[offset].ReinterpretCast<uint16_t>();
        const uint32_t directMask = masks & 255U;
        const bool needPartial = !partial && (masks >> 8U) != 0U;
        // Non-diverted waves have two zero words at the end of this line.
        const uint32_t byte = 10U + ((tok >> 5U) & 1U);
        const uint32_t directPacked = partial ? 0U : ub_[kRedMarkerUb].GetValue(byte);
        for (uint32_t pending = directMask; pending; pending &= pending - 1U) {
            const uint32_t k = __builtin_ctz(pending);
            const uint64_t row = partial ? RelayOff(bank_, tok, k) : DirectOff(bank_, tok, k);
            uint64_t addr = base_ + row;
            addr = LocalOrInbox<partial>(addr, tok, k);
            constexpr uint32_t saved = kHidden - WaveCodec::wireBytes / sizeof(uint16_t);
            const uint32_t count = kHidden - ((directPacked >> k) & 1U) * saved;
            DataCopy(inputs[k * kHidden], Gm<uint16_t>(addr), count);
        }
        if constexpr (!partial) {
            // Both regular and lookahead loads follow the matching ready
            // sample. Capture the format before the next poll reuses that UB.
            const uint32_t bank = offset == kFinalInputsUb ? 0U : 1U;
            const auto raw = ub_[kRedMarkerUb].ReinterpretCast<uint64_t>().GetValue(1U);
            const bool packed = !((raw >> (32U + ((tok >> 5U) & 1U))) & 1ULL);
            packedInputs_[bank] = (uint32_t(packed) << kSlots) | directPacked;
            const uint32_t count = packed ? WaveCodec::wireBytes / sizeof(uint16_t) : kHidden;
            if (needPartial) {
                const uint64_t dst = RetOff(bank_, tok) + (packed ? ShortShift(tok) : 0ULL);
                DataCopy(inputs[kSlots * kHidden], Gm<uint16_t>(base_ + dst), count);
            }
        }
        return masks;
    }
    // A pair may leave two local output stores outstanding. This state
    // starts only after all relay work, and D7 always retires the chain.
    bool pendingFinal_ = false;
    static_assert(kFinalInputsEnd + 512U <= kUbBytes - 512U);
    static_assert(kSlots == 8U && kReducers == 32U);
    uint32_t packedInputs_[2] = {};
    __aicore__ static constexpr bool NicWave(uint32_t w)
    {
        return w == 3 || w == kSecondNic;
    }
    __aicore__ inline void IssueFormats(uint32_t w)
    {
        if (!NicWave(w)) return;
        Fence<HardEvent::S_MTE2>(EVENT_ID4);
        auto map = ub_[kFinalInputsEnd].ReinterpretCast<uint64_t>();
        if (NicWave(w))
            DataCopy(map[4U], Gm<uint64_t>(base_ + NicMapOff(bank_, w, 0U), true), 4U * kNicMapBytes / 8U);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID4);
    }
    __aicore__ inline void ReadFormats(uint32_t w, uint32_t lane)
    {
        if (!NicWave(w)) return;
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID4);
        auto map = ub_[kFinalInputsEnd].ReinterpretCast<uint64_t>();
        if (NicWave(w)) {
            for (uint32_t p = 0; p < 4U; ++p) {
                auto entry = map[4U + p * (kNicMapBytes / 8U)];
                // A skipped/empty writer leaves only an older epoch.
                if (entry.GetValue(0U) == epoch_) {
                    auto bytes = entry.ReinterpretCast<uint8_t>();
                    packedInputs_[0] |= bytes.GetValue(kLine + lane);
                    packedInputs_[1] |= bytes.GetValue(kLine + lane + kReducers);
                }
            }
        }
    }
    __aicore__ inline void AddWirePair(__ubuf__ float* sum, __ubuf__ Pair8Reduce::Element* rows,
                                       uint32_t a, uint32_t b, float wa, float wb, uint32_t packed)
    {
        auto* x = reinterpret_cast<__ubuf__ uint8_t*>(rows + a * kHidden);
        auto* y = reinterpret_cast<__ubuf__ uint8_t*>(rows + b * kHidden);
        const bool pa = (packed >> a) & 1U;
        const bool pb = (packed >> b) & 1U;
        if (pa && pb) WaveCodec::DecodeAddPair<true, true>(x, y, sum, wa, wb);
        else if (pa) WaveCodec::DecodeAddPair<true, false>(x, y, sum, wa, wb);
        else if (pb) WaveCodec::DecodeAddPair<false, true>(x, y, sum, wa, wb);
        else Pair8Reduce::AddTwo(sum, rows + a * kHidden, rows + b * kHidden, wa, wb);
    }
    __aicore__ inline void AddWireOne(__ubuf__ float* sum, __ubuf__ Pair8Reduce::Element* rows,
                                      uint32_t k, float weight, uint32_t packed)
    {
        if ((packed >> k) & 1U)
            WaveCodec::DecodeAddRow<false, false>(reinterpret_cast<__ubuf__ uint8_t*>(rows + k * kHidden),
                                                    sum, weight, 12U);
        else WeightedAdd(sum, rows + k * kHidden, weight);
    }
    template <bool partial = false, bool second = false>
    __aicore__ inline void FinishFinal(uint32_t tok, uint32_t masks, uint32_t offset,
                                      LocalTensor<float> weights, GlobalTensor<uint16_t>& outputGm)
    {
        // Paired inputs live in the two high banks. The idle low input
        // scratch can hold the second output until both writes have drained.
        auto outEl = ub_[second ? kRedInputsUb : kRedOutUb].ReinterpretCast<Pair8Reduce::Element>();
        auto* rows = reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(ub_[offset].GetPhyAddr());
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto* sum = reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr());
        uint32_t directMask = masks & 255U;
        bool needPartial = !partial && (masks >> 8U) != 0U;
        while (directMask) {
            const uint32_t a = __builtin_ctz(directMask);
            directMask &= directMask - 1U;
            if (directMask) {
                const uint32_t b = __builtin_ctz(directMask);
                directMask &= directMask - 1U;
                AddWirePair(sum, rows, a, b, weights.GetValue(a), weights.GetValue(b), packedInputs_[second]);
            } else if (needPartial) {
                // Append the returned subtotal after the last odd DIRECT.
                // AddTwo uses exactly the original two FP32 adds in this order.
                AddWirePair(sum, rows, a, kSlots, weights.GetValue(a), 1.0f, packedInputs_[second]);
                needPartial = false;
            } else {
                AddWireOne(sum, rows, a, weights.GetValue(a), packedInputs_[second]);
            }
            PipeBarrier<PIPE_V>();
        }
        if (needPartial) {
            AddWireOne(sum, rows, kSlots, 1.0f, packedInputs_[second]);
            PipeBarrier<PIPE_V>();
        }
        // Previous stores read only the two output slots, not the FP32 sum.
        if constexpr (!partial && !second) {
            if (pendingFinal_) WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
        Cast(outEl, accum, RoundMode::CAST_RINT, kHidden);
        Fence<HardEvent::V_MTE3>(EVENT_ID6);
        if constexpr (partial) {
            DataCopy(Gm<uint16_t>(base_ + StageOff(bank_, tok), true), outEl.ReinterpretCast<uint16_t>(), kHidden);
        } else {
            DataCopy(outputGm[uint64_t(tok) * kRowHidden + column_], outEl.ReinterpretCast<uint16_t>(), ValidWidth());
        }
    }
    bool nextFinalReady_ = false;
    // Each reducer owns at most two tokens in one ready wave. A prepared
    // final list omits masked slots without changing the K order.
    template <bool partial>
    __aicore__ inline void ReduceReadyPair(uint32_t w, uint32_t r, uint32_t limit,
                                          LocalTensor<int32_t> plans, GlobalTensor<uint16_t>& outputGm,
                                          bool lookAhead = false, uint32_t nextWave = 0U)
    {
        static_assert(kFinalBanks == 2U && kWaveTokens == 2U * kReducers);
        const uint32_t tok = w * kWaveTokens + r;
        if (tok >= limit) return;
        const uint32_t next = tok + kReducers;
        const bool paired = next < limit;
        auto plan = plans[(tok / kReducers) * kPlanWords];
        auto words = plan.ReinterpretCast<uint32_t>();
        constexpr uint32_t shift = partial ? 8U : 0U;
        constexpr uint32_t weightStart = 8U;
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        {
            Duplicate(accum, 0.0f, kHidden);
            PipeBarrier<PIPE_V>();
        }
        // Lookahead already releases bank 0 after the first vector result.
        // A chained last pair inherits that edge from its predecessor.
        if (!lookAhead && !pendingFinal_) Fence<HardEvent::V_MTE2>(EVENT_ID6);
        const uint32_t a = words.GetValue(0U) >> shift;
        if (partial || !nextFinalReady_)
            IssueFinalInputs<partial>(tok, a, kFinalInputsUb);
        // A hit carries the bank-0 load event from the preceding pair.
        if (partial || !nextFinalReady_) SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
        // Let the next first input load while V is still reading bank 1.
        if constexpr (!partial) {
            // A two-bank hit consumed this event when it queued bank 1.
            if (pendingFinal_ && !nextFinalReady_) WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
        }
        const uint32_t b = paired ? words.GetValue(kPlanWords) >> shift : 0U;
        if (paired && (partial || !nextFinalReady_))
            IssueFinalInputs<partial>(next, b, kFinalInputsUb + kFinalBankBytes);
        // A full token pair may consume bank 1 without waiting for
        // the following ready line. Defer the scalar wait until both stores issue.
        if (!partial && lookAhead) {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
            auto line = ub_[kRedMarkerUb].ReinterpretCast<uint64_t>();
            Fence<HardEvent::S_MTE2>(EVENT_ID6);
            DataCopy(line, Gm<uint64_t>(base_ + WaveFinalReadyOff(bank_, nextWave, r), true),
                     kLine / sizeof(uint64_t));
            SetFlag<HardEvent::MTE2_S>(EVENT_ID5);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        // A masked local token still needs zero output. No remote subtotal
        // exists for an empty member mask, so never write its staging slot.
        if (!partial || a) {
            FinishFinal<partial, false>(tok, a, kFinalInputsUb, plan[weightStart].ReinterpretCast<float>(), outputGm);
        }
        // Token 1 loads have already been issued to bank 1. Only the
        // following marker read and possible prefetch wait for bank 0.
        if (!partial && lookAhead) Fence<HardEvent::V_MTE2>(EVENT_ID6);
        if (paired) {
            {
                Duplicate(accum, 0.0f, kHidden);
                PipeBarrier<PIPE_V>();
            }
            if (!partial && lookAhead) WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
            else
                Fence<HardEvent::MTE2_V>(EVENT_ID6);
            if (!partial || b) {
                FinishFinal<partial, true>(next, b, kFinalInputsUb + kFinalBankBytes,
                                            plan[kPlanWords + weightStart].ReinterpretCast<float>(), outputGm);
            }
        }
        if constexpr (!partial) {
            pendingFinal_ = lookAhead;
            if (lookAhead) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
            }
        }
        if constexpr (!partial) nextFinalReady_ = false;
        if (!partial && lookAhead) {
            // A miss falls back to the normal cursor with no speculative payload reads.
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);
            nextFinalReady_ = ub_[kRedMarkerUb].ReinterpretCast<uint64_t>().GetValue(0U) >= epoch_;
            if (nextFinalReady_) {
                // Index from the plan base: the next token may be in an
                // earlier wave, or skip one or two completed waves.
                const uint32_t bits = plans.ReinterpretCast<uint32_t>().GetValue(2U * nextWave * kPlanWords);
                IssueFinalInputs(r + nextWave * kWaveTokens, bits, kFinalInputsUb);
                // Keep the two bank dependencies separate. Bank 0 can load
                // during token 1's VF, bank 1 only after its last vector read.
                SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
                const uint32_t bits1 = plans.ReinterpretCast<uint32_t>().GetValue((2U * nextWave + 1U) * kPlanWords);
                // The previous vector read already signalled this edge.
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
                IssueFinalInputs(r + nextWave * kWaveTokens + kReducers, bits1, kFinalInputsUb + kFinalBankBytes);
            }
        }
        // Partial publication and the last pair still need a full drain.
        if (!partial && lookAhead) return;
        Fence<HardEvent::MTE3_S>(EVENT_ID6);
    }
    __aicore__ inline void RunReducer(
        GM_ADDR destAddr, uint32_t rowLimit,
        GM_ADDR planAddr, GM_ADDR outputAddr)
    {
        const uint32_t r = core_ - 10U;
        auto m = ub_[kRedMarkerUb].ReinterpretCast<uint64_t>();
        // All remote writers already scan privately. No other consumer needs the directory.
        if (selfIndex_) PrepareLocalRows(destAddr, r);
        else
        // Phase 0 (t=0): all 32 reducers partition destinations[0..rows) into 16 owner buckets in parallel.
        {
            const uint32_t rows = entryRows_;
            if (rows > rowLimit) { Trap(); return; }
            const uint32_t beg = (r * rows) / kReducers;
            const uint32_t end = ((r + 1U) * rows) / kReducers;
            if (end - beg > kScanMaxPerReducer) { Trap(); return; }
            auto metaBuf = ub_[kRedScanCntUb].ReinterpretCast<uint64_t>();
            auto* cntPtr = reinterpret_cast<__ubuf__ uint16_t*>(metaBuf.GetPhyAddr());
            auto* meta64 = reinterpret_cast<__ubuf__ uint64_t*>(metaBuf.GetPhyAddr());
            for (uint32_t i = 0; i < 8U; ++i) meta64[i] = 0ULL;
            if (end > beg) {
                GlobalTensor<int32_t> destGm;
                destGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(destAddr));
                auto tile = ub_[0U].ReinterpretCast<int32_t>();
                if (end - beg <= kScanChunkRows) {
                    const uint32_t n = end - beg;
                    Fence<HardEvent::S_MTE2>(EVENT_ID6);
                    DataCopyPad(tile, destGm[3U * beg], {1U, n * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
                    Fence<HardEvent::MTE2_V>(EVENT_ID6);
                    asc_vf_call<PartitionRoutes>(dim3(32),
                        reinterpret_cast<__ubuf__ const int32_t*>(tile.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t*>(ub_[kPartitionUb].GetPhyAddr()), cntPtr, beg, n);
                    Fence<HardEvent::V_S>(EVENT_ID6);
                    Fence<HardEvent::S_MTE3>(EVENT_ID6);
                    if (cntPtr[kRanks] == 0U) {
                        // 16 slices, each [owner][reducer][32]. Consumers read
                        // only the live prefix, as for the rounded copies below.
                        constexpr uint16_t blocks = kScanCompactStride * sizeof(uint32_t) / 32U;
                        constexpr uint16_t srcGap = kScanChunkRows * sizeof(uint32_t) / 32U - blocks;
                        constexpr uint16_t dstGap = (kReducers - 1U) * blocks;
                        auto packed = ub_[kPartitionUb].ReinterpretCast<uint32_t>();
                        DataCopy(Gm<uint32_t>(base_ + ScanCompactOff(bank_, 0U, r), true), packed,
                                 DataCopyParams{kRanks, blocks, srcGap, dstGap});
                    } else {
                        for (uint32_t o = 0U; o < kRanks; ++o) {
                            const uint32_t c = cntPtr[o];
                            if (c == 0U) continue;
                            const uint64_t dst = c <= kScanCompactStride ? ScanCompactOff(bank_, o, r)
                                                                        : ScanDataOff(bank_, o, r);
                            auto slice = ub_[kPartitionUb + o * kScanChunkRows * 4U].ReinterpretCast<uint32_t>();
                            DataCopy(Gm<uint32_t>(base_ + dst, true), slice, (c + 7U) & ~7U);
                        }
                    }
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                } else {
                    // Retain the streaming path for slices of 257..2048 rows.
                    uint32_t flushed[kRanks]{};
                    uint32_t localCnt[kRanks]{};
                    auto* tp = reinterpret_cast<__ubuf__ const int32_t*>(tile.GetPhyAddr());
                    auto* outPtr = reinterpret_cast<__ubuf__ uint32_t*>(ub_[kRedScanOutUb].GetPhyAddr());
                    for (uint32_t off = beg; off < end; off += kScanChunkRows) {
                        const uint32_t n = (end - off < kScanChunkRows) ? (end - off) : kScanChunkRows;
                        Fence<HardEvent::S_MTE2>(EVENT_ID6);
                        DataCopyPad(tile, destGm[3U * off], {1U, n * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
                        Fence<HardEvent::MTE2_S>(EVENT_ID6);
                        for (uint32_t i = 0; i < n; ++i) {
                            const uint32_t owner = uint32_t(tp[3U * i]);
                            const uint32_t tok = uint32_t(tp[3U * i + 1U]);
                            const uint32_t k = uint32_t(tp[3U * i + 2U]);
                            const uint32_t packed = ((off + i) << 12U) | (tok << 3U) | k;
                            if (localCnt[owner] == kScanCompactStride) {
                                Fence<HardEvent::S_MTE3>(EVENT_ID6);
                                auto slice = ub_[kRedScanOutUb + owner * kScanCompactStride * 4U].ReinterpretCast<uint32_t>();
                                DataCopy(Gm<uint32_t>(base_ + ScanDataOff(bank_, owner, r) + uint64_t(flushed[owner]) * 4ULL, true),
                                         slice, kScanCompactStride);
                                Fence<HardEvent::MTE3_S>(EVENT_ID6);
                                flushed[owner] += kScanCompactStride;
                                localCnt[owner] = 0U;
                            }
                            outPtr[owner * kScanCompactStride + localCnt[owner]++] = packed;
                        }
                    }
                    Fence<HardEvent::S_MTE3>(EVENT_ID6);
                    for (uint32_t o = 0; o < kRanks; ++o) {
                        const uint32_t lc = localCnt[o];
                        const uint32_t totalC = flushed[o] + lc;
                        cntPtr[o] = uint16_t(totalC);
                        if (lc == 0U) continue;
                        const uint32_t aligned = (lc + 7U) & ~7U;
                        auto slice = ub_[kRedScanOutUb + o * kScanCompactStride * 4U].ReinterpretCast<uint32_t>();
                        if (totalC <= kScanCompactStride) {
                            DataCopy(Gm<uint32_t>(base_ + ScanCompactOff(bank_, o, r), true), slice, aligned);
                        } else {
                            DataCopy(Gm<uint32_t>(base_ + ScanDataOff(bank_, o, r) + uint64_t(flushed[o]) * 4ULL, true),
                                     slice, aligned);
                        }
                    }
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                }
            }
            meta64[4U] = epoch_;
            Fence<HardEvent::S_MTE3>(EVENT_ID6);
            DataCopy(Gm<uint64_t>(base_ + ScanMetaOff(bank_, r), true), metaBuf, 8U);
            Fence<HardEvent::MTE3_S>(EVENT_ID6);
        }
        GlobalTensor<uint16_t> outputGm;
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(outputAddr));
        auto accum = ub_[kRedAccumUb].ReinterpretCast<float>();
        auto localPlans = ub_[kLocalPlanUb].ReinterpretCast<int32_t>();
        auto peerPlans = ub_[kPeerPlanUb].ReinterpretCast<int32_t>();
        ReadRouteSlices(r, planAddr, m);
        uint32_t partialW = 0U, finalW = 0U;
        FinalCursor finalCursor;
        nextFinalReady_ = false;
        uint32_t missing = RequiredPeers(peerPlans, 0U);
        uint32_t pending = 3U;
        uint64_t rawReturns = 0;
        while (partialW < MemberWaves() || finalW < waves_) {
            if (partialW < MemberWaves()) {
                uint32_t ready;
                if (partialW < kRelayFirst) {
                    ready = ProbePeerPair(partialW, pending, missing);
                } else {
                    // The compressed suffix also needs the joined format map.
                    ReadGm(m, base_ + WaveRelayReadyOff(bank_, partialW, r), kLine);
                    ready = m.GetValue(0U) >= epoch_ ? 3U : 0U;
                }
                if (ready) {
                    pending ^= ready;
                    const uint32_t lane = r;
                    // Two different source/packet pairs stay live to the
                    // existing PartialDone handoff. No per-row MTE3 drain.
                    constexpr uint32_t stride = kRowBytes + WaveCodec::scratch;
                    static_assert(kFinalInputsUb + 2U * stride <= kFinalInputsEnd);
                    while (ready) {
                        const uint32_t sub = __builtin_ctz(ready);
                        ready &= ready - 1U;
                        const uint32_t tok = partialW * kWaveTokens + sub * kReducers + lane;
                        if (tok < peerBs_) {
                            auto planBuf = peerPlans[(tok / kReducers) * kPlanWords];
                            auto weights = planBuf[8U].ReinterpretCast<float>();
                            Duplicate(accum, 0.0f, kHidden);
                            PipeBarrier<PIPE_V>();
                            const uint32_t relayMask = planBuf.ReinterpretCast<uint32_t>().GetValue(0U) >> 8U;
                            if (relayMask != 0U) {
                                ReduceMask(relayMask, base_ + RelayOff(bank_, tok, 0U), weights, tok);
                                auto raw = ub_[kFinalInputsUb + sub * stride];
                                auto packet = raw[kRowBytes];
                                Cast(raw.ReinterpretCast<Pair8Reduce::Element>(), accum, RoundMode::CAST_RINT, kHidden);
                                PipeBarrier<PIPE_V>();
                                if (PlainSubtotal(partialW)) {
                                    rawReturns |= 1ULL << (tok % kWaveTokens);
                                    Fence<HardEvent::V_MTE3>(EVENT_ID6);
                                    DataCopy(Gm<uint8_t>(base_ + StageOff(bank_, tok), true), raw, kRowBytes);
                                    continue;
                                }
                                WaveCodec::Encode(reinterpret_cast<__ubuf__ uint8_t*>(raw.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ uint8_t*>(packet.GetPhyAddr()));
                                Fence<HardEvent::V_S>(EVENT_ID6);
                                const bool packed = WaveCodec::Fits(packet.ReinterpretCast<uint32_t>().GetValue(WaveCodec::body / 4U - 1U));
                                rawReturns |= uint64_t(!packed) << (tok % kWaveTokens);
                                Fence<HardEvent::V_MTE3>(EVENT_ID6);
                                const uint64_t dst = StageOff(bank_, tok) + (packed ? ShortShift(tok) : 0ULL);
                                auto stage = Gm<uint8_t>(base_ + dst, true);
                                if (packed) DataCopy(stage, packet, WaveCodec::wireBytes);
                                else DataCopy(stage, raw, kRowBytes);
                            }
                        }
                    }
                    // A missing partner never forces a full-wave wait. Keep
                    // its scratch alive until final reduction actually needs it.
                    if (pending) continue;
                    // Local stores and their notification use one MTE3 pipe.
                    // Keep a single data-before-notify fence per active wave.
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                    m.SetValue(0U, epoch_);
                    m.SetValue(1U, rawReturns);
                    m.SetValue(2U, 0);
                    m.SetValue(3U, 0);
                    Fence<HardEvent::S_MTE3>(EVENT_ID6);
                    DataCopy(Gm<uint64_t>(base_ + PartialDoneOff(bank_, lane, partialW), true), m, 4U);
                    Fence<HardEvent::MTE3_S>(EVENT_ID6);
                    pending = 3U;
                    rawReturns = 0;
                    if (partialW + 1U < kRelayFirst) missing = RequiredPeers(peerPlans, partialW + 1U);
                    ++partialW;
                    // Unblock the peer's return first. A miss on the next
                    // ordered wave falls through to local final reduction.
                    continue;
                }
            }
            if (finalW < waves_) {
                ReadGm(m, base_ + WaveFinalReadyOff(bank_, finalW, r), kLine, true);
                if (m.GetValue(0U) >= epoch_) {
                    if (pending != 3U) Fence<HardEvent::MTE3_MTE2>(EVENT_ID6);
                    // A hit already consumed the next ready line and queued its
                    // first bank. Only a miss needs to return to the outer poll.
                    do {
                        const uint32_t nextWave = finalCursor.Following(finalW);
                        const bool lookAhead = partialW == MemberWaves() && FinalCursor::FullWave(nextWave, ownBs_);
                        ReduceReadyPair<false>(finalW, r, ownBs_, localPlans, outputGm, lookAhead, nextWave);
                        finalCursor.Done(finalW);
                    } while (nextFinalReady_);
                } else {
                    finalCursor.Miss(finalW, waves_);
                }
            }
        }
        queue_.Drain();
    }
    const __gm__ UbxDispatch::CommArgs* args_ = nullptr;
    uint32_t column_ = 0;
    Pair8Reduce::RowQueue queue_;
    LocalTensor<uint8_t> ub_;
    uint64_t base_ = 0ULL;
    uint64_t epoch_ = 0ULL;
    uint32_t rank_ = 0U, core_ = 0U, bank_ = 0U, ownBs_ = 0U, peerBs_ = 0U, waves_ = 0U;
};
} // namespace UbxCombine::Pair8Urma
