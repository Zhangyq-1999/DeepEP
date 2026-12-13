// Copyright (c) 2026, Lu Lu
#pragma once
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/sync/sync.h>
#include <ubx/kernels/combine_payload_probe.h>

namespace UbxCombine::Pair8Reduce {

#if DEEPEP_PAIR8_FP16
using Element = half;
using VectorElement = vector_half;
#else
using Element = bfloat16_t;
using VectorElement = vector_bfloat16_t;
#endif

__simd_callee__ inline void ToFloat(vector_float& out, VectorElement in, vector_bool mask)
{
#if DEEPEP_PAIR8_FP16
    asc_half2float(out, in, mask, ASC_POSITION_EVEN);
#else
    asc_bfloat162float(out, in, mask, ASC_POSITION_EVEN);
#endif
}

// One VF per snapshot. A vector lane represents one TopK slot. In each lane,
// a zero witness, or an escaped witness with no recovery record, blocks the row.
__simd_vf__ inline void ReadyRows(__ubuf__ uint32_t* result, __ubuf__ uint32_t* snapshot, uint32_t rows)
{
    using namespace PayloadProbe;
    const auto live = asc_update_mask_b32(rows);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t offsets, ones, bits, sum;
    asc_mul_scalar(offsets, reinterpret_cast<vector_uint32_t&>(lane), uint32_t(blocksPerSlot * 8U), live);
    auto records = asc_gather(snapshot + footerBlock * 8U, offsets, live);
    const auto noRecord = asc_eq_scalar(records, 0U, live);
    // Fold independent missing / escaped masks. A footer is required only once per row.
    auto w = asc_gather(snapshot, offsets, live);
    auto empty = asc_eq_scalar(w, 0U, live);
    auto escape = asc_eq_scalar(w, 1U, live);
    for (uint16_t f = 1; f < fragments; ++f) {
        w = asc_gather(snapshot + uint32_t(f) * 8U, offsets, live);
        empty = asc_or(empty, asc_eq_scalar(w, 0U, live), live);
        escape = asc_or(escape, asc_eq_scalar(w, 1U, live), live);
    }
    const auto missingRow = asc_or(empty, asc_and(escape, noRecord, live), live);
    asc_duplicate_scalar(ones, 1U, live);
    asc_shiftleft(bits, ones, lane, live);
    asc_duplicate_scalar_merge(bits, 0U, missingRow);
    asc_reduce_sum(sum, bits, live);
    uint32_t one = 1U;
    asc_storealign(result, sum, asc_update_mask_b32(one));
}

// A subtotal has just one row. Gather its fragment heads in parallel instead of
// walking 15/16 fragments with a single active vector lane. 2 = missing, 1 = needs footer.
__simd_vf__ inline void ProbePartial(__ubuf__ uint32_t* result, __ubuf__ uint32_t* snapshot)
{
    uint32_t n = PayloadProbe::fragments, one = 1;
    const auto live = asc_update_mask_b32(n);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t offsets, status, worst;
    asc_shiftleft_scalar(offsets, reinterpret_cast<vector_uint32_t&>(lane), int16_t(3), live);
    auto w = asc_gather(snapshot, offsets, live);
    asc_duplicate_scalar(status, 0U, live);
    asc_duplicate_scalar_merge(status, 1U, asc_eq_scalar(w, 1U, live));
    asc_duplicate_scalar_merge(status, 2U, asc_eq_scalar(w, 0U, live));
    asc_reduce_max(worst, status, live);
    asc_storealign(result, worst, asc_update_mask_b32(one));
}

// Preserve separate FP32 products and slot-order additions, including the rounded peer subtotal.
template <bool two>
__simd_vf__ inline void Add(__ubuf__ float* dst, __ubuf__ Element* a, __ubuf__ Element* b, float wa, float wb)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < PayloadProbe::tileWidth / 64; ++i) {
        const uint32_t off = uint32_t(i) * 64U;
        VectorElement av, bv;
        vector_float sum, x, y, wx, wy, first, total;
        asc_loadalign(sum, dst + off);
        asc_loadalign_unpack(av, a + off);
        ToFloat(x, av, all);
        asc_mul_scalar(wx, x, wa, all);
        asc_add(first, sum, wx, all);
        if constexpr (two) {
            asc_loadalign_unpack(bv, b + off);
            ToFloat(y, bv, all);
            asc_mul_scalar(wy, y, wb, all);
            asc_add(total, first, wy, all);
            asc_storealign(dst + off, total, all);
        } else asc_storealign(dst + off, first, all);
    }
}

using namespace AscendC;
template <typename T>
__aicore__ inline __ubuf__ T* Ptr(LocalTensor<uint8_t> data)
{
    return reinterpret_cast<__ubuf__ T*>(data.GetPhyAddr());
}

class RowQueue {
    uint32_t used_ = 0;
public:
    __aicore__ inline uint32_t Acquire() {
        const uint32_t lane = used_++ & 1U;
        if (used_ > 2) asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(lane));
        return lane;
    }
    __aicore__ inline void Loaded(uint32_t lane) {
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(lane));
    }
    template <bool two>
    __aicore__ inline void Accumulate(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> inputs,
                                      uint32_t lane, float wa, float wb = 0.0f) {
        const uint32_t other = lane ^ 1U;
        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(lane));
        if constexpr (two) asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(other));
        Add<two>(Ptr<float>(dst), Ptr<Element>(inputs[lane * PayloadProbe::payloadBytes]),
                 Ptr<Element>(inputs[other * PayloadProbe::payloadBytes]), wa, wb);
        PipeBarrier<PIPE_V>();
        asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(lane));
        if constexpr (two) asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(other));
    }
    __aicore__ inline void Drain() {
        for (uint32_t lane = 0; lane < 2 && lane < used_; ++lane)
            asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(lane));
        used_ = 0;
    }
};
}  // namespace UbxCombine::Pair8Reduce
