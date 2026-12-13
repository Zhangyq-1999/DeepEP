// Copyright (c) 2026, Lu Lu
#pragma once

#include <ubx/kernels/ll_transport.h>
#include <ubx/kernels/combine_pair8_layout.h>
#include <deep_ep/common/compiled.hpp>
#include <c_api/defs/defs.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_broadcast.h>
#include <c_api/reg_compute/compute/reg_compare.h>
#include <c_api/reg_compute/compute/reg_index.h>
#include <c_api/reg_compute/compute/reg_logic.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/compute/reg_permute_sel.h>
#include <c_api/reg_compute/compute/reg_reduce.h>
#include <c_api/reg_compute/gather/ub_gather.h>
#include <c_api/reg_compute/scatter/ub_scatter.h>
#include <c_api/reg_compute/store/storealign.h>

namespace UbxCombine::PayloadProbe {
constexpr uint32_t fragmentBytes = Pair8Layout::blockBytes;
constexpr uint32_t tileWidth = Pair8Layout::TileWidth(DEEPEP_PAIR8_ROW_HIDDEN);
constexpr uint32_t payloadBytes = 2U * tileWidth, fragments = payloadBytes / fragmentBytes;
// The first word is inside even a 32-element BF16 tail. Never poll hardware padding.
constexpr uint32_t witness = 0, blocksPerSlot = Pair8Layout::mailboxBlocks;
constexpr uint32_t stride = Pair8Layout::mailboxBytes, footerBlock = blocksPerSlot - 1U;
constexpr uint32_t oneUnit = 1U << fragments, footer = footerBlock * fragmentBytes + witness;
static_assert(payloadBytes % fragmentBytes == 0 && stride % fragmentBytes == 0);
static_assert(fragments > 0 && fragments <= footerBlock && fragments <= 16U);

// A zeroed SHMEM stripe is empty. Encode only a zero witness as 1. A row
// containing either 0 or 1 also publishes a 32-byte record with the bitmap of
// original zeros. Thus even all-zero rows and arbitrary NaN payloads round-trip.
__simd_vf__ inline void Encode(__ubuf__ uint32_t* first, __ubuf__ uint32_t* record)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t n = fragments, headerWords = 8, firstWord = 1;
    const auto active = asc_update_mask_b32(n);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, ones, zeros, bits, codes, sum, header;
    asc_duplicate_scalar(ones, 1U, all);
    asc_duplicate_scalar(zeros, 0U, all);
    asc_shiftleft_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), int16_t(7), all);
    auto probes = asc_gather(first, index, active);
    const auto empty = asc_eq_scalar(probes, 0U, active);
    asc_scatter(first, ones, index, empty);
    asc_shiftleft(bits, ones, lane, active);
    // The low bits recover zeros. Count literal ones above the bitmap so a row
    // with only literal ones still publishes a nonempty footer. At most 16 lanes.
    asc_select(codes, bits, zeros, empty);
    asc_duplicate_scalar_merge(codes, oneUnit, asc_eq_scalar(probes, 1U, active));
    asc_reduce_sum(sum, codes, active);
    asc_select(header, sum, zeros, asc_update_mask_b32(firstWord));
    asc_storealign(record, header, asc_update_mask_b32(headerWords));
}

__simd_vf__ inline void RestoreZeros(__ubuf__ uint32_t* first, uint32_t mask)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t n = fragments;
    const auto active = asc_update_mask_b32(n);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t ones, zeros, index, bits, bitmap;
    asc_duplicate_scalar(ones, 1U, all);
    asc_duplicate_scalar(zeros, 0U, all);
    asc_duplicate_scalar(bitmap, mask, all);
    asc_shiftleft(bits, ones, lane, active);
    asc_and(bits, bits, bitmap, active);
    asc_shiftleft_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), int16_t(7), all);
    asc_scatter(first, zeros, index, asc_ne_scalar(bits, 0U, active));
}

// The caller owns the lane and has made its payload visible to Vector.
__aicore__ inline void Put(const __gm__ UbxDispatch::CommArgs* args, uint32_t peer, uint64_t offset,
                           AscendC::LocalTensor<uint8_t> packet)
{
    using namespace AscendC;
    UbxTransport::Check(args, peer, offset, stride);
    if (!args->peerMems[peer]) {
        Trap();
        return;
    }
    auto record = packet[payloadBytes].ReinterpretCast<uint32_t>();
    Encode(reinterpret_cast<__ubuf__ uint32_t*>(packet[witness].GetPhyAddr()),
           reinterpret_cast<__ubuf__ uint32_t*>(record.GetPhyAddr()));
    UbxTransport::Sync<HardEvent::V_S>(7U);
    const bool escaped = record.GetValue(0U) != 0U;
    UbxTransport::Sync<HardEvent::S_MTE3>(7U);
    auto dst = UbxTransport::Tensor(args->peerMems[peer] + offset, true);
    DataCopy(dst, packet, payloadBytes);
    if (escaped) DataCopy(dst[footer], packet[payloadBytes], 32U);
}

__aicore__ inline void PadTile(AscendC::LocalTensor<uint8_t> packet, uint32_t elements)
{
    if constexpr (DEEPEP_PAIR8_ROW_HIDDEN % tileWidth != 0U) {
        if (elements < tileWidth) {
            AscendC::Duplicate(packet[elements * 2U].ReinterpretCast<float>(), 0.0f, (tileWidth - elements) / 2U);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
}

__aicore__ inline void Load(AscendC::LocalTensor<uint16_t> input, AscendC::GlobalTensor<uint8_t> src,
                            AscendC::LocalTensor<float> snapshot, uint32_t row, AscendC::LocalTensor<float> zeros)
{
    using namespace AscendC;
    auto data = input.ReinterpretCast<uint8_t>();
    const auto bitmap = snapshot.ReinterpretCast<uint32_t>().GetValue((row * blocksPerSlot + footerBlock) * 8U);
    DataCopy(data, src, payloadBytes);
    // Read the complete row before resetting its probes. A racing reset would
    // overwrite real BF16 data. Only escaped zero words need a Vector repair.
    UbxTransport::Sync<HardEvent::MTE2_MTE3>(7U);
    DataCopyPad(src[witness], zeros.ReinterpretCast<uint8_t>(), {uint16_t(blocksPerSlot), 32U, 0U, fragmentBytes - 32U, 0U});
    if (bitmap & (oneUnit - 1U)) {
        UbxTransport::Sync<HardEvent::MTE2_V>(7U);
        RestoreZeros(reinterpret_cast<__ubuf__ uint32_t*>(data[witness].GetPhyAddr()), bitmap);
        PipeBarrier<PIPE_V>();
    }
}
}  // namespace UbxCombine::PayloadProbe
