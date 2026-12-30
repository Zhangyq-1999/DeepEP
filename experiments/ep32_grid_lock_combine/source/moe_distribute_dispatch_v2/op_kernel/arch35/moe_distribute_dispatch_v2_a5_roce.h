/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 **/

/*!
 * \file moe_distribute_dispatch_v2_a5_roce.h
 * \brief
 */
#ifndef MOE_DISTRIBUTE_DISPATCH_V2_A5_ROCE_H
#define MOE_DISTRIBUTE_DISPATCH_V2_A5_ROCE_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
// This RoCE implementation requires the Ascend 950 Hcomm APIs.
#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "adv_api/reduce/reduce.h"
#include "adv_api/math/xor.h"
#include "adv_api/reduce/sum.h"
#include "adv_api/hcomm/hcomm.h"
#include "c_api/asc_simd.h"
#include "kernel_tiling/kernel_tiling.h"
#include "utils/std/algorithm.h"
#include "../moe_distribute_dispatch_v2_tiling.h"
#include "../moe_distribute_v2_constant.h"
#include "../moe_distribute_dispatch_v2_quant.h"
#include "../moe_distribute_elastic.h"
#include "../moe_distribute_v2_base.h"
#include "../check_winsize.h"
#include "../hccl_context_holder.h"
#include "../mc2_moe_context_holder.h"
#if __has_include("../../common/mc2_moe_context.h")
#include "../../common/mc2_moe_context.h"
#include "../../common/moe_distribute_base.h"
#else
#include "../../../common/op_kernel/mc2_moe_context.h"
#include "../../../common/op_kernel/moe_distribute_base.h"
#endif

namespace Mc2Kernel {
constexpr uint64_t SERVER_STATE_ALIGN = 512UL;
constexpr uint64_t SERVER_TOKEN_AREA_OFFSET = SERVER_STATE_ALIGN;
constexpr uint32_t SERVER_ACTIVE_BS_OFFSET = sizeof(uint32_t);
// The first word of the Combine assist header carries the tagged active token count.
constexpr uint32_t ROCE_ASSIST_TOKEN_COUNT_TAG = 0xA5500000U;
constexpr uint32_t INSERT_DATA_STRIDE = 1U;
constexpr uint32_t COMM_COPY_BLOCK = 15U;
constexpr uint32_t FLAG_COPY_BLOCK = 1U;
constexpr uint32_t INSERT_FLAG_STRIDE = 15U;
constexpr uint32_t COMM_FLAG_COPY_STRIDE = 504;
constexpr uint32_t MAX_LOCAL_SEND_BUFFERS = 8U;
constexpr uint32_t ROCE_DATA_STATE_NUM = 2; // RoCE区按dataState_对半分区
constexpr uint32_t ROCE_CHAN_TOKEN = 0U;
constexpr uint32_t ROCE_CHAN_MASK = 1U;
constexpr uint32_t ROCE_COUNT_CORES = 4U;
constexpr uint32_t MAX_ROCE_SENDER_CORES = 8U;
constexpr uint32_t ROCE_MAX_GATHER_CORES = 32U;
constexpr uint32_t MASK_TILE_BLOCKS = 32U;
constexpr uint32_t MASK_TILE_BYTES = MASK_TILE_BLOCKS * SERVER_STATE_ALIGN;
constexpr uint32_t MASK_COUNT_WORD = 1U;
constexpr uint32_t MASK_HISTOGRAM_BINS = 256U;
constexpr uint32_t ROCE_WQEBB_BYTES = 64U;
constexpr uint32_t FLAG_COMPARE_ALIGN = 256U;
#define FLOAT_OVERFLOW_MODE_CTRL 60
constexpr uint32_t GATHER_VECTOR_WORDS = 64U;

#define RoceDispatchTypeClass \
    typename ContextHolder, typename XType, typename ExpandXOutType, int32_t QuantMode, bool IsSmoothScaleExist
#define RoceDispatchTypeFunc ContextHolder, XType, ExpandXOutType, QuantMode, IsSmoothScaleExist

using namespace AscendC;
using namespace MoeDistributeV2Base;
using namespace Mc2Aclnn;

struct RoceMaskWireTile {
    GM_ADDR source;
    GM_ADDR target;
    uint32_t sourceBytes, blocks; // Per card when packing multiple cards in one tile.
    uint32_t cards{1U};
};

struct RoceMaskCountTile {
    uint32_t firstRank, ranks, firstExpert, experts;
    bool fullCards;
};

struct RoceCopyCursor {
    uint32_t nextPair, pairsRead, pair, ordinal, count, destination;
    GM_ADDR sourceBase{nullptr};
};

namespace ExpertMaskWire {
constexpr uint32_t WORDS = 8U;
constexpr uint32_t LANES = 64U;
constexpr uint32_t BITS = 4U * LANES;

// Keep all 32 ID bits until after range testing. Padded rows and
// out-of-group experts use a dedicated bin outside the live half.
__simd_callee__ inline vector_uint32_t Bucket(__ubuf__ int32_t* ids, uint32_t pos, uint32_t n, uint32_t first,
                                              uint32_t width)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto lane = (vector_uint32_t)asc_arange(int32_t{0});
    vector_int32_t values;
    asc_loadalign(values, ids + (pos < n ? pos : 0U));
    const auto relative = asc_add_scalar((vector_uint32_t)values, 0U - first, all);
    const auto valid = asc_lt_scalar(asc_add_scalar(lane, pos, all), n, all);
    const auto take = asc_and(asc_lt_scalar(relative, width, all), valid, all);
    return asc_select(relative, asc_duplicate_scalar(127U), take);
}

__simd_vf__ void Build(__ubuf__ uint32_t* rows, __ubuf__ int32_t* ids, uint32_t first, uint32_t experts,
                       uint32_t active, uint32_t n, uint32_t stride)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    const auto zero = asc_duplicate_scalar(0U);
    const auto index = (vector_uint32_t)asc_arange(int32_t{0});
    const auto firstWord = asc_eq_scalar(index, 0U, all);
    const auto secondWord = asc_eq_scalar(index, 1U, all);
    const auto keep = asc_lt_scalar(index, WORDS, all);
    const auto token = asc_duplicate_scalar(active);
    const uint32_t blocks = (n + BITS - 1U) / BITS;
    for (uint32_t base = 0U; base < experts; base += LANES) {
        const uint32_t remain = experts - base;
        const uint32_t width = remain < LANES ? remain : LANES;
        auto total = zero;
        for (uint32_t b = 0U; b < blocks; ++b) {
            const uint32_t start = b * BITS;
            const auto a = Bucket(ids, start, n, first + base, width);
            const auto c = Bucket(ids, start + LANES, n, first + base, width);
            const auto d = Bucket(ids, start + 2U * LANES, n, first + base, width);
            const auto e = Bucket(ids, start + 3U * LANES, n, first + base, width);
            vector_uint16_t ac, de, discard16;
            vector_uint8_t bins, discard8;
            asc_deintlv(ac, discard16, (vector_uint16_t)a, (vector_uint16_t)c);
            asc_deintlv(de, discard16, (vector_uint16_t)d, (vector_uint16_t)e);
            asc_deintlv(bins, discard8, (vector_uint8_t)ac, (vector_uint8_t)de);
            // Accumulate per-block counts in 32 bits. Even repeated
            // selections of a single expert cannot overflow a histogram.
            auto hist = asc_duplicate_scalar(uint16_t{0});
            asc_frequency_histogram_bin0(hist, bins, bytes);
            total = asc_add(total, asc_unpack_lower(hist), all);
            for (uint32_t j = 0U; j < width; ++j) {
                auto* bitmap = rows + (base + j) * stride + WORDS + b * WORDS;
                asc_storealign(bitmap, asc_eq_scalar(bins, static_cast<uint8_t>(j), bytes));
            }
        }
        for (uint32_t j = 0U; j < width; ++j) {
            auto* row = rows + (base + j) * stride;
            const auto value = asc_gather(total, asc_duplicate_scalar(j));
            const auto count = asc_select(value, zero, secondWord);
            asc_storealign(row, asc_select(token, count, firstWord), keep);
        }
    }
}
} // namespace ExpertMaskWire

static __aicore__ inline void CopyGatherWireTailVf(__local_mem__ uint32_t* destination, __local_mem__ uint32_t* source,
                                                   uint32_t kLane, uint32_t scaleLane, uint32_t k, float scale)
{
    Reg::RegTensor<uint32_t> values, lanes, kValues;
    Reg::RegTensor<float> scaleValues;
    Reg::MaskReg full = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg kMask, scaleMask;
    // Both patches are in the same 256 B vector. Copy the other half as-is.
    const uint32_t patchBase = kLane < GATHER_VECTOR_WORDS ? 0U : GATHER_VECTOR_WORDS;
    const uint32_t plainBase = GATHER_VECTOR_WORDS - patchBase;
    Reg::DataCopy(values, source + plainBase);
    Reg::DataCopy(destination + plainBase, values, full);
    Reg::DataCopy(values, source + patchBase);
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(lanes), int32_t(0));
    Reg::Compares<uint32_t, CMPMODE::EQ>(kMask, lanes, kLane - patchBase, full);
    Reg::Compares<uint32_t, CMPMODE::EQ>(scaleMask, lanes, scaleLane - patchBase, full);
    Reg::Duplicate(kValues, k, full);
    Reg::Duplicate(scaleValues, scale, full);
    Reg::Select(values, kValues, values, kMask);
    Reg::Select(values, reinterpret_cast<Reg::RegTensor<uint32_t>&>(scaleValues), values, scaleMask);
    Reg::DataCopy(destination + patchBase, values, full);
}

static __aicore__ inline void PrefixCountsVf(__local_mem__ uint32_t* status, uint32_t count, uint32_t base)
{
    Reg::RegTensor<uint32_t> values, laneIds, shiftedIds, shiftedValues, sum, zeros, carry;
    Reg::MaskReg full = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg active;
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(laneIds), int32_t(0));
    Reg::Duplicate(zeros, 0U, full);
    for (uint32_t offset = 0U; count != 0U; offset += 64U) {
        const uint32_t blockCount = count < 64U ? count : 64U;
        Reg::MaskReg tail = Reg::UpdateMask<uint32_t>(count);
        Reg::DataCopy(values, status + offset);
        for (uint32_t distance = 1U; distance < 64U; distance <<= 1U) {
            Reg::Compares<uint32_t, CMPMODE::GE>(active, laneIds, distance, full);
            Reg::Adds(shiftedIds, laneIds, uint32_t(0U - distance), full);
            Reg::Select(shiftedIds, shiftedIds, zeros, active);
            Reg::Gather(shiftedValues, values, shiftedIds);
            Reg::Add(sum, values, shiftedValues, full);
            Reg::Select(values, sum, values, active);
        }
        if (offset == 0U) {
            Reg::Adds(values, values, base, full);
        } else {
            Reg::Add(values, values, carry, full);
        }
        Reg::DataCopy(status + offset, values, tail);
        if (count != 0U) {
            Reg::Duplicate(shiftedIds, blockCount - 1U, full);
            Reg::Gather(carry, values, shiftedIds);
        }
    }
}

static __aicore__ inline void GatherCountRowsVf(__local_mem__ uint32_t* rows, __local_mem__ uint32_t* status,
                                                uint32_t firstRow, uint32_t count)
{
    Reg::RegTensor<uint32_t> laneIds, indices, values;
    Reg::MaskReg full = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(laneIds), int32_t(0));
    // Reg Gather uses element indices; each received count header occupies eight words.
    Reg::Add(indices, laneIds, laneIds, full);
    Reg::Add(indices, indices, indices, full);
    Reg::Add(indices, indices, indices, full);
    Reg::Adds(indices, indices, firstRow * uint32_t(UB_ALIGN / sizeof(uint32_t)) + MASK_COUNT_WORD, full);
    for (uint32_t offset = 0U; count != 0U; offset += 64U) {
        Reg::MaskReg tail = Reg::UpdateMask<uint32_t>(count);
        Reg::Gather(values, rows, indices, tail);
        Reg::DataCopy(status + offset, values, tail);
        Reg::Adds(indices, indices, 64U * uint32_t(UB_ALIGN / sizeof(uint32_t)), full);
    }
}

static __aicore__ inline void SumCountValuesVf(__local_mem__ uint32_t* status, __local_mem__ uint32_t* output,
                                               uint32_t count)
{
    Reg::RegTensor<uint32_t> values, sum, total;
    uint32_t oneWord = 1U;
    Reg::MaskReg one = Reg::UpdateMask<uint32_t>(oneWord);
    Reg::Duplicate(total, 0U, one);
    for (uint32_t offset = 0U; count != 0U; offset += 64U) {
        Reg::MaskReg tail = Reg::UpdateMask<uint32_t>(count);
        Reg::DataCopy(values, status + offset);
        Reg::ReduceSum(sum, values, tail);
        Reg::Add(total, total, sum, one);
    }
    Reg::DataCopy(output, total, one);
}

static __aicore__ inline void CheckFlagSequenceVf(__local_mem__ uint32_t* flags, __local_mem__ uint32_t* matches,
                                                  uint32_t count, uint64_t sequence)
{
    Reg::RegTensor<uint32_t> values, laneIds, parity, ones, zeros, low, high, expected, selected, result;
    Reg::MaskReg full = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    uint32_t words = count * 2U;
    Reg::MaskReg tail = Reg::UpdateMask<uint32_t>(words);
    Reg::MaskReg even, equal;
    Reg::DataCopy(values, flags);
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(laneIds), int32_t(0));
    Reg::Duplicate(ones, 1U, full);
    Reg::Duplicate(zeros, 0U, full);
    Reg::And(parity, laneIds, ones, full);
    Reg::Compares<uint32_t, CMPMODE::EQ>(even, parity, 0U, full);
    Reg::Duplicate(low, static_cast<uint32_t>(sequence), full);
    Reg::Duplicate(high, static_cast<uint32_t>(sequence >> 32U), full);
    Reg::Select(expected, low, high, even);
    Reg::Compare<uint32_t, CMPMODE::EQ>(equal, values, expected, tail);
    Reg::Select(selected, ones, zeros, equal);
    Reg::ReduceSum(result, selected, tail);
    uint32_t oneWord = 1U;
    Reg::MaskReg output = Reg::UpdateMask<uint32_t>(oneWord);
    Reg::DataCopy(matches, result, output);
}

// One vector submission for the whole set of independent input rows.
// Every slot has a full compare register followed by its reduction scratch.
static __aicore__ inline void CheckCopyWaveVf(__local_mem__ uint32_t* flags, uint32_t stride, uint32_t blocks,
                                              uint16_t slots, uint64_t sequence)
{
    for (uint16_t i = 0U; i < slots; ++i) {
        auto* row = flags + i * stride;
        CheckFlagSequenceVf(row, row + FLAG_COMPARE_ALIGN / sizeof(uint32_t), blocks, sequence);
    }
}

template <RoceDispatchTypeClass>
class MoeDistributeDispatchV2Roce {
public:
    using XInType = typename std::conditional<
        (Std::IsSame<XType, fp4x2_e2m1_t>::value) || (Std::IsSame<XType, fp4x2_e1m2_t>::value), uint8_t, XType>::type;
    using XOutType = typename std::conditional<(Std::IsSame<ExpandXOutType, fp4x2_e2m1_t>::value) ||
                                                   (Std::IsSame<ExpandXOutType, fp4x2_e1m2_t>::value),
                                               uint8_t, ExpandXOutType>::type;
    using XCommInType = XOutType;
    using XCommOutType = XOutType;
    static constexpr bool SHARED_INT8 =
        QuantMode == PERTOKEN_DYNAMIC_QUANT && IsSmoothScaleExist && Std::IsSame<XOutType, int8_t>::value;
    static constexpr bool SHARED_MX =
        (QuantMode == MX_QUANT || QuantMode == MX_QUANT_CLIP) && sizeof(XCommInType) == 1U && sizeof(XOutType) == 1U;
    static constexpr bool FAST_BYTE_PACK =
        SHARED_INT8 ||
        (SHARED_MX && (Std::IsSame<XOutType, fp8_e4m3fn_t>::value || Std::IsSame<XOutType, fp8_e5m2_t>::value));
    __aicore__ inline MoeDistributeDispatchV2Roce(){};
    __aicore__ inline void Init(GM_ADDR mc2Context, GM_ADDR x, GM_ADDR expertIds, GM_ADDR scales, GM_ADDR xActiveMask,
                                GM_ADDR expertScales, GM_ADDR elasticInfo, GM_ADDR expandXOut, GM_ADDR dynamicScalesOut,
                                GM_ADDR expandIdxOut, GM_ADDR expertTokenNumsOut, GM_ADDR sendCountsOut,
                                GM_ADDR expandScalesOut, GM_ADDR workspaceGM,
                                const MoeDistributeDispatchV2Info* dispatchV2Info);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitRecieveTilingContext(const MoeDistributeDispatchV2Info* dispatchV2Info);
    __aicore__ inline void InitCommInfo(GM_ADDR mc2Context);
    __aicore__ inline void ConfigureRoleCores();
    __aicore__ inline bool CanPipelineDomains() const;
    __aicore__ inline bool UsesVectorReceiveCounts() const;
    __aicore__ inline void InitComputeInfo();
    __aicore__ inline void InitSetWindows(const MoeDistributeDispatchV2Info* dispatchV2Info);
    __aicore__ inline void InitExtraInfo();
    __aicore__ inline void InitMaskInfo(uint64_t availableBytes);
    __aicore__ inline void CalcSplitRange(uint32_t totalCnt, uint32_t coreNum, uint32_t relativeId, uint32_t& startIdx,
                                          uint32_t& endIdx, uint32_t& perCnt);
    __aicore__ inline void SplitToCore(uint32_t curSendCnt, uint32_t startAivId, uint32_t curUseAivNum,
                                       uint32_t& startTokenId, uint32_t& endTokenId, uint32_t& sendTokenNum);
    __aicore__ inline void InitMaskReSource();
    __aicore__ inline void TokenActiveMaskCal();
    __aicore__ inline void ExpertActiveMaskCal();
    __aicore__ inline void ApplyExpertMask(LocalTensor<int32_t> expertIds, LocalTensor<bool> expertMask,
                                           LocalTensor<half> halfMask, LocalTensor<int32_t> intMask, uint32_t count);
    __aicore__ inline void CalTokenMask();
    __aicore__ inline void CalExpertSendMask();
    __aicore__ inline void InitCalCumSumBuffer(bool forward);
    __aicore__ inline void ForwardMasksOnCopyCore(uint32_t relativeCore);
    __aicore__ inline uint32_t GetCumSum();
    __aicore__ inline void CalRecvAndSetFlag();
    __aicore__ inline void SetExpertTokenNums();
    __aicore__ inline void SetOwnedExpertTokenNums(uint32_t prefix);
    __aicore__ inline bool OwnsCompleteExpertRows() const;
    __aicore__ inline void PrepareMaskServer(uint32_t server, uint32_t cardsPerTile, uint32_t tilesPerCard,
                                             uint32_t tiles);
    __aicore__ inline void InitMaskFlagBuffer(uint32_t flagOffset);
    __aicore__ inline void InitMaskWireFlags(uint32_t flagOffset);
    __aicore__ inline void ReadSourceMaskTile(const RoceMaskWireTile& tile, LocalTensor<uint8_t>& wire);
    __aicore__ inline RoceMaskWireTile GetSenderMaskTile(GM_ADDR source, GM_ADDR staging, uint32_t item,
                                                         uint32_t cardsPerTile, uint32_t tilesPerCard);
    __aicore__ inline void ReadMaskRows(GM_ADDR wire, uint64_t offset, uint32_t bytes, LocalTensor<uint8_t>& rows);
    __aicore__ inline void ForwardMaskTile(const RoceMaskWireTile& tile, uint32_t slot);
    __aicore__ inline RoceMaskWireTile GetForwardMaskTile(uint32_t server, uint32_t firstRank, uint32_t item);
    __aicore__ inline void PrefetchMaskFlags(const RoceMaskWireTile& tile, uint32_t slot);
    __aicore__ inline RoceMaskCountTile GetCountTile(uint32_t item);
    __aicore__ inline RoceMaskWireTile GetCountWireTile(const RoceMaskCountTile& tile);
    __aicore__ inline bool IssueCountTile(uint32_t item, uint32_t total);
    __aicore__ inline uint32_t GetCountRowFlagBlocks(const RoceMaskCountTile& tile, uint32_t& firstBlock);
    __aicore__ inline void PrefetchCountFlags(const RoceMaskCountTile& tile, uint32_t slot);
    __aicore__ inline bool TestCountFlags(const RoceMaskCountTile& tile, uint32_t slot);
    __aicore__ inline void IssueSenderMask(const RoceMaskWireTile& tile, uint32_t slot);
    __aicore__ inline void ForwardMaskServer(uint32_t server, uint32_t firstRank, uint32_t endRank);
    __aicore__ inline bool IssueForwardMask(uint32_t server, uint32_t firstRank, uint32_t item, uint32_t total);
    __aicore__ inline void SplitRemoteMaskWork(uint32_t& firstServer, uint32_t& endServer, uint32_t& firstRank,
                                               uint32_t& endRank);
    __aicore__ inline void DistributeExpertMasks();
    __aicore__ inline void ReadReceiveMaskTile(const RoceMaskCountTile& tile, LocalTensor<uint32_t>& rows);
    __aicore__ inline uint32_t ReadReceiveCounts(const RoceMaskCountTile& tile, LocalTensor<uint32_t>& rows);
    __aicore__ inline void PublishCountReady(uint32_t total);
    __aicore__ inline void CollectReceiveCounts();
    __aicore__ inline void CalCumSum();
    template <typename T, bool disableL2 = false>
    __aicore__ inline void ReadDataFromWindows(GM_ADDR dataAddr, uint32_t blockCnt, LocalTensor<T>& xInTensor);
    template <typename T, bool disableL2 = false>
    __aicore__ inline void WriteDataToWinOut(LocalTensor<T>& xOutTensor, LocalTensor<T>& xTempTensor, GM_ADDR rankGM,
                                             uint32_t blockCnt);
    template <bool isContinueWait>
    __aicore__ inline bool WaitFlag(GM_ADDR flagAddr, LocalTensor<uint64_t> flagInLTTensor, uint32_t srcStride,
                                    uint32_t waitNum);
    __aicore__ inline uint32_t GetFlagCheckBufferSize(uint32_t flagNum);
    __aicore__ inline bool CheckFlagBySequence(LocalTensor<uint64_t> flagTensor, uint32_t flagNum);
    __aicore__ inline void CalServerSplitCore(uint32_t serverNum, uint32_t startAivId, uint32_t useAivNum,
                                              uint32_t& startServerId, uint32_t& endServerId, uint32_t& useAivPerServer,
                                              uint32_t& firstAivId);
    __aicore__ inline void InitQuantBuffers();
    __aicore__ inline void FinishQuantMetadata(LocalTensor<XCommInType>& output, uint32_t token, uint32_t slot);
    __aicore__ inline void QuantAllTokens();
    __aicore__ inline LocalTensor<uint32_t> InitGatherTokenBuffer();
    __aicore__ inline void PrefetchGatherHeader(uint32_t server);
    __aicore__ inline uint32_t WaitStatusFlag(uint32_t serverIdx, LocalTensor<uint32_t>& tokenCntTensor);
    __aicore__ inline void FillKAndScale(LocalTensor<XOutType>& xOutTensor, uint32_t k, float expertScale);
    __aicore__ inline void ProcessToken(LocalTensor<XCommInType>& xInTensor, GM_ADDR rankGM, uint32_t topKIndex,
                                        float expertScale);
    __aicore__ inline void QuantCleanTensor(LocalTensor<XInType>& tokenData, bool reuse);
    __aicore__ inline void StoreTokenBitmap(uint32_t serverIdx, uint32_t tokenId, uint32_t bitmap,
                                            uint32_t tokenStride);
    __aicore__ inline void SendToExpert(LocalTensor<XCommInType>& recvTmpTensor, uint32_t serverIdx,
                                        uint32_t tokenStride, uint32_t bufferIndex);
    __aicore__ inline void WaitToken(uint32_t tokenCnt, uint32_t serverIdx, uint32_t startTokenIdx,
                                     uint32_t tokenStride);
    __aicore__ inline uint64_t GetCombineServerInfoOffset(uint32_t serverIdx) const;
    __aicore__ inline void GatherServerTokens(uint32_t serverIdx, uint32_t firstAivId, uint32_t useAivPerServer,
                                              LocalTensor<uint32_t>& serverFlagTensor);
    __aicore__ inline void GatherTokenFrRemote();
    __aicore__ inline void GatherPair(uint32_t lane);
    __aicore__ inline uint32_t ReadGatherActiveTokens(GM_ADDR header);
    __aicore__ inline void LoadGatherRecord(GM_ADDR address, uint32_t slot);
    __aicore__ inline void ConsumeGatherPairInput(uint32_t server, uint32_t slot);
    __aicore__ inline void ConfigureRouteMessage(uint64_t ubBytes);
    __aicore__ inline void SendRouteIds(uint32_t peer);
    __aicore__ inline uint32_t LoadRouteIds(uint32_t server, LocalTensor<int32_t> ids);
    __aicore__ inline void RebuildMasks(uint32_t server, uint32_t first, uint32_t count);
    static constexpr uint32_t MAX_STRIPES = 8U;
    __aicore__ inline bool Streaming() const
    {
        return SHARED_INT8 && streaming_;
    }

    __aicore__ inline void ForwardDirectory(uint32_t lane);
    __aicore__ inline void ReleaseStreamPackets();
    __aicore__ inline uint32_t StripeCount(uint32_t units) const
    {
        const uint32_t registered = Mc2Aclnn::ROCE_CHANNEL_PER_SERVER +
                                    AscendC::Std::min(MAX_STRIPES - Mc2Aclnn::ROCE_CHANNEL_PER_SERVER,
                                                      static_cast<uint32_t>(stripeContext_->directGatherQpCapacity));
        return AscendC::Std::min(registered, AscendC::Std::max(units, 1U));
    }
    __aicore__ inline void SendRouteStripe(bool prefix);
    __aicore__ inline void HcclTokenDispatch();
    __aicore__ inline LocalTensor<uint8_t> InitSenderBuffers();
    __aicore__ inline void PublishLocalServerHeader();
    template <bool SendMask, bool SendToken>
    __aicore__ inline void SubmitServerBatch(uint32_t server, GM_ADDR source, LocalTensor<uint8_t> storage);
    __aicore__ inline void ReadTokenData(uint32_t tokenIndex, LocalTensor<XInType>& tokenData, bool reuse);
    __aicore__ inline void QuantToken(LocalTensor<XInType>& xInTensor, LocalTensor<XCommInType>& xOutTensor,
                                      uint32_t slot);
    __aicore__ inline void WriteToken(uint32_t tokenIndex, LocalTensor<XCommInType>& xOutTensor, uint32_t slot);
    __aicore__ inline uint32_t InitLocalCopyBuffer(uint32_t& firstPair, uint32_t& endPair, bool& balance);
    __aicore__ inline uint32_t FindCopyBoundary(uint32_t first, uint32_t end, uint32_t lanes, uint64_t target,
                                                uint32_t& row);
    __aicore__ inline void WaitCumSumFlag(uint32_t firstPair, uint32_t endPair);
    __aicore__ inline uint32_t CopyPrefix(uint32_t pair)
    {
        return pair == 0U ? 0U : static_cast<uint32_t>(sendCntTensor_.GetValue(pair - 1U - copyPrefixStart_));
    }
    __aicore__ inline uint32_t PollCopyRows(uint32_t slots);
    __aicore__ inline void CopySharedWaves(RoceCopyCursor& cursor, uint32_t end, uint32_t firstRow, uint32_t endRow);
    __aicore__ inline void WaitAndFormatOutput(RoceCopyCursor& cursor, uint32_t end, uint32_t endRow,
                                               uint32_t tokenCount);
    __aicore__ inline void InitCopyTokenIndices();
    __aicore__ inline void BuildCopyTokenIds(uint32_t slot);
    __aicore__ inline bool IssueCopyPair(uint32_t& pair, uint32_t end, uint32_t slot);
    __aicore__ inline GM_ADDR GetCopyPairBase(uint32_t pair);
    __aicore__ inline void SubmitCopyFlag(GM_ADDR sourceBase, uint32_t ordinal, uint32_t destination, uint32_t slot);
    __aicore__ inline bool IssueCopyToken(uint32_t slot, uint32_t queueSlot, bool reuse);
    __aicore__ inline void LoadNextCopyPair(RoceCopyCursor& cursor, uint32_t end);
    __aicore__ inline void PrefetchCopyTokens(RoceCopyCursor& cursor, uint32_t end, uint32_t endRow, uint32_t slots);
    __aicore__ inline void PrefetchCurrentCopyTokens(RoceCopyCursor& cursor, uint32_t slots);
    __aicore__ inline void CopyExpertPairs(uint32_t first, uint32_t end, uint32_t firstRow, uint32_t endRow);
    __aicore__ inline void CopyOut(LocalTensor<XOutType> tokenTensor, uint32_t dstPosition, uint32_t tokenCount);
    __aicore__ inline void LocalWindowCopy();
    __aicore__ inline void InitMaskWorkspace(const MoeDistributeDispatchV2Info* dispatchV2Info);

    __aicore__ inline GM_ADDR GetRoceDispatchAddr(GM_ADDR roceBufferBase) const
    {
        return roceBufferBase + static_cast<uint64_t>(dataState_) * roceStateCapacity_;
    }

    // 以下地址均以GetRoceDispatchAddr返回的当前半区起点为基准；serverId须小于serverNum_。
    __aicore__ inline GM_ADDR GetRoceMaskSendAddr(GM_ADDR dispatchBase, uint32_t targetServerId) const
    {
        return dispatchBase + static_cast<uint64_t>(serverNum_) * SERVER_STATE_ALIGN +
               static_cast<uint64_t>(targetServerId) * maskSlotBytes_;
    }

    // 接收区按 source server 索引：框间只有与本地同 localIndex 的远端卡会发给本卡，
    // 一个 server 只需一个接收槽，容量按本卡单次最多发送的 token 数(axisMaxBS_)计算。
    __aicore__ inline GM_ADDR GetRoceReceiveAddr(GM_ADDR dispatchBase, uint32_t sourceServerId) const
    {
        return dispatchBase + roceSendAreaSize_ + static_cast<uint64_t>(sourceServerId) * roceReceiveSlotSize_;
    }

    __aicore__ inline GM_ADDR GetRoceMaskReceiveAddr(GM_ADDR dispatchBase, uint32_t sourceServerId) const
    {
        return GetRoceReceiveAddr(dispatchBase, sourceServerId) + SERVER_TOKEN_AREA_OFFSET +
               static_cast<uint64_t>(axisMaxBS_) * serverRecordAlignLen_;
    }

    // server的RoCE注册区首地址：本地项为本卡，远端项为同localIndex的对端卡
    __aicore__ inline GM_ADDR GetRoceBaseByServerId(uint32_t serverIndex) const
    {
        return reinterpret_cast<GM_ADDR>(ctx_.GetRoceBufferByServerId(serverIndex));
    }

    __aicore__ inline GM_ADDR GetWindAddrByRankId(const int32_t rankId)
    {
        return ctx_.GetWindAddrByRankId(rankId, epRankIdOriginal_) + winDataSizeOffsetEp_;
    }

    __aicore__ inline GM_ADDR GetWindStateAddrByRankId(const int32_t rankId)
    {
        return ctx_.GetWindStateAddrByRankId(rankId, epRankIdOriginal_) + dataState_ * WIN_STATE_OFFSET;
    }

    __aicore__ inline void InitPrefetchBuffers(uint32_t offset, uint32_t depth, uint32_t slotBytes);
    __aicore__ inline void ReleasePrefetchBuffers();
    template <uint32_t srcStride = COMM_FLAG_COPY_STRIDE>
    __aicore__ inline void SubmitPrefetchedFlag(uint32_t slot, GM_ADDR address, uint32_t count);
    template <uint32_t srcStride = COMM_FLAG_COPY_STRIDE>
    __aicore__ inline bool TestPrefetchedFlag(uint32_t slot, GM_ADDR address, uint32_t count);
    __aicore__ inline void IssueQuantInput(uint32_t token, uint32_t slot, bool reuse);
    __aicore__ inline bool IssueGatherInput(GM_ADDR source, uint32_t index, uint32_t total, uint32_t first,
                                            uint32_t stride, bool local);
    GlobalTensor<XInType> xGMTensor_;
    GlobalTensor<int32_t> expertIdsGMTensor_;
    GlobalTensor<float> scalesGMTensor_;
    GlobalTensor<float> expertScalesGMTensor_;
    GlobalTensor<float> expandScalesOutGMTensor_;
    GlobalTensor<int64_t> expertTokenNumsOutGMTensor_;
    GlobalTensor<bool> xActiveMaskGMTensor_;
    GlobalTensor<int32_t> expandIdxGMTensor_;
    GlobalTensor<uint32_t> combineServerInfoGMTensor_;
    GlobalTensor<uint32_t> selfDataStatusGMTensor_;

    LocalTensor<int32_t> expertIdsTensor_;
    LocalTensor<int32_t> statusTensor_;
    LocalTensor<uint64_t> copyStatusTensor_;
    LocalTensor<uint32_t> combineBitmapTensor_;
    // A pair is determined by the UB domain size, independently of token and expert counts.
    uint32_t pairHalf_{0U};
    bool streaming_{false};
    __aicore__ inline void ConfigureStreaming();
    uint64_t pairPlanOffset_{0U};
    uint32_t pairPlanCursor_{0U};
    uint32_t pairPlanLimit_{0U};
    uint32_t pairWorkers_{0U};
    uint32_t pairStoreBase_{0U};
    uint32_t gatherStoreBase_{0U};
    uint32_t usableUbBytes_{0U};
    __aicore__ inline void MakePairPlan(uint32_t lane);
    __aicore__ inline void InitPairPlan(const MoeDistributeDispatchV2Info* info);
    __aicore__ inline void PublishPairWord(uint32_t server, uint32_t record, uint32_t value);
    __aicore__ inline void RecordPairRoute(uint32_t server, uint32_t token, uint32_t all, uint32_t away);
    LocalTensor<bool> expertMaskInputTensor_;
    LocalTensor<uint64_t> commFlagTensor_;
    LocalTensor<int32_t> sendCntTensor_;
    LocalTensor<uint32_t> pendingTokenIds_;

    LocalTensor<int64_t> tokenNumBuf_;
    LocalTensor<uint64_t> sumCoreBuf_;
    LocalTensor<uint64_t> sumLocalBuf_;
    LocalTensor<uint64_t> countReadyBuf_;
    LocalTensor<XCommInType> tokenDataBuf_;
    LocalTensor<bool> quantExpertMaskBuf_;
    LocalTensor<uint8_t> quantExpertMaskScratchBuf_;
    LocalTensor<uint8_t> dstExpBuf_;
    LocalTensor<uint8_t> subExpBuf_;
    LocalTensor<uint8_t> gatherMaskBuf_;
    LocalTensor<XCommInType> gatherPacketBuf_;
    LocalTensor<uint64_t> flagPrefetchBuf_;
    uint32_t flagPrefetchDepth_{0};
    uint32_t flagSlotWords_{0};
    uint32_t gatherPacketSlot_{0};
    bool gatherPair_{false};
    bool dedicatedMaskForward_{false};
    bool fastGatherPack_{false};
    bool shareRouteFrame_{false};
    uint32_t quantBufferNum_{0};
    bool independentInput_{false};
    __aicore__ inline void BeginQuantInputs();
    uint32_t gatherPacketBufferNum_{0};
    uint32_t gatherInputBufferNum_{0};
    uint32_t copyBufferNum_{0};
    // WaitCumSumFlag retires the flag comparison before local copy starts.
    // Reuse its UB block for addresses, flag and payload descriptors, and pair IDs.
    static constexpr uint32_t COPY_SOURCE = 0U;
    static constexpr uint32_t COPY_FLAG = MAX_LOCAL_SEND_BUFFERS;
    static constexpr uint32_t COPY_PAYLOAD = 2U * MAX_LOCAL_SEND_BUFFERS;
    static constexpr uint32_t COPY_PAIR = 3U * MAX_LOCAL_SEND_BUFFERS;
    static_assert((COPY_PAIR + MAX_LOCAL_SEND_BUFFERS) * sizeof(uint64_t) <= FLAG_COMPARE_ALIGN);
    uint32_t copyActiveMask_{0U};
    uint32_t countMaskBufferNum_{0};
    uint32_t senderMaskBufferNum_{0};
    LocalTensor<uint8_t> senderMaskBuf_;
    LocalTensor<uint32_t> pendingTokenBuf_;
    LocalTensor<uint8_t> localCopyMaskBuf_;
    LocalTensor<uint32_t> localCopyIndexBuf_;
    LocalTensor<uint16_t> expertFreqBuf_;
    LocalTensor<XOutType> copyTokenBuf_;

    LocalTensor<uint8_t> inputBuf_;
    LocalTensor<uint8_t> countMaskBuf_;
    LocalTensor<XCommInType> quantPacketBuf_;

    GM_ADDR expandXOutGM_;
    GM_ADDR sendCountsOutGM_;
    GM_ADDR windowGM_;
    GM_ADDR statusDataSpaceGm_;

    GM_ADDR workspaceGM_;
    GM_ADDR countReadyGM_;
    uint64_t maskAreaOffset_{0};
    GM_ADDR rawMaskGM_;
    uint32_t maskBytes_{0};
    uint32_t maskCardPayloadBytes_{0};
    uint32_t maskCardBytes_{0};
    uint32_t copyPrefixStart_{0};
    uint64_t expertTokenStride_{0};

    uint32_t axisBS_{0};
    uint32_t axisMaxBS_{0};
    uint32_t combineBitmapTokenNum_{0};
    uint32_t axisH_{0};
    uint32_t axisK_{0};
    uint32_t aivNum_{0};
    uint32_t epWorldSize_{0};
    uint32_t epWorldSizeOriginal_{0};
    int32_t epRankId_{0};
    int32_t serverId_{0};          // 当前卡所在server编号
    int32_t rankSizePerServer_{0}; // 一个server内的rank数 epWorldSize_ -> rankSizePerServer_
    int32_t epRankIdOriginal_{0};
    uint32_t aivId_{0}; // aiv id
    uint32_t moeExpertNum_{0};
    uint32_t globalBS_{0};
    uint32_t moeExpertNumPerRank_{0};
    uint32_t startRankId_{0}; // 当前server的起始卡号 全局编号
    uint32_t expertNumInServer_{0}; // 当前server中共享专家副本数 + moe专家数 totalExpertNum_ -> expertNumInServer_
    uint32_t hOutSize_{0};
    uint32_t hAlignSize_{0};
    uint32_t hCommuSize_{0};
    uint32_t serverTripleOffset_{0};       // server窗记录：srcRank/tokenIndex起始，int32元素偏移
    uint32_t serverExpertIdsOffset_{0};    // server窗记录：expertIds列表起始，int32元素偏移
    uint32_t serverExpertScalesOffset_{0}; // server窗记录：expertScales起始，float元素偏移
    uint32_t serverRecordLen_{0};          // server窗单条记录字节长度（数据+三元组+元数据）
    uint32_t serverRecordBlockCnt_{0};     // server窗单条记录480B块数（写窗/等flag用）
    uint32_t serverRecordAlignLen_{0};     // server窗单条记录512B对齐后长度（记录槽位步长）
    uint32_t routeBlocks_{0U};
    uint32_t routeScratch_{0U};
    uint32_t producerCount_{0U};
    uint32_t producerLane_{0U};
    uint64_t maskSlotBytes_{0};       // Registered mask staging bytes per destination server.
    uint64_t roceSendAreaSize_{0};    // Header and mask staging, separate from receive slots.
    uint64_t roceReceiveSlotSize_{0}; // One source server: header, fixed token slots and mask wire.
    uint64_t roceBufferSize_{0};      // RoCE注册区容量，取自context(与URMA窗口winSize同语义)
    uint64_t roceStateCapacity_{0};   // RoCE单个0/1半区容量=roceBufferSize_/ROCE_DATA_STATE_NUM
    uint32_t dataState_{0};
    uint64_t opSequence_{0}; // 本轮绝对轮次R(win状态块opCnt+1，InitWinState维护)，通信flag统一使用
    uint32_t axisBsAlignSize_{0};
    uint32_t activeMaskBsCnt_{0};
    uint64_t winDataSizeOffsetEp_{0};
    bool isTokenMaskFlag_ = false;
    bool isExpertMaskFlag_ = false;
    uint64_t totalWinSizeEp_{0};
    uint32_t expertTokenNumsType_{1};
    int32_t expertIdsCnt_{0};
    int32_t tokenQuantAlign_{0};
    uint32_t rscvStatusNum_{0};
    uint32_t startStatusIndex_{0};
    uint32_t endStatusIndex_{0};
    uint32_t recStatusNumPerCore_{0};
    uint32_t maxSize_{0};
    uint32_t blockCntPerTokenToExpert_{0};
    uint32_t maxBlockCnt_{0};
    uint32_t serverNum_{0};
    uint32_t hScaleIdxSize_{0};
    uint32_t tokenAlign_{0};
    uint32_t expertScaleAlign_{0};
    uint32_t scaleInBytes_{0};
    uint32_t scaleOutBytes_{0};
    uint32_t aivUsedCumSum_{0};
    uint32_t aivUsedRemotComm_{0}; // 用于专门框间通信的aiv数
    uint32_t aivUsedGather_{0};
    uint32_t copyInAxisH_{0};
    uint32_t copyOutAxisH_{0};

    AscendC::Hcomm<COMM_PROTOCOL_ROCE> hcomm_; // 框间RoCE通信对象
    ContextHolder ctx_;
    __gm__ Mc2MoeContext* stripeContext_{nullptr};
    MoeDistributeDispatchV2Quant<XInType, ExpandXOutType, XOutType, QuantMode, IsSmoothScaleExist> quantInst_;
};

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitRecieveTilingContext(
    const MoeDistributeDispatchV2Info* dispatchV2Info)
{
    InitMaskWorkspace(dispatchV2Info);

    aivId_ = GetBlockIdx();

    totalWinSizeEp_ = static_cast<uint64_t>(dispatchV2Info->totalWinSizeEp);
    epRankId_ = dispatchV2Info->epRankId;
    epRankIdOriginal_ = dispatchV2Info->epRankId;
    quantBufferNum_ = dispatchV2Info->roceQuantBufferNum;
    gatherPacketBufferNum_ = dispatchV2Info->roceGatherBufferNum;
    gatherInputBufferNum_ = gatherPacketBufferNum_;
    copyBufferNum_ = dispatchV2Info->roceCopyBufferNum;
    countMaskBufferNum_ = dispatchV2Info->roceCountMaskBufferNum;
    senderMaskBufferNum_ = dispatchV2Info->roceSenderMaskBufferNum;
    axisBS_ = dispatchV2Info->bs;
    axisH_ = dispatchV2Info->h;
    epWorldSizeOriginal_ = dispatchV2Info->epWorldSize;
    epWorldSize_ = dispatchV2Info->epWorldSize;
    moeExpertNum_ = dispatchV2Info->moeExpertNum;
    globalBS_ = dispatchV2Info->globalBs;
    scaleInBytes_ = dispatchV2Info->scalesCol * dispatchV2Info->scalesTypeSize; // 量化使用
    isTokenMaskFlag_ = dispatchV2Info->isTokenMask;
    isExpertMaskFlag_ = dispatchV2Info->isExpertMask;
    expertTokenNumsType_ = dispatchV2Info->expertTokenNumsType;
    axisK_ = dispatchV2Info->k;
    aivNum_ = dispatchV2Info->aivNum;
    copyInAxisH_ = axisH_;
    copyOutAxisH_ = axisH_;
    if constexpr (Std::IsSame<ExpandXOutType, fp4x2_e2m1_t>::value ||
                  Std::IsSame<ExpandXOutType, fp4x2_e1m2_t>::value) {
        copyOutAxisH_ = Ceil(axisH_, FP4_ELEMS_PER_BYTE); // 这里按照Int8进行搬运
    }
    if constexpr (Std::IsSame<XType, fp4x2_e2m1_t>::value || Std::IsSame<XType, fp4x2_e1m2_t>::value) {
        copyInAxisH_ = Ceil(axisH_, FP4_ELEMS_PER_BYTE); // 这里按照Int8进行搬运
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitMaskWorkspace(
    const MoeDistributeDispatchV2Info* dispatchV2Info)
{
    const auto& info = *dispatchV2Info;
    maskBytes_ = Align32(Ceil(info.globalBs / info.epWorldSize * info.k, BITS_PER_BYTE));
    maskCardPayloadBytes_ = info.moeExpertNum / info.epWorldSize * (UB_ALIGN + maskBytes_);
    maskCardBytes_ = Ceil(maskCardPayloadBytes_, SPLIT_BLOCK_DATA_SIZE) * SERVER_STATE_ALIGN;
    rawMaskGM_ = workspaceGM_;
    countReadyGM_ = rawMaskGM_ + static_cast<uint64_t>(info.moeExpertNum) * (UB_ALIGN + maskBytes_);
    const uint64_t rawTokenBytes = Align32(static_cast<uint64_t>(info.h) * sizeof(half));
    expertTokenStride_ =
        (rawTokenBytes + 2U * UB_ALIGN + SPLIT_BLOCK_DATA_SIZE - 1U) / SPLIT_BLOCK_DATA_SIZE * SERVER_STATE_ALIGN;
    const uint64_t expertCapacity = AscendC::Std::max(1U, info.moeExpertNum / info.epWorldSize);
    maskAreaOffset_ = static_cast<uint64_t>(info.globalBs / info.epWorldSize) * info.epWorldSize * expertCapacity *
                      expertTokenStride_;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitCommInfo(GM_ADDR mc2Context)
{
    ctx_.InitAndCheck(mc2Context, epWorldSize_, totalWinSizeEp_, nullptr, expandXOutGM_);
    stripeContext_ = reinterpret_cast<__gm__ Mc2MoeContext*>(mc2Context);
    uint32_t epRankIdHccl = ctx_.GetEpRankId();
    statusDataSpaceGm_ = ctx_.GetStatusDataSpaceGm();
    selfDataStatusGMTensor_.SetGlobalBuffer(
        reinterpret_cast<__gm__ uint32_t*>(statusDataSpaceGm_ + DISPATCH_STATE_WIN_OFFSET + aivId_ * WIN_ADDR_ALIGN));
    LocalTensor<uint32_t> dataStateTensor(TPosition::VECCALC, 0U, UB_ALIGN / sizeof(uint32_t));
    dataState_ = InitWinState<true>(selfDataStatusGMTensor_, epRankIdHccl, ctx_.GetEpWorldSize(), epRankIdOriginal_,
                                    moeExpertNum_, epWorldSizeOriginal_, globalBS_, dataStateTensor);
    // Protect the state writeback before MTE2 reuses the same UB address for expert IDs.
    DispatchSync<HardEvent::MTE3_MTE2, true>();
    opSequence_ = dataStateTensor.ReinterpretCast<uint64_t>().GetValue(OP_CNT_POSUL);
    rankSizePerServer_ = ctx_.GetRankNumPerUbDomain();
    serverNum_ = epWorldSize_ / rankSizePerServer_;
    ConfigureRoleCores();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ConfigureRoleCores()
{
    aivUsedCumSum_ = ROCE_COUNT_CORES;
    aivUsedRemotComm_ = AscendC::Std::min(serverNum_, MAX_ROCE_SENDER_CORES);
    aivUsedGather_ = aivNum_ - aivUsedRemotComm_ - aivUsedCumSum_;
    if constexpr (ROCE_MAX_GATHER_CORES != 0U) {
        aivUsedGather_ = AscendC::Std::min(aivUsedGather_, ROCE_MAX_GATHER_CORES);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CanPipelineDomains() const
{
    // A pair of domains permits XOR peer selection and disjoint mask/token channels.
    return serverNum_ == 2U && rankSizePerServer_ != 0U && (rankSizePerServer_ & (rankSizePerServer_ - 1U)) == 0U &&
           !isTokenMaskFlag_ && !isExpertMaskFlag_;
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::UsesVectorReceiveCounts() const
{
    // Each VF reads a full vector even when only its active lanes are stored.
    const uint32_t lanes = SIZE_ALIGN_256 / sizeof(uint32_t);
    return recStatusNumPerCore_ != 0U && Ceil(recStatusNumPerCore_, lanes) * lanes <= rscvStatusNum_;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitComputeInfo()
{
    axisMaxBS_ = globalBS_ / epWorldSizeOriginal_;
    combineBitmapTokenNum_ = Align32(axisMaxBS_ * sizeof(uint32_t)) / sizeof(uint32_t);
    moeExpertNumPerRank_ = moeExpertNum_ / epWorldSize_;
    serverId_ = epRankId_ / rankSizePerServer_;
    startRankId_ = serverId_ * rankSizePerServer_;
    expertNumInServer_ = rankSizePerServer_ * moeExpertNumPerRank_;
    expertIdsCnt_ = axisBS_ * axisK_;
    rscvStatusNum_ = epWorldSize_ * moeExpertNumPerRank_;
    dedicatedMaskForward_ = CanPipelineDomains() && aivNum_ >= 2U * aivUsedCumSum_ + aivUsedRemotComm_ + aivUsedGather_;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitPairPlan(
    const MoeDistributeDispatchV2Info* info)
{
    // Bank: original Combine | original Dispatch | grouped raw rows | relay plans.
    // In particular, enough room for the legacy Dispatch mask plane must remain.
    const uint64_t bank = totalWinSizeEp_ / 2U;
    const uint64_t plan = static_cast<uint64_t>(serverNum_) * (axisMaxBS_ + 1U) * UB_ALIGN +
                          Align32(serverNum_ * axisMaxBS_ * sizeof(uint32_t));
    const uint64_t original =
        info->roceDispatchOffset + maskAreaOffset_ + static_cast<uint64_t>(epWorldSize_) * maskCardBytes_;
    const uint64_t bfRow =
        ((Align32(axisH_ * sizeof(half)) + sizeof(float) + SPLIT_BLOCK_DATA_SIZE - 1U) / SPLIT_BLOCK_DATA_SIZE) *
        SERVER_STATE_ALIGN;
    const uint64_t raw = static_cast<uint64_t>(serverNum_) * axisMaxBS_ * axisK_ * bfRow;
    if (CanPipelineDomains() && stripeContext_->directGatherQpCapacity != 0U && rankSizePerServer_ > 1U &&
        epRankIdOriginal_ == epRankId_ && epWorldSize_ == epWorldSizeOriginal_ && axisMaxBS_ != 0U &&
        original + raw + plan <= bank) {
        pairHalf_ = rankSizePerServer_ / 2U;
        pairPlanOffset_ = bank - plan - info->roceDispatchOffset;
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ConfigureStreaming()
{
    if constexpr (SHARED_INT8) {
        // One completion record per producer and stripe. Keep the original
        // forwarding schedule when the producers cannot fill enough waves.
        const uint64_t packets = static_cast<uint64_t>(gatherInputBufferNum_) * serverRecordAlignLen_;
        const uint64_t probes =
            static_cast<uint64_t>(gatherInputBufferNum_) * GetFlagCheckBufferSize(serverRecordBlockCnt_);
        const uint64_t directory =
            routeScratch_ + AscendC::Std::max(probes, static_cast<uint64_t>(GetFlagCheckBufferSize(MASK_TILE_BLOCKS)));
        streaming_ = shareRouteFrame_ && routeBlocks_ != 0U && pairWorkers_ != 0U &&
                     static_cast<uint64_t>(axisMaxBS_) * serverNum_ >= MAX_STRIPES * aivNum_ && aivUsedGather_ != 0U &&
                     aivUsedGather_ <= MASK_TILE_BLOCKS && gatherInputBufferNum_ >= 2U &&
                     gatherInputBufferNum_ <= EVENT_ID7 && packets + directory <= usableUbBytes_ &&
                     MAX_STRIPES * aivUsedGather_ * UB_ALIGN <= maskSlotBytes_;
    }
    // The tagged count and full original masks keep their public locations.
    // Spare words in the header name this Dispatch bank and transfer generation.
    if (aivId_ == 0U) {
        auto* header = combineServerInfoGMTensor_.GetPhyAddr(0U);
        AscendC::WriteGmByPassDCache(header + 1U, pairHalf_ != 0U ? (0x50413810U | dataState_) : 0U);
        if (pairHalf_ != 0U) {
            AscendC::WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(header + 2U), opSequence_);
            const uint64_t capacity = stripeContext_->directGatherQpCapacity;
            AscendC::WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(header + 4U), (capacity << 32U) | aivNum_);
            AscendC::WriteGmByPassDCache(header + 6U, static_cast<uint32_t>(Streaming()));
        }
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PublishPairWord(uint32_t server,
                                                                                          uint32_t record,
                                                                                          uint32_t value)
{
    // Each record is one aligned transaction. Reserve a new source for each
    // pending MTE3 and fence the arena before recycling its first slot.
    if (pairPlanCursor_ == pairPlanLimit_) {
        DispatchSync<HardEvent::MTE3_S, true>();
        pairPlanCursor_ = 0U;
    }
    const uint32_t index = pairPlanCursor_++ * (UB_ALIGN / sizeof(uint64_t));
    LocalTensor<uint64_t> words = combineBitmapTensor_.ReinterpretCast<uint64_t>();
    words.SetValue(index, value);
    words.SetValue(index + 1U, 0ULL);
    words.SetValue(index + 2U, 0ULL);
    words.SetValue(index + 3U, opSequence_);
    const uint64_t row = static_cast<uint64_t>(server) * (axisMaxBS_ + 1U) + record;
    GM_ADDR dest = GetWindAddrByRankId(epRankId_ ^ pairHalf_) + pairPlanOffset_ + row * UB_ALIGN;
    GlobalTensor<uint64_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(dest));
    dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DispatchSync<HardEvent::S_MTE3, true>();
    DataCopy(dst, words[index], UB_ALIGN / sizeof(uint64_t));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::RecordPairRoute(uint32_t server,
                                                                                          uint32_t token, uint32_t all,
                                                                                          uint32_t away)
{
    // The representative is the lowest original TopK slot in the remote half.
    const uint32_t primary = (all & ~away) | (away & (0U - away));
    auto* own = reinterpret_cast<__gm__ uint32_t*>(windowGM_ + pairPlanOffset_ +
                                                   static_cast<uint64_t>(serverNum_) * (axisMaxBS_ + 1U) * UB_ALIGN);
    const uint64_t local = static_cast<uint64_t>(server) * axisMaxBS_ + token;
    const uint64_t out = GetCombineServerInfoOffset(server) + UB_ALIGN / sizeof(uint32_t) + token;
    if (pairPlanLimit_ >= 3U) {
        // Every pending MTE3 source is an independent aligned UB row.
        // PublishPairWord fences the two new scalar stores and its own
        // third row together. The two local words stay at the public
        // and private addresses expected by the next Combine kernel.
        if (pairPlanLimit_ - pairPlanCursor_ < 3U) {
            DispatchSync<HardEvent::MTE3_S, true>();
            pairPlanCursor_ = 0U;
        }
        const uint32_t first = pairPlanCursor_ * (UB_ALIGN / sizeof(uint32_t));
        const uint32_t second = first + UB_ALIGN / sizeof(uint32_t);
        pairPlanCursor_ += 2U;
        combineBitmapTensor_.SetValue(first, all);
        combineBitmapTensor_.SetValue(second, primary);
        PublishPairWord(server, token, away);
        GlobalTensor<uint32_t> plan;
        plan.SetGlobalBuffer(own);
        plan.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams word{1U, uint32_t(sizeof(uint32_t)), 0U, 0U, 0U};
        DataCopyPad(combineServerInfoGMTensor_[out], combineBitmapTensor_[first], word);
        DataCopyPad(plan[local], combineBitmapTensor_[second], word);
        return;
    }
    AscendC::WriteGmByPassDCache(combineServerInfoGMTensor_.GetPhyAddr(out), all);
    AscendC::WriteGmByPassDCache(own + local, primary);
    PublishPairWord(server, token, away);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitSetWindows(
    const MoeDistributeDispatchV2Info* dispatchV2Info)
{
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    for (int tempepRankId = 0; tempepRankId < epWorldSize_; tempepRankId++) {
        OOMCheckAddrRange<XOutType>(reinterpret_cast<__gm__ XOutType*>(GetWindAddrByRankId(tempepRankId)),
                                    totalWinSizeEp_);
        OOMCheckAddrRange<float>(reinterpret_cast<__gm__ float*>(GetWindStateAddrByRankId(tempepRankId)), STATE_SIZE);
    }
#endif
    winDataSizeOffsetEp_ = dataState_ * (totalWinSizeEp_ / 2) + dispatchV2Info->roceDispatchOffset;
    windowGM_ = GetWindAddrByRankId(epRankIdOriginal_);
#if defined(ASCENDC_OOM) && ASCENDC_OOM == 1
    GlobalTensor<XOutType> winDouble;
    winDouble.SetGlobalBuffer(reinterpret_cast<__gm__ XOutType*>(windowGM_));
    winDouble.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    OOMCheckAddrRange<XOutType>((__gm__ XOutType*)(winDouble.GetPhyAddr()), totalWinSizeEp_);
#endif
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitExtraInfo()
{
    hOutSize_ = copyOutAxisH_ * sizeof(XOutType);
    quantInst_.QuantInit(hAlignSize_, hOutSize_, scaleInBytes_, tokenQuantAlign_, hScaleIdxSize_, scaleOutBytes_,
                         axisH_);
    if constexpr (QuantMode == MX_QUANT || QuantMode == MX_QUANT_CLIP) {
        // MX loads two vector registers (256 FP16/BF16 elements) even on the last iteration.
        hAlignSize_ = Align256(axisH_) * sizeof(XInType);
    }
    hScaleIdxSize_ = Align32(hScaleIdxSize_);
    expertScaleAlign_ = hScaleIdxSize_ / sizeof(uint32_t);
    tokenAlign_ = hScaleIdxSize_ + UB_ALIGN;
    serverTripleOffset_ = tokenQuantAlign_;
    serverExpertIdsOffset_ = serverTripleOffset_ + UB_ALIGN / sizeof(int32_t);
    serverExpertScalesOffset_ = serverExpertIdsOffset_ + Align32(axisK_ * sizeof(int32_t)) / sizeof(int32_t);
    serverRecordLen_ = serverExpertScalesOffset_ * sizeof(int32_t) + Align32(axisK_ * sizeof(float));
    serverRecordBlockCnt_ = Ceil(serverRecordLen_, SPLIT_BLOCK_DATA_SIZE);
    maskSlotBytes_ = static_cast<uint64_t>(rankSizePerServer_) * maskCardBytes_;
    roceSendAreaSize_ = static_cast<uint64_t>(serverNum_) * (SERVER_STATE_ALIGN + maskSlotBytes_);
    blockCntPerTokenToExpert_ = Ceil(tokenAlign_, SPLIT_BLOCK_DATA_SIZE);
    serverRecordAlignLen_ = serverRecordBlockCnt_ * SERVER_STATE_ALIGN;
    roceReceiveSlotSize_ =
        SERVER_STATE_ALIGN + static_cast<uint64_t>(axisMaxBS_) * serverRecordAlignLen_ + maskSlotBytes_;
    roceBufferSize_ = ctx_.GetRoceBufferSize();
    roceStateCapacity_ = roceBufferSize_ / ROCE_DATA_STATE_NUM;
    hCommuSize_ = blockCntPerTokenToExpert_ * SERVER_STATE_ALIGN;
    maxBlockCnt_ = AscendC::Std::max(serverRecordBlockCnt_, blockCntPerTokenToExpert_);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitMaskInfo(uint64_t availableBytes)
{
    activeMaskBsCnt_ = axisBS_;
    if (Streaming()) {
        // The primary lanes validate the companion producer before consuming its rows.
        producerCount_ = aivUsedGather_;
        producerLane_ = aivId_ - aivUsedCumSum_ - aivUsedRemotComm_;
        independentInput_ = false;
        return;
    }
    const uint32_t idsBytes = Ceil(expertIdsCnt_ * sizeof(int32_t), ALIGNED_LEN_256) * ALIGNED_LEN_256;
    maxSize_ = AscendC::Std::max(idsBytes, Align32(axisBS_ * sizeof(half)));
    maxSize_ = AscendC::Std::max(maxSize_, GetFlagCheckBufferSize(aivNum_));
    maxSize_ = Ceil(maxSize_, ALIGNED_LEN_256) * ALIGNED_LEN_256;
    const uint32_t dstExpOffset = idsBytes + maxSize_;
    const uint32_t freqOffset = dstExpOffset + maxSize_;
    const uint32_t maskRowsOffset = freqOffset + MASK_HISTOGRAM_BINS * sizeof(uint16_t);
    producerCount_ = aivNum_;
    producerLane_ = aivId_;
    if (routeBlocks_ != 0U) {
        // This lane has the same QP before and after the local barrier.
        // The remaining lanes cover all tokens and the local half of the
        // expert table. Their largest row slice cannot grow.
        const uint32_t owner = aivUsedCumSum_ + (static_cast<uint32_t>(serverId_) ^ 1U);
        --producerCount_;
        producerLane_ = aivId_ == owner ? producerCount_ : aivId_ - (aivId_ > owner ? 1U : 0U);
    }
    const uint32_t maskRowsBytes =
        Align32(AscendC::Std::max(maxSize_, Ceil(moeExpertNum_, aivNum_) * (UB_ALIGN + maskBytes_)));
    // Split the same UB into two non-overlapping live regions only
    // when both fit. Bound the initial producer slots by local token work.
    const uint32_t tokens = producerLane_ < axisBS_ ? Ceil(axisBS_ - producerLane_, producerCount_) : 0U;
    const uint32_t slots = AscendC::Std::min(quantBufferNum_, tokens);
    const uint32_t maskEnd =
        maskRowsOffset + maskRowsBytes + (isExpertMaskFlag_ ? Align32(expertIdsCnt_ * sizeof(bool)) : 0U);
    const uint32_t budget = static_cast<uint32_t>(AscendC::Std::min(availableBytes, uint64_t{248U * 1024U})) /
                            ALIGNED_LEN_256 * ALIGNED_LEN_256;
    const uint32_t maskSpan = Ceil(maskEnd, ALIGNED_LEN_256) * ALIGNED_LEN_256;
    const uint32_t freeBytes = budget > maskSpan ? budget - maskSpan : 0U;
    const uint64_t perRow =
        static_cast<uint64_t>(Align32(hAlignSize_)) + 2ULL * serverRecordAlignLen_ + Align32(axisK_);
    // Count both optional scratch tensors here. Overestimating scratch
    // leaves prefetch off, with the same vector path and slot layout.
    constexpr uint32_t floatVectors = SHARED_INT8 ? 3U : 1U;
    const uint64_t scratch = static_cast<uint64_t>(Align32(axisK_ * sizeof(half))) + Align32(axisK_ * sizeof(int32_t)) +
                             floatVectors * Align32(axisH_ * sizeof(float)) +
                             Ceil(serverRecordBlockCnt_ * UB_ALIGN, SIZE_ALIGN_256) * SIZE_ALIGN_256;
    independentInput_ = slots > 0U && slots * perRow + scratch <= freeBytes;
    const uint32_t maskBase = independentInput_ ? freeBytes : 0U;
    expertIdsTensor_ = LocalTensor<int32_t>(TPosition::VECCALC, maskBase, idsBytes / sizeof(int32_t));
    gatherMaskBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, maskBase + idsBytes, maxSize_);
    dstExpBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, maskBase + dstExpOffset, maxSize_);
    expertFreqBuf_ = LocalTensor<uint16_t>(TPosition::VECCALC, maskBase + freqOffset, MASK_HISTOGRAM_BINS);
    subExpBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, maskBase + maskRowsOffset, maskRowsBytes);
    if (isExpertMaskFlag_) {
        expertMaskInputTensor_ = LocalTensor<bool>(TPosition::VECCALC, maskBase + maskRowsOffset + maskRowsBytes,
                                                   Align32(expertIdsCnt_ * sizeof(bool)) / sizeof(bool));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::Init(
    GM_ADDR mc2Context, GM_ADDR x, GM_ADDR expertIds, GM_ADDR scales, GM_ADDR xActiveMask, GM_ADDR expertScales,
    GM_ADDR elasticInfo, GM_ADDR expandXOut, GM_ADDR dynamicScalesOut, GM_ADDR expandIdxOut, GM_ADDR expertTokenNumsOut,
    GM_ADDR sendCountsOut, GM_ADDR expandScalesOut, GM_ADDR workspaceGM,
    const MoeDistributeDispatchV2Info* dispatchV2Info)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
    xGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ XInType*>(x));
    xGMTensor_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    xActiveMaskGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ bool*>(xActiveMask));
    expertScalesGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(expertScales));
    expandScalesOutGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(expandScalesOut));
    expertIdsGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expertIds));
    quantInst_.dynamicScalesOutGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dynamicScalesOut));
    expertTokenNumsOutGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(expertTokenNumsOut));
    expandIdxGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expandIdxOut));
    combineServerInfoGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(
        expandIdxOut + static_cast<uint64_t>(dispatchV2Info->a) * EXPAND_IDX_INFO * sizeof(int32_t)));
    workspaceGM_ = workspaceGM;
    expandXOutGM_ = expandXOut;
    sendCountsOutGM_ = sendCountsOut; // 无GlobalTensor
    if constexpr (IsSmoothScaleExist) {
        scalesGMTensor_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));
    }
    InitRecieveTilingContext(dispatchV2Info);
    InitCommInfo(mc2Context);
    InitComputeInfo();
    InitSetWindows(dispatchV2Info);
    InitPairPlan(dispatchV2Info);
    InitExtraInfo();
    // The decision uses the common wire layout. It cannot depend on
    // rank-local occupancy, peer progress, or the number of active rows.
    // Keep all weights only when the complete server record already fits
    // the expert slot. Its byte count and flag locations never change.
    if constexpr (SHARED_INT8 || SHARED_MX) {
        shareRouteFrame_ = CanPipelineDomains() && rankSizePerServer_ <= sizeof(uint32_t) * BITS_PER_BYTE &&
                           axisK_ != 0U && axisK_ <= sizeof(uint32_t) * BITS_PER_BYTE &&
                           serverRecordBlockCnt_ == blockCntPerTokenToExpert_ && hCommuSize_ <= expertTokenStride_ &&
                           serverExpertScalesOffset_ + axisK_ <=
                               blockCntPerTokenToExpert_ * (SPLIT_BLOCK_DATA_SIZE / sizeof(uint32_t));
        if (shareRouteFrame_) {
            // The mask plane and both Combine regions retain their
            // original offsets. Only pack the immutable data prefix.
            expertTokenStride_ = hCommuSize_;
            // Reserve one MTE2_S event outside the mask queue.
            copyBufferNum_ = AscendC::Std::min(copyBufferNum_, static_cast<uint32_t>(EVENT_ID7));
        }
    }
    // Matched Domain Pair8 requires full unmasked token records. This is
    // the existing window and topology admission, independent of H or BS.
    const uint32_t used = 2U * aivUsedCumSum_ + aivUsedRemotComm_ + aivUsedGather_;
    const uint64_t space =
        AscendC::Std::min(uint64_t{248U * 1024U}, static_cast<uint64_t>(dispatchV2Info->totalUbSize));
    usableUbBytes_ = static_cast<uint32_t>(space / UB_ALIGN * UB_ALIGN);
    if (pairHalf_ != 0U && dedicatedMaskForward_ && aivNum_ > used && axisK_ != 0U &&
        axisK_ <= sizeof(uint32_t) * BITS_PER_BYTE &&
        dispatchV2Info->totalUbSize >= 2U * SERVER_STATE_ALIGN + SIZE_ALIGN_256) {
        pairWorkers_ = aivNum_ - used;
        pairPlanLimit_ = static_cast<uint32_t>((space - 2U * SERVER_STATE_ALIGN) / UB_ALIGN);
    }
    ConfigureRouteMessage(dispatchV2Info->totalUbSize);
    ConfigureStreaming();
    InitMaskInfo(dispatchV2Info->totalUbSize);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CalcSplitRange(
    uint32_t totalCnt, uint32_t coreNum, uint32_t relativeId, uint32_t& startIdx, uint32_t& endIdx, uint32_t& perCnt)
{
    perCnt = totalCnt / coreNum;
    uint32_t remainderCnt = totalCnt % coreNum;
    if (relativeId < remainderCnt) {
        perCnt += 1;
        startIdx = relativeId * perCnt;
    } else {
        startIdx = perCnt * relativeId + remainderCnt;
    }
    endIdx = startIdx + perCnt;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SplitToCore(
    uint32_t curSendCnt, uint32_t startAivId, uint32_t curUseAivNum, uint32_t& startTokenId, uint32_t& endTokenId,
    uint32_t& sendTokenNum)
{
    CalcSplitRange(curSendCnt, curUseAivNum, aivId_ - startAivId, startTokenId, endTokenId, sendTokenNum);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitMaskReSource()
{
    if (isExpertMaskFlag_) {
        DataCopyPadExtParams<bool> maskCopyPadParams{false, 0U, 0U, 0U};
        DataCopyExtParams maskParams{1U, static_cast<uint32_t>(expertIdsCnt_ * sizeof(bool)), 0U, 0U, 0U};
        DataCopyPad(expertMaskInputTensor_, xActiveMaskGMTensor_, maskParams, maskCopyPadParams);
    }

    DataCopyExtParams expertIdsCntParams = {1U, static_cast<uint32_t>(expertIdsCnt_ * sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> expertIdsCntCopyPadParams{false, 0U, 0U, 0U};
    DataCopyPad(expertIdsTensor_, expertIdsGMTensor_, expertIdsCntParams, expertIdsCntCopyPadParams); // copy expertid
    DispatchSync<HardEvent::MTE2_V, true>(); // 后续全部都需要依赖此数据，在这里全部一起等待
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::TokenActiveMaskCal()
{
    // 搬运x_active_mask, 当前仅用于计算有效token总数
    axisBsAlignSize_ = Ceil(axisBS_ * sizeof(bool), UB_ALIGN) * UB_ALIGN;
    LocalTensor<bool> maskInputTensor = dstExpBuf_.ReinterpretCast<bool>();
    LocalTensor<half> maskTmpTensor = subExpBuf_.ReinterpretCast<half>();
    LocalTensor<half> sumOutTensor = gatherMaskBuf_.ReinterpretCast<half>();
    DataCopyExtParams maskParams = {1U, static_cast<uint32_t>(axisBS_ * sizeof(bool)), 0U, 0U, 0U};
    DataCopyPadExtParams<bool> maskCopyPadParams{false, 0U, 0U, 0U};
    DataCopyPad(maskInputTensor, xActiveMaskGMTensor_, maskParams, maskCopyPadParams);
    DispatchSync<HardEvent::MTE2_V, true>();
    LocalTensor<int8_t> maskInputInt8Tensor = maskInputTensor.ReinterpretCast<int8_t>();
    Cast(maskTmpTensor, maskInputInt8Tensor, RoundMode::CAST_NONE, axisBS_);
    SumParams params{1, axisBsAlignSize_, axisBS_};
    // The raw mask is consumed by Cast before Sum reuses its UB on the V pipe.
    Sum(sumOutTensor, maskTmpTensor, maskInputTensor.ReinterpretCast<uint8_t>(), params);
    DispatchSync<HardEvent::V_S, true>();
    activeMaskBsCnt_ = static_cast<int32_t>(sumOutTensor.GetValue(0));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ExpertActiveMaskCal()
{
    ApplyExpertMask(expertIdsTensor_, expertMaskInputTensor_, subExpBuf_.ReinterpretCast<half>(),
                    gatherMaskBuf_.ReinterpretCast<int32_t>(), expertIdsCnt_);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ApplyExpertMask(
    LocalTensor<int32_t> expertIds, LocalTensor<bool> expertMask, LocalTensor<half> halfMask,
    LocalTensor<int32_t> intMask, uint32_t count)
{
    Adds(expertIds, expertIds, moeExpertNum_, count);
    Cast(halfMask, expertMask.ReinterpretCast<int8_t>(), RoundMode::CAST_NONE, count);
    Cast(intMask, halfMask, RoundMode::CAST_RINT, count);
    Mul(expertIds, expertIds, intMask, count);
    Adds(expertIds, expertIds, -moeExpertNum_, count);
    Abs(expertIds, expertIds, count);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CalTokenMask()
{
    InitMaskReSource();
    if (isTokenMaskFlag_) {
        TokenActiveMaskCal();
    }
    if (isExpertMaskFlag_) {
        ExpertActiveMaskCal();
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CalExpertSendMask()
{
    uint32_t firstExpert, endExpert, expertCount;
    const uint32_t span = routeBlocks_ != 0U ? expertNumInServer_ : moeExpertNum_;
    CalcSplitRange(span, producerCount_, producerLane_, firstExpert, endExpert, expertCount);
    if (routeBlocks_ != 0U) {
        firstExpert += static_cast<uint32_t>(serverId_) * expertNumInServer_;
    }
    const uint32_t recordBytes = UB_ALIGN + maskBytes_;
    LocalTensor<uint32_t> expertMaskTensorU32 = subExpBuf_.ReinterpretCast<uint32_t>();
    if (expertCount != 0U) {
        // The IDs are already padded to the vector width in InitMaskInfo.
        // Count only selected lanes. Both the wire count and bit positions
        // come from the same predicates, including any partial final block.
        PipeBarrier<PIPE_V>();
        asc_vf_call<ExpertMaskWire::Build>(reinterpret_cast<__ubuf__ uint32_t*>(expertMaskTensorU32.GetPhyAddr()),
                                           reinterpret_cast<__ubuf__ int32_t*>(expertIdsTensor_.GetPhyAddr()),
                                           firstExpert, expertCount, activeMaskBsCnt_, activeMaskBsCnt_ * axisK_,
                                           recordBytes / sizeof(uint32_t));
        DispatchSync<HardEvent::S_MTE3, true>();
        DispatchSync<HardEvent::V_MTE3, true>();
        GlobalTensor<uint32_t> output;
        output.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint32_t*>(rawMaskGM_ + static_cast<uint64_t>(firstExpert) * recordBytes));
        DataCopy(output, expertMaskTensorU32, expertCount * recordBytes / sizeof(uint32_t));
        // If the two arenas are disjoint, the mask DMA precedes each
        // payload transfer on MTE3. QuantAllTokens waits for every slot.
        // The fallback reuses this arena immediately and needs the fence.
        if (!independentInput_ || quantBufferNum_ == 0U) {
            DispatchSync<HardEvent::MTE3_V, true>();
        }
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetFlagCheckBufferSize(uint32_t flagNum)
{
    uint32_t compareBufferSize = Ceil(flagNum * sizeof(uint64_t), FLAG_COMPARE_ALIGN) * FLAG_COMPARE_ALIGN;
    uint32_t gatherBufferSize = Ceil(flagNum * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN;
    uint32_t compareCount = compareBufferSize / sizeof(uint64_t);
    uint32_t compareMaskSize = Ceil(compareCount, BITS_PER_BYTE * UB_ALIGN) * UB_ALIGN;
    return compareBufferSize + gatherBufferSize + compareMaskSize;
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CheckFlagBySequence(
    LocalTensor<uint64_t> flagTensor, uint32_t flagNum)
{
    if (flagNum == 0) {
        return true;
    }

    uint32_t compareCount =
        Ceil(flagNum * sizeof(uint64_t), FLAG_COMPARE_ALIGN) * FLAG_COMPARE_ALIGN / sizeof(uint64_t);
    uint32_t compareBufferSize = compareCount * sizeof(uint64_t);
    uint32_t gatherBufferSize = Ceil(flagNum * sizeof(uint32_t), UB_ALIGN) * UB_ALIGN;
    LocalTensor<uint8_t> flagBuffer = flagTensor.ReinterpretCast<uint8_t>();
    LocalTensor<uint32_t> gatherOutTensor = flagBuffer[compareBufferSize].ReinterpretCast<uint32_t>();
    LocalTensor<uint8_t> compareMaskTensor = flagBuffer[compareBufferSize + gatherBufferSize];
    LocalTensor<uint32_t> compareMaskU32Tensor = compareMaskTensor.ReinterpretCast<uint32_t>();

    if (flagNum <= 32U) {
        VF_CALL<CheckFlagSequenceVf>(reinterpret_cast<__local_mem__ uint32_t*>(flagTensor.GetPhyAddr()),
                                     reinterpret_cast<__local_mem__ uint32_t*>(gatherOutTensor.GetPhyAddr()), flagNum,
                                     opSequence_);
        DispatchSync<HardEvent::V_S, true>();
        return gatherOutTensor.GetValue(0U) == flagNum * 2U;
    }
    Compares(compareMaskTensor, flagTensor, opSequence_, AscendC::CMPMODE::EQ, compareCount);
    uint64_t arrivedNum = 0;
    GatherMask(gatherOutTensor, flagTensor.ReinterpretCast<uint32_t>(), compareMaskU32Tensor, true, flagNum,
               {1, 1, 0, 0}, arrivedNum);
    DispatchSync<HardEvent::V_S, true>();
    return arrivedNum == flagNum;
}

template <RoceDispatchTypeClass>
template <bool isContinueWait>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WaitFlag(GM_ADDR flagAddr,
                                                                                   LocalTensor<uint64_t> flagInLTTensor,
                                                                                   uint32_t srcStride, uint32_t waitNum)
{
    uint32_t copyNum = 1; // srcStride为0时flag连续存放，可一次拷入
    uint32_t copyBlockLength = waitNum * sizeof(uint64_t);

    if (srcStride != 0) {
        copyNum = waitNum;
        copyBlockLength = sizeof(uint64_t);
    }

    GlobalTensor<uint64_t> flagInGMTensor;
    flagInGMTensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(flagAddr));
    flagInGMTensor.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopyExtParams flagCopyParams{static_cast<uint16_t>(copyNum), copyBlockLength, srcStride, 0, 0};
    DataCopyPadExtParams<uint64_t> flagPadParams{false, 0U, 0U, 0U};
    bool isArrived = false;
    do {
        DataCopyPad<uint64_t, PaddingMode::Compact>(flagInLTTensor, flagInGMTensor, flagCopyParams, flagPadParams);
        DispatchSync<HardEvent::MTE2_V, true>();
        isArrived = CheckFlagBySequence(flagInLTTensor, waitNum);
        DispatchSync<HardEvent::V_MTE2, true>();
        if constexpr (isContinueWait) {
            if (isArrived) { // 循环等待直到全部到达
                break;
            }
        }

    } while (isContinueWait);

    return isArrived;
}

template <RoceDispatchTypeClass>
template <typename T, bool disableL2>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadDataFromWindows(GM_ADDR dataAddr,
                                                                                              uint32_t blockCnt,
                                                                                              LocalTensor<T>& xInTensor)
{
    GlobalTensor<T> dataFlagGlobal;
    dataFlagGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dataAddr));
    if constexpr (disableL2) {
        dataFlagGlobal.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    DataCopyParams srcTokenCopyParams{static_cast<uint16_t>(blockCnt), static_cast<uint32_t>(SPLIT_BLOCK_DATA_SIZE),
                                      static_cast<uint32_t>(SERVER_STATE_ALIGN - SPLIT_BLOCK_DATA_SIZE), 0};
    DataCopyPadParams srcTokenPadParams{false, 0U, 0U, 0U};
    DataCopyPad(xInTensor, dataFlagGlobal, srcTokenCopyParams, srcTokenPadParams);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitMaskFlagBuffer(uint32_t flagOffset)
{
    constexpr uint32_t flagWords = MASK_TILE_BLOCKS * UB_ALIGN / sizeof(uint64_t);
    commFlagTensor_ = LocalTensor<uint64_t>(TPosition::VECCALC, flagOffset, flagWords);
    Duplicate(commFlagTensor_, opSequence_, flagWords);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitMaskWireFlags(uint32_t flagOffset)
{
    InitMaskFlagBuffer(flagOffset);
    const DataCopyParams flags{MASK_TILE_BLOCKS, FLAG_COPY_BLOCK, 0U, INSERT_FLAG_STRIDE};
    LocalTensor<uint64_t> wire = countMaskBuf_.ReinterpretCast<uint64_t>();
    for (uint32_t slot = 0U; slot < countMaskBufferNum_; ++slot) {
        DataCopy(wire[(slot * MASK_TILE_BYTES + SPLIT_BLOCK_DATA_SIZE) / sizeof(uint64_t)], commFlagTensor_, flags);
    }
    DispatchSync<HardEvent::V_MTE3, true>();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadSourceMaskTile(
    const RoceMaskWireTile& tile, LocalTensor<uint8_t>& wire)
{
    GlobalTensor<uint8_t> input;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(tile.source));
    input.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    const uint32_t tail = tile.sourceBytes % SPLIT_BLOCK_DATA_SIZE;
    if (tile.cards == 1U || tail == 0U) {
        const uint32_t fullBlocks = tile.sourceBytes / SPLIT_BLOCK_DATA_SIZE * tile.cards;
        if (fullBlocks != 0U) {
            DataCopy(wire, input,
                     DataCopyParams{static_cast<uint16_t>(fullBlocks), COMM_COPY_BLOCK, 0U, INSERT_DATA_STRIDE});
        }
        if (tail != 0U) {
            DataCopy(wire[fullBlocks * SERVER_STATE_ALIGN], input[fullBlocks * SPLIT_BLOCK_DATA_SIZE], tail);
        }
        return;
    }

    // Group the same block of several short cards into one strided copy.
    for (uint32_t block = 0U; block < tile.blocks; ++block) {
        const uint32_t bytes = block + 1U == tile.blocks ? tail : SPLIT_BLOCK_DATA_SIZE;
        const DataCopyParams copy{static_cast<uint16_t>(tile.cards), static_cast<uint16_t>(bytes / UB_ALIGN),
                                  static_cast<uint16_t>((maskCardPayloadBytes_ - bytes) / UB_ALIGN),
                                  static_cast<uint16_t>((maskCardBytes_ - bytes) / UB_ALIGN)};
        DataCopy(wire[block * SERVER_STATE_ALIGN], input[block * SPLIT_BLOCK_DATA_SIZE], copy);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline RoceMaskWireTile MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetSenderMaskTile(
    GM_ADDR source, GM_ADDR staging, uint32_t item, uint32_t cardsPerTile, uint32_t tilesPerCard)
{
    const uint32_t rank = item / tilesPerCard * cardsPerTile;
    const uint32_t firstBlock = item % tilesPerCard * MASK_TILE_BLOCKS;
    const uint32_t cards = AscendC::Std::min(cardsPerTile, rankSizePerServer_ - rank);
    const uint32_t payloadOffset = firstBlock * SPLIT_BLOCK_DATA_SIZE;
    const uint32_t bytes =
        AscendC::Std::min(maskCardPayloadBytes_ - payloadOffset, MASK_TILE_BLOCKS * SPLIT_BLOCK_DATA_SIZE);
    return {source + static_cast<uint64_t>(rank) * maskCardPayloadBytes_ + payloadOffset,
            staging + static_cast<uint64_t>(rank) * maskCardBytes_ + firstBlock * SERVER_STATE_ALIGN, bytes,
            Ceil(bytes, SPLIT_BLOCK_DATA_SIZE), cards};
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueSenderMask(const RoceMaskWireTile& tile,
                                                                                          uint32_t slot)
{
    AscendC::WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
    LocalTensor<uint8_t> wire = senderMaskBuf_[slot * MASK_TILE_BYTES];
    ReadSourceMaskTile(tile, wire);
    AscendC::SetFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(slot));
}

template <RoceDispatchTypeClass>
__aicore__ inline RoceMaskWireTile MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetForwardMaskTile(
    uint32_t server, uint32_t firstRank, uint32_t item)
{
    const uint32_t tiles = Ceil(maskCardBytes_, MASK_TILE_BLOCKS * SERVER_STATE_ALIGN);
    const uint32_t rank = firstRank + item / tiles;
    const uint32_t offset = item % tiles * MASK_TILE_BLOCKS * SERVER_STATE_ALIGN;
    const uint32_t bytes = AscendC::Std::min(MASK_TILE_BLOCKS * SERVER_STATE_ALIGN, maskCardBytes_ - offset);
    const uint32_t blocks = bytes / SERVER_STATE_ALIGN;
    const uint32_t sourceRank = server * rankSizePerServer_ + epRankId_ % rankSizePerServer_;
    GM_ADDR target = GetWindAddrByRankId(startRankId_ + rank) + maskAreaOffset_ +
                     static_cast<uint64_t>(sourceRank) * maskCardBytes_ + offset;
    if (server == static_cast<uint32_t>(serverId_)) {
        const uint32_t targetRank = server * rankSizePerServer_ + rank;
        const uint32_t payloadOffset = offset / SERVER_STATE_ALIGN * SPLIT_BLOCK_DATA_SIZE;
        const uint32_t payload =
            AscendC::Std::min(maskCardPayloadBytes_ - payloadOffset, blocks * SPLIT_BLOCK_DATA_SIZE);
        GM_ADDR source = rawMaskGM_ + static_cast<uint64_t>(targetRank) * maskCardPayloadBytes_ + payloadOffset;
        return {source, target, payload, blocks};
    }
    GM_ADDR source = GetRoceMaskReceiveAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(serverId_)), server);
    return {source + static_cast<uint64_t>(rank) * maskCardBytes_ + offset, target, bytes, blocks};
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PrefetchMaskFlags(
    const RoceMaskWireTile& tile, uint32_t slot)
{
    SubmitPrefetchedFlag(slot, tile.source + SPLIT_BLOCK_DATA_SIZE, tile.blocks);
}

template <RoceDispatchTypeClass>
__aicore__ inline RoceMaskCountTile MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetCountTile(uint32_t item)
{
    const uint32_t row = UB_ALIGN + maskBytes_;
    const uint32_t blocks = Ceil(moeExpertNumPerRank_ * row, SPLIT_BLOCK_DATA_SIZE);
    const bool full = blocks <= MASK_TILE_BLOCKS;
    const uint32_t first = startStatusIndex_ / epWorldSize_;
    const uint32_t end = Ceil(endStatusIndex_, epWorldSize_);
    const uint32_t experts =
        full ? end - first : (MASK_TILE_BLOCKS * SPLIT_BLOCK_DATA_SIZE - (SPLIT_BLOCK_DATA_SIZE - UB_ALIGN)) / row;
    const uint32_t rankCapacity = full ? MASK_TILE_BLOCKS / blocks : 1U;
    const bool localFirst = CanPipelineDomains();
    uint32_t ranks = rankCapacity;
    if (localFirst) {
        // Align each tile to one server and keep source rank groups UB-aligned where possible.
        ranks = static_cast<uint32_t>(rankSizePerServer_);
        while (ranks > rankCapacity) {
            ranks >>= 1U;
        }
    }
    const uint32_t rankTiles = Ceil(epWorldSize_, ranks);
    const uint32_t expert = first + item / rankTiles * experts;
    uint32_t rankTile = item % rankTiles;
    if (localFirst || (dedicatedMaskForward_ && rankTiles == 2U)) {
        rankTile ^= static_cast<uint32_t>(serverId_) * (rankTiles / 2U);
    }
    const uint32_t rank = rankTile * ranks;
    return {rank, AscendC::Std::min(ranks, epWorldSize_ - rank), expert, AscendC::Std::min(experts, end - expert),
            full};
}

template <RoceDispatchTypeClass>
__aicore__ inline RoceMaskWireTile MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetCountWireTile(
    const RoceMaskCountTile& tile)
{
    const uint32_t row = UB_ALIGN + maskBytes_;
    const uint32_t cardBlocks = Ceil(moeExpertNumPerRank_ * row, SPLIT_BLOCK_DATA_SIZE);
    GM_ADDR card = windowGM_ + maskAreaOffset_ + static_cast<uint64_t>(tile.firstRank) * maskCardBytes_;
    const uint32_t offset = tile.fullCards ? 0U : tile.firstExpert * row;
    const uint32_t bytes = tile.fullCards ? tile.ranks * cardBlocks * SPLIT_BLOCK_DATA_SIZE : tile.experts * row;
    return {card + offset / SPLIT_BLOCK_DATA_SIZE * SERVER_STATE_ALIGN, nullptr, bytes,
            Ceil(offset % SPLIT_BLOCK_DATA_SIZE + bytes, SPLIT_BLOCK_DATA_SIZE)};
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetCountRowFlagBlocks(
    const RoceMaskCountTile& tile, uint32_t& firstBlock)
{
    // Block-major compact groups must begin at a 32-byte UB boundary.
    if (tile.fullCards && tile.ranks % (UB_ALIGN / sizeof(uint64_t)) == 0U) {
        const uint32_t row = UB_ALIGN + maskBytes_;
        firstBlock = tile.firstExpert * row / SPLIT_BLOCK_DATA_SIZE;
        return Ceil((tile.firstExpert + tile.experts) * row, SPLIT_BLOCK_DATA_SIZE) - firstBlock;
    }
    return 0U;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PrefetchCountFlags(
    const RoceMaskCountTile& tile, uint32_t slot)
{
    uint32_t firstBlock = 0U;
    const uint32_t blocks = GetCountRowFlagBlocks(tile, firstBlock);
    if (blocks == 0U) {
        PrefetchMaskFlags(GetCountWireTile(tile), slot);
        return;
    }
    AscendC::WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    GlobalTensor<uint64_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(
        windowGM_ + maskAreaOffset_ + static_cast<uint64_t>(tile.firstRank) * maskCardBytes_ +
        static_cast<uint64_t>(firstBlock) * SERVER_STATE_ALIGN + SPLIT_BLOCK_DATA_SIZE));
    source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint64_t> destination = flagPrefetchBuf_[slot * flagSlotWords_];
    for (uint32_t block = 0U; block < blocks; ++block) {
        DataCopyPad<uint64_t, PaddingMode::Compact>(
            destination[block * tile.ranks], source[block * SERVER_STATE_ALIGN / sizeof(uint64_t)],
            DataCopyExtParams{static_cast<uint16_t>(tile.ranks), uint32_t(sizeof(uint64_t)),
                              static_cast<uint32_t>(maskCardBytes_ - sizeof(uint64_t)), 0U, 0U},
            DataCopyPadExtParams<uint64_t>{false, 0U, 0U, 0U});
    }
    AscendC::SetFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::TestCountFlags(const RoceMaskCountTile& tile,
                                                                                         uint32_t slot)
{
    uint32_t firstBlock = 0U;
    const uint32_t blocks = GetCountRowFlagBlocks(tile, firstBlock);
    if (blocks == 0U) {
        const auto wire = GetCountWireTile(tile);
        return TestPrefetchedFlag(slot, wire.source + SPLIT_BLOCK_DATA_SIZE, wire.blocks);
    }
    AscendC::WaitFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));
    const bool ready = CheckFlagBySequence(flagPrefetchBuf_[slot * flagSlotWords_], blocks * tile.ranks);
    AscendC::SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    if (!ready) {
        PrefetchCountFlags(tile, slot);
    }
    return ready;
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueCountTile(uint32_t item, uint32_t total)
{
    const uint32_t slot = item % countMaskBufferNum_;
    const auto tile = GetCountTile(item);
    if (!TestCountFlags(tile, slot)) {
        return false;
    }
    if (item >= countMaskBufferNum_) {
        // Refill only after the scalar Count consumer has read this slot.
        DispatchSync<HardEvent::S_MTE2, true>(static_cast<TEventID>(slot));
    }
    LocalTensor<uint32_t> rows = countMaskBuf_.ReinterpretCast<uint32_t>()[slot * MASK_TILE_BYTES / sizeof(uint32_t)];
    ReadReceiveMaskTile(tile, rows);
    AscendC::SetFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
    if (item + countMaskBufferNum_ < total) {
        PrefetchCountFlags(GetCountTile(item + countMaskBufferNum_), slot);
    }
    return true;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitCalCumSumBuffer(bool forward)
{
    const uint32_t wireBytes = countMaskBufferNum_ * MASK_TILE_BYTES;
    const uint32_t prefetchOffset = wireBytes + MASK_TILE_BLOCKS * UB_ALIGN;
    const uint32_t prefetchSlotBytes = GetFlagCheckBufferSize(32U);
    const uint32_t statusOffset = prefetchOffset + countMaskBufferNum_ * prefetchSlotBytes;
    const uint32_t statusBytes = Align32(rscvStatusNum_ * sizeof(int32_t));
    const uint32_t tokenNumOffset = statusOffset + statusBytes;
    const uint32_t tokenNumBytes = Align32(moeExpertNumPerRank_ * sizeof(int64_t));
    const uint32_t sumCoreOffset = tokenNumOffset + tokenNumBytes;
    const uint32_t sumLocalOffset = sumCoreOffset + aivNum_ * UB_ALIGN;
    const uint32_t sumLocalBytes = AscendC::Std::max(aivUsedCumSum_ * UB_ALIGN, GetFlagCheckBufferSize(aivUsedCumSum_));

    countMaskBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, wireBytes);
    if (forward) {
        InitMaskWireFlags(wireBytes);
    }
    InitPrefetchBuffers(prefetchOffset, countMaskBufferNum_, prefetchSlotBytes);
    statusTensor_ = LocalTensor<int32_t>(TPosition::VECCALC, statusOffset, statusBytes / sizeof(int32_t));
    tokenNumBuf_ = LocalTensor<int64_t>(TPosition::VECCALC, tokenNumOffset, tokenNumBytes / sizeof(int64_t));
    sumCoreBuf_ = LocalTensor<uint64_t>(TPosition::VECCALC, sumCoreOffset, aivNum_ * UB_ALIGN / sizeof(uint64_t));
    sumLocalBuf_ = LocalTensor<uint64_t>(TPosition::VECCALC, sumLocalOffset, sumLocalBytes / sizeof(uint64_t));
    countReadyBuf_ =
        LocalTensor<uint64_t>(TPosition::VECCALC, sumLocalOffset + sumLocalBytes, UB_ALIGN / sizeof(uint64_t));
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetCumSum()
{
    LocalTensor<uint64_t>& rows = sumLocalBuf_;
    if (aivId_ == 0U) {
        return 0U;
    }
    WaitFlag<true>(countReadyGM_, rows, UB_ALIGN - sizeof(uint64_t), aivId_);
    GlobalTensor<uint64_t> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(countReadyGM_));
    global.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(rows, global, aivId_ * UB_ALIGN / sizeof(uint64_t));
    DispatchSync<HardEvent::MTE2_S, true>();
    uint32_t base = 0U;
    LocalTensor<uint32_t> counts = rows.ReinterpretCast<uint32_t>();
    for (uint32_t core = 0U; core < aivId_; ++core) {
        base += counts.GetValue(core * UB_ALIGN / sizeof(uint32_t) + 2U);
    }
    return base;
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::OwnsCompleteExpertRows() const
{
    return UsesVectorReceiveCounts() && startStatusIndex_ % epWorldSize_ == 0U &&
           endStatusIndex_ % epWorldSize_ == 0U && moeExpertNumPerRank_ % aivUsedCumSum_ == 0U;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CalRecvAndSetFlag()
{
    uint32_t prefix = GetCumSum();
    const uint32_t initialPrefix = prefix;
    const bool ownsExperts = OwnsCompleteExpertRows();
    const bool vectorPrefix = UsesVectorReceiveCounts();
    if (vectorPrefix) {
        DispatchSync<HardEvent::S_V, true>();
        if (ownsExperts) {
            if (prefix != 0U) {
                Adds(statusTensor_, statusTensor_, static_cast<int32_t>(prefix), recStatusNumPerCore_);
            }
        } else {
            VF_CALL<PrefixCountsVf>(reinterpret_cast<__local_mem__ uint32_t*>(statusTensor_.GetPhyAddr()),
                                    recStatusNumPerCore_, prefix);
        }
    } else {
        for (uint32_t index = 0U; index < recStatusNumPerCore_; ++index) {
            prefix += statusTensor_.GetValue(index);
            statusTensor_.SetValue(index, prefix);
        }
    }
    GlobalTensor<int32_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sendCountsOutGM_));
    if (vectorPrefix) {
        DispatchSync<HardEvent::V_MTE3, true>();
    } else {
        DispatchSync<HardEvent::S_MTE3, true>();
    }
    if (recStatusNumPerCore_ != 0U) {
        DataCopyExtParams copy{1U, recStatusNumPerCore_ * uint32_t(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(output[startStatusIndex_], statusTensor_, copy);
        PipeBarrier<PIPE_MTE3>(); // Complete this core's prefix write before publishing ready.
    }
    LocalTensor<uint64_t>& ready = sumCoreBuf_;
    Duplicate(ready, opSequence_, aivNum_ * UB_ALIGN / sizeof(uint64_t));
    GlobalTensor<uint64_t> flags;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(statusDataSpaceGm_ + CUMSUM_FLAG_OFFSET +
                                                             static_cast<uint64_t>(aivId_) * UB_ALIGN));
    DispatchSync<HardEvent::V_MTE3, true>();
    DataCopy(flags, ready,
             DataCopyParams{static_cast<uint16_t>(aivNum_), 1U, 0U, static_cast<uint16_t>(aivUsedCumSum_ - 1U)});
    // Copy consumes prefixes and bitmaps; expert metadata remains a kernel completion dependency.
    // The prefix MTE3 barrier above completes this writer's output before readiness is published.
    if (ownsExperts) {
        SetOwnedExpertTokenNums(initialPrefix);
    } else if (aivId_ == 0U) {
        if (aivUsedCumSum_ > 1U) {
            DispatchSync<HardEvent::MTE3_MTE2, true>();
            WaitFlag<true>(statusDataSpaceGm_ + CUMSUM_FLAG_OFFSET + UB_ALIGN, sumLocalBuf_,
                           UB_ALIGN - sizeof(uint64_t), aivUsedCumSum_ - 1U);
        }
        SetExpertTokenNums();
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SetOwnedExpertTokenNums(uint32_t prefix)
{
    const uint32_t begin = startStatusIndex_ / epWorldSize_;
    const uint32_t count = recStatusNumPerCore_ / epWorldSize_;
    int32_t previous = static_cast<int32_t>(prefix);
    DispatchSync<HardEvent::V_S, true>();
    for (uint32_t expert = 0U; expert < count; ++expert) {
        const int32_t inclusive = statusTensor_.GetValue((expert + 1U) * epWorldSize_ - 1U);
        tokenNumBuf_.SetValue(expert, expertTokenNumsType_ == 0U ? inclusive : inclusive - previous);
        previous = inclusive;
    }
    DispatchSync<HardEvent::S_MTE3, true>();
    DataCopyPad(expertTokenNumsOutGMTensor_[begin], tokenNumBuf_,
                DataCopyExtParams{1U, count * uint32_t(sizeof(int64_t)), 0U, 0U, 0U});
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SetExpertTokenNums()
{
    GlobalTensor<int32_t> prefixes;
    prefixes.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sendCountsOutGM_));
    prefixes.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DispatchSync<HardEvent::MTE3_MTE2, true>();
    DataCopyPad(statusTensor_, prefixes, DataCopyExtParams{1U, rscvStatusNum_ * uint32_t(sizeof(int32_t)), 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
    DispatchSync<HardEvent::MTE2_S, true>();
    LocalTensor<int64_t>& expertCounts = tokenNumBuf_;
    int32_t previous = 0;
    for (uint32_t expert = 0U; expert < moeExpertNumPerRank_; ++expert) {
        const int32_t inclusive = statusTensor_.GetValue((expert + 1U) * epWorldSize_ - 1U);
        expertCounts.SetValue(expert, expertTokenNumsType_ == 0U ? inclusive : inclusive - previous);
        previous = inclusive;
    }
    DispatchSync<HardEvent::S_MTE3, true>();
    DataCopyPad(expertTokenNumsOutGMTensor_, expertCounts,
                DataCopyExtParams{1U, moeExpertNumPerRank_ * uint32_t(sizeof(int64_t)), 0U, 0U, 0U});
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CalCumSum()
{
    InitCalCumSumBuffer(!dedicatedMaskForward_);
    if (!dedicatedMaskForward_) {
        uint32_t first, end, count;
        SplitToCore(rankSizePerServer_, 0U, aivUsedCumSum_, first, end, count);
        ForwardMaskServer(serverId_, first, end);
        DistributeExpertMasks();
    }
    CollectReceiveCounts();
    PipeBarrier<PIPE_MTE3>();
    ReleasePrefetchBuffers();
    CalRecvAndSetFlag();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ForwardMasksOnCopyCore(uint32_t relativeCore)
{
    uint32_t first, end, count;
    CalcSplitRange(rankSizePerServer_, aivUsedCumSum_, relativeCore, first, end, count);
    const uint32_t local = static_cast<uint32_t>(serverId_);
    if (!Streaming()) {
        InitCalCumSumBuffer(true);
        ForwardMaskServer(local, first, end);
        if (routeBlocks_ == 0U) {
            ForwardMaskServer(local ^ 1U, first, end);
        }
        ReleasePrefetchBuffers();
        if (routeBlocks_ == 0U) {
            return;
        }
    }
    // Reuse a single directory decoder. The local VF does not wait for
    // the remote directory, and its last store precedes reusing the UB.
    for (uint32_t side = Streaming() ? 0U : 1U; side < serverNum_; ++side) {
        PipeBarrier<PIPE_ALL>();
        RebuildMasks(local ^ side, first, count);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PrepareMaskServer(uint32_t server,
                                                                                            uint32_t cardsPerTile,
                                                                                            uint32_t tilesPerCard,
                                                                                            uint32_t tiles)
{
    GM_ADDR staging = GetRoceMaskSendAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(serverId_)), server);
    GM_ADDR source = rawMaskGM_ + static_cast<uint64_t>(server) * rankSizePerServer_ * maskCardPayloadBytes_;
    for (uint32_t slot = 0U; slot < senderMaskBufferNum_; ++slot) {
        IssueSenderMask(GetSenderMaskTile(source, staging, slot, cardsPerTile, tilesPerCard), slot);
    }
    for (uint32_t item = 0U; item < tiles; ++item) {
        const uint32_t slot = item % senderMaskBufferNum_;
        const auto tile = GetSenderMaskTile(source, staging, item, cardsPerTile, tilesPerCard);
        AscendC::WaitFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(slot));
        LocalTensor<uint8_t> wire = senderMaskBuf_[slot * MASK_TILE_BYTES];
        GlobalTensor<uint8_t> target;
        target.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(tile.target));
        DataCopy(target, wire, tile.cards * tile.blocks * SERVER_STATE_ALIGN);
        AscendC::SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
        const uint32_t next = item + senderMaskBufferNum_;
        if (next < tiles) {
            IssueSenderMask(GetSenderMaskTile(source, staging, next, cardsPerTile, tilesPerCard), slot);
        }
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadMaskRows(GM_ADDR wire, uint64_t offset,
                                                                                       uint32_t bytes,
                                                                                       LocalTensor<uint8_t>& rows)
{
    uint32_t copied = 0U;
    while (copied < bytes) {
        const uint64_t position = offset + copied;
        const uint32_t within = position % SPLIT_BLOCK_DATA_SIZE;
        const uint32_t full = within == 0U ? (bytes - copied) / SPLIT_BLOCK_DATA_SIZE : 0U;
        const uint32_t part =
            full ? SPLIT_BLOCK_DATA_SIZE : AscendC::Std::min<uint32_t>(bytes - copied, SPLIT_BLOCK_DATA_SIZE - within);
        const uint32_t blocks = full ? full : 1U;
        GlobalTensor<uint8_t> source;
        source.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t*>(wire + position / SPLIT_BLOCK_DATA_SIZE * SERVER_STATE_ALIGN + within));
        source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopyPad(rows[copied], source, DataCopyExtParams{static_cast<uint16_t>(blocks), part, UB_ALIGN, 0U, 0U},
                    DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
        copied += blocks * part;
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ForwardMaskTile(const RoceMaskWireTile& tile,
                                                                                          uint32_t slot)
{
    AscendC::WaitFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(slot));
    LocalTensor<uint8_t> wire = countMaskBuf_[slot * MASK_TILE_BYTES];
    GlobalTensor<uint8_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(tile.target));
    output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopy(output, wire, tile.blocks * SERVER_STATE_ALIGN);
    AscendC::SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueForwardMask(uint32_t server,
                                                                                           uint32_t firstRank,
                                                                                           uint32_t item,
                                                                                           uint32_t total)
{
    const bool local = server == static_cast<uint32_t>(serverId_);
    const uint32_t slot = item % countMaskBufferNum_;
    const auto tile = GetForwardMaskTile(server, firstRank, item);
    if (!local && !TestPrefetchedFlag(slot, tile.source + SPLIT_BLOCK_DATA_SIZE, tile.blocks)) {
        return false;
    }
    AscendC::WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
    LocalTensor<uint8_t> wire = countMaskBuf_[slot * MASK_TILE_BYTES];
    if (local) {
        ReadSourceMaskTile(tile, wire);
    } else {
        GlobalTensor<uint8_t> input;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(tile.source));
        input.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(wire, input, tile.sourceBytes);
    }
    AscendC::SetFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(slot));
    if (!local && item + countMaskBufferNum_ < total) {
        PrefetchMaskFlags(GetForwardMaskTile(server, firstRank, item + countMaskBufferNum_), slot);
    }
    return true;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ForwardMaskServer(uint32_t server,
                                                                                            uint32_t firstRank,
                                                                                            uint32_t endRank)
{
    const uint32_t total = (endRank - firstRank) * Ceil(maskCardBytes_, MASK_TILE_BLOCKS * SERVER_STATE_ALIGN);
    const bool local = server == static_cast<uint32_t>(serverId_);
    const uint32_t slots = AscendC::Std::min(total, countMaskBufferNum_);
    for (uint32_t slot = 0U; slot < slots; ++slot) {
        AscendC::SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
        if (!local) {
            PrefetchMaskFlags(GetForwardMaskTile(server, firstRank, slot), slot);
        }
    }
    uint32_t issued = 0U;
    for (uint32_t done = 0U; done < total; ++done) {
        do {
            while (issued < total && issued < done + countMaskBufferNum_ &&
                   IssueForwardMask(server, firstRank, issued, total)) {
                ++issued;
            }
        } while (issued == done);
        ForwardMaskTile(GetForwardMaskTile(server, firstRank, done), done % countMaskBufferNum_);
    }
    for (uint32_t slot = 0U; slot < slots; ++slot) {
        AscendC::WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SplitRemoteMaskWork(uint32_t& firstServer,
                                                                                              uint32_t& endServer,
                                                                                              uint32_t& firstRank,
                                                                                              uint32_t& endRank)
{
    const uint32_t remoteServers = serverNum_ - 1U; // Caller excludes the single-server case.
    uint32_t count;
    if (remoteServers > aivUsedCumSum_) {
        SplitToCore(remoteServers, 0U, aivUsedCumSum_, firstServer, endServer, count);
        firstRank = 0U;
        endRank = rankSizePerServer_;
        return;
    }
    const uint32_t coresPerServer = aivUsedCumSum_ / remoteServers;
    const uint32_t extra = aivUsedCumSum_ % remoteServers;
    const uint32_t wideCores = (coresPerServer + 1U) * extra;
    firstServer = aivId_ < wideCores ? aivId_ / (coresPerServer + 1U) : extra + (aivId_ - wideCores) / coresPerServer;
    endServer = firstServer + 1U;
    const uint32_t firstCore = firstServer * coresPerServer + AscendC::Std::min(firstServer, extra);
    const uint32_t groupCores = coresPerServer + (firstServer < extra ? 1U : 0U);
    SplitToCore(rankSizePerServer_, firstCore, groupCores, firstRank, endRank, count);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::DistributeExpertMasks()
{
    if (serverNum_ <= 1U) {
        return;
    }
    uint32_t first, end, firstRank, endRank;
    SplitRemoteMaskWork(first, end, firstRank, endRank);
    if (firstRank == endRank) {
        return;
    }
    const uint32_t local = static_cast<uint32_t>(serverId_);
    for (uint32_t index = first; index < end; ++index) {
        const uint32_t server = index < local ? index : index + 1U;
        ForwardMaskServer(server, firstRank, endRank);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadReceiveCounts(
    const RoceMaskCountTile& tile, LocalTensor<uint32_t>& rows)
{
    if (UsesVectorReceiveCounts()) {
        // MTE2_S is already consumed by the caller. Keep the flag-prefetch event IDs independent.
        DispatchSync<HardEvent::S_V, true>();
        for (uint32_t expert = 0U; expert < tile.experts; ++expert) {
            const uint32_t base = (tile.firstExpert + expert) * epWorldSize_;
            const uint32_t first =
                AscendC::Std::max(tile.firstRank, startStatusIndex_ > base ? startStatusIndex_ - base : 0U);
            if (base >= endStatusIndex_) {
                continue;
            }
            const uint32_t end = AscendC::Std::min(tile.firstRank + tile.ranks, endStatusIndex_ - base);
            if (first >= end) {
                continue;
            }
            const uint32_t destination = base + first - startStatusIndex_;
            const uint32_t source = expert * tile.ranks + first - tile.firstRank;
            if (destination % (UB_ALIGN / sizeof(uint32_t)) == 0U) {
                VF_CALL<GatherCountRowsVf>(
                    reinterpret_cast<__local_mem__ uint32_t*>(rows.GetPhyAddr()),
                    reinterpret_cast<__local_mem__ uint32_t*>(statusTensor_.GetPhyAddr()) + destination, source,
                    end - first);
            } else {
                // Preserve arbitrary EP/core splits without unaligned vector stores.
                for (uint32_t rank = first; rank < end; ++rank) {
                    statusTensor_.SetValue(
                        base + rank - startStatusIndex_,
                        rows.GetValue((expert * tile.ranks + rank - tile.firstRank) * (UB_ALIGN / sizeof(uint32_t)) +
                                      MASK_COUNT_WORD));
                }
            }
        }
        // A later S_MTE2 refill must wait for all vector reads of this wire slot.
        DispatchSync<HardEvent::V_S, true>();
        return 0U; // Reduce the complete per-core status array once after all tiles.
    }
    uint32_t total = 0U;
    for (uint32_t expert = 0U; expert < tile.experts; ++expert) {
        for (uint32_t rank = 0U; rank < tile.ranks; ++rank) {
            const uint32_t pair = (tile.firstExpert + expert) * epWorldSize_ + tile.firstRank + rank;
            if (pair < startStatusIndex_ || pair >= endStatusIndex_) {
                continue;
            }
            const uint32_t offset = (expert * tile.ranks + rank) * UB_ALIGN;
            const uint32_t selected = rows.GetValue(offset / sizeof(uint32_t) + MASK_COUNT_WORD);
            statusTensor_.SetValue(pair - startStatusIndex_, selected);
            total += selected;
        }
    }
    return total;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadReceiveMaskTile(
    const RoceMaskCountTile& tile, LocalTensor<uint32_t>& rows)
{
    const uint32_t row = UB_ALIGN + maskBytes_;
    // Count flags cover the entire header and bitmap of each assigned expert/rank row.
    // Copy waits for the writers of its assigned rows before reading their bitmaps.
    for (uint32_t expert = 0U; expert < tile.experts; ++expert) {
        const uint32_t base = (tile.firstExpert + expert) * epWorldSize_;
        const uint32_t first =
            AscendC::Std::max(tile.firstRank, startStatusIndex_ > base ? startStatusIndex_ - base : 0U);
        const uint32_t end = AscendC::Std::min(tile.firstRank + tile.ranks, endStatusIndex_ - base);
        if (first >= end) {
            continue;
        }
        const uint64_t offset = static_cast<uint64_t>(tile.firstExpert + expert) * row;
        GlobalTensor<uint32_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(
            windowGM_ + maskAreaOffset_ + static_cast<uint64_t>(first) * maskCardBytes_ +
            offset / SPLIT_BLOCK_DATA_SIZE * SERVER_STATE_ALIGN + offset % SPLIT_BLOCK_DATA_SIZE));
        source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        const uint32_t target = (expert * tile.ranks + first - tile.firstRank) * UB_ALIGN / sizeof(uint32_t);
        DataCopyPad(rows[target], source,
                    DataCopyExtParams{static_cast<uint16_t>(end - first), UB_ALIGN,
                                      static_cast<uint32_t>(maskCardBytes_ - UB_ALIGN), 0U, 0U},
                    DataCopyPadExtParams<uint32_t>{false, 0U, 0U, 0U});
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PublishCountReady(uint32_t total)
{
    LocalTensor<uint64_t>& ready = countReadyBuf_;
    Duplicate(ready, opSequence_, UB_ALIGN / sizeof(uint64_t));
    DispatchSync<HardEvent::V_S, true>();
    ready.ReinterpretCast<uint32_t>().SetValue(2, total);
    GlobalTensor<uint64_t> global;
    global.SetGlobalBuffer(
        reinterpret_cast<__gm__ uint64_t*>(countReadyGM_ + static_cast<uint64_t>(aivId_) * UB_ALIGN));
    DispatchSync<HardEvent::S_MTE3, true>();
    DataCopy(global, ready, UB_ALIGN / sizeof(uint64_t));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CollectReceiveCounts()
{
    SplitToCore(rscvStatusNum_, 0U, aivUsedCumSum_, startStatusIndex_, endStatusIndex_, recStatusNumPerCore_);
    if (recStatusNumPerCore_ == 0U) {
        PublishCountReady(0U);
        return;
    }
    const auto first = GetCountTile(0U);
    const uint32_t expertTiles = Ceil(Ceil(endStatusIndex_, epWorldSize_) - first.firstExpert, first.experts);
    const uint32_t total = expertTiles * Ceil(epWorldSize_, first.ranks);
    for (uint32_t item = 0U; item < AscendC::Std::min(total, countMaskBufferNum_); ++item) {
        PrefetchCountFlags(GetCountTile(item), item);
    }
    uint32_t issued = 0U;
    uint32_t sum = 0U;
    for (uint32_t done = 0U; done < total; ++done) {
        do {
            while (issued < total && issued < done + countMaskBufferNum_ && IssueCountTile(issued, total)) {
                ++issued;
            }
        } while (issued == done);
        const uint32_t slot = done % countMaskBufferNum_;
        AscendC::WaitFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
        LocalTensor<uint32_t> rows =
            countMaskBuf_.ReinterpretCast<uint32_t>()[slot * MASK_TILE_BYTES / sizeof(uint32_t)];
        sum += ReadReceiveCounts(GetCountTile(done), rows);
    }
    if (UsesVectorReceiveCounts()) {
        DispatchSync<HardEvent::S_V, true>();
        if (OwnsCompleteExpertRows()) {
            VF_CALL<PrefixCountsVf>(reinterpret_cast<__local_mem__ uint32_t*>(statusTensor_.GetPhyAddr()),
                                    recStatusNumPerCore_, 0U);
            DispatchSync<HardEvent::V_S, true>();
            sum = statusTensor_.GetValue(recStatusNumPerCore_ - 1U);
        } else {
            VF_CALL<SumCountValuesVf>(reinterpret_cast<__local_mem__ uint32_t*>(statusTensor_.GetPhyAddr()),
                                      reinterpret_cast<__local_mem__ uint32_t*>(countReadyBuf_.GetPhyAddr()),
                                      recStatusNumPerCore_);
            DispatchSync<HardEvent::V_S, true>();
            sum = countReadyBuf_.ReinterpretCast<uint32_t>().GetValue(0U);
        }
    }
    PublishCountReady(sum);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PublishLocalServerHeader()
{
    GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(serverId_));
    GM_ADDR header = GetRoceReceiveAddr(base, serverId_);
    auto* activeBs = reinterpret_cast<__gm__ uint32_t*>(header + SERVER_ACTIVE_BS_OFFSET);
    AscendC::WriteGmByPassDCache(activeBs, activeMaskBsCnt_);
    AscendC::WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(header + SPLIT_BLOCK_DATA_SIZE), opSequence_);
}

template <RoceDispatchTypeClass>
__aicore__ inline LocalTensor<uint8_t> MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitSenderBuffers()
{
    const uint32_t wireBytes = senderMaskBufferNum_ * MASK_TILE_BYTES;
    const uint32_t batchOffset = wireBytes + MASK_TILE_BLOCKS * UB_ALIGN;
    senderMaskBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, wireBytes);
    InitMaskFlagBuffer(wireBytes);
    LocalTensor<uint64_t> wire = senderMaskBuf_.ReinterpretCast<uint64_t>();
    const DataCopyParams flags{MASK_TILE_BLOCKS, FLAG_COPY_BLOCK, 0U, INSERT_FLAG_STRIDE};
    for (uint32_t slot = 0U; slot < senderMaskBufferNum_; ++slot) {
        DataCopy(wire[(slot * MASK_TILE_BYTES + SPLIT_BLOCK_DATA_SIZE) / sizeof(uint64_t)], commFlagTensor_, flags);
        AscendC::SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
    }
    DispatchSync<HardEvent::V_MTE3, true>();
    return LocalTensor<uint8_t>(TPosition::VECCALC, batchOffset, 3U * ROCE_WQEBB_BYTES);
}

template <RoceDispatchTypeClass>
template <bool SendMask, bool SendToken>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SubmitServerBatch(
    uint32_t server, GM_ADDR source, LocalTensor<uint8_t> storage)
{
    const uint32_t localServer = static_cast<uint32_t>(serverId_);
    GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(localServer));
    GM_ADDR remote = GetRoceDispatchAddr(GetRoceBaseByServerId(server));
    if constexpr (SendMask) {
        auto maskBatch = hcomm_.MakeBatchHandle(ctx_.GetRoceHandleByServerId(server, localServer, ROCE_CHAN_MASK),
                                                storage, ROCE_WQEBB_BYTES, remote, base);
        hcomm_.WriteNbi(maskBatch, GetRoceMaskReceiveAddr(remote, localServer), GetRoceMaskSendAddr(base, server),
                        static_cast<uint32_t>(maskSlotBytes_));
        hcomm_.BatchCommit(maskBatch);
    }
    if constexpr (SendToken) {
        const uint32_t tokenBytes = static_cast<uint32_t>(
            SERVER_TOKEN_AREA_OFFSET + static_cast<uint64_t>(activeMaskBsCnt_) * serverRecordAlignLen_);
        auto dataBatch =
            hcomm_.MakeBatchHandle(ctx_.GetRoceHandleByServerId(server, localServer, ROCE_CHAN_TOKEN),
                                   storage[SendMask ? ROCE_WQEBB_BYTES : 0U], ROCE_WQEBB_BYTES, remote, base);
        hcomm_.WriteNbi(dataBatch, GetRoceReceiveAddr(remote, localServer), source, tokenBytes);
        hcomm_.BatchCommit(dataBatch);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ConfigureRouteMessage(uint64_t ubBytes)
{
    // This is a wire-format decision. Use only common tiling, never the
    // active row count or route sparsity of an individual source rank.
    if (!dedicatedMaskForward_ || aivUsedRemotComm_ != serverNum_ || !CanPipelineDomains() || axisK_ == 0U ||
        moeExpertNumPerRank_ == 0U) {
        return;
    }
    const uint64_t need = static_cast<uint64_t>(axisMaxBS_) * axisK_ * sizeof(int32_t) + UB_ALIGN;
    const uint64_t frames = (need + SPLIT_BLOCK_DATA_SIZE - 1U) / SPLIT_BLOCK_DATA_SIZE;
    const uint64_t wire = frames * SERVER_STATE_ALIGN;
    const uint64_t limit = AscendC::Std::min(ubBytes, uint64_t{248U * 1024U});
    if (wire >= maskSlotBytes_ || wire > limit) {
        return;
    }
    const uint64_t scratch =
        (frames * SPLIT_BLOCK_DATA_SIZE + ALIGNED_LEN_256 - 1U) / ALIGNED_LEN_256 * ALIGNED_LEN_256;
    const uint64_t cards = Ceil(static_cast<uint32_t>(rankSizePerServer_), aivUsedCumSum_);
    const uint64_t send = scratch + wire + 2U * ROCE_WQEBB_BYTES;
    const uint64_t recv = scratch + GetFlagCheckBufferSize(MASK_TILE_BLOCKS) +
                          cards * (static_cast<uint64_t>(maskCardPayloadBytes_) + maskCardBytes_);
    if (send <= limit && recv <= limit) {
        routeBlocks_ = static_cast<uint32_t>(frames);
        routeScratch_ = static_cast<uint32_t>(scratch);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SendRouteIds(uint32_t peer)
{
    // A single registered slot carries the exact expert IDs and count.
    // Clear all padding, including inactive rows and the last sector.
    const uint32_t words = routeBlocks_ * (SPLIT_BLOCK_DATA_SIZE / sizeof(int32_t));
    const uint32_t bytes = routeBlocks_ * SERVER_STATE_ALIGN;
    LocalTensor<int32_t> ids(TPosition::VECCALC, 0U, routeScratch_ / sizeof(int32_t));
    LocalTensor<uint64_t> wire(TPosition::VECCALC, routeScratch_, bytes / sizeof(uint64_t));
    Duplicate(ids, int32_t{-1}, words);
    Duplicate(wire, opSequence_, bytes / sizeof(uint64_t));
    DispatchSync<HardEvent::V_MTE2, true>();
    if (expertIdsCnt_ != 0) {
        DataCopyExtParams get{1U, static_cast<uint32_t>(expertIdsCnt_ * sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0U};
        DataCopyPad(ids, expertIdsGMTensor_, get, pad);
    }
    DispatchSync<HardEvent::MTE2_S, true>();
    ids.SetValue(words - 1U, static_cast<int32_t>(activeMaskBsCnt_));
    DispatchSync<HardEvent::S_V, true>();
    const DataCopyParams pack{static_cast<uint16_t>(routeBlocks_), COMM_COPY_BLOCK, 0U, INSERT_DATA_STRIDE};
    DataCopy(wire.ReinterpretCast<int32_t>(), ids, pack);
    DispatchSync<HardEvent::V_MTE3, true>();
    const uint32_t local = static_cast<uint32_t>(serverId_);
    GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(local));
    GM_ADDR remote = GetRoceDispatchAddr(GetRoceBaseByServerId(peer));
    GM_ADDR src = GetRoceMaskSendAddr(base, peer);
    GlobalTensor<uint64_t> target;
    target.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(src));
    DataCopy(target, wire, bytes / sizeof(uint64_t));
    PipeBarrier<PIPE_MTE3>();
    LocalTensor<uint8_t> storage(TPosition::VECCALC, routeScratch_ + bytes, 2U * ROCE_WQEBB_BYTES);
    const uint32_t padding =
        (ROCE_WQEBB_BYTES - reinterpret_cast<uintptr_t>(storage.GetPhyAddr()) % ROCE_WQEBB_BYTES) % ROCE_WQEBB_BYTES;
    auto maskBatch = hcomm_.MakeBatchHandle(ctx_.GetRoceHandleByServerId(peer, local, ROCE_CHAN_MASK), storage[padding],
                                            ROCE_WQEBB_BYTES, remote, base);
    hcomm_.WriteNbi(maskBatch, GetRoceMaskReceiveAddr(remote, local), src, bytes);
    hcomm_.BatchCommit(maskBatch);
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::LoadRouteIds(uint32_t server,
                                                                                           LocalTensor<int32_t> ids)
{
    const uint32_t local = static_cast<uint32_t>(serverId_);
    if (server == local) {
        if (expertIdsCnt_ != 0U) {
            DataCopyPad(ids, expertIdsGMTensor_,
                        DataCopyExtParams{1U, static_cast<uint32_t>(expertIdsCnt_ * sizeof(int32_t)), 0U, 0U, 0U},
                        DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
            DispatchSync<HardEvent::MTE2_S, true>();
        }
        return static_cast<uint32_t>(activeMaskBsCnt_);
    }
    GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(local));
    GM_ADDR source = GetRoceMaskReceiveAddr(base, server);
    const uint32_t words = routeBlocks_ * (SPLIT_BLOCK_DATA_SIZE / sizeof(int32_t));
    const uint32_t checkBytes = GetFlagCheckBufferSize(MASK_TILE_BLOCKS);
    LocalTensor<uint64_t> flags(TPosition::VECCALC, routeScratch_, checkBytes / sizeof(uint64_t));
    // No record, including the final count, is consumed before *all*
    // contributing sectors belong to this invocation.
    for (uint32_t offset = 0U; offset < routeBlocks_; offset += MASK_TILE_BLOCKS) {
        const uint32_t take = AscendC::Std::min(routeBlocks_ - offset, MASK_TILE_BLOCKS);
        WaitFlag<true>(source + offset * SERVER_STATE_ALIGN + SPLIT_BLOCK_DATA_SIZE, flags,
                       SERVER_STATE_ALIGN - sizeof(uint64_t), take);
    }
    ReadDataFromWindows<int32_t, true>(source, routeBlocks_, ids);
    DispatchSync<HardEvent::MTE2_S, true>();
    const uint32_t active = static_cast<uint32_t>(ids.GetValue(words - 1U));
    if (active > axisMaxBS_) {
        AscendC::Trap();
        return 0U;
    }
    return active;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::RebuildMasks(uint32_t server, uint32_t first,
                                                                                       uint32_t count)
{
    if (count == 0U) {
        return;
    }
    const uint32_t rowsAt = routeScratch_ + GetFlagCheckBufferSize(MASK_TILE_BLOCKS);
    const uint32_t wireAt = rowsAt + count * maskCardPayloadBytes_;
    LocalTensor<int32_t> ids(TPosition::VECCALC, 0U, routeScratch_ / sizeof(int32_t));
    LocalTensor<uint32_t> rows(TPosition::VECCALC, rowsAt, count * maskCardPayloadBytes_ / sizeof(uint32_t));
    LocalTensor<uint64_t> wire(TPosition::VECCALC, wireAt, count * maskCardBytes_ / sizeof(uint64_t));
    const uint32_t active = LoadRouteIds(server, ids);
    DispatchSync<HardEvent::S_V, true>();
    Duplicate(rows, uint32_t{0}, count * maskCardPayloadBytes_ / sizeof(uint32_t));
    Duplicate(wire, opSequence_, count * maskCardBytes_ / sizeof(uint64_t));
    PipeBarrier<PIPE_V>();
    asc_vf_call<ExpertMaskWire::Build>(reinterpret_cast<__ubuf__ uint32_t*>(rows.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ int32_t*>(ids.GetPhyAddr()),
                                       (startRankId_ + first) * moeExpertNumPerRank_, count * moeExpertNumPerRank_,
                                       active, active * axisK_, (UB_ALIGN + maskBytes_) / sizeof(uint32_t));
    PipeBarrier<PIPE_V>();
    const uint32_t blocks = maskCardPayloadBytes_ / SPLIT_BLOCK_DATA_SIZE;
    const uint32_t tail = maskCardPayloadBytes_ % SPLIT_BLOCK_DATA_SIZE;
    auto packed = wire.ReinterpretCast<uint32_t>();
    const DataCopyParams pack{static_cast<uint16_t>(blocks), COMM_COPY_BLOCK, 0U, INSERT_DATA_STRIDE};
    for (uint32_t card = 0U; card < count; ++card) {
        const uint32_t src = card * maskCardPayloadBytes_;
        const uint32_t dst = card * maskCardBytes_;
        if (blocks != 0U) {
            DataCopy(packed[dst / sizeof(uint32_t)], rows[src / sizeof(uint32_t)], pack);
        }
        if (tail != 0U) {
            DataCopy(packed[(dst + blocks * SERVER_STATE_ALIGN) / sizeof(uint32_t)],
                     rows[(src + blocks * SPLIT_BLOCK_DATA_SIZE) / sizeof(uint32_t)], tail / sizeof(uint32_t));
        }
    }
    DispatchSync<HardEvent::V_MTE3, true>();
    for (uint32_t card = 0U; card < count; ++card) {
        const auto tile = GetForwardMaskTile(server, first + card, 0U);
        GlobalTensor<uint64_t> dest;
        dest.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(tile.target));
        dest.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(dest, wire[card * maskCardBytes_ / sizeof(uint64_t)], maskCardBytes_ / sizeof(uint64_t));
    }
    DispatchSync<HardEvent::MTE3_S, true>();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SendRouteStripe(bool prefix)
{
    // Two servers, exactly one remote peer. Its validated handles start
    // with the token and mask queues, followed by the spare queues.
    // The mask owner posts the route IDs first. In the streaming path
    // the split unit is a full producer wave, including a partial tail.
    const uint32_t rows = static_cast<uint32_t>(activeMaskBsCnt_);
    const uint32_t width = Streaming() ? producerCount_ : 1U;
    const uint32_t units = Ceil(rows, width);
    const uint32_t lanes = StripeCount(units);
    const uint32_t owner = prefix ? ROCE_CHAN_TOKEN : ROCE_CHAN_MASK;
    if (owner >= lanes) {
        return;
    }
    const uint32_t per = units / lanes;
    const uint32_t extra = units - per * lanes;
    const uint64_t stride = serverRecordAlignLen_;
    const uint32_t local = static_cast<uint32_t>(serverId_);
    const uint32_t remote = local ^ 1U;
    GM_ADDR src = GetRoceDispatchAddr(GetRoceBaseByServerId(local));
    GM_ADDR dst = GetRoceDispatchAddr(GetRoceBaseByServerId(remote));
    GM_ADDR send = GetRoceReceiveAddr(src, local);
    GM_ADDR receive = GetRoceReceiveAddr(dst, local);
    // The two AIVs submit disjoint SQs. Never reuse scratch between commits.
    constexpr uint32_t wqeBytes = (MAX_STRIPES / 2U + 1U) * ROCE_WQEBB_BYTES;
    LocalTensor<uint8_t> scratch(TPosition::VECCALC, 0U, wqeBytes);
    LocalTensor<uint64_t> flags(TPosition::VECCALC, wqeBytes, GetFlagCheckBufferSize(width) / sizeof(uint64_t));
    const uint32_t skip =
        (ROCE_WQEBB_BYTES - reinterpret_cast<uintptr_t>(scratch.GetPhyAddr()) % ROCE_WQEBB_BYTES) % ROCE_WQEBB_BYTES;
    for (uint32_t q = owner; q < lanes; q += 2U) {
        const uint32_t first = (q * per + AscendC::Std::min(q, extra)) * width;
        const uint32_t count = AscendC::Std::min(rows - first, (per + (q < extra ? 1U : 0U)) * width);
        if (Streaming() && count != 0U) {
            GM_ADDR done = GetRoceMaskSendAddr(src, local) + q * width * UB_ALIGN;
            const uint32_t producers = AscendC::Std::min(width, MASK_TILE_BLOCKS);
            WaitFlag<true>(done, flags, UB_ALIGN - sizeof(uint64_t), AscendC::Std::min(count, producers));
        }
        const uint64_t offset = q == 0U ? 0U : SERVER_TOKEN_AREA_OFFSET + static_cast<uint64_t>(first) * stride;
        const uint32_t length =
            static_cast<uint32_t>(static_cast<uint64_t>(count) * stride + (q == 0U ? SERVER_TOKEN_AREA_OFFSET : 0U));
        const uint64_t handle = stripeContext_->hcommHandle_[q];
        auto batch =
            hcomm_.MakeBatchHandle(handle, scratch[skip + (q / 2U) * ROCE_WQEBB_BYTES], ROCE_WQEBB_BYTES, dst, src);
        hcomm_.WriteNbi(batch, receive + offset, send + offset, length);
        hcomm_.BatchCommit(batch);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::HcclTokenDispatch()
{
    uint32_t first, end, count;
    SplitToCore(serverNum_, aivUsedCumSum_, aivUsedRemotComm_, first, end, count);
    const uint32_t localServer = static_cast<uint32_t>(serverId_);
    const bool parallelToken = CanPipelineDomains() && aivUsedRemotComm_ == serverNum_;
    if (routeBlocks_ != 0U) {
        SendRouteStripe(first == localServer);
        return;
    }
    if (count == 1U && first == localServer) {
        if (parallelToken) {
            // QuantAllTokens drained the local token writes before Process synchronized the AIVs.
            // This AIV owns only the token QP. The peer-server AIV still prepares and sends the masks.
            LocalTensor<uint8_t> storage(TPosition::VECCALC, 0U, 2U * ROCE_WQEBB_BYTES);
            const uint32_t padding =
                (ROCE_WQEBB_BYTES - reinterpret_cast<uintptr_t>(storage.GetPhyAddr()) % ROCE_WQEBB_BYTES) %
                ROCE_WQEBB_BYTES;
            GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(localServer));
            SubmitServerBatch<false, true>(localServer ^ 1U, GetRoceReceiveAddr(base, localServer), storage[padding]);
        }
        return;
    }
    const uint32_t cardBlocks = maskCardBytes_ / SERVER_STATE_ALIGN;
    const uint32_t ranksPerServer = static_cast<uint32_t>(rankSizePerServer_);
    uint32_t cardsPerTile = AscendC::Std::max(1U, MASK_TILE_BLOCKS / cardBlocks);
    if (senderMaskBufferNum_ > 1U && ranksPerServer > 1U && ranksPerServer <= cardsPerTile) {
        // Let MTE2 prefetch the second tile while MTE3 writes the first.
        cardsPerTile = Ceil(ranksPerServer, 2U);
    }
    const uint32_t tilesPerCard = Ceil(cardBlocks, MASK_TILE_BLOCKS);
    const uint32_t tiles = Ceil(ranksPerServer, cardsPerTile) * tilesPerCard;
    senderMaskBufferNum_ = AscendC::Std::min(senderMaskBufferNum_, tiles);
    LocalTensor<uint8_t> storage = InitSenderBuffers();
    GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(localServer));
    GM_ADDR source = GetRoceReceiveAddr(base, localServer);
    const uint32_t padding =
        (ROCE_WQEBB_BYTES - reinterpret_cast<uintptr_t>(storage.GetPhyAddr()) % ROCE_WQEBB_BYTES) % ROCE_WQEBB_BYTES;
    for (uint32_t server = first; server < end; ++server) {
        if (server == localServer) {
            continue; // CalCumSum forwards the local mask rows.
        }
        PrepareMaskServer(server, cardsPerTile, tilesPerCard, tiles);
        PipeBarrier<PIPE_MTE3>();
        if (parallelToken) {
            SubmitServerBatch<true, false>(server, source, storage[padding]);
        } else {
            SubmitServerBatch<true, true>(server, source, storage[padding]);
        }
    }
    for (uint32_t slot = 0U; slot < senderMaskBufferNum_; ++slot) {
        AscendC::WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CalServerSplitCore(
    uint32_t serverNum, uint32_t startAivId, uint32_t useAivNum, uint32_t& startServerId, uint32_t& endServerId,
    uint32_t& useAivPerServer, uint32_t& firstAivId)
{
    uint32_t relativeAivId = aivId_ - startAivId; // 相对Id
    useAivPerServer = useAivNum / serverNum;      // 每个server分几个核处理
    if (useAivPerServer > 0) { // 核数>=server数：一个server由多个核协作，当前核只负责其中1个server
        uint32_t remainderAivNum = useAivNum % serverNum;
        if (relativeAivId < remainderAivNum * (useAivPerServer + 1)) { // 落在前remainder个多核桶
            startServerId = relativeAivId / (useAivPerServer + 1);
            useAivPerServer += 1; // 前面的server多分一个核
            firstAivId = startAivId + startServerId * useAivPerServer;
        } else {
            startServerId = (relativeAivId - remainderAivNum) / useAivPerServer;
            firstAivId = startAivId + startServerId * useAivPerServer + remainderAivNum;
        }
        endServerId = startServerId + 1;
    } else { // 核数<server数：一个核负责多个server，按SplitToCore同构对server分片
        CalcSplitRange(serverNum, useAivNum, relativeAivId, startServerId, endServerId, useAivPerServer);
        useAivPerServer = 1; // 组内仅当前核，整段token都由本核处理
        firstAivId = aivId_;
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitPrefetchBuffers(uint32_t offset,
                                                                                              uint32_t depth,
                                                                                              uint32_t slotBytes)
{
    flagPrefetchDepth_ = depth;
    flagSlotWords_ = slotBytes / sizeof(uint64_t);
    flagPrefetchBuf_ = LocalTensor<uint64_t>(TPosition::VECCALC, offset, depth * flagSlotWords_);
    for (uint32_t slot = 0U; slot < depth; ++slot) {
        AscendC::SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReleasePrefetchBuffers()
{
    for (uint32_t slot = 0U; slot < flagPrefetchDepth_; ++slot) {
        AscendC::WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    }
}

template <RoceDispatchTypeClass>
template <uint32_t srcStride>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SubmitPrefetchedFlag(uint32_t slot,
                                                                                               GM_ADDR address,
                                                                                               uint32_t count)
{
    AscendC::WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    GlobalTensor<uint64_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(address));
    source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    const uint32_t blocks = srcStride == 0U ? 1U : count;
    const uint32_t bytes = srcStride == 0U ? count * sizeof(uint64_t) : sizeof(uint64_t);
    LocalTensor<uint64_t> destination = flagPrefetchBuf_[slot * flagSlotWords_];
    DataCopyPadExtParams<uint64_t> pad{false, 0U, 0U, 0U};
    DataCopyPad<uint64_t, PaddingMode::Compact>(
        destination, source, DataCopyExtParams{static_cast<uint16_t>(blocks), bytes, srcStride, 0U, 0U}, pad);
    AscendC::SetFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));
}

template <RoceDispatchTypeClass>
template <uint32_t srcStride>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::TestPrefetchedFlag(uint32_t slot,
                                                                                             GM_ADDR address,
                                                                                             uint32_t count)
{
    AscendC::WaitFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));
    LocalTensor<uint64_t> flags = flagPrefetchBuf_[slot * flagSlotWords_];
    const bool ready = CheckFlagBySequence(flags, count);
    AscendC::SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
    if (!ready) {
        SubmitPrefetchedFlag<srcStride>(slot, address, count);
    }
    return ready;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueQuantInput(uint32_t token, uint32_t slot,
                                                                                          bool reuse)
{
    LocalTensor<XInType> input = inputBuf_.ReinterpretCast<XInType>()[slot * Align32(hAlignSize_) / sizeof(XInType)];
    ReadTokenData(token, input, reuse);
    AscendC::SetFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));
    LocalTensor<XCommInType> plain = tokenDataBuf_[slot * serverRecordAlignLen_ / sizeof(XCommInType)];
    const uint64_t routeOffset = static_cast<uint64_t>(token) * axisK_;
    DataCopyPad(plain.template ReinterpretCast<int32_t>()[serverExpertIdsOffset_], expertIdsGMTensor_[routeOffset],
                DataCopyExtParams{1U, static_cast<uint32_t>(axisK_ * sizeof(int32_t)), 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
    DataCopyPad(plain.template ReinterpretCast<float>()[serverExpertScalesOffset_], expertScalesGMTensor_[routeOffset],
                DataCopyExtParams{1U, static_cast<uint32_t>(axisK_ * sizeof(float)), 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
    if (isExpertMaskFlag_) {
        DataCopyPad(quantExpertMaskBuf_[slot * Align32(axisK_)], xActiveMaskGMTensor_[routeOffset],
                    DataCopyExtParams{1U, axisK_, 0U, 0U, 0U}, DataCopyPadExtParams<bool>{false, 0U, 0U, 0U});
    }
    if constexpr (QuantMode == UNQUANT && IsSmoothScaleExist) {
        DataCopyPadExtParams<uint8_t> pad{true, 0U, 0U, 0U};
        DataCopyExtParams copy{1U, scaleInBytes_, 0U, 0U, 0U};
        LocalTensor<uint8_t> scale = plain.template ReinterpretCast<uint8_t>()[Align32(hOutSize_)];
        DataCopyPad(scale,
                    scalesGMTensor_.template ReinterpretCast<uint8_t>()[static_cast<uint64_t>(token) * scaleInBytes_],
                    copy, pad);
    }
    AscendC::SetFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot + quantBufferNum_));
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueGatherInput(
    GM_ADDR source, uint32_t index, uint32_t total, uint32_t first, uint32_t stride, bool local)
{
    const uint32_t slot = index % gatherInputBufferNum_;
    GM_ADDR token = source + static_cast<uint64_t>(first + index * stride) * serverRecordAlignLen_;
    if (!local && !TestPrefetchedFlag(slot, token + SPLIT_BLOCK_DATA_SIZE, serverRecordBlockCnt_)) {
        return false;
    }
    if (index >= gatherInputBufferNum_) {
        DispatchSync<HardEvent::S_MTE2, true>(static_cast<TEventID>(slot));
    }
    // The receiver consumes the same 512-byte records for every wave.
    // The prefetch ring owns the lower V_MTE2 events. Reserve the last
    // event for the vector read of a retained record before refilling it.
    if (fastGatherPack_ && index >= gatherInputBufferNum_) {
        DispatchSync<HardEvent::V_MTE2, true>(EVENT_ID7);
    }
    LoadGatherRecord(token, slot);
    const uint32_t next = index + gatherInputBufferNum_;
    if (!local && next < total) {
        GM_ADDR flags = source + static_cast<uint64_t>(first + next * stride) * serverRecordAlignLen_;
        SubmitPrefetchedFlag(slot, flags + SPLIT_BLOCK_DATA_SIZE, serverRecordBlockCnt_);
    }
    return true;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitQuantBuffers()
{
    if (!independentInput_) {
        PipeBarrier<PIPE_ALL>();
    }
    const uint32_t inputBytes = quantBufferNum_ * Align32(hAlignSize_);
    const uint32_t recordBytes = quantBufferNum_ * serverRecordAlignLen_;
    const uint32_t packetOffset = inputBytes + recordBytes;
    const uint32_t maskOffset = packetOffset + recordBytes;
    const uint32_t maskBytes = quantBufferNum_ * Align32(axisK_);
    uint32_t flagOffset = maskOffset + maskBytes;
    inputBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, inputBytes);
    tokenDataBuf_ = LocalTensor<XCommInType>(TPosition::VECCALC, inputBytes, recordBytes / sizeof(XCommInType));
    quantPacketBuf_ = LocalTensor<XCommInType>(TPosition::VECCALC, packetOffset, recordBytes / sizeof(XCommInType));
    quantExpertMaskBuf_ = LocalTensor<bool>(TPosition::VECCALC, maskOffset, maskBytes / sizeof(bool));
    if (isExpertMaskFlag_) {
        const uint32_t maskScratchBytes = Align32(axisK_ * sizeof(half)) + Align32(axisK_ * sizeof(int32_t));
        quantExpertMaskScratchBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, flagOffset, maskScratchBytes);
        flagOffset += maskScratchBytes;
    }
    if constexpr (QuantMode == MX_QUANT || QuantMode == MX_QUANT_CLIP || !Std::IsSame<ExpandXOutType, XType>::value) {
        // Only the vector pipe uses this scratch. Input and record slots rotate independently.
        const uint32_t scratchBytes = Align32(axisH_ * sizeof(float));
        quantInst_.floatLocalTemp_ = LocalTensor<float>(TPosition::VECCALC, flagOffset, scratchBytes / sizeof(float));
        flagOffset += scratchBytes;
        if constexpr (SHARED_INT8) {
            // The first payload's MTE2_V event covers this transfer. Keep the
            // shared row intact across tokens, including the abs/max reduction.
            quantInst_.smoothScalesTensor_ = LocalTensor<float>(TPosition::VECCALC, flagOffset, axisH_);
            flagOffset += scratchBytes;
            quantInst_.absScratchTensor_ = LocalTensor<float>(TPosition::VECCALC, flagOffset, axisH_);
            flagOffset += scratchBytes;
            DataCopyPad(quantInst_.smoothScalesTensor_, scalesGMTensor_,
                        DataCopyExtParams{1U, static_cast<uint32_t>(axisH_ * sizeof(float)), 0U, 0U, 0U},
                        DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
        }
    }
    const uint32_t flagBytes = Ceil(serverRecordBlockCnt_ * UB_ALIGN, SIZE_ALIGN_256) * SIZE_ALIGN_256;
    commFlagTensor_ = LocalTensor<uint64_t>(TPosition::VECCALC, flagOffset, flagBytes / sizeof(uint64_t));
    Duplicate(commFlagTensor_, opSequence_, flagBytes / sizeof(uint64_t));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadTokenData(uint32_t tokenIndex,
                                                                                        LocalTensor<XInType>& tokenData,
                                                                                        bool reuse)
{
    if constexpr (QuantMode == MX_QUANT || QuantMode == MX_QUANT_CLIP) {
        QuantCleanTensor(tokenData, reuse);
    } else if (reuse) {
        DispatchSync<HardEvent::V_MTE2, true>();
    }
    if constexpr (Std::IsSame<XInType, fp8_e5m2_t>::value || Std::IsSame<XInType, fp8_e4m3fn_t>::value ||
                  Std::IsSame<XInType, hifloat8_t>::value) {
        DataCopyPadParams pad{true, 0U, 0U, 0U};
        DataCopyParams copy{1U, static_cast<uint16_t>(copyInAxisH_ * sizeof(XInType)), 0U, 0U};
        DataCopyPad(tokenData, xGMTensor_[static_cast<uint64_t>(tokenIndex) * copyInAxisH_], copy, pad);
    } else {
        DataCopyPadExtParams<XInType> pad{true, 0U, 0U, 0U};
        DataCopyExtParams copy{1U, static_cast<uint32_t>(copyInAxisH_ * sizeof(XInType)), 0U, 0U, 0U};
        DataCopyPad(tokenData, xGMTensor_[static_cast<uint64_t>(tokenIndex) * copyInAxisH_], copy, pad);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::QuantToken(
    LocalTensor<XInType>& xInTensor, LocalTensor<XCommInType>& xOutTensor, uint32_t slot)
{
    xOutTensor = tokenDataBuf_[slot * serverRecordAlignLen_ / sizeof(XCommInType)];
    if constexpr (SHARED_INT8) {
        const float multiplier = quantInst_.template PrepareDynamicQuant<true>(xInTensor, 0U, scalesGMTensor_,
                                                                               quantInst_.GetDynamicQuantMaxValue());
        quantInst_.template StoreDynamicQuantOutput<true>(xOutTensor, multiplier);
    } else if constexpr (QuantMode == MX_QUANT) {
        quantInst_.QuantDynamicMx(xOutTensor, xInTensor);
    } else if constexpr (QuantMode == MX_QUANT_CLIP) {
        quantInst_.QuantDynamicMxClip(xOutTensor, xInTensor);
    } else if constexpr (!Std::IsSame<ExpandXOutType, XType>::value) {
        LocalTensor<float> floatLocalTemp = quantInst_.floatLocalTemp_;
        Cast(floatLocalTemp, xInTensor, RoundMode::CAST_NONE, copyInAxisH_);
        Cast(xOutTensor, floatLocalTemp, RoundMode::CAST_ROUND, copyInAxisH_);
    } else {
        DataCopy(xOutTensor, xInTensor, Align32(copyInAxisH_ * sizeof(XInType)) / sizeof(XCommInType));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WriteToken(
    uint32_t tokenIndex, LocalTensor<XCommInType>& xOutTensor, uint32_t slot)
{
    GM_ADDR sourceSlot =
        GetRoceReceiveAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(static_cast<uint32_t>(serverId_))),
                           static_cast<uint32_t>(serverId_)) +
        SERVER_TOKEN_AREA_OFFSET + static_cast<uint64_t>(tokenIndex) * serverRecordAlignLen_;
    AscendC::WaitFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
    LocalTensor<XCommInType> flagged = quantPacketBuf_[slot * serverRecordAlignLen_ / sizeof(XCommInType)];
    WriteDataToWinOut<XCommInType, true>(xOutTensor, flagged, sourceSlot, serverRecordBlockCnt_);
    AscendC::SetFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::FinishQuantMetadata(
    LocalTensor<XCommInType>& output, uint32_t token, uint32_t slot)
{
    const uint64_t route = (static_cast<uint64_t>(token) << 32U) | epRankId_;
    LocalTensor<uint64_t> header = output.template ReinterpretCast<uint64_t>()[serverTripleOffset_ / 2U];
    Duplicate(header, route, UB_ALIGN / sizeof(uint64_t));
    AscendC::WaitFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot + quantBufferNum_));
    if (isExpertMaskFlag_) {
        LocalTensor<half> halfMask = quantExpertMaskScratchBuf_.ReinterpretCast<half>();
        LocalTensor<int32_t> intMask =
            quantExpertMaskScratchBuf_.ReinterpretCast<int32_t>()[Align32(axisK_ * sizeof(half)) / sizeof(int32_t)];
        ApplyExpertMask(output.template ReinterpretCast<int32_t>()[serverExpertIdsOffset_],
                        quantExpertMaskBuf_[slot * Align32(axisK_)], halfMask, intMask, axisK_);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::BeginQuantInputs()
{
    InitQuantBuffers();
    for (uint32_t slot = 0U; slot < quantBufferNum_; ++slot) {
        IssueQuantInput(producerLane_ + slot * producerCount_, slot, false);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::QuantAllTokens()
{
    if (!Streaming() && producerLane_ + 1U == producerCount_) {
        PublishLocalServerHeader();
    }
    const uint32_t count =
        producerLane_ < activeMaskBsCnt_ ? Ceil(activeMaskBsCnt_ - producerLane_, producerCount_) : 0U;
    quantBufferNum_ = AscendC::Std::min(quantBufferNum_, count);
    // Both paths use the same expert mask and quantizer. MTE2_V for
    // each prefetched slot remains live across the mask VF. Defer the
    // MTE3_V slot priming until the mask store has consumed its event.
    if (independentInput_ && count != 0U) {
        BeginQuantInputs();
    }
    if (!Streaming()) {
        CalExpertSendMask();
    }
    if (count == 0U) {
        return;
    }
    if (!independentInput_) {
        BeginQuantInputs();
    }
    for (uint32_t slot = 0U; slot < quantBufferNum_; ++slot) {
        AscendC::SetFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
    }
    uint32_t stripe = 0U;
    uint32_t per = 0U;
    uint32_t extra = 0U;
    uint32_t end = 0U;
    GM_ADDR done = nullptr;
    if (Streaming()) {
        const uint32_t waves = Ceil(static_cast<uint32_t>(activeMaskBsCnt_), producerCount_);
        const uint32_t lanes = StripeCount(waves);
        per = waves / lanes;
        extra = waves - per * lanes;
        end = per + (extra != 0U ? 1U : 0U);
        const uint32_t local = static_cast<uint32_t>(serverId_);
        done = GetRoceMaskSendAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(local)), local) + producerLane_ * UB_ALIGN;
    }
    for (uint32_t item = 0U; item < count; ++item) {
        const uint32_t slot = item % quantBufferNum_;
        const uint32_t token = producerLane_ + item * producerCount_;
        AscendC::WaitFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));
        LocalTensor<XInType> input =
            inputBuf_.ReinterpretCast<XInType>()[slot * Align32(hAlignSize_) / sizeof(XInType)];
        LocalTensor<XCommInType> output;
        QuantToken(input, output, slot);
        FinishQuantMetadata(output, token, slot);
        WriteToken(token, output, slot);
        if (Streaming() && (item + 1U == end || item + 1U == count)) {
            // Fence only this producer's DMA. Reaching its last row is
            // sufficient even if the final wave omits this producer.
            GlobalTensor<uint64_t> epoch;
            epoch.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(done + stripe * producerCount_ * UB_ALIGN));
            epoch.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            PipeBarrier<PIPE_MTE3>();
            DataCopy(epoch, commFlagTensor_, UB_ALIGN / sizeof(uint64_t));
            ++stripe;
            end += per + (stripe < extra ? 1U : 0U);
        }
        if (item + quantBufferNum_ < count) {
            IssueQuantInput(token + quantBufferNum_ * producerCount_, slot, true);
        }
    }
    for (uint32_t slot = 0U; slot < quantBufferNum_; ++slot) {
        AscendC::WaitFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline LocalTensor<uint32_t> MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitGatherTokenBuffer()
{
    const uint32_t inputBytes = gatherInputBufferNum_ * serverRecordAlignLen_;
    const uint32_t tokenBytes = gatherInputBufferNum_ * hCommuSize_;
    const uint32_t packetOffset = inputBytes + tokenBytes;
    const uint32_t packetBytes = gatherPacketBufferNum_ * hCommuSize_;
    const uint32_t flagOffset = packetOffset + packetBytes;
    const uint32_t flagBytes = Ceil(maxBlockCnt_ * UB_ALIGN, SIZE_ALIGN_256) * SIZE_ALIGN_256;
    const uint32_t prefetchOffset = flagOffset + flagBytes;
    const uint32_t flagCheckSize = GetFlagCheckBufferSize(serverRecordBlockCnt_);
    const uint32_t bitmapOffset = prefetchOffset + gatherInputBufferNum_ * flagCheckSize;
    const uint32_t minGroupCores = AscendC::Std::max(1U, aivUsedGather_ / (serverNum_ - 1U));
    const uint32_t tailPayload = (serverRecordBlockCnt_ - 1U) * SPLIT_BLOCK_DATA_SIZE;
    const uint32_t tripleBytes = static_cast<uint32_t>(serverTripleOffset_) * sizeof(uint32_t);
    const uint32_t weightBytes = expertScaleAlign_ * sizeof(uint32_t);
    // One local and one remote slot per lane. Refill after both scalar and vector reads drain.
    const bool compatibleWire = FAST_BYTE_PACK && CanPipelineDomains() && serverRecordBlockCnt_ > 1U &&
                                serverRecordAlignLen_ == hCommuSize_ &&
                                blockCntPerTokenToExpert_ == serverRecordBlockCnt_ && weightBytes >= tailPayload &&
                                tripleBytes >= tailPayload && serverRecordLen_ <= tailPayload + SPLIT_BLOCK_DATA_SIZE &&
                                expertScaleAlign_ == serverExpertIdsOffset_ &&
                                (tripleBytes + 2U * sizeof(uint32_t) - tailPayload) / SIZE_ALIGN_256 ==
                                    (weightBytes - tailPayload) / SIZE_ALIGN_256;
    // Reserve the final V_MTE2 event for input-slot ownership only.
    gatherPair_ = CanPipelineDomains() && gatherInputBufferNum_ >= 2U && gatherInputBufferNum_ <= EVENT_ID7;
    const uint32_t bitmapBytes = Ceil(combineBitmapTokenNum_, minGroupCores) * UB_ALIGN;
    pairPlanLimit_ = bitmapBytes / UB_ALIGN;

    inputBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, inputBytes);
    tokenDataBuf_ = LocalTensor<XCommInType>(TPosition::VECCALC, inputBytes, tokenBytes / sizeof(XCommInType));
    // Only the packet sources stay live on MTE3 when the Pair8 planner
    // has its own cores. Keep them above the complete gather scratch,
    // including the extra header check, and above the next copy phase.
    const uint64_t scratchEnd = static_cast<uint64_t>(bitmapOffset) + bitmapBytes + GetFlagCheckBufferSize(1U);
    if (gatherPair_ && pairWorkers_ != 0U && scratchEnd + packetBytes <= usableUbBytes_) {
        gatherStoreBase_ = usableUbBytes_ - packetBytes;
    }
    const uint32_t pendingBase = gatherStoreBase_ != 0U ? gatherStoreBase_ : packetOffset;
    gatherPacketBuf_ = LocalTensor<XCommInType>(TPosition::VECCALC, pendingBase, packetBytes / sizeof(XCommInType));
    gatherPacketSlot_ = 0U;
    for (uint32_t slot = 0U; slot < gatherPacketBufferNum_; ++slot) {
        SetFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
    }
    InitPrefetchBuffers(prefetchOffset, gatherInputBufferNum_, flagCheckSize);
    commFlagTensor_ = LocalTensor<uint64_t>(TPosition::VECCALC, flagOffset, flagBytes / sizeof(uint64_t));
    combineBitmapTensor_ = LocalTensor<uint32_t>(TPosition::VECCALC, bitmapOffset, bitmapBytes / sizeof(uint32_t));
    fastGatherPack_ = compatibleWire && gatherPacketBufferNum_ <= EVENT_ID7;
    // Wire-format forwarding uses inputBuf_ directly. Its unused native
    // token scratch can stage several independent 32-byte Pair8 records.
    // The slot-reuse fence in PublishPairWord and the exit fences still
    // guard every source. Keep the original arena on the copy path.
    if (pairHalf_ != 0U && fastGatherPack_ && tokenBytes > bitmapBytes) {
        combineBitmapTensor_ = LocalTensor<uint32_t>(TPosition::VECCALC, inputBytes, tokenBytes / sizeof(uint32_t));
        pairPlanLimit_ = tokenBytes / UB_ALIGN;
    }
    if (!fastGatherPack_) {
        Duplicate<uint64_t>(commFlagTensor_, opSequence_, flagBytes / sizeof(uint64_t));
    }
    return LocalTensor<uint32_t>(TPosition::VECCALC, bitmapOffset + bitmapBytes,
                                 GetFlagCheckBufferSize(1U) / sizeof(uint32_t));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PrefetchGatherHeader(uint32_t server)
{
    GM_ADDR header = GetRoceReceiveAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(serverId_)), server);
    SubmitPrefetchedFlag<0U>(0U, header + SPLIT_BLOCK_DATA_SIZE, 1U);
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WaitStatusFlag(
    uint32_t serverIdx, LocalTensor<uint32_t>& tokenCntTensor)
{
    if (serverIdx == static_cast<uint32_t>(serverId_)) {
        return activeMaskBsCnt_;
    }
    GlobalTensor<uint32_t> statusCntGlobal;
    GM_ADDR header =
        GetRoceReceiveAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(static_cast<uint32_t>(serverId_))), serverIdx);
    statusCntGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(header + SERVER_ACTIVE_BS_OFFSET));
    while (!TestPrefetchedFlag<0U>(0U, header + SPLIT_BLOCK_DATA_SIZE, 1U)) {
    }
    DataCopyPad(tokenCntTensor, statusCntGlobal, DataCopyExtParams{1U, sizeof(uint32_t), 0U, 0U, 0U},
                DataCopyPadExtParams<uint32_t>{false, 0U, 0U, 0U});
    DispatchSync<HardEvent::MTE2_S, true>();
    return tokenCntTensor.GetValue(0);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::FillKAndScale(
    LocalTensor<XOutType>& xOutTensor, uint32_t k, float expertScale)
{
    LocalTensor<int32_t> xOutTint32 = xOutTensor.template ReinterpretCast<int32_t>();
    LocalTensor<float> xOutTfloat = xOutTensor.template ReinterpretCast<float>();
    // 覆写 k/scale 前，等待首次 UB 搬运及上一专家的 Vector 读取完成。
    DispatchSync<HardEvent::V_S, true>();
    xOutTint32(tokenQuantAlign_ + 2) = k;
    xOutTfloat(expertScaleAlign_) = expertScale;
    DispatchSync<HardEvent::S_V, true>();
}

template <RoceDispatchTypeClass>
template <typename T, bool disableL2>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WriteDataToWinOut(LocalTensor<T>& xOutTensor,
                                                                                            LocalTensor<T>& xTempTensor,
                                                                                            GM_ADDR rankGM,
                                                                                            uint32_t blockCnt)
{
    DataCopyParams insertDataParams = {static_cast<uint16_t>(blockCnt), COMM_COPY_BLOCK, 0U, INSERT_DATA_STRIDE};
    DataCopyParams insertFlagParams = {static_cast<uint16_t>(blockCnt), FLAG_COPY_BLOCK, 0U, INSERT_FLAG_STRIDE};
    LocalTensor<uint64_t> xFlagTensor = xTempTensor.template ReinterpretCast<uint64_t>();
    // A5 的 UB 到 UB 搬运走 V 管线。
    DataCopy(xTempTensor, xOutTensor, insertDataParams);
    DataCopy(xFlagTensor[SPLIT_BLOCK_DATA_SIZE / sizeof(uint64_t)], commFlagTensor_, insertFlagParams);
    DispatchSync<HardEvent::V_MTE3, true>();
    uint32_t copyCount = blockCnt * SERVER_STATE_ALIGN / sizeof(T);
    GlobalTensor<T> dataDstWinGMTensor;
    dataDstWinGMTensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rankGM));
    if constexpr (disableL2) {
        dataDstWinGMTensor.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    DataCopy(dataDstWinGMTensor, xTempTensor, copyCount);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ProcessToken(
    LocalTensor<XCommInType>& xInTensor, GM_ADDR rankGM, uint32_t topKIndex, float expertScale)
{
    const auto event = static_cast<TEventID>(gatherPacketSlot_);
    AscendC::WaitFlag<HardEvent::MTE3_V>(event);
    LocalTensor<XCommInType> flagged = gatherPacketBuf_[gatherPacketSlot_ * hCommuSize_ / sizeof(XCommInType)];
    if (fastGatherPack_) {
        // The input slot retains the source record and every ready flag.
        // Only the top-k slot and expert weight differ in the final wire block.
        const uint32_t wirePrefixBlocks = serverRecordBlockCnt_ - 1U;
        const uint32_t wirePrefixBytes = wirePrefixBlocks * SERVER_STATE_ALIGN;
        const uint32_t payloadPrefixWords = wirePrefixBlocks * SPLIT_BLOCK_DATA_SIZE / sizeof(uint32_t);
        const uint32_t topKLane = serverTripleOffset_ + 2U - payloadPrefixWords;
        const uint32_t weightLane = expertScaleAlign_ - payloadPrefixWords;
        DataCopy(flagged, xInTensor, wirePrefixBytes);
        LocalTensor<XCommInType> targetTail = flagged[wirePrefixBytes];
        LocalTensor<XCommInType> sourceTail = xInTensor[wirePrefixBytes];
        VF_CALL<CopyGatherWireTailVf>(reinterpret_cast<__local_mem__ uint32_t*>(targetTail.GetPhyAddr()),
                                      reinterpret_cast<__local_mem__ uint32_t*>(sourceTail.GetPhyAddr()), topKLane,
                                      weightLane, topKIndex, expertScale);
        DispatchSync<HardEvent::V_MTE3, true>();
        GlobalTensor<XCommInType> target;
        target.SetGlobalBuffer(reinterpret_cast<__gm__ XCommInType*>(rankGM));
        target.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(target, flagged, hCommuSize_ / sizeof(XCommInType));
    } else {
        FillKAndScale(xInTensor, topKIndex, expertScale);
        WriteDataToWinOut<XCommInType, true>(xInTensor, flagged, rankGM, blockCntPerTokenToExpert_);
    }
    SetFlag<HardEvent::MTE3_V>(event);
    if (++gatherPacketSlot_ == gatherPacketBufferNum_) {
        gatherPacketSlot_ = 0U;
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::QuantCleanTensor(
    LocalTensor<XInType>& tokenData, bool reuse)
{
    // The DMA replaces the complete input prefix. Only its final partial
    // block and the remaining MX vector padding require initialization.
    const uint32_t bytes = copyInAxisH_ * sizeof(XInType);
    const uint32_t prefix = bytes / UB_ALIGN * UB_ALIGN;
    if (prefix < hAlignSize_) {
        LocalTensor<uint8_t> dst = tokenData.template ReinterpretCast<uint8_t>();
        Duplicate(dst[prefix], QUANT_PADDING_VALUE, hAlignSize_ - prefix);
    }
    if (reuse || prefix < hAlignSize_) {
        DispatchSync<HardEvent::V_MTE2, true>();
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline uint64_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetCombineServerInfoOffset(
    uint32_t serverIdx) const
{
    return static_cast<uint64_t>(serverIdx) * (combineBitmapTokenNum_ + UB_ALIGN / sizeof(uint32_t));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::StoreTokenBitmap(uint32_t serverIdx,
                                                                                           uint32_t tokenId,
                                                                                           uint32_t bitmap,
                                                                                           uint32_t tokenStride)
{
    const uint64_t offset = GetCombineServerInfoOffset(serverIdx) + UB_ALIGN / sizeof(uint32_t) + tokenId;
    if (CanPipelineDomains()) {
        // Each lane owns a distinct (source server, token) word. Combine starts after this kernel ends.
        AscendC::WriteGmByPassDCache(combineServerInfoGMTensor_.GetPhyAddr(offset), bitmap);
        return;
    }
    const uint32_t source = tokenId / tokenStride * (UB_ALIGN / sizeof(uint32_t));
    combineBitmapTensor_.SetValue(source, bitmap);
    DispatchSync<HardEvent::S_MTE3, true>();
    DataCopyPad(combineServerInfoGMTensor_[offset], combineBitmapTensor_[source],
                DataCopyExtParams{1U, uint32_t(sizeof(uint32_t)), 0U, 0U, 0U});
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SendToExpert(
    LocalTensor<XCommInType>& recvTmpTensor, uint32_t serverIdx, uint32_t tokenStride, uint32_t bufferIndex)
{
    LocalTensor<XCommInType> tokenData;
    LocalTensor<uint32_t> routing = recvTmpTensor.template ReinterpretCast<uint32_t>();
    LocalTensor<float> weights = recvTmpTensor.template ReinterpretCast<float>();
    const bool forwardWire = fastGatherPack_;
    const uint32_t flagWords = forwardWire ? (serverRecordBlockCnt_ - 1U) * UB_ALIGN / sizeof(uint32_t) : 0U;
    const uint32_t sourceRank = routing.GetValue(serverTripleOffset_ + flagWords);
    const uint32_t tokenId = routing.GetValue(serverTripleOffset_ + flagWords + 1U);
    const uint32_t expertsPerRank = moeExpertNumPerRank_;
    const uint32_t routes = axisK_;
    uint32_t away = 0U;
    uint32_t forwarded = 0U;
    uint32_t bitmap = 0U;
    for (uint32_t k = 0U; k < routes; ++k) {
        const uint32_t expertId = routing.GetValue(serverExpertIdsOffset_ + flagWords + k);
        // Reject the other domain before division. Valid local routes need only one quotient.
        const uint32_t inServer = expertId - startRankId_ * expertsPerRank;
        if (inServer >= expertNumInServer_) {
            continue;
        }
        const uint32_t rankInServer = inServer / expertsPerRank;
        const uint32_t targetRank = startRankId_ + rankInServer;
        const uint32_t localExpert = inServer - rankInServer * expertsPerRank;
        if (bitmap == 0U) {
            if (shareRouteFrame_) {
                // Every destination of this token uses the same record.
                // Recycle this source only after the last outgoing DMA.
                const auto slot = static_cast<TEventID>(gatherPacketSlot_);
                AscendC::WaitFlag<HardEvent::MTE3_V>(slot);
                tokenData = gatherPacketBuf_[gatherPacketSlot_ * hCommuSize_ / sizeof(XCommInType)];
                if (forwardWire) {
                    DataCopy(tokenData, recvTmpTensor, hCommuSize_ / sizeof(XCommInType));
                } else {
                    DataCopyParams payload{static_cast<uint16_t>(serverRecordBlockCnt_), COMM_COPY_BLOCK, 0U,
                                           INSERT_DATA_STRIDE};
                    DataCopyParams flags{static_cast<uint16_t>(serverRecordBlockCnt_), FLAG_COPY_BLOCK, 0U,
                                         INSERT_FLAG_STRIDE};
                    DataCopy(tokenData, recvTmpTensor, payload);
                    auto stamp = tokenData.template ReinterpretCast<uint64_t>();
                    DataCopy(stamp[SPLIT_BLOCK_DATA_SIZE / sizeof(uint64_t)], commFlagTensor_, flags);
                }
                DispatchSync<HardEvent::V_MTE3, true>();
                if (!forwardWire && !gatherPair_) {
                    // The legacy reader has no dedicated V_MTE2 event.
                    DispatchSync<HardEvent::V_S, true>();
                }
            } else if (forwardWire) {
                tokenData = recvTmpTensor;
            } else {
                tokenData = tokenDataBuf_[bufferIndex * hCommuSize_ / sizeof(XCommInType)];
                DataCopy(tokenData, recvTmpTensor, hScaleIdxSize_ / sizeof(XCommInType));
            }
        }
        bitmap |= 1U << k;
        if (pairWorkers_ == 0U && ((targetRank ^ epRankId_) & pairHalf_) != 0U) {
            away |= 1U << k;
        }
        // The expert bitmap above retains all K entries, even for a
        // repeated rank. Only the physical packet is shared.
        if (shareRouteFrame_) {
            const uint32_t bit = 1U << rankInServer;
            // Its receive-side copy reads this card's own RoCE buffer.
            // No peer addresses or cross-kernel lifetimes are involved.
            if (targetRank == epRankId_ || (forwarded & bit) != 0U) {
                continue;
            }
            forwarded |= bit;
        }
        const uint64_t pair = shareRouteFrame_ ? static_cast<uint64_t>(sourceRank) :
                                                 static_cast<uint64_t>(sourceRank) * expertsPerRank + localExpert;
        GM_ADDR target = GetWindAddrByRankId(targetRank) + (pair * axisMaxBS_ + tokenId) * expertTokenStride_;
        if (shareRouteFrame_) {
            GlobalTensor<XCommInType> dst;
            dst.SetGlobalBuffer(reinterpret_cast<__gm__ XCommInType*>(target));
            dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            DataCopy(dst, tokenData, hCommuSize_ / sizeof(XCommInType));
        } else {
            ProcessToken(tokenData, target, k, weights.GetValue(serverExpertScalesOffset_ + flagWords + k));
        }
    }
    if (shareRouteFrame_ && bitmap != 0U) {
        AscendC::SetFlag<HardEvent::MTE3_V>(static_cast<TEventID>(gatherPacketSlot_));
        if (++gatherPacketSlot_ == gatherPacketBufferNum_) {
            gatherPacketSlot_ = 0U;
        }
    }
    if (pairWorkers_ != 0U) {
        return;
    }
    if (pairHalf_ != 0U) {
        RecordPairRoute(serverIdx, tokenId, bitmap, away);
    } else {
        StoreTokenBitmap(serverIdx, tokenId, bitmap, tokenStride);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WaitToken(uint32_t tokenCnt,
                                                                                    uint32_t serverIdx,
                                                                                    uint32_t startTokenIdx,
                                                                                    uint32_t tokenStride)
{
    GM_ADDR source =
        GetRoceReceiveAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(serverId_)), serverIdx) + SERVER_TOKEN_AREA_OFFSET;
    const bool local = serverIdx == static_cast<uint32_t>(serverId_);
    for (uint32_t item = 0U; !local && item < AscendC::Std::min(tokenCnt, gatherInputBufferNum_); ++item) {
        GM_ADDR token = source + static_cast<uint64_t>(startTokenIdx + item * tokenStride) * serverRecordAlignLen_;
        SubmitPrefetchedFlag(item, token + SPLIT_BLOCK_DATA_SIZE, serverRecordBlockCnt_);
    }
    uint32_t issued = 0U;
    for (uint32_t done = 0U; done < tokenCnt; ++done) {
        do {
            while (issued < tokenCnt && issued < done + gatherInputBufferNum_ &&
                   IssueGatherInput(source, issued, tokenCnt, startTokenIdx, tokenStride, local)) {
                ++issued;
            }
        } while (issued == done);
        const uint32_t slot = done % gatherInputBufferNum_;
        AscendC::WaitFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
        LocalTensor<XCommInType> input =
            inputBuf_.ReinterpretCast<XCommInType>()[slot * serverRecordAlignLen_ / sizeof(XCommInType)];
        SendToExpert(input, serverIdx, tokenStride, slot);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GatherServerTokens(
    uint32_t serverIdx, uint32_t firstAivId, uint32_t useAivPerServer, LocalTensor<uint32_t>& serverFlagTensor)
{
    const uint32_t tokenCount = WaitStatusFlag(serverIdx, serverFlagTensor);
    const uint32_t firstToken = aivId_ - firstAivId;
    if (pairWorkers_ == 0U && firstToken == 0U) {
        AscendC::WriteGmByPassDCache(combineServerInfoGMTensor_.GetPhyAddr(GetCombineServerInfoOffset(serverIdx)),
                                     ROCE_ASSIST_TOKEN_COUNT_TAG ^ tokenCount);
        if (pairHalf_ != 0U) {
            PublishPairWord(serverIdx, axisMaxBS_, tokenCount);
        }
    }
    const uint32_t count = firstToken < tokenCount ? Ceil(tokenCount - firstToken, useAivPerServer) : 0U;
    WaitToken(count, serverIdx, firstToken, useAivPerServer);
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReadGatherActiveTokens(GM_ADDR header)
{
    auto* epoch = reinterpret_cast<__gm__ uint64_t*>(header + SPLIT_BLOCK_DATA_SIZE);
    if (AscendC::ReadGmByPassDCache(epoch) != opSequence_) {
        return ~uint32_t{0};
    }
    return AscendC::ReadGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(header + SERVER_ACTIVE_BS_OFFSET));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::LoadGatherRecord(GM_ADDR address,
                                                                                           uint32_t slot)
{
    auto input = inputBuf_.template ReinterpretCast<XCommInType>()[slot * serverRecordAlignLen_ / sizeof(XCommInType)];
    if (fastGatherPack_) {
        GlobalTensor<XCommInType> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ XCommInType*>(address));
        source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(input, source, serverRecordAlignLen_ / sizeof(XCommInType));
    } else {
        ReadDataFromWindows<XCommInType, true>(address, serverRecordBlockCnt_, input);
    }
    AscendC::SetFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ConsumeGatherPairInput(uint32_t server,
                                                                                                 uint32_t slot)
{
    AscendC::WaitFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
    auto input = inputBuf_.template ReinterpretCast<XCommInType>()[slot * serverRecordAlignLen_ / sizeof(XCommInType)];
    SendToExpert(input, server, aivUsedGather_, slot);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GatherPair(uint32_t lane)
{
    constexpr uint32_t unset = ~uint32_t{0};
    if (lane >= axisMaxBS_) {
        return;
    }
    const uint32_t local = static_cast<uint32_t>(serverId_);
    const uint32_t peer = local ^ 1U;
    GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(local));
    GM_ADDR localHeader = GetRoceReceiveAddr(base, local);
    GM_ADDR peerHeader = GetRoceReceiveAddr(base, peer);
    const uint32_t stride = aivUsedGather_;
    const uint32_t localCount = static_cast<uint32_t>(activeMaskBsCnt_);
    uint32_t mine = lane;
    uint32_t next = lane;
    const uint64_t offset = SERVER_TOKEN_AREA_OFFSET + static_cast<uint64_t>(lane) * serverRecordAlignLen_;
    const uint64_t step = static_cast<uint64_t>(stride) * serverRecordAlignLen_;
    GM_ADDR mineData = localHeader + offset;
    GM_ADDR nextData = peerHeader + offset;
    if (mine < localCount) {
        LoadGatherRecord(mineData, 0U);
    }
    uint32_t peerCount = ReadGatherActiveTokens(peerHeader);
    if (pairWorkers_ == 0U && lane == 0U) {
        AscendC::WriteGmByPassDCache(combineServerInfoGMTensor_.GetPhyAddr(GetCombineServerInfoOffset(local)),
                                     ROCE_ASSIST_TOKEN_COUNT_TAG ^ localCount);
        if (pairHalf_ != 0U) {
            PublishPairWord(local, axisMaxBS_, localCount);
        }
    }
    // One chain of independent flag reads per lane. Prepost the next
    // read before forwarding the completed packet and keep consuming
    // local input whenever the peer header or a record is still in flight.
    bool issued = false;
    while (mine < localCount || peerCount == unset || next < peerCount) {
        bool ready = false;
        if (peerCount != unset && next < peerCount) {
            if (!issued) {
                SubmitPrefetchedFlag(1U, nextData + SPLIT_BLOCK_DATA_SIZE, serverRecordBlockCnt_);
                issued = true;
            }
            if (TestPrefetchedFlag(1U, nextData + SPLIT_BLOCK_DATA_SIZE, serverRecordBlockCnt_)) {
                if (next != lane) {
                    DispatchSync<HardEvent::S_MTE2, true>(EVENT_ID1);
                    DispatchSync<HardEvent::V_MTE2, true>(EVENT_ID7);
                }
                LoadGatherRecord(nextData, 1U);
                ready = true;
                next += stride;
                issued = next < peerCount;
                if (issued) {
                    nextData += step;
                    SubmitPrefetchedFlag(1U, nextData + SPLIT_BLOCK_DATA_SIZE, serverRecordBlockCnt_);
                }
            }
        }
        if (mine < localCount) {
            ConsumeGatherPairInput(local, 0U);
            mine += stride;
            if (mine < localCount) {
                DispatchSync<HardEvent::S_MTE2, true>(EVENT_ID0);
                DispatchSync<HardEvent::V_MTE2, true>(EVENT_ID7);
                mineData += step;
                LoadGatherRecord(mineData, 0U);
            }
        }
        if (ready) {
            ConsumeGatherPairInput(peer, 1U);
        }
        if (peerCount == unset) {
            peerCount = ReadGatherActiveTokens(peerHeader);
        }
    }
    // A distinct lane can publish the second count while other owners
    // are still working. Short, empty and partial waves follow the same rule.
    if (pairWorkers_ == 0U && lane + 1U == AscendC::Std::min(stride, axisMaxBS_)) {
        AscendC::WriteGmByPassDCache(combineServerInfoGMTensor_.GetPhyAddr(GetCombineServerInfoOffset(peer)),
                                     ROCE_ASSIST_TOKEN_COUNT_TAG ^ peerCount);
        if (pairHalf_ != 0U) {
            PublishPairWord(peer, axisMaxBS_, peerCount);
        }
    }
}

// Unmasked INT8 records already contain the immutable header, IDs and weights.
// Each gather lane owns its wire buffers until all its MTE3 writes have retired.
template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ForwardDirectory(uint32_t lane)
{
    const uint32_t local = static_cast<uint32_t>(serverId_);
    const uint32_t self = epRankId_ - startRankId_;
    const uint32_t expertBase = startRankId_ * moeExpertNumPerRank_;
    const uint32_t size = serverRecordAlignLen_ / sizeof(uint32_t);
    const uint32_t depth = gatherInputBufferNum_;
    // Keep outstanding packet stores above the prefix, masks and copy pipeline.
    gatherStoreBase_ = usableUbBytes_ - depth * serverRecordAlignLen_;
    LocalTensor<uint32_t> packets(TPosition::VECCALC, gatherStoreBase_, depth * size);
    LocalTensor<int32_t> ids(TPosition::VECCALC, 0U, routeScratch_ / sizeof(int32_t));
    for (uint32_t i = 0U; i < depth; ++i) {
        AscendC::SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(i));
    }
    uint32_t send = 0U;
    for (uint32_t side = 0U; side < serverNum_; ++side) {
        const uint32_t server = local ^ side;
        const uint32_t source = server * rankSizePerServer_ + self;
        GM_ADDR header = GetRoceReceiveAddr(GetRoceDispatchAddr(GetRoceBaseByServerId(local)), server);
        GM_ADDR start = header + SERVER_TOKEN_AREA_OFFSET;
        if (side != 0U) {
            DispatchSync<HardEvent::S_MTE2, true>();
        }
        const uint32_t count = LoadRouteIds(server, ids);
        const uint32_t step = aivUsedGather_;
        if (side != 0U) {
            InitPrefetchBuffers(routeScratch_, depth, GetFlagCheckBufferSize(serverRecordBlockCnt_));
            for (uint32_t i = 0U; i < depth && lane + i * step < count; ++i) {
                const uint64_t offset = static_cast<uint64_t>(lane + i * step) * serverRecordAlignLen_;
                SubmitPrefetchedFlag(i, start + offset + SPLIT_BLOCK_DATA_SIZE, serverRecordBlockCnt_);
            }
        }
        uint32_t check = 0U;
        for (uint32_t t = lane; t < count; t += step) {
            // Decode the directory without waiting for the payload to reach UB.
            uint32_t targets = 0U;
            for (uint32_t k = 0U; k < axisK_; ++k) {
                const uint32_t relative = static_cast<uint32_t>(ids.GetValue(t * axisK_ + k)) - expertBase;
                if (relative < expertNumInServer_) {
                    targets |= 1U << (relative / moeExpertNumPerRank_);
                }
            }
            targets &= ~(1U << self);
            GM_ADDR input = start + static_cast<uint64_t>(t) * serverRecordAlignLen_;
            if (side != 0U) {
                while (!TestPrefetchedFlag(check, input + SPLIT_BLOCK_DATA_SIZE, serverRecordBlockCnt_)) {
                }
                const uint32_t next = t + step * depth;
                if (next < count) {
                    const uint64_t offset = static_cast<uint64_t>(next) * serverRecordAlignLen_;
                    SubmitPrefetchedFlag(check, start + offset + SPLIT_BLOCK_DATA_SIZE, serverRecordBlockCnt_);
                }
                if (++check == depth) {
                    check = 0U;
                }
            }
            if (targets == 0U) {
                continue;
            }
            const auto ev = static_cast<TEventID>(send);
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(ev);
            GlobalTensor<uint32_t> src;
            src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(input));
            src.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            auto frame = packets[send * size];
            DataCopy(frame, src, size);
            DispatchSync<HardEvent::MTE2_MTE3, true>(ev);
            const uint64_t offset = (static_cast<uint64_t>(source) * axisMaxBS_ + t) * expertTokenStride_;
            while (targets != 0U) {
                const uint32_t bit = static_cast<uint32_t>(ScalarGetSFFValue<1>(static_cast<uint64_t>(targets)));
                targets &= targets - 1U;
                GlobalTensor<uint32_t> dest;
                dest.SetGlobalBuffer(
                    reinterpret_cast<__gm__ uint32_t*>(GetWindAddrByRankId(startRankId_ + bit) + offset));
                dest.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                DataCopy(dest, frame, size);
            }
            AscendC::SetFlag<HardEvent::MTE3_MTE2>(ev);
            if (++send == depth) {
                send = 0U;
            }
        }
        if (side != 0U) {
            ReleasePrefetchBuffers();
        }
    }
    DispatchSync<HardEvent::S_MTE2, true>();
    DispatchSync<HardEvent::S_V, true>();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::ReleaseStreamPackets()
{
    if (Streaming() && gatherStoreBase_ != 0U) {
        for (uint32_t i = 0U; i < gatherInputBufferNum_; ++i) {
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(i));
        }
        gatherStoreBase_ = 0U;
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GatherTokenFrRemote()
{
    LocalTensor<uint32_t> serverFlagTensor = InitGatherTokenBuffer();
    const uint32_t firstGather = aivUsedCumSum_ + aivUsedRemotComm_;
    if (gatherPair_) {
        GatherPair(aivId_ - firstGather);
    } else {
        uint32_t first, end, groupSize, groupBegin;
        CalServerSplitCore(serverNum_ - 1U, firstGather, aivUsedGather_, first, end, groupSize, groupBegin);
        if (first < end) {
            PrefetchGatherHeader(first < static_cast<uint32_t>(serverId_) ? first : first + 1U);
        }
        GatherServerTokens(serverId_, firstGather, aivUsedGather_, serverFlagTensor);
        if (fastGatherPack_) {
            DispatchSync<HardEvent::V_MTE2, true>(EVENT_ID7);
        }
        DispatchSync<HardEvent::MTE3_S, true>();
        DispatchSync<HardEvent::MTE3_MTE2, true>();
        for (uint32_t index = first; index < end; ++index) {
            const uint32_t server = index < static_cast<uint32_t>(serverId_) ? index : index + 1U;
            GatherServerTokens(server, groupBegin, groupSize, serverFlagTensor);
            if (index + 1U < end) {
                PrefetchGatherHeader(index + 1U < static_cast<uint32_t>(serverId_) ? index + 1U : index + 2U);
            }
            DispatchSync<HardEvent::MTE3_S, true>();
            DispatchSync<HardEvent::MTE3_MTE2, true>();
        }
    }
    if (gatherStoreBase_ != 0U) {
        // Consume all flag events, and finish the readers of the low
        // input area. Slot 7 is outside the prefetch ring on this path.
        ReleasePrefetchBuffers();
        DispatchSync<HardEvent::V_MTE2, true>(EVENT_ID7);
        DispatchSync<HardEvent::S_MTE2, true>();
        DispatchSync<HardEvent::S_V, true>();
        return;
    }
    if (pairHalf_ != 0U) {
        DispatchSync<HardEvent::MTE3_S, true>();
        DispatchSync<HardEvent::MTE3_MTE2, true>();
    }
    ReleasePrefetchBuffers();
    for (uint32_t slot = 0U; slot < gatherPacketBufferNum_; ++slot) {
        AscendC::WaitFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueCopyPair(uint32_t& pair, uint32_t end,
                                                                                        uint32_t slot)
{
    // Empty buckets share the same predecessor. Load it once per run.
    const uint32_t previous = CopyPrefix(pair);
    while (pair < end) {
        const uint32_t current = pair++;
        if (static_cast<uint32_t>(sendCntTensor_.GetValue(current - copyPrefixStart_)) == previous) {
            continue;
        }
        const uint32_t rowBytes = UB_ALIGN + maskBytes_;
        GM_ADDR card = windowGM_ + maskAreaOffset_ + static_cast<uint64_t>(current % epWorldSize_) * maskCardBytes_;
        LocalTensor<uint8_t> mask = localCopyMaskBuf_[slot * rowBytes];
        ReadMaskRows(card, current / epWorldSize_ * rowBytes, rowBytes, mask);
        AscendC::SetFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
        copyStatusTensor_.SetValue(COPY_PAIR + slot, current);
        return true;
    }
    return false;
}

template <RoceDispatchTypeClass>
__aicore__ inline GM_ADDR MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::GetCopyPairBase(uint32_t pair)
{
    const uint32_t localExpert = pair / epWorldSize_;
    const uint32_t rank = pair - localExpert * epWorldSize_;
    if (shareRouteFrame_) {
        const uint32_t origin = rank / rankSizePerServer_;
        if (startRankId_ + rank - origin * rankSizePerServer_ == epRankId_) {
            GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(static_cast<uint32_t>(serverId_)));
            return GetRoceReceiveAddr(base, origin) + SERVER_TOKEN_AREA_OFFSET;
        }
        return windowGM_ + static_cast<uint64_t>(rank) * axisMaxBS_ * expertTokenStride_;
    }
    const uint64_t expert = static_cast<uint64_t>(rank) * moeExpertNumPerRank_ + localExpert;
    return windowGM_ + expert * axisMaxBS_ * expertTokenStride_;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::SubmitCopyFlag(GM_ADDR sourceBase,
                                                                                         uint32_t ordinal,
                                                                                         uint32_t destination,
                                                                                         uint32_t slot)
{
    const uint32_t flat = pendingTokenIds_.GetValue(ordinal);
    const uint32_t token = shareRouteFrame_ ? flat / axisK_ : flat;
    const uint32_t route = shareRouteFrame_ ? flat - token * axisK_ : 0U;
    GM_ADDR source = sourceBase + static_cast<uint64_t>(token) * expertTokenStride_;
    copyStatusTensor_.SetValue(COPY_SOURCE + slot, reinterpret_cast<uint64_t>(source));
    copyStatusTensor_.SetValue(COPY_FLAG + slot, (static_cast<uint64_t>(route) << 32U) | (destination + ordinal));
    copyActiveMask_ |= 1U << slot;
    SubmitPrefetchedFlag(slot, source + SPLIT_BLOCK_DATA_SIZE, blockCntPerTokenToExpert_);
}

template <RoceDispatchTypeClass>
__aicore__ inline bool MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::IssueCopyToken(uint32_t slot,
                                                                                         uint32_t queueSlot, bool reuse)
{
    if ((copyActiveMask_ & (1U << slot)) == 0U) {
        return false;
    }
    GM_ADDR source = reinterpret_cast<GM_ADDR>(copyStatusTensor_.GetValue(COPY_SOURCE + slot));
    if (!TestPrefetchedFlag(slot, source + SPLIT_BLOCK_DATA_SIZE, blockCntPerTokenToExpert_)) {
        return false;
    }
    // The first traversal writes empty slots. Subsequent traversals must
    // wait for the previous copy-out of the exact physical slot.
    if (reuse) {
        AscendC::WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(queueSlot));
    }
    const uint32_t slotBytes = blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE;
    LocalTensor<XOutType> token = copyTokenBuf_[queueSlot * slotBytes / sizeof(XOutType)];
    ReadDataFromWindows<XOutType, true>(source, blockCntPerTokenToExpert_, token);
    AscendC::SetFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(queueSlot));
    copyStatusTensor_.SetValue(COPY_PAYLOAD + queueSlot, copyStatusTensor_.GetValue(COPY_FLAG + slot));
    copyActiveMask_ &= ~(1U << slot);
    return true;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::LoadNextCopyPair(RoceCopyCursor& cursor,
                                                                                           uint32_t end)
{
    const uint32_t slot = cursor.pairsRead++ % copyBufferNum_;
    cursor.pair = static_cast<uint32_t>(copyStatusTensor_.GetValue(COPY_PAIR + slot));
    cursor.destination = CopyPrefix(cursor.pair);
    cursor.count = CopyPrefix(cursor.pair + 1U) - cursor.destination;
    cursor.ordinal = 0U;
    cursor.sourceBase = GetCopyPairBase(cursor.pair);
    BuildCopyTokenIds(slot);
    IssueCopyPair(cursor.nextPair, end, slot);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PrefetchCopyTokens(RoceCopyCursor& cursor,
                                                                                             uint32_t end,
                                                                                             uint32_t endRow,
                                                                                             uint32_t slots)
{
    for (uint32_t slot = 0U; slot < slots; ++slot) {
        if ((copyActiveMask_ & (1U << slot)) != 0U) {
            continue;
        }
        if (cursor.ordinal == cursor.count) {
            // Empty buckets advance no rows, including those after the last live bucket.
            if (cursor.destination + cursor.count == endRow) {
                break;
            }
            LoadNextCopyPair(cursor, end);
        }
        SubmitCopyFlag(cursor.sourceBase, cursor.ordinal++, cursor.destination, slot);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PrefetchCurrentCopyTokens(
    RoceCopyCursor& cursor, uint32_t slots)
{
    for (uint32_t slot = 0U; slot < slots && cursor.ordinal < cursor.count; ++slot) {
        if ((copyActiveMask_ & (1U << slot)) == 0U) {
            SubmitCopyFlag(cursor.sourceBase, cursor.ordinal++, cursor.destination, slot);
        }
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::PollCopyRows(uint32_t slots)
{
    const uint32_t blocks = blockCntPerTokenToExpert_;
    const uint32_t stride = flagSlotWords_ * (sizeof(uint64_t) / sizeof(uint32_t));
    auto flags = flagPrefetchBuf_.ReinterpretCast<uint32_t>();
    for (uint32_t slot = 0U; slot < slots; ++slot) {
        if ((copyActiveMask_ & (1U << slot)) != 0U) {
            AscendC::WaitFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));
        }
    }
    VF_CALL<CheckCopyWaveVf>(reinterpret_cast<__local_mem__ uint32_t*>(flags.GetPhyAddr()), stride, blocks,
                             static_cast<uint16_t>(slots), opSequence_);
    DispatchSync<HardEvent::V_S, true>();
    uint32_t ready = 0U;
    for (uint32_t slot = 0U; slot < slots; ++slot) {
        if ((copyActiveMask_ & (1U << slot)) == 0U) {
            continue;
        }
        AscendC::SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
        if (flags.GetValue(slot * stride + FLAG_COMPARE_ALIGN / sizeof(uint32_t)) == blocks * 2U) {
            ready |= 1U << slot;
        } else {
            GM_ADDR source = reinterpret_cast<GM_ADDR>(copyStatusTensor_.GetValue(COPY_SOURCE + slot));
            SubmitPrefetchedFlag(slot, source + SPLIT_BLOCK_DATA_SIZE, blocks);
        }
    }
    return ready;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CopySharedWaves(RoceCopyCursor& cursor,
                                                                                          uint32_t end,
                                                                                          uint32_t firstRow,
                                                                                          uint32_t endRow)
{
    const uint32_t bytes = blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE;
    const uint32_t depth = AscendC::Std::min(endRow - firstRow, copyBufferNum_);
    copyActiveMask_ = 0U;
    PrefetchCopyTokens(cursor, end, endRow, depth);
    for (uint32_t row = firstRow; row < endRow;) {
        uint32_t ready = PollCopyRows(depth);
        if (ready == 0U) {
            continue;
        }
        if (row != firstRow) {
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID7);
        }
        // Pending slots retain their own source and output coordinates. Pack
        // completed payloads sequentially so late packets do not stop the next read.
        copyActiveMask_ ^= ready;
        uint32_t slots = 0U;
        do {
            const uint32_t slot = static_cast<uint32_t>(ScalarGetSFFValue<1>(static_cast<uint64_t>(ready)));
            GM_ADDR source = reinterpret_cast<GM_ADDR>(copyStatusTensor_.GetValue(COPY_SOURCE + slot));
            LocalTensor<XOutType> token = copyTokenBuf_[slots * bytes / sizeof(XOutType)];
            ReadDataFromWindows<XOutType, true>(source, blockCntPerTokenToExpert_, token);
            copyStatusTensor_.SetValue(COPY_PAYLOAD + slots, copyStatusTensor_.GetValue(COPY_FLAG + slot));
            ++slots;
            ready &= ready - 1U;
        } while (ready != 0U);
        AscendC::SetFlag<HardEvent::MTE2_S>(EVENT_ID7);
        if (row + slots < endRow) {
            PrefetchCopyTokens(cursor, end, endRow, depth);
        }
        AscendC::WaitFlag<HardEvent::MTE2_S>(EVENT_ID7);
        auto words = copyTokenBuf_.template ReinterpretCast<uint32_t>();
        for (uint32_t slot = 0U; slot < slots; ++slot) {
            const uint32_t base = slot * (bytes / sizeof(uint32_t));
            const uint32_t index = static_cast<uint32_t>(copyStatusTensor_.GetValue(COPY_PAYLOAD + slot) >> 32U);
            const uint32_t weight = words.GetValue(base + serverExpertScalesOffset_ + index);
            words.SetValue(base + tokenQuantAlign_ + 2U, index);
            words.SetValue(base + expertScaleAlign_, weight);
        }
        DispatchSync<HardEvent::S_MTE3, true>();
        for (uint32_t start = 0U; start < slots;) {
            const uint32_t position = static_cast<uint32_t>(copyStatusTensor_.GetValue(COPY_PAYLOAD + start));
            uint32_t run = 1U;
            while (start + run < slots &&
                   static_cast<uint32_t>(copyStatusTensor_.GetValue(COPY_PAYLOAD + start + run)) == position + run) {
                ++run;
            }
            auto payload = copyTokenBuf_[start * bytes / sizeof(XOutType)];
            CopyOut(payload, position, run);
            start += run;
        }
        row += slots;
        if (row < endRow) {
            AscendC::SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID7);
        }
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CopyExpertPairs(uint32_t first, uint32_t end,
                                                                                          uint32_t firstRow,
                                                                                          uint32_t endRow)
{
    uint32_t next = first;
    for (uint32_t slot = 0U; slot < copyBufferNum_ && next < end; ++slot) {
        IssueCopyPair(next, end, slot);
    }
    RoceCopyCursor cursor{next, 0U, 0U, 0U, 0U, firstRow};
    if constexpr (SHARED_INT8) {
        if (shareRouteFrame_ && blockCntPerTokenToExpert_ <= FLAG_COMPARE_ALIGN / sizeof(uint64_t) &&
            copyBufferNum_ > 1U && endRow - firstRow >= copyBufferNum_) {
            CopySharedWaves(cursor, end, firstRow, endRow);
            return;
        }
    }
    // The fallback path reuses MTE3_MTE2 events 0..6. The wave path only uses event 7.
    ReleaseStreamPackets();
    WaitAndFormatOutput(cursor, end, endRow, endRow - firstRow);
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitLocalCopyBuffer(uint32_t& firstPair,
                                                                                                  uint32_t& endPair,
                                                                                                  bool& balance)
{
    const uint32_t prefixOffset = GetFlagCheckBufferSize(aivUsedCumSum_);
    const uint32_t routeBytes = Align32(axisMaxBS_ * axisK_ * sizeof(uint32_t));
    const uint32_t pendingBytes = copyBufferNum_ * routeBytes;
    const uint32_t maskBytes = copyBufferNum_ * (UB_ALIGN + maskBytes_);
    const uint32_t tokenBytes = copyBufferNum_ * blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE;
    const uint64_t fixedBytes =
        static_cast<uint64_t>(prefixOffset) + pendingBytes + routeBytes + maskBytes + tokenBytes +
        static_cast<uint64_t>(copyBufferNum_) * GetFlagCheckBufferSize(blockCntPerTokenToExpert_);
    // Every lane must select the same partition. Budget the widest producer
    // section plus its aligned predecessor before using a wider prefix DMA.
    const uint32_t maxPrefix = Align32(Ceil(rscvStatusNum_, aivUsedCumSum_) * sizeof(int32_t)) + UB_ALIGN;
    balance = CanPipelineDomains() && aivNum_ > aivUsedCumSum_ && rscvStatusNum_ > aivNum_ &&
              axisMaxBS_ * axisK_ >= rscvStatusNum_ && fixedBytes + maxPrefix <= usableUbBytes_;
    uint32_t count;
    CalcSplitRange(rscvStatusNum_, balance ? aivUsedCumSum_ : aivNum_, balance ? aivId_ % aivUsedCumSum_ : aivId_,
                   firstPair, endPair, count);
    if (count == 0U) {
        return 0U;
    }
    copyPrefixStart_ =
        (firstPair == 0U ? 0U : firstPair - 1U) / (UB_ALIGN / sizeof(int32_t)) * (UB_ALIGN / sizeof(int32_t));
    const uint32_t prefixBytes = Align32((endPair - copyPrefixStart_) * sizeof(int32_t));
    const uint32_t pendingOffset = prefixOffset + prefixBytes;
    const uint32_t indexOffset = pendingOffset + pendingBytes;
    const uint32_t maskOffset = indexOffset + routeBytes;
    const uint32_t tokenOffset = maskOffset + maskBytes;
    const uint64_t endOfCopy = fixedBytes + prefixBytes;
    // A gather lane and a plan lane are mutually exclusive. Fall back
    // to the full fence for overlapping intervals, including flag space.
    const uint32_t liveBase = gatherStoreBase_ != 0U ? gatherStoreBase_ : pairStoreBase_;
    if (liveBase == 0U || endOfCopy > liveBase) {
        PipeBarrier<PIPE_ALL>();
    }

    copyStatusTensor_ = LocalTensor<uint64_t>(TPosition::VECCALC, 0U, prefixOffset / sizeof(uint64_t));
    sendCntTensor_ = LocalTensor<int32_t>(TPosition::VECCALC, prefixOffset, prefixBytes / sizeof(int32_t));
    pendingTokenBuf_ = LocalTensor<uint32_t>(TPosition::VECCALC, pendingOffset, pendingBytes / sizeof(uint32_t));
    localCopyIndexBuf_ = LocalTensor<uint32_t>(TPosition::VECCALC, indexOffset, routeBytes / sizeof(uint32_t));
    localCopyMaskBuf_ = LocalTensor<uint8_t>(TPosition::VECCALC, maskOffset, maskBytes);
    copyTokenBuf_ = LocalTensor<XOutType>(TPosition::VECCALC, tokenOffset, tokenBytes / sizeof(XOutType));
    pendingTokenIds_ = pendingTokenBuf_;
    return tokenOffset + tokenBytes;
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WaitCumSumFlag(uint32_t firstPair,
                                                                                         uint32_t endPair)
{
    GM_ADDR flagAddr =
        statusDataSpaceGm_ + CUMSUM_FLAG_OFFSET + static_cast<uint64_t>(aivId_) * aivUsedCumSum_ * UB_ALIGN;
    // Output offsets use the predecessor prefix as well as every assigned pair.
    // A count core publishes only after its complete mask rows and prefixes are visible.
    // Core 0 still completes expertTokenNums before the kernel can finish.
    const uint32_t predecessor = firstPair == 0U ? 0U : firstPair - 1U;
    uint32_t firstCore;
    uint32_t endCore;
    if (rscvStatusNum_ % aivUsedCumSum_ == 0U) {
        // Include the predecessor's owner at each boundary of an equal slice.
        const uint32_t entriesPerCore = rscvStatusNum_ / aivUsedCumSum_;
        firstCore = predecessor / entriesPerCore;
        endCore = (endPair - 1U) / entriesPerCore + 1U;
    } else {
        firstCore = aivUsedCumSum_;
        endCore = 0U;
        for (uint32_t core = 0U; core < aivUsedCumSum_; ++core) {
            uint32_t first, end, count;
            CalcSplitRange(rscvStatusNum_, aivUsedCumSum_, core, first, end, count);
            if (count != 0U && first < endPair && end > predecessor) {
                firstCore = AscendC::Std::min(firstCore, core);
                endCore = core + 1U;
            }
        }
    }
    flagAddr += static_cast<uint64_t>(firstCore) * UB_ALIGN;
    WaitFlag<true>(flagAddr, copyStatusTensor_, UB_ALIGN - sizeof(uint64_t), endCore - firstCore);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::CopyOut(LocalTensor<XOutType> tokenTensor,
                                                                                  uint32_t dstPosition,
                                                                                  uint32_t tokenCount)
{
    GlobalTensor<XOutType> expandXOutGlobal;
    expandXOutGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ XOutType*>(expandXOutGM_) +
                                     static_cast<uint64_t>(dstPosition) * copyOutAxisH_);
    expandXOutGlobal.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopyExtParams scalesCopyParams{
        uint16_t(tokenCount), static_cast<uint32_t>(scaleOutBytes_),
        static_cast<uint32_t>((blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE - scaleOutBytes_) / UB_ALIGN), 0U, 0U};
    DataCopyExtParams tokenCopyParams{
        uint16_t(tokenCount), hOutSize_,
        static_cast<uint32_t>((blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE - hOutSize_) / UB_ALIGN), 0U, 0U};
    DataCopyExtParams expandIdxCopyParams{
        uint16_t(tokenCount), EXPAND_IDX_INFO * sizeof(int32_t),
        static_cast<uint32_t>((blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE) / UB_ALIGN - 1), 0U, 0U};
    DataCopyExtParams dataCopyexpandScaleParams{
        uint16_t(tokenCount), sizeof(float),
        static_cast<uint32_t>((blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE) / UB_ALIGN - 1), 0U, 0U};

    LocalTensor<int32_t> tokenInt32Tensor = tokenTensor.template ReinterpretCast<int32_t>();
    quantInst_.CopyScalesToOut(dstPosition, scaleOutBytes_, tokenTensor, scalesCopyParams);
    DataCopyPad(expandXOutGlobal, tokenTensor, tokenCopyParams);
    DataCopyPad(expandIdxGMTensor_[static_cast<uint64_t>(dstPosition) * EXPAND_IDX_INFO],
                tokenInt32Tensor[tokenQuantAlign_], expandIdxCopyParams);
    LocalTensor<float> tokenFloatTensor = tokenTensor.template ReinterpretCast<float>();
    DataCopyPad(expandScalesOutGMTensor_[dstPosition], tokenFloatTensor[expertScaleAlign_],
                dataCopyexpandScaleParams); // 拷贝expert专家系数
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::InitCopyTokenIndices()
{
    LocalTensor<uint32_t>& tokenIds = localCopyIndexBuf_;
    const uint32_t routes = axisMaxBS_ * axisK_;
    CreateVecIndex(tokenIds.ReinterpretCast<int32_t>(), int32_t(0), routes);
    // Retain the flattened route ordinal so the output can identify
    // its own K without rescanning the source expert IDs.
    if (shareRouteFrame_) {
        return;
    }
    if ((axisK_ & (axisK_ - 1U)) == 0U) {
        uint32_t shift = 0U;
        for (uint32_t n = axisK_; n > 1U; n >>= 1U) {
            ++shift;
        }
        if (shift != 0U) {
            ShiftRight(tokenIds, tokenIds, shift, routes);
        }
    } else {
        Duplicate(pendingTokenIds_, axisK_, routes);
        Div(tokenIds, tokenIds, pendingTokenIds_, routes);
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::BuildCopyTokenIds(uint32_t slot)
{
    const uint32_t rowBytes = UB_ALIGN + maskBytes_;
    AscendC::WaitFlag<HardEvent::MTE2_S>(static_cast<TEventID>(slot));
    LocalTensor<uint32_t> words = localCopyMaskBuf_[slot * rowBytes].ReinterpretCast<uint32_t>();
    pendingTokenIds_ = pendingTokenBuf_[slot * Align32(axisMaxBS_ * axisK_ * sizeof(uint32_t)) / sizeof(uint32_t)];
    LocalTensor<uint32_t>& tokenIds = localCopyIndexBuf_;
    const uint32_t routes = words.GetValue(0U) * axisK_;
    uint64_t selected = 0U;
    DispatchSync<HardEvent::S_V, true>();
    GatherMask(pendingTokenIds_, tokenIds, words[UB_ALIGN / sizeof(uint32_t)], true, routes, {1, 1, 0, 0}, selected);
    DispatchSync<HardEvent::V_S, true>();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::WaitAndFormatOutput(RoceCopyCursor& cursor,
                                                                                              uint32_t end,
                                                                                              uint32_t endRow,
                                                                                              uint32_t tokenCount)
{
    const uint32_t slots = AscendC::Std::min(tokenCount, copyBufferNum_);
    copyActiveMask_ = 0U;
    PrefetchCopyTokens(cursor, end, endRow, slots);
    uint32_t issued = 0U;
    uint32_t done = 0U;
    while (done < tokenCount) {
        do {
            for (uint32_t slot = 0U; slot < slots && issued < done + copyBufferNum_; ++slot) {
                if (IssueCopyToken(slot, issued % copyBufferNum_, issued >= copyBufferNum_)) {
                    ++issued;
                }
            }
            if (issued == done) {
                PrefetchCopyTokens(cursor, end, endRow, slots);
            }
        } while (issued == done);
        const uint32_t slot = done % copyBufferNum_;
        // Coalesce only consecutive payload slots with consecutive output positions.
        // Stop at the physical UB ring boundary and keep every slot's event balanced.
        const uint32_t available = AscendC::Std::min(issued - done, copyBufferNum_ - slot);
        uint32_t run = 1U;
        const uint32_t position = static_cast<uint32_t>(copyStatusTensor_.GetValue(COPY_PAYLOAD + slot));
        while (run < available &&
               static_cast<uint32_t>(copyStatusTensor_.GetValue(COPY_PAYLOAD + slot + run)) == position + run) {
            ++run;
        }
        for (uint32_t offset = 0U; offset < run; ++offset) {
            AscendC::WaitFlag<HardEvent::MTE2_MTE3>(static_cast<TEventID>(slot + offset));
        }
        const uint32_t slotBytes = blockCntPerTokenToExpert_ * SPLIT_BLOCK_DATA_SIZE;
        LocalTensor<XOutType> token = copyTokenBuf_[slot * slotBytes / sizeof(XOutType)];
        if (shareRouteFrame_) {
            // A flag slot and the accepted payload slot can differ. Use
            // the saved payload ordinal even if a later flag is ready first.
            DispatchSync<HardEvent::MTE2_S, true>(EVENT_ID7);
            auto words = token.template ReinterpretCast<uint32_t>();
            for (uint32_t offset = 0U; offset < run; ++offset) {
                const uint32_t base = offset * (slotBytes / sizeof(uint32_t));
                const uint32_t index =
                    static_cast<uint32_t>(copyStatusTensor_.GetValue(COPY_PAYLOAD + slot + offset) >> 32U);
                const uint32_t weight = words.GetValue(base + serverExpertScalesOffset_ + index);
                words.SetValue(base + tokenQuantAlign_ + 2U, index);
                words.SetValue(base + expertScaleAlign_, weight);
            }
            DispatchSync<HardEvent::S_MTE3, true>();
        }
        CopyOut(token, position, run);
        for (uint32_t offset = 0U; offset < run; ++offset) {
            AscendC::SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot + offset));
        }
        done += run;
        // Refill flags while MTE3 drains payloads, without waiting for another pair's mask.
        PrefetchCurrentCopyTokens(cursor, slots);
        // Only wait for another pair's mask when no ready payload remains in the FIFO.
        if (issued == done) {
            PrefetchCopyTokens(cursor, end, endRow, slots);
        }
    }
    for (uint32_t slot = 0U; slot < slots; ++slot) {
        AscendC::WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
    }
}

template <RoceDispatchTypeClass>
__aicore__ inline uint32_t MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::FindCopyBoundary(
    uint32_t first, uint32_t end, uint32_t lanes, uint64_t target, uint32_t& row)
{
    // Search cumulative rows in units of 1 / lanes. Adjacent lanes must
    // choose exactly the same whole bucket, including at a tie.
    uint32_t last = end - 1U;
    while (first < last) {
        const uint32_t mid = first + (last - first) / 2U;
        if (static_cast<uint64_t>(sendCntTensor_.GetValue(mid - copyPrefixStart_)) * lanes < target) {
            first = mid + 1U;
        } else {
            last = mid;
        }
    }
    const uint32_t before = CopyPrefix(first);
    const uint32_t after = sendCntTensor_.GetValue(first - copyPrefixStart_);
    const bool upper = 2U * target >= (static_cast<uint64_t>(before) + after) * lanes;
    row = upper ? after : before;
    return first + static_cast<uint32_t>(upper);
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::LocalWindowCopy()
{
    uint32_t startProcessId, endProcessId;
    bool balance;
    const uint32_t prefetchOffset = InitLocalCopyBuffer(startProcessId, endProcessId, balance);
    if (prefetchOffset == 0U) {
        return;
    }
    // Generate the vector of source token indices independently of the
    // prefix. The wait only touches the lower, disjoint flag scratch.
    InitCopyTokenIndices();
    WaitCumSumFlag(startProcessId, endProcessId);
    GlobalTensor<int32_t> workspaceGlobal;
    workspaceGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sendCountsOutGM_));
    workspaceGlobal.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    DataCopyExtParams copy{1U, static_cast<uint32_t>((endProcessId - copyPrefixStart_) * sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0U};
    DataCopyPad(sendCntTensor_, workspaceGlobal[copyPrefixStart_], copy, pad);
    DispatchSync<HardEvent::MTE2_S, true>();
    uint32_t firstRow = CopyPrefix(startProcessId);
    uint32_t endRow = CopyPrefix(endProcessId);
    if (firstRow == endRow) {
        return;
    }
    const uint32_t group = aivId_ % aivUsedCumSum_;
    const uint32_t worker = balance ? aivId_ / aivUsedCumSum_ : 0U;
    const uint32_t workers = balance ? Ceil(aivNum_ - group, aivUsedCumSum_) : 1U;
    const bool split = balance && Streaming();
    const uint32_t local = static_cast<uint32_t>(serverId_);
    uint32_t nearby = 0U;
    if (split) {
        // Each prefix range may start or finish in the middle of an expert.
        // Count the local source rows without fetching a second prefix.
        for (uint32_t p = startProcessId; p < endProcessId;) {
            const uint32_t stop = AscendC::Std::min(endProcessId, p + rankSizePerServer_ - p % rankSizePerServer_);
            if ((p / rankSizePerServer_ & 1U) == local) {
                nearby += CopyPrefix(stop) - CopyPrefix(p);
            }
            p = stop;
        }
    }
    const uint32_t total = endRow - firstRow;
    InitPrefetchBuffers(prefetchOffset, copyBufferNum_, GetFlagCheckBufferSize(blockCntPerTokenToExpert_));
    bool posted = false;
    for (uint32_t side = 0U; side < (split ? serverNum_ : 1U); ++side) {
        uint32_t lane = worker;
        uint32_t lanes = workers;
        uint32_t rows = total;
        if (split) {
            rows = side == 0U ? nearby : total - nearby;
            if (side == 0U) {
                // Peers arrive later. Only the local pass excludes busy forwarding
                // cores. They rejoin the other workers for the remote pass.
                const uint32_t begin = aivUsedCumSum_ + aivUsedRemotComm_ - group;
                const uint32_t before = Ceil(begin, aivUsedCumSum_);
                const uint32_t after = Ceil(begin + aivUsedGather_, aivUsedCumSum_);
                if (lane >= before && lane < after) {
                    continue;
                }
                lanes -= after - before;
                if (lane >= after) {
                    lane -= after - before;
                }
            }
        }
        uint32_t consumed = 0U;
        for (uint32_t p = startProcessId; p < endProcessId && consumed < rows;) {
            const uint32_t first = p;
            p = split ? AscendC::Std::min(endProcessId, p + rankSizePerServer_ - p % rankSizePerServer_) : endProcessId;
            if (split && (first / rankSizePerServer_ & 1U) != (local ^ side)) {
                continue;
            }
            uint32_t beginRow = CopyPrefix(first);
            uint32_t stopRow = CopyPrefix(p);
            if (beginRow == stopRow) {
                continue;
            }
            const uint64_t target =
                static_cast<uint64_t>(beginRow - consumed) * lanes + static_cast<uint64_t>(rows) * lane;
            consumed += stopRow - beginRow;
            if (target >= static_cast<uint64_t>(stopRow) * lanes) {
                continue;
            }
            if (target + rows <= static_cast<uint64_t>(beginRow) * lanes) {
                break;
            }
            uint32_t beginPair = first;
            uint32_t stopPair = p;
            if (target > static_cast<uint64_t>(beginRow) * lanes) {
                beginPair = FindCopyBoundary(first, p, lanes, target, beginRow);
            }
            if (target + rows < static_cast<uint64_t>(stopRow) * lanes) {
                stopPair = FindCopyBoundary(first, p, lanes, target + rows, stopRow);
            }
            if (beginRow != stopRow) {
                if (posted) {
                    DispatchSync<HardEvent::MTE3_MTE2, true>(EVENT_ID7);
                }
                CopyExpertPairs(beginPair, stopPair, beginRow, stopRow);
                posted = true;
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
    ReleasePrefetchBuffers();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::MakePairPlan(uint32_t lane)
{
    if (lane >= axisMaxBS_) {
        return;
    }
    constexpr uint32_t payload = SPLIT_BLOCK_DATA_SIZE / sizeof(uint32_t);
    const uint32_t first = serverExpertIdsOffset_ / payload;
    const uint32_t within = serverExpertIdsOffset_ - first * payload;
    const uint32_t blocks = Ceil(within + axisK_, payload);
    // A uint32_t route mask fits within two 480-byte payload sectors.
    // Reuse each sector only after consuming its previous expert IDs.
    const uint32_t idBytes = Streaming() ? routeScratch_ : 2U * SERVER_STATE_ALIGN;
    auto ids = LocalTensor<uint32_t>(TPosition::VECCALC, 0U, idBytes / sizeof(uint32_t));
    // A count plus at most three aligned slots per token and per domain.
    // Keep stores at the top of the existing arena. An undersized arena
    // still uses the original wrap fence in RecordPairRoute.
    const uint64_t waves = Ceil(axisMaxBS_, pairWorkers_);
    const uint64_t wanted = (3ULL * waves + 1ULL) * serverNum_;
    const uint32_t planStart = Streaming() ? idBytes + GetFlagCheckBufferSize(MASK_TILE_BLOCKS) : idBytes;
    pairPlanLimit_ = (usableUbBytes_ - planStart) / UB_ALIGN;
    const uint32_t held = wanted < pairPlanLimit_ ? static_cast<uint32_t>(wanted) : pairPlanLimit_;
    pairStoreBase_ = planStart + (pairPlanLimit_ - held) * UB_ALIGN;
    pairPlanLimit_ = held;
    combineBitmapTensor_ =
        LocalTensor<uint32_t>(TPosition::VECCALC, pairStoreBase_, pairPlanLimit_ * UB_ALIGN / sizeof(uint32_t));
    const uint32_t local = static_cast<uint32_t>(serverId_);
    const uint32_t domain = startRankId_ * moeExpertNumPerRank_;
    const uint32_t halfWidth = pairHalf_ * moeExpertNumPerRank_;
    const uint32_t opposite = (epRankId_ & pairHalf_) != 0U ? 0U : halfWidth;
    GM_ADDR base = GetRoceDispatchAddr(GetRoceBaseByServerId(local));
    bool reuse = false;
    for (uint32_t side = 0U; side < serverNum_; ++side) {
        const uint32_t server = local ^ side;
        GM_ADDR header = GetRoceReceiveAddr(base, server);
        uint32_t count = static_cast<uint32_t>(activeMaskBsCnt_);
        if (Streaming()) {
            // Both domains use the directory, independent of token arrival.
            if (side != 0U) {
                DispatchSync<HardEvent::S_MTE2, true>();
            }
            count = LoadRouteIds(server, ids.template ReinterpretCast<int32_t>());
        } else if (side != 0U) {
            do {
                count = ReadGatherActiveTokens(header);
            } while (count == ~uint32_t{0});
        }
        if (lane == 0U) {
            AscendC::WriteGmByPassDCache(combineServerInfoGMTensor_.GetPhyAddr(GetCombineServerInfoOffset(server)),
                                         ROCE_ASSIST_TOKEN_COUNT_TAG ^ count);
            PublishPairWord(server, axisMaxBS_, count);
        }
        for (uint32_t t = lane; t < count; t += pairWorkers_) {
            if (!Streaming()) {
                GM_ADDR data = header + SERVER_TOKEN_AREA_OFFSET + static_cast<uint64_t>(t) * serverRecordAlignLen_ +
                               static_cast<uint64_t>(first) * SERVER_STATE_ALIGN;
                if (side != 0U) {
                    // Read only the sectors containing IDs. With several SQs,
                    // a header cannot imply availability of another token.
                    for (uint32_t j = 0U; j < blocks; ++j) {
                        auto* epoch =
                            reinterpret_cast<__gm__ uint64_t*>(data + j * SERVER_STATE_ALIGN + SPLIT_BLOCK_DATA_SIZE);
                        while (AscendC::ReadGmByPassDCache(epoch) != opSequence_) {
                        }
                    }
                }
                if (reuse) {
                    DispatchSync<HardEvent::S_MTE2, true>();
                }
                ReadDataFromWindows<uint32_t, true>(data, blocks, ids);
                DispatchSync<HardEvent::MTE2_S, true>();
            }
            const uint32_t index = Streaming() ? t * axisK_ : within;
            uint32_t all = 0U;
            uint32_t away = 0U;
            for (uint32_t k = 0U; k < axisK_; ++k) {
                const uint32_t rel = ids.GetValue(index + k) - domain;
                if (rel < expertNumInServer_) {
                    all |= 1U << k;
                }
                if (rel - opposite < halfWidth) {
                    away |= 1U << k;
                }
            }
            RecordPairRoute(server, t, all, away);
            reuse = true;
        }
    }
    // Every ID load was consumed through MTE2_S. Release the low ID
    // scratch to both producers. The high store ring is still live.
    DispatchSync<HardEvent::S_MTE2, true>();
    DispatchSync<HardEvent::S_V, true>();
}

template <RoceDispatchTypeClass>
__aicore__ inline void MoeDistributeDispatchV2Roce<RoceDispatchTypeFunc>::Process()
{
    if ASCEND_IS_AIV {
        const uint32_t firstGather = aivUsedCumSum_ + aivUsedRemotComm_;
        const uint32_t firstCopyOnly = firstGather + aivUsedGather_;
        const uint32_t peer = static_cast<uint32_t>(serverId_) ^ 1U;
        // The directory and token header use disjoint SQs. In streaming
        // mode only Gather lanes produce records, in their own row order.
        if (routeBlocks_ != 0U && aivId_ == aivUsedCumSum_ + peer) {
            PipeBarrier<PIPE_ALL>();
            SendRouteIds(peer);
        } else if (Streaming() && aivId_ == aivUsedCumSum_ + static_cast<uint32_t>(serverId_)) {
            PublishLocalServerHeader();
        } else if (!Streaming() || (aivId_ >= firstGather && aivId_ < firstCopyOnly)) {
            if (!Streaming()) {
                CalTokenMask();
            }
            QuantAllTokens();
        }
        if (Streaming()) {
            // Wait for this lane's last epoch store before reusing the UB.
            // Gather reads its own rows. RoCE senders check each stripe.
            PipeBarrier<PIPE_ALL>();
        } else {
            SyncAll<true>();
        }
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(1);
        if (aivId_ < aivUsedCumSum_) {
            CalCumSum();
        } else if (aivId_ < aivUsedCumSum_ + aivUsedRemotComm_) {
            HcclTokenDispatch();
        } else if (aivId_ < firstCopyOnly) {
            if (Streaming()) {
                ForwardDirectory(aivId_ - firstGather);
            } else {
                GatherTokenFrRemote();
            }
        } else if (dedicatedMaskForward_ && aivId_ - firstCopyOnly < aivUsedCumSum_) {
            ForwardMasksOnCopyCore(aivId_ - firstCopyOnly);
        } else if (pairWorkers_ != 0U) {
            MakePairPlan(aivId_ - firstCopyOnly - aivUsedCumSum_);
        }
        LocalWindowCopy();
        ReleaseStreamPackets();
        // All gather slots, including unused ones, have exactly one
        // pending MTE3_V event. Output copy uses other event directions.
        if (gatherStoreBase_ != 0U) {
            for (uint32_t slot = 0U; slot < gatherPacketBufferNum_; ++slot) {
                AscendC::WaitFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
            }
        }
        // Also covers a lane without assigned pairs or with an empty output.
        if (pairStoreBase_ != 0U) {
            DispatchSync<HardEvent::MTE3_S, true>();
        }
    }
}

} // namespace Mc2Kernel
#endif // defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#endif // MOE_DISTRIBUTE_DISPATCH_V2_A5_ROCE_H
