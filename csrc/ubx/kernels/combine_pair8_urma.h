// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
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

namespace UbxCombine::Pair8Urma {
using namespace AscendC;

constexpr uint32_t kRowHidden = DEEPEP_PAIR8_ROW_HIDDEN;
constexpr uint32_t kHidden = PayloadProbe::tileWidth;
constexpr uint32_t kRowBytes = kHidden * 2U;
constexpr uint32_t kMaxTokens = deep_ep::kEp16MaxTokens;
constexpr uint32_t kSlots = 8U;
constexpr uint32_t kWaveTokens = 64U;
constexpr uint32_t kMaxWaves = (kMaxTokens + kWaveTokens - 1U) / kWaveTokens;
constexpr uint32_t kRanks = 16U;
constexpr uint32_t kCores = 56U;
constexpr uint32_t kReducers = 32U;
constexpr uint32_t kReadyReplicas = 16U;
constexpr uint32_t kLine = 32U;
constexpr uint32_t kUrmaBatch = 32U;
constexpr uint32_t kStageRingRows = 2048U;
constexpr uint32_t kMaxMatched = kMaxTokens * kSlots * 2U;
constexpr uint32_t kScanMaxPerReducer = 2048U;
constexpr uint32_t kScanCompactStride = 32U;
constexpr uint32_t kScanChunkRows = 256U;

// Complete URMA arena follows both MEM banks, before the single 4 MiB flag tail.
// Its internal ping-pong banks and control offsets are independent of MEM.
constexpr uint64_t kUrmaBase = deep_ep::kEp16CombineUrmaBase;
// Keep adjacent epochs disjoint even when successive calls change hidden size.
constexpr uint32_t kMaxRowBytes = Pair8Layout::maxTile * 2U;
constexpr uint64_t kDirectBankBytes = uint64_t(kMaxTokens) * kSlots * kMaxRowBytes;
constexpr uint64_t kRelayBankBytes = uint64_t(kMaxTokens) * kSlots * kMaxRowBytes;
constexpr uint64_t kStageBankBytes = uint64_t(kMaxTokens) * kMaxRowBytes;
constexpr uint64_t kRetBankBytes = uint64_t(kMaxTokens) * kMaxRowBytes;
constexpr uint64_t kExpertStageBankBytes = 7ULL * kStageRingRows * kMaxRowBytes;

constexpr uint64_t kDirectOffset = 0ULL;
constexpr uint64_t kRelayOffset = kDirectOffset + 2ULL * kDirectBankBytes;
constexpr uint64_t kStageOffset = kRelayOffset + 2ULL * kRelayBankBytes;
constexpr uint64_t kRetOffset = kStageOffset + 2ULL * kStageBankBytes;
constexpr uint64_t kExpertStageOffset = kRetOffset + 2ULL * kRetBankBytes;
// Fixed hidden-independent offsets so switching H (e.g. H=4096 <-> H=3840) on the same
// ElasticBuffer never overlaps data buffers with epoch/control/scan regions.
constexpr uint64_t kControlOffset = 480ULL << 20U;
constexpr uint64_t kScanDataOffset = 482ULL << 20U;
constexpr uint64_t kScanDataBankBytes = uint64_t(kRanks) * kReducers * kScanMaxPerReducer * sizeof(uint32_t);
constexpr uint64_t kScanCompactOffset = 492ULL << 20U;
constexpr uint64_t kScanCompactBankBytes = uint64_t(kRanks) * kReducers * kScanCompactStride * sizeof(uint32_t);
static_assert(kExpertStageOffset + 2ULL * kExpertStageBankBytes <= kControlOffset);
static_assert(kScanDataOffset + 2ULL * kScanDataBankBytes <= kScanCompactOffset);
static_assert(kScanCompactOffset + 2ULL * kScanCompactBankBytes <= deep_ep::kEp16CombineUrmaBytes);

constexpr uint64_t kEpochCtrl = 0ULL;
constexpr uint64_t kEpochSrcCtrl = 4096ULL;
constexpr uint64_t kCreditCtrl = 8192ULL;
constexpr uint64_t kConsumerDoneCtrl = 16384ULL;
constexpr uint64_t kWaveRelayCtrl = 32768ULL;
constexpr uint64_t kWaveDirectCtrl = 65536ULL;
constexpr uint64_t kWaveStage1Ctrl = 98304ULL;
constexpr uint64_t kPartialDoneCtrl = 114688ULL;
constexpr uint64_t kPartialWaveReadyCtrl = 163840ULL;
constexpr uint64_t kWaveRelayReadyCtrl = 196608ULL;
constexpr uint64_t kWaveDirectReadyCtrl = 229376ULL;
constexpr uint64_t kWaveStage1ReadyCtrl = 262144ULL;
constexpr uint64_t kStageReadyCtrl = 294912ULL;
constexpr uint64_t kScanMetaCtrl = 327680ULL;
constexpr uint64_t kStageW0ProgCtrl = 339968ULL;

constexpr uint32_t kUbBytes = 128U * 1024U;

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
inline constexpr aclshmemx_udma_op_config_t kRoDefer{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kRoSubmit{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kSoSubmit{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_SO};
#endif

template <class T>
__aicore__ inline GlobalTensor<T> Gm(uint64_t address)
{
    GlobalTensor<T> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    t.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    return t;
}

template <HardEvent E>
__aicore__ inline void Fence(event_t ev = EVENT_ID6)
{
    SetFlag<E>(ev);
    WaitFlag<E>(ev);
}

template <class T>
__aicore__ inline void ReadGm(LocalTensor<T> dst, uint64_t src, uint32_t bytes)
{
    Fence<HardEvent::S_MTE2>(EVENT_ID6);
    DataCopy(dst, Gm<T>(src), bytes / sizeof(T));
    Fence<HardEvent::MTE2_S>(EVENT_ID6);
}

__aicore__ inline void WriteMarker(LocalTensor<uint64_t> scratch, uint64_t dst, uint64_t epoch)
{
    for (uint32_t i = 0; i < 4U; ++i) scratch.SetValue(i, epoch);
    Fence<HardEvent::S_MTE3>(EVENT_ID6);
    DataCopy(Gm<uint64_t>(dst), scratch, 4U);
    Fence<HardEvent::MTE3_S>(EVENT_ID6);
}

// Each sender owns one (peer, QP) for the whole tile. Keep the last WQE
// pending so every wave, early wave-zero flush and ring wrap closes its batch.
class UrmaBatch {
    uint64_t base_, source_, offset_;
    uint32_t core_, qp_, peer_;
    LocalTensor<uint8_t> scratch_;
    bool held_ = false;
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
    aclshmemx_submit_state_t state_{};
    template <bool submit>
    __aicore__ inline void Post()
    {
        auto* dst = reinterpret_cast<__gm__ uint8_t*>(base_ + offset_);
        auto* src = reinterpret_cast<__gm__ uint8_t*>(source_);
        auto* buf = Pair8Reduce::Ptr<uint8_t>(scratch_);
        if constexpr (submit)
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kRoSubmit>(
                dst, src, buf, kRowBytes, peer_, qp_, EVENT_ID5, aclshmemx_submit_t(state_));
        else
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kRoDefer>(
                dst, src, buf, kRowBytes, peer_, qp_, EVENT_ID5, aclshmemx_defer_t(state_));
    }
#endif
public:
    __aicore__ inline void Init(uint64_t base, uint32_t peer, uint32_t core, uint32_t qp, LocalTensor<uint8_t> scratch)
    {
        base_ = base;
        core_ = core;
        peer_ = peer;
        qp_ = qp;
        scratch_ = scratch;
    }
    __aicore__ inline void Put(uint64_t offset, uint64_t src)
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        if (held_) Post<false>();
        offset_ = offset;
        source_ = src;
        held_ = true;
        if (state_.pending_count + 1U == kUrmaBatch) Flush();
#endif
    }
    __aicore__ inline void Flush()
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        if (held_) Post<true>();
        held_ = false;
#endif
    }
    __aicore__ inline void Publish(uint64_t offset)
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        Flush();
        aclshmemx_udma_qp_put_nbi<uint64_t, PIPE_MTE3, kSoSubmit>(
            reinterpret_cast<__gm__ uint64_t*>(base_ + offset),
            reinterpret_cast<__gm__ uint64_t*>(base_ + kControlOffset + kEpochSrcCtrl + uint64_t(core_) * kLine),
            Pair8Reduce::Ptr<uint64_t>(scratch_), 1U, peer_, qp_, EVENT_ID5);
#endif
    }
    __aicore__ inline void Quiet()
    {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
        Flush();
        aclshmemx_udma_qp_quiet(peer_, qp_);
#endif
    }
};

class Kernel {
    // Shared control UB offsets (for senders / stagers / coordinator)
    static constexpr uint32_t kMarkerUb = 0U;
    static constexpr uint32_t kStatusUb = 64U;                  // up to 2048 B
    static constexpr uint32_t kWqeScratchUb = 2560U;            // 2048 B (32 * 64), 512B-aligned
    static constexpr uint32_t kPayloadUb = 4608U;               // 2 ping-pong banks * 4 * kRowBytes (<= 65536 B)
    static constexpr uint32_t kRouteTileUb = 70144U;            // 512 * 12 = 6144 B
    static constexpr uint32_t kMatchedUb = 76288U;              // 8192 * 4 = 32768 B
    static constexpr uint32_t kNextUb = 109056U;                // 8192 * 2 = 16384 B
    static constexpr uint32_t kStage1PlanUb = 4608U;            // 64 * 64 = 4096 B
    static_assert(kNextUb + kMaxMatched * 2U <= kUbBytes);

    // Reducer UB offsets (disjoint from sender layout, fits in 128 KiB)
    static constexpr uint32_t kRedAccumUb = 0U;                 // kHidden * 4 (<= 16384 B)
    static constexpr uint32_t kRedInputsUb = kHidden * 4U;      // 2 * kHidden * 2 (<= 16384 B)
    static constexpr uint32_t kRedOutUb = kRedInputsUb + 2U * kRowBytes; // kRowBytes (<= 8192 B)
    static constexpr uint32_t kRedPlanUb = kRedOutUb + kRowBytes;        // 64 B
    static constexpr uint32_t kRedMarkerUb = kRedPlanUb + 64U;           // 32 B
    static constexpr uint32_t kRedScanOutUb = 45056U;                    // 16 * 32 * 4 = 2048 B
    static constexpr uint32_t kRedScanCntUb = kRedScanOutUb + kRanks * kScanCompactStride * 4U; // 64 B
    static_assert(kRedScanCntUb + 64U <= kUbBytes);


public:
    __aicore__ inline void Run(GM_ADDR comm, GM_ADDR expert, GM_ADDR destinations, GM_ADDR counts,
                               GM_ADDR plan, GM_ADDR output, uint32_t experts, uint32_t bs, uint32_t rowLimit,
                               uint32_t planPitch)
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
        bs_ = bs;
        planPitch_ = planPitch;
        waves_ = (bs + kWaveTokens - 1U) / kWaveTokens;
        ub_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, kUbBytes);

        for (uint32_t tile = 0; tile < Pair8Layout::Tiles(kRowHidden); ++tile) {
            column_ = tile * kHidden;
            RunTile(expert, destinations, counts, plan, output, experts, rowLimit);
        }
    }

private:
    __aicore__ inline uint32_t ValidWidth() const { return Pair8Layout::ValidWidth(kRowHidden, column_); }

    __aicore__ inline void RunTile(GM_ADDR expert, GM_ADDR destinations, GM_ADDR counts, GM_ADDR plan,
                                   GM_ADDR output, uint32_t experts, uint32_t rowLimit)
    {
        const bool reducer = core_ >= 10U && core_ < 42U;
        auto m = ub_[reducer ? kRedMarkerUb : kMarkerUb].ReinterpretCast<uint64_t>();
        ReadGm(m, base_ + EpochOff(core_), kLine);
        epoch_ = m.GetValue(0U) + 1ULL;
        if (!epoch_) { Trap(); return; }
        bank_ = uint32_t(epoch_ & 1ULL);
        WriteMarker(m, base_ + EpochOff(core_), epoch_);
        WriteMarker(m, base_ + EpochSrcOff(core_), epoch_);

        if (reducer) RunReducer(destinations, counts, experts, rowLimit, plan, output);
        else if (core_ == 7U) ReturnPartials(plan);
        else if (core_ == 8U) Coordinate();
        else Route(expert);

        if (core_) WriteMarker(m, base_ + ConsumerDoneOff(bank_, core_), epoch_);
        else {
            while (!AllReady(ConsumerDoneOff(bank_, 1U), kCores - 1U)) {}
            for (uint32_t i = 0; i < 4U; ++i) m.SetValue(i, epoch_);
            Fence<HardEvent::S_MTE3>();
            // Only seven half-group peers and the subtotal partner wait for this bank.
            for (uint32_t i = 0; i < 8U; ++i) {
                const uint32_t p = i < 7U ? Pair8Layout::WavePeer(rank_, i) : rank_ ^ 8U;
                DataCopy(Gm<uint64_t>(PeerUrmaBase(p) + CreditOff(rank_, bank_)), m, 4U);
            }
            Fence<HardEvent::MTE3_S>();
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ static constexpr uint64_t DirectOff(uint32_t bank, uint32_t t, uint32_t k)
    {
        return kDirectOffset + uint64_t(bank) * kDirectBankBytes + (uint64_t(t) * kSlots + k) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t RelayOff(uint32_t bank, uint32_t t, uint32_t k)
    {
        return kRelayOffset + uint64_t(bank) * kRelayBankBytes + (uint64_t(t) * kSlots + k) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t StageOff(uint32_t bank, uint32_t t)
    {
        return kStageOffset + uint64_t(bank) * kStageBankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t RetOff(uint32_t bank, uint32_t t)
    {
        return kRetOffset + uint64_t(bank) * kRetBankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t ExpertStageOff(uint32_t bank, uint32_t senderCore, uint32_t slot)
    {
        return kExpertStageOffset + uint64_t(bank) * kExpertStageBankBytes +
               (uint64_t(senderCore) * kStageRingRows + slot) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t EpochOff(uint32_t c) { return kControlOffset + kEpochCtrl + uint64_t(c) * kLine; }
    __aicore__ static constexpr uint64_t EpochSrcOff(uint32_t c) { return kControlOffset + kEpochSrcCtrl + uint64_t(c) * kLine; }
    __aicore__ static constexpr uint64_t CreditOff(uint32_t p, uint32_t b)
    {
        return kControlOffset + kCreditCtrl + (uint64_t(p) * 2U + b) * kLine;
    }
    __aicore__ static constexpr uint64_t ConsumerDoneOff(uint32_t b, uint32_t c)
    {
        return kControlOffset + kConsumerDoneCtrl + (uint64_t(b) * kCores + c) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveRelayOff(uint32_t b, uint32_t sender, uint32_t w)
    {
        return kControlOffset + kWaveRelayCtrl + ((uint64_t(b) * kMaxWaves + w) * kRanks + sender) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveDirectOff(uint32_t b, uint32_t sender, uint32_t w)
    {
        return kControlOffset + kWaveDirectCtrl + ((uint64_t(b) * kMaxWaves + w) * kRanks + sender) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveStage1Off(uint32_t b, uint32_t w)
    {
        return kControlOffset + kWaveStage1Ctrl + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialDoneOff(uint32_t b, uint32_t r, uint32_t w)
    {
        return kControlOffset + kPartialDoneCtrl + ((uint64_t(b) * kMaxWaves + w) * kReducers + r) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialWaveReadyOff(uint32_t b, uint32_t w)
    {
        return kControlOffset + kPartialWaveReadyCtrl + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveRelayReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveRelayReadyCtrl + ((uint64_t(b) * kMaxWaves + w) * kReadyReplicas + rep) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveDirectReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveDirectReadyCtrl + ((uint64_t(b) * kMaxWaves + w) * kReadyReplicas + rep) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveStage1ReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveStage1ReadyCtrl + ((uint64_t(b) * kMaxWaves + w) * kReadyReplicas + rep) * kLine;
    }
    __aicore__ static constexpr uint64_t StageReadyOff(uint32_t b, uint32_t senderCore, uint32_t bucket)
    {
        return kControlOffset + kStageReadyCtrl + ((uint64_t(b) * 7U + senderCore) * (2U * kMaxWaves) + bucket) * kLine;
    }
    __aicore__ static constexpr uint64_t StageW0ProgOff(uint32_t b, uint32_t senderCore)
    {
        return kControlOffset + kStageW0ProgCtrl + (uint64_t(b) * 7U + senderCore) * kLine;
    }
    __aicore__ static constexpr uint64_t ScanMetaOff(uint32_t b, uint32_t r)
    {
        return kControlOffset + kScanMetaCtrl + (uint64_t(b) * kReducers + r) * 64ULL;
    }
    __aicore__ static constexpr uint64_t ScanDataOff(uint32_t b, uint32_t owner, uint32_t r)
    {
        return kScanDataOffset + uint64_t(b) * kScanDataBankBytes +
               (uint64_t(owner) * kReducers + r) * kScanMaxPerReducer * sizeof(uint32_t);
    }
    __aicore__ static constexpr uint64_t ScanCompactOff(uint32_t b, uint32_t owner, uint32_t r)
    {
        return kScanCompactOffset + uint64_t(b) * kScanCompactBankBytes +
               (uint64_t(owner) * kReducers + r) * kScanCompactStride * sizeof(uint32_t);
    }

    __aicore__ inline void WaitCredit(uint32_t peer)
    {
        if (epoch_ > 2ULL) Poll(CreditOff(peer, bank_), epoch_ - 2ULL);
    }

    __aicore__ inline uint64_t PeerUrmaBase(uint32_t peer) const
    {
        return reinterpret_cast<uint64_t>(args_->peerMems[peer]) - uint64_t(peer) * 1024ULL + kUrmaBase;
    }

    // Scan records are two lines wide with the epoch in the second line.
    __aicore__ inline bool AllReady(uint64_t off, uint32_t rows, uint32_t lines = 1U)
    {
        auto st = ub_[kStatusUb].ReinterpretCast<uint64_t>();
        ReadGm(st, base_ + off, rows * lines * kLine);
        for (uint32_t i = 1; i <= rows; ++i)
            if (st.GetValue((i * lines - 1U) * 4U) < epoch_) return false;
        return true;
    }

    __aicore__ inline uint64_t Poll(uint64_t off, uint64_t need)
    {
        auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
        do { ReadGm(m, base_ + off, kLine); } while (m.GetValue(0) < need);
        return m.GetValue(0);
    }

    __aicore__ inline uint32_t Count(uint32_t owner)
    {
        auto* counts = Pair8Reduce::Ptr<uint16_t>(ub_[kStatusUb]);
        uint32_t n = 0;
        for (uint32_t r = 0; r < kReducers; ++r) n += counts[r * 32U + owner];
        return n;
    }

    // Both sides of staging must visit the same packed descriptors in stable order.
    // One owner at a time, including on the skew fallback. Low 12 bits are token:slot.
    static constexpr uint16_t end = 0xffffU;
    uint16_t head_[kMaxWaves], count_[kMaxWaves];
    __aicore__ inline void Collect(uint32_t owner)
    {
        uint16_t tail[kMaxWaves];
        for (uint32_t w = 0; w < waves_; ++w) {
            head_[w] = end;
            count_[w] = 0;
        }
        auto* counts = Pair8Reduce::Ptr<uint16_t>(ub_[kStatusUb]);
        auto* links = Pair8Reduce::Ptr<uint16_t>(ub_[kNextUb]);
        auto* packed = Pair8Reduce::Ptr<uint32_t>(ub_[kMatchedUb]);
        ReadGm(ub_[kPayloadUb], base_ + ScanCompactOff(bank_, owner, 0U), kReducers * kScanCompactStride * 4U);
        uint32_t total = 0;
        for (uint32_t r = 0; r < kReducers; ++r) {
            const uint32_t n = counts[r * 32U + owner];
            if (n > kScanMaxPerReducer || total + n > kMaxMatched) { Trap(); return; }
            for (uint32_t off = 0; off < n; off += kScanChunkRows) {
                const uint32_t size = n - off < kScanChunkRows ? n - off : kScanChunkRows;
                auto* rows = Pair8Reduce::Ptr<uint32_t>(ub_[kPayloadUb]) + r * kScanCompactStride;
                if (n > kScanCompactStride) {
                    ReadGm(ub_[kRouteTileUb], base_ + ScanDataOff(bank_, owner, r) + off * 4U, ((size + 7U) & ~7U) * 4U);
                    rows = Pair8Reduce::Ptr<uint32_t>(ub_[kRouteTileUb]);
                }
                for (uint32_t i = 0; i < size; ++i) {
                    const uint32_t v = rows[i], w = (v & 4095U) / (kWaveTokens * kSlots);
                    const uint16_t idx = uint16_t(total++);
                    packed[idx] = v;
                    links[idx] = end;
                    if (count_[w]++) links[tail[w]] = idx;
                    else head_[w] = idx;
                    tail[w] = idx;
                }
            }
        }
    }

    __aicore__ inline uint64_t Inbox(bool direct, uint32_t row) const
    {
        return (direct ? DirectOff(bank_, 0, 0) : RelayOff(bank_, 0, 0)) + uint64_t(row & 4095U) * kRowBytes;
    }
    __aicore__ inline uint64_t Done(bool direct, uint32_t w) const
    {
        return direct ? WaveDirectOff(bank_, rank_, w) : WaveRelayOff(bank_, rank_, w);
    }

    enum class Path { Local, Stage, Wrap };
    // Local/FM and URMA staging share the same two four-row buffers. At ring
    // wrap the sender owns staging and must quiet before recycling any slot.
    template <Path path>
    __aicore__ inline void Copy(uint32_t w, bool direct, uint32_t sender, uint64_t inbox, uint32_t& slot)
    {
        auto* packed = Pair8Reduce::Ptr<uint32_t>(ub_[kMatchedUb]);
        auto* links = Pair8Reduce::Ptr<uint16_t>(ub_[kNextUb]);
        uint16_t cur = head_[w];
        uint32_t chunks = 0;
        while (cur != end) {
            const uint32_t lane = chunks++ & 1U;
            if (chunks > 2) WaitFlag<HardEvent::MTE3_MTE2>(lane);
            if constexpr (path == Path::Wrap) {
                if (slot + 4U > kStageRingRows) {
                    batch_.Quiet();
                    slot = 0;
                }
            }
            const uint32_t buf = kPayloadUb + lane * 4U * kRowBytes;
            uint32_t rows[4], n = 0;
            while (cur != end && n < 4U) {
                rows[n++] = packed[cur];
                cur = links[cur];
            }
            for (uint32_t i = 0; i < n; ++i) {
                auto data = ub_[buf + i * kRowBytes];
                const uint64_t pos = uint64_t(rows[i] >> 12U) * kRowHidden + column_;
                DataCopy(data.ReinterpretCast<uint16_t>(), expert_[pos], ValidWidth());
                if constexpr (kRowHidden % kHidden != 0U) {
                    Fence<HardEvent::MTE2_V>();
                    PayloadProbe::PadTile(data, ValidWidth());
                    Fence<HardEvent::V_MTE3>();
                }
            }
            Fence<HardEvent::MTE2_MTE3>(static_cast<event_t>(lane));
            for (uint32_t i = 0; i < n; ++i) {
                const uint64_t dst = path == Path::Local ? inbox + Inbox(direct, rows[i])
                                                        : base_ + ExpertStageOff(bank_, sender, slot + i);
                DataCopy(Gm<uint8_t>(dst), ub_[buf + i * kRowBytes], kRowBytes);
            }
            SetFlag<HardEvent::MTE3_MTE2>(lane);
            if constexpr (path == Path::Wrap) {
                Fence<HardEvent::MTE3_S>();
                for (uint32_t i = 0; i < n; ++i)
                    batch_.Put(Inbox(direct, rows[i]), base_ + ExpertStageOff(bank_, sender, slot + i));
                Fence<HardEvent::S_MTE2>();
            }
            slot += n;
            if constexpr (path == Path::Stage) {
                if (!direct && !w && chunks == 1U && cur != end) {
                    Fence<HardEvent::MTE3_S>();
                    WriteMarker(ub_[kMarkerUb].ReinterpretCast<uint64_t>(),
                                base_ + StageW0ProgOff(bank_, sender), (epoch_ << 16U) | n);
                }
            }
        }
        for (uint32_t i = 0; i < 2 && i < chunks; ++i) WaitFlag<HardEvent::MTE3_MTE2>(i);
        Fence<HardEvent::MTE3_S>();
    }

    __aicore__ inline void CopyMesh(uint32_t peer, bool direct, uint32_t first = 0, uint32_t step = 1)
    {
        Collect(direct ? peer : peer ^ 8U);
        const uint64_t inbox = PeerUrmaBase(peer);
        uint32_t unused = 0;
        for (uint32_t w = first; w < waves_; w += step) {
            Copy<Path::Local>(w, direct, 0, inbox, unused);
            WriteMarker(ub_[kMarkerUb].ReinterpretCast<uint64_t>(), inbox + Done(direct, w), epoch_);
        }
    }

    __aicore__ inline void SendStaged(uint32_t w, bool direct, uint32_t& slot)
    {
        auto* packed = Pair8Reduce::Ptr<uint32_t>(ub_[kMatchedUb]);
        auto* links = Pair8Reduce::Ptr<uint16_t>(ub_[kNextUb]);
        const bool first = !w && !direct;
        if (!first) Poll(StageReadyOff(bank_, core_, 2U*w + direct), epoch_);
        uint16_t cur = head_[w];
        uint32_t sent = 0;
        while (cur != end) {
            const uint32_t limit = first ? uint32_t(Poll(StageW0ProgOff(bank_, core_),
                (epoch_ << 16U) + sent + 1U) & 0xffffU) : count_[w];
            while (sent < limit && cur != end) {
                batch_.Put(Inbox(direct, packed[cur]), base_ + ExpertStageOff(bank_, core_, slot++));
                cur = links[cur];
                ++sent;
            }
            if (first && sent <= 4U) batch_.Flush();
        }
    }

    __aicore__ inline void Route(GM_ADDR expert)
    {
        expert_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expert));
        while (!AllReady(ScanMetaOff(bank_, 0), kReducers, 2)) {}
        // Within the mesh, 0..2 send RELAY and 43/45/47 send DIRECT.
        // Reuse the three freed stagers for self traffic, with one writer
        // per (phase, wave). No staging or QP is needed for these copies.
        if (core_ == 9U || (core_ >= 42U && core_ < 48U && !(core_ & 1U))) {
            const uint32_t worker = core_ == 9U ? 0U : 1U + (core_ - 42U) / 2U;
            CopyMesh(rank_, worker >= 2U, worker & 1U, 2U);
            return;
        }
        const bool stager = core_ >= 42U;
        const uint32_t sender = stager ? (core_ - 42U) / 2U : core_;
        const uint32_t peer = Pair8Layout::WavePeer(rank_, sender);
        if (sender < 3U) {
            WaitCredit(peer);
            CopyMesh(peer, stager);
            return;
        }

        // Only the four cross-mesh senders and their two stagers use this ring.
        const uint32_t relayRows = Count(peer ^ 8U);
        const bool fits = relayRows + Count(peer) <= kStageRingRows;
        if (stager) {
            const bool direct = (core_ & 1U) != 0U;
            if (fits) {
                Collect(direct ? peer : peer ^ 8U);
                uint32_t slot = direct ? relayRows : 0U;
                auto m = ub_[kMarkerUb].ReinterpretCast<uint64_t>();
                for (uint32_t w = 0; w < waves_; ++w) {
                    Copy<Path::Stage>(w, direct, sender, base_, slot);
                    if (!w && !direct) WriteMarker(m, base_ + StageW0ProgOff(bank_, sender), (epoch_ << 16U) | count_[w]);
                    else WriteMarker(m, base_ + StageReadyOff(bank_, sender, 2U*w + direct), epoch_);
                }
            }
            return;
        }
        WaitCredit(peer);
        batch_.Init(base_, peer, core_, core_ - 3U, ub_[kWqeScratchUb]);
        uint32_t slot = 0;
        for (uint32_t phase = 0; phase < 2U; ++phase) {
            Collect(phase ? peer : peer ^ 8U);
            for (uint32_t w = 0; w < waves_; ++w) {
                if (fits) SendStaged(w, phase, slot);
                else Copy<Path::Wrap>(w, phase, core_, base_, slot);
                batch_.Publish(Done(phase, w));
            }
        }
        batch_.Quiet();
    }

    __aicore__ inline void ReturnPartials(GM_ADDR planAddr)
    {
        const uint32_t partner = rank_ ^ 8U;
        WaitCredit(partner);
        batch_.Init(base_, partner, core_, 4U, ub_[kWqeScratchUb]);
        GlobalTensor<int32_t> plansGm;
        plansGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planAddr));
        auto planBuf = ub_[kStage1PlanUb].ReinterpretCast<uint32_t>();

        for (uint32_t w = 0; w < waves_; ++w) {
            const uint32_t t0 = w * kWaveTokens;
            const uint32_t left = bs_ - t0;
            const uint32_t n = left < kWaveTokens ? left : kWaveTokens;
            Fence<HardEvent::S_MTE2>(EVENT_ID6);
            DataCopy(planBuf.ReinterpretCast<int32_t>(), plansGm[(planPitch_ + t0) * 16U], n * 16U);
            Fence<HardEvent::MTE2_S>(EVENT_ID6);

            Poll(PartialWaveReadyOff(bank_, w), epoch_);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t masks = planBuf.GetValue(i * 16U);
                if ((masks >> 8U) != 0U) {
                    const uint32_t tok = t0 + i;
                    batch_.Put(RetOff(bank_, tok), base_ + StageOff(bank_, tok));
                }
            }
            batch_.Publish(WaveStage1Off(bank_, w));
        }
        batch_.Quiet();
    }

    __aicore__ inline void Coordinate()
    {
        // Dedicated UB on core 8. Broadcast 16 replica lines in one contiguous
        // DMA. Consumers inspect only the first uint64 of their own replica.
        auto marks = ub_[kPayloadUb].ReinterpretCast<uint64_t>();
        for (uint32_t i = 0; i < kReadyReplicas * 4U; ++i) marks.SetValue(i, epoch_);
        Fence<HardEvent::S_MTE3>();
        uint32_t relay = 0, direct = 0, stage = 0, partial = 0;
        const uint32_t halfBase = rank_ & ~7U;
        while (relay < waves_ || direct < waves_ || stage < waves_ || partial < waves_) {
            if (relay < waves_ && AllReady(WaveRelayOff(bank_, halfBase, relay), 8))
                DataCopy(Gm<uint64_t>(base_ + WaveRelayReadyOff(bank_, relay++, 0)), marks, kReadyReplicas * 4U);
            if (direct < waves_ && AllReady(WaveDirectOff(bank_, halfBase, direct), 8))
                DataCopy(Gm<uint64_t>(base_ + WaveDirectReadyOff(bank_, direct++, 0)), marks, kReadyReplicas * 4U);
            if (stage < waves_ && AllReady(WaveStage1Off(bank_, stage), 1))
                DataCopy(Gm<uint64_t>(base_ + WaveStage1ReadyOff(bank_, stage++, 0)), marks, kReadyReplicas * 4U);
            if (partial < waves_ && AllReady(PartialDoneOff(bank_, 0, partial), kReducers))
                DataCopy(Gm<uint64_t>(base_ + PartialWaveReadyOff(bank_, partial++)), marks, 4U);
        }
        Fence<HardEvent::MTE3_S>();
    }

    __aicore__ inline uint32_t Load(uint64_t address)
    {
        const uint32_t lane = queue_.Acquire();
        DataCopy(ub_[kRedInputsUb + lane * kRowBytes], Gm<uint8_t>(address), kRowBytes);
        queue_.Loaded(lane);
        return lane;
    }

    template <bool relay>
    __aicore__ inline void ReduceWave(uint32_t w, uint32_t r)
    {
        auto plan = ub_[kRedPlanUb].ReinterpretCast<int32_t>();
        auto weights = ub_[kRedPlanUb + 32U].ReinterpretCast<float>();
        auto sum = ub_[kRedAccumUb];
        auto inputs = ub_[kRedInputsUb];
        auto out = ub_[kRedOutUb].ReinterpretCast<Pair8Reduce::Element>();
        for (uint32_t sub = 0; sub < kWaveTokens; sub += kReducers) {
            const uint32_t tok = w * kWaveTokens + sub + r;
            if (tok >= bs_) break;
            Fence<HardEvent::S_MTE2>();
            DataCopy(plan, plans_[(tok + (relay ? planPitch_ : 0U)) * 16U], 16U);
            Duplicate(sum.ReinterpretCast<float>(), 0.0f, kHidden);
            PipeBarrier<PIPE_V>();
            Fence<HardEvent::MTE2_S>();
            const uint32_t masks = plan.ReinterpretCast<uint32_t>().GetValue(0);
            uint32_t mask = relay ? masks >> 8U : masks & 255U;
            if (relay && !mask) continue;
            const uint64_t start = base_ + (relay ? RelayOff(bank_, tok, 0) : DirectOff(bank_, tok, 0));
            while (mask) {
                const uint32_t a = __builtin_ctz(mask);
                mask &= mask - 1U;
                const uint32_t lane = Load(start + a * kRowBytes);
                if (!mask) {
                    queue_.Accumulate<false>(sum, inputs, lane, weights.GetValue(a));
                    break;
                }
                const uint32_t b = __builtin_ctz(mask);
                mask &= mask - 1U;
                Load(start + b * kRowBytes);
                queue_.Accumulate<true>(sum, inputs, lane, weights.GetValue(a), weights.GetValue(b));
            }
            if (!relay && (masks >> 8U)) {
                const uint32_t lane = Load(base_ + RetOff(bank_, tok));
                queue_.Accumulate<false>(sum, inputs, lane, 1.0f);
            }
            Cast(out, sum.ReinterpretCast<float>(), RoundMode::CAST_RINT, kHidden);
            Fence<HardEvent::V_MTE3>();
            if constexpr (relay) DataCopy(Gm<uint16_t>(base_ + StageOff(bank_, tok)), out.ReinterpretCast<uint16_t>(), kHidden);
            else DataCopy(output_[uint64_t(tok) * kRowHidden + column_], out.ReinterpretCast<uint16_t>(), ValidWidth());
            Fence<HardEvent::MTE3_S>();
        }
    }

    __aicore__ inline void FlushSlice(uint32_t owner, uint32_t r, uint32_t off, uint32_t n, bool spill)
    {
        const uint64_t addr = spill ? ScanDataOff(bank_, owner, r) + off * 4U : ScanCompactOff(bank_, owner, r);
        auto slice = ub_[kRedScanOutUb + owner * kScanCompactStride * 4U].ReinterpretCast<uint32_t>();
        const uint32_t words = (n + 7U) & ~7U;
        DataCopy(Gm<uint32_t>(base_ + addr), slice, words);
    }

    __aicore__ inline void Scan(GM_ADDR destAddr, GM_ADDR countsAddr, uint32_t experts, uint32_t rowLimit, uint32_t r)
    {
        GlobalTensor<int32_t> counts, routes;
        counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(countsAddr));
        routes.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(destAddr));
        auto tile = ub_.ReinterpretCast<int32_t>();
        Fence<HardEvent::S_MTE2>();
        DataCopyPad(tile, counts[experts - 1U], {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
        Fence<HardEvent::MTE2_S>();
        const uint32_t rows = uint32_t(tile.GetValue(0));
        const uint32_t beg = r * rows / kReducers, limit = (r + 1U) * rows / kReducers;
        if (rows > rowLimit || limit - beg > kScanMaxPerReducer) { Trap(); return; }
        uint32_t sizes[kRanks]{};
        auto* out = Pair8Reduce::Ptr<uint32_t>(ub_[kRedScanOutUb]);
        auto* tp = Pair8Reduce::Ptr<uint32_t>(ub_);
        for (uint32_t off = beg; off < limit; off += kScanChunkRows) {
            const uint32_t n = limit - off < kScanChunkRows ? limit - off : kScanChunkRows;
            Fence<HardEvent::S_MTE2>();
            DataCopyPad(tile, routes[3U * off], {1U, n * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
            Fence<HardEvent::MTE2_S>();
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t owner = tp[3U*i], pos = sizes[owner]++;
                if (pos && pos % kScanCompactStride == 0) {
                    Fence<HardEvent::S_MTE3>();
                    FlushSlice(owner, r, pos - kScanCompactStride, kScanCompactStride, true);
                    Fence<HardEvent::MTE3_S>();
                }
                out[owner * kScanCompactStride + pos % kScanCompactStride] =
                    ((off + i) << 12U) | (tp[3U*i + 1U] << 3U) | tp[3U*i + 2U];
            }
        }
        auto* meta = Pair8Reduce::Ptr<uint16_t>(ub_[kRedScanCntUb]);
        Fence<HardEvent::S_MTE3>();
        for (uint32_t owner = 0; owner < kRanks; ++owner) {
            const uint32_t n = sizes[owner];
            meta[owner] = uint16_t(n);
            if (n) {
                const uint32_t off = (n - 1U) / kScanCompactStride * kScanCompactStride;
                FlushSlice(owner, r, off, n - off, off != 0);
            }
        }
        Fence<HardEvent::MTE3_S>();
        auto header = ub_[kRedScanCntUb].ReinterpretCast<uint64_t>();
        header.SetValue(4, epoch_);
        for (uint32_t i = 5; i < 8; ++i) header.SetValue(i, 0ULL);
        Fence<HardEvent::S_MTE3>();
        DataCopy(Gm<uint64_t>(base_ + ScanMetaOff(bank_, r)), header, 8U);
        Fence<HardEvent::MTE3_S>();
    }

    __aicore__ inline void RunReducer(GM_ADDR dest, GM_ADDR counts, uint32_t experts, uint32_t rowLimit,
                                      GM_ADDR plan, GM_ADDR output)
    {
        const uint32_t r = core_ - 10U, rep = core_ % kReadyReplicas;
        Scan(dest, counts, experts, rowLimit, r);
        plans_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(plan));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
        auto m = ub_[kRedMarkerUb].ReinterpretCast<uint64_t>();
        uint32_t partial = 0, finalWave = 0;
        bool direct = false;
        while (partial < waves_ || finalWave < waves_) {
            if (partial < waves_) {
                ReadGm(m, base_ + WaveRelayReadyOff(bank_, partial, rep), kLine);
                if (m.GetValue(0) >= epoch_) {
                    ReduceWave<true>(partial, r);
                    WriteMarker(m, base_ + PartialDoneOff(bank_, r, partial++), epoch_);
                }
            }
            if (finalWave >= waves_) continue;
            if (!direct) {
                ReadGm(m, base_ + WaveDirectReadyOff(bank_, finalWave, rep), kLine);
                direct = m.GetValue(0) >= epoch_;
            }
            if (direct) {
                ReadGm(m, base_ + WaveStage1ReadyOff(bank_, finalWave, rep), kLine);
                if (m.GetValue(0) >= epoch_) {
                    ReduceWave<false>(finalWave++, r);
                    direct = false;
                }
            }
        }
        queue_.Drain();
    }

    GlobalTensor<uint16_t> expert_, output_;
    GlobalTensor<int32_t> plans_;
    UrmaBatch batch_;
    const __gm__ UbxDispatch::CommArgs* args_ = nullptr;
    uint32_t column_ = 0;
    Pair8Reduce::RowQueue queue_;
    LocalTensor<uint8_t> ub_;
    uint64_t base_ = 0ULL;
    uint32_t planPitch_ = 0;
    uint64_t epoch_ = 0ULL;
    uint32_t rank_ = 0U, core_ = 0U, bank_ = 0U, bs_ = 0U, waves_ = 0U;
};
}  // namespace UbxCombine::Pair8Urma
