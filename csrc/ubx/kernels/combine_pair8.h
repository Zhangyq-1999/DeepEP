// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include <shmem.h>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include <ubx/kernels/combine_payload_probe.h>
#include <ubx/kernels/combine_pair8_reduce.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/reg_compute/store/storealign.h>

namespace UbxCombine::Pair8 {
using namespace AscendC;
using Pair8Reduce::Ptr;
constexpr uint32_t rowHidden = DEEPEP_PAIR8_ROW_HIDDEN, hidden = PayloadProbe::tileWidth;
constexpr uint32_t slots = Pair8Layout::slots, packetBytes = Pair8Layout::PacketBytes(hidden);
static_assert(rowHidden > 0 && rowHidden <= 8192 && rowHidden % 32U == 0);
#ifdef DEEPEP_PAIR8_RELAY_COUNT
constexpr uint32_t senders = 24, relays = DEEPEP_PAIR8_RELAY_COUNT, finals = 32 - relays;
static_assert(relays >= 8 && relays <= 24 && relays % 4U == 0);
#else
constexpr uint32_t senders = 24, relays = 16, finals = 16;
#endif
static_assert(senders + relays + finals == 56);

constexpr uint32_t maxTokens = deep_ep::kEp16MaxTokens, fragments = PayloadProbe::blocksPerSlot, wire = PayloadProbe::stride;
constexpr uint32_t relayRow = maxTokens * slots, partialRow = 2 * relayRow;
// A fixed GM row pitch and recovery-word position survive successive shape changes.
static_assert(DEEPEP_PAIR8_WAVES <= (maxTokens + 31U) / 32U);

constexpr uint32_t kWaves = DEEPEP_PAIR8_WAVES == 0 ? 1U : DEEPEP_PAIR8_WAVES;
constexpr uint32_t maskClasses = kWaves + 1U;
// Each 32 resident descriptors contributes one stable bitmap per class.
__simd_vf__ inline void SendRowMasks(__ubuf__ uint32_t* out, __ubuf__ uint32_t* routes, uint32_t n,
                                     uint32_t groupKey)
{
    vector_int32_t lane = asc_arange(0);
    for (uint16_t half = 0; half < (n + 31U) / 32U; ++half) {
        uint32_t count = n - 32U * half;
        if (count > 32U) count = 32U;
        const auto live = asc_update_mask_b32(count);
        vector_uint32_t indices, ones, bits, zeros, selected, sum;
        asc_mul_scalar(indices, reinterpret_cast<vector_uint32_t&>(lane), 3U, live);
        auto owner = asc_gather(routes + 96U * half, indices, live);
        vector_uint32_t ownerHalf;
        asc_shiftright_scalar(ownerHalf, owner, int16_t(3), live);
        vector_uint32_t group;
        if constexpr (kWaves > 1U) {
            asc_add_scalar(indices, indices, 1U, live);
            auto token = asc_gather(routes + 96U * half, indices, live);
            asc_shiftright_scalar(group, token, int16_t(5), live);
        }
        asc_duplicate_scalar(ones, 1U, live);
        asc_duplicate_scalar(zeros, 0U, live);
        asc_shiftleft(bits, ones, lane, live);
        constexpr uint32_t plainClasses = kWaves - 1U;
        for (uint16_t p = 0; p < plainClasses; ++p) {
            asc_select(selected, bits, zeros, asc_eq_scalar(group, p, live));
            asc_reduce_sum(sum, selected, live);
            uint32_t one = 1;
            asc_storealign(out + (maskClasses * half + p) * 8U, sum, asc_update_mask_b32(one));
        }
        // Only the final source-token wave has distinct member and DIRECT masks.
        vector_uint32_t tailBits;
        if constexpr (kWaves == 1U) tailBits = bits;
        else asc_select(tailBits, bits, zeros, asc_eq_scalar(group, plainClasses, live));
        auto direct = asc_eq_scalar(ownerHalf, groupKey, live);
        uint32_t one = 1U;
        const auto firstLane = asc_update_mask_b32(one);
        auto* tail = out + (maskClasses * half + plainClasses) * 8U;
        asc_select(selected, zeros, tailBits, direct);
        asc_reduce_sum(sum, selected, live);
        asc_storealign(tail, sum, firstLane);
        asc_select(selected, tailBits, zeros, direct);
        asc_reduce_sum(sum, selected, live);
        asc_storealign(tail + 8U, sum, firstLane);
    }
}

class Kernel {
    // Four accumulators, two inputs, one reusable output, four plans and a probe snapshot.
    static constexpr uint32_t inputs = 4 * hidden * 4;
    static constexpr uint32_t frame = inputs + 2 * hidden * 2;
    // A reducer is either relay or final for its entire lifetime.
    static constexpr uint32_t meta = frame + packetBytes;
    static constexpr uint32_t flags = meta + 4 * 64;
    static constexpr uint32_t compare = flags + slots * fragments * 32;
    static constexpr uint32_t zeros = compare + 256;
    static constexpr uint32_t bytes = Pair8Layout::ArenaBytes(hidden, kWaves);
    static_assert(zeros + fragments * 32 <= bytes);
    static_assert(bytes <= 128 * 1024);
    struct Context {
        uint32_t token, remaining;
        bool needPartial, done;
    };
public:
    __aicore__ inline void Run(GM_ADDR comm, GM_ADDR expert, GM_ADDR destinations, GM_ADDR counts,
                               GM_ADDR plan, GM_ADDR output, uint32_t experts, uint32_t bs, uint32_t rowLimit,
                               uint32_t peerBs, uint32_t planPitch)
    {
        const auto* args = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(comm);
        rank_ = args->rank;
        util_set_ffts_config(args->fftsVal);
        const uint32_t core = GetBlockIdx();
        ub_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, bytes);
        // Retire the bank counter write before using the same UB for payloads.
        auto state = ub_.ReinterpretCast<uint32_t>();
        GlobalTensor<uint32_t> counter;
        counter.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->peerMems[rank_] +
                                Pair8Layout::CounterOffset(core)));
        DataCopy(state, counter, 8U);
        UbxTransport::Sync<HardEvent::MTE2_S>(7);
        const uint32_t bank = state.GetValue(0U) == 0U ? 1U : 0U;
        state.SetValue(0U, bank);
        UbxTransport::Sync<HardEvent::S_MTE3>(7);
        DataCopy(counter, state, 8U);
        UbxTransport::Sync<HardEvent::MTE3_S>(7);
        base_ = Pair8Layout::BankOffset(bank);
        args_ = args;
        uint32_t rows = 0;
        if (core < senders) {
            GlobalTensor<int32_t> count;
            count.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts));
            auto value = ub_.ReinterpretCast<int32_t>();
            DataCopyPad(value, count[experts - 1U], {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
            UbxTransport::Sync<HardEvent::MTE2_S>(7);
            rows = uint32_t(value.GetValue(0));
            if (rows > rowLimit) { Trap(); return; }
        } else {
            plans_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(plan));
            output_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
        }
        for (uint32_t i = 0; i < Pair8Layout::Tiles(rowHidden); ++i) {
            column_ = i * hidden;
            if (core < senders) Send(core, expert, destinations, rows);
            else Receive(core - senders, bs, peerBs, planPitch);
            if (i + 1U < Pair8Layout::Tiles(rowHidden)) PipeBarrier<PIPE_ALL>();
            base_ += deep_ep::kPair8ShapeStripe;
        }
        PipeBarrier<PIPE_ALL>();
    }
private:
    __aicore__ inline uint32_t ValidWidth() const
    {
        return Pair8Layout::ValidWidth(rowHidden, column_);
    }
    struct PendingRow { uint32_t peer, row, lane; };
#ifdef DEEPEP_PAIR8_PREFETCH
    PendingRow pending_;
    bool hasPending_ = false;
#endif
    uint32_t nextLane_ = 0;

    __aicore__ inline void Publish(PendingRow p)
    {
        WaitFlag<HardEvent::MTE2_V>(p.lane);
        auto packet = ub_[p.lane * packetBytes];
        PayloadProbe::PadTile(packet, ValidWidth());
        PayloadProbe::Put(args_, p.peer, base_ + uint64_t(p.row) * wire, packet);
        SetFlag<HardEvent::MTE3_MTE2>(p.lane);
    }
    __aicore__ inline void Issue(LocalTensor<int32_t>& table, GlobalTensor<uint16_t>& expert,
                                  uint32_t tile, uint32_t index)
    {
        const uint32_t owner = table.GetValue(3*index), t = table.GetValue(3*index+1), k = table.GetValue(3*index+2);
        const bool relay = (owner ^ rank_) & 8U;
        const uint32_t lane = nextLane_;
        nextLane_ ^= 1U;
        PendingRow cur{relay ? owner ^ 8U : owner, (relay ? relayRow : 0U) + t * slots + k, lane};
        WaitFlag<HardEvent::MTE3_MTE2>(lane);
        DataCopy(ub_[lane * packetBytes].ReinterpretCast<uint16_t>(),
                 expert[uint64_t(tile + index) * rowHidden + column_], ValidWidth());
        SetFlag<HardEvent::MTE2_V>(lane);
#ifdef DEEPEP_PAIR8_PREFETCH
        if (hasPending_) Publish(pending_);
        pending_ = cur;
        hasPending_ = true;
#else
        Publish(cur);
#endif
    }

    __aicore__ inline void Send(uint32_t core, GM_ADDR input, GM_ADDR route, uint32_t rows)
    {
        const uint32_t begin = core * rows / senders, end = (core + 1) * rows / senders;
        if (begin == end) return;
        GlobalTensor<uint16_t> expert;
        GlobalTensor<int32_t> destinations;
        expert.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input));
        destinations.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route));
        auto table = ub_[2 * packetBytes].ReinterpretCast<int32_t>();
        for (uint32_t lane = 0; lane < 2; ++lane) SetFlag<HardEvent::MTE3_MTE2>(lane);
        constexpr uint32_t tileRows = Pair8Layout::tileRows;
        static_assert(2U * packetBytes + 12U * tileRows + (tileRows / 32U) * maskClasses * 32U <= bytes);
        const uint32_t groupKey = rank_ / 8U;
        auto bandMasks = ub_[2U * packetBytes + 12U * tileRows].ReinterpretCast<uint32_t>();
        for (uint32_t tile = begin; tile < end; tile += tileRows) {
            const uint32_t n = end - tile < tileRows ? end - tile : tileRows;
            if (tile != begin) {
                UbxTransport::Sync<HardEvent::S_MTE2>(7);
            }
            DataCopyPad(table, destinations[3 * tile], {1U, n * 12, 0U, 0U, 0U}, {false, 0U, 0U, 0});
            if (DEEPEP_PAIR8_WAVES != 0 && n > 1U) {
                UbxTransport::Sync<HardEvent::MTE2_V>(7);
                SendRowMasks(reinterpret_cast<__ubuf__ uint32_t*>(bandMasks.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ uint32_t*>(table.GetPhyAddr()), n, groupKey);
                UbxTransport::Sync<HardEvent::V_S>(7);
                for (uint32_t band = 0; band < maskClasses; ++band) {
                    for (uint32_t part = 0; part < (n + 31U) / 32U; ++part) {
                        uint32_t mask = bandMasks.GetValue((maskClasses * part + band) * 8U);
                        for (; mask; mask &= mask - 1U)
                            Issue(table, expert, tile, part * 32U + __builtin_ctz(mask));
                    }
                }
            } else {
                UbxTransport::Sync<HardEvent::MTE2_S>(7);
                for (uint32_t i = 0; i < n; ++i) Issue(table, expert, tile, i);
            }
        }
#ifdef DEEPEP_PAIR8_PREFETCH
        if (hasPending_) Publish(pending_);
        hasPending_ = false;
#endif
        for (uint32_t lane = 0; lane < 2; ++lane) WaitFlag<HardEvent::MTE3_MTE2>(lane);
    }

    __aicore__ inline void Receive(uint32_t worker, uint32_t ownBs, uint32_t peerBs, uint32_t planPitch)
    {
        const bool relayOnly = worker < relays;
        const uint32_t bs = relayOnly ? peerBs : ownBs;
        if (!relayOnly) worker -= relays;
        if (worker >= bs) return;
        Duplicate(ub_[zeros].ReinterpretCast<float>(), 0.0f, fragments * 8);
        UbxTransport::Sync<HardEvent::V_MTE3>(7);
        UbxTransport::Sync<HardEvent::V_MTE2>(7);
        if (relayOnly) ReceiveIndependent<true>(worker, bs, planPitch);
        else ReceiveIndependent<false>(worker, bs, planPitch);
        queue_.Drain();
    }

    // Size the context ring to the largest possible token count per worker.
    template <bool relayOnly>
    __aicore__ inline void ReceiveIndependent(uint32_t worker, uint32_t bs, uint32_t planPitch)
    {
        constexpr uint32_t workers = relayOnly ? relays : finals;
        constexpr uint32_t depth = DEEPEP_PAIR8_WAVES == 0 ? 1U : (kWaves == 1 ? 2U : 4U);
        Context ctx[depth];
        for (uint32_t c = 0; c < depth; ++c)
            ctx[c] = {worker + c * workers, 0U, false, true};
        bool pending;
        do {
            pending = false;
            for (uint32_t c = 0; c < depth; ++c) {
                constexpr bool relay = relayOnly;
                auto& x = ctx[c];
                if (x.token >= bs) continue;
                if (x.done) {
                    auto record = ub_[meta + c * 64U].ReinterpretCast<int32_t>();
                    UbxTransport::Sync<HardEvent::S_MTE2>(7);
                    DataCopy(record, plans_[(x.token + (relay ? planPitch : 0U)) * 16U], 16);
                    Duplicate(ub_[c*hidden*4].ReinterpretCast<float>(), 0.0f, hidden);
                    PipeBarrier<PIPE_V>();
                    UbxTransport::Sync<HardEvent::MTE2_S>(7);
                    const uint32_t masks = record.ReinterpretCast<uint32_t>().GetValue(0);
                    x.remaining = relay ? masks >> 8U : masks & 255U;
                    x.needPartial = !relay && (masks >> 8U) != 0;
                    x.done = relay && !x.remaining;
                }
                if (!x.done) Advance(x, c, relay);
                if (x.done) {
                    x.token += depth * workers;
                }
                pending |= x.token < bs;
            }
        } while (pending);
    }

    // One strided transfer snapshots all marker words for the consecutive rows.
    template <bool partial = false>
    __aicore__ inline uint32_t Probe(GM_ADDR start, uint32_t rows)
    {
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        DataCopy(ub_[flags], UbxTransport::Tensor(start + PayloadProbe::witness, true),
                 {uint16_t(rows * fragments), 1U, 15U, 0U});
        UbxTransport::Sync<HardEvent::MTE2_V>(7);
        auto* result = Ptr<uint32_t>(ub_[compare]);
        auto* snapshot = Ptr<uint32_t>(ub_[flags]);
        if constexpr (partial) Pair8Reduce::ProbePartial(result, snapshot);
        else Pair8Reduce::ReadyRows(result, snapshot, rows);
        UbxTransport::Sync<HardEvent::V_S>(7);
        const uint32_t status = result[0];
        if constexpr (partial) return status == 0U || (status == 1U && snapshot[PayloadProbe::footerBlock * 8U]);
        return status;
    }
    __aicore__ inline uint32_t Load(GM_ADDR addr, uint32_t snapshotRow = 0)
    {
        const uint32_t lane = queue_.Acquire();
        auto input = ub_[inputs + lane*hidden*2].ReinterpretCast<uint16_t>();
        PayloadProbe::Load(input, UbxTransport::Tensor(addr, true), ub_[flags].ReinterpretCast<float>(),
                                snapshotRow, ub_[zeros].ReinterpretCast<float>());
        queue_.Loaded(lane);
        return lane;
    }
    __aicore__ inline void Advance(Context& x, uint32_t c, bool relay)
    {
        auto info = ub_[meta + c * 64U];
        auto dst = ub_[c * hidden * 4U];
        auto inbox = args_->peerMems[rank_] + base_;
        auto start = inbox + ((relay ? relayRow : 0U) + x.token * slots) * wire;
        if (x.remaining) {
            // Only the first..last outstanding slots can participate. Escape
            // records use window-relative snapshot rows, weights use original k.
            const uint32_t firstRow = __builtin_ctz(x.remaining);
            const uint32_t rowCount = 32U - __builtin_clz(x.remaining) - firstRow;
            const uint32_t ready = Probe(start + firstRow * wire, rowCount) << firstRow;
            const uint32_t missing = x.remaining & ~ready;
            uint32_t prefix = missing ? x.remaining & ((missing & (0U - missing)) - 1U) : x.remaining;
            x.remaining ^= prefix;
            auto weights = info[32].ReinterpretCast<float>();
            while (prefix) {
                const uint32_t a = __builtin_ctz(prefix);
                prefix &= prefix - 1U;
                const uint32_t al = Load(start + a*wire, a - firstRow);
                if (!prefix) {
                    queue_.Accumulate<false>(dst, ub_[inputs], al, weights.GetValue(a));
                    break;
                }
                const uint32_t b = __builtin_ctz(prefix);
                prefix &= prefix - 1U;
                Load(start + b * wire, b - firstRow);
                queue_.Accumulate<true>(dst, ub_[inputs], al, weights.GetValue(a), weights.GetValue(b));
            }
            if (x.remaining) return;
        }
        const uint64_t offset = uint64_t(partialRow + x.token) * wire;
        if (x.needPartial) {
            if (!Probe<true>(inbox + offset, 1U)) return;
            const uint32_t lane = Load(inbox + offset);
            queue_.Accumulate<false>(dst, ub_[inputs], lane, 1.0f);
        }

        auto out = ub_[frame].ReinterpretCast<Pair8Reduce::Element>();
        UbxTransport::Sync<HardEvent::MTE3_V>(7);
        Cast(out, dst.ReinterpretCast<float>(), RoundMode::CAST_RINT, hidden);
        if (relay) {
            PipeBarrier<PIPE_V>();
            PayloadProbe::Put(args_, rank_ ^ 8U, base_ + offset, ub_[frame]);
        } else {
            UbxTransport::Sync<HardEvent::V_MTE3>(7);
            DataCopy(output_[uint64_t(x.token) * rowHidden + column_], out.ReinterpretCast<uint16_t>(), ValidWidth());
        }
        x.done = true;
    }
    const __gm__ UbxDispatch::CommArgs* args_;
    Pair8Reduce::RowQueue queue_;
    LocalTensor<uint8_t> ub_;
    GlobalTensor<int32_t> plans_;
    GlobalTensor<uint16_t> output_;
    uint64_t base_;
    uint32_t rank_, column_;
};
}
