// Copyright (c) 2026, Lu Lu
// Modified by ryan_li 2026

#ifndef COMBINE_DEDUP_EP_COMBINE_MEMORY_SERVER_DEDUP_KERNEL_H
#define COMBINE_DEDUP_EP_COMBINE_MEMORY_SERVER_DEDUP_KERNEL_H

#include <kernel_operator.h>

#include <ubx/kernels/ep_memory_server_dedup_count_layout.h>
#include <ubx/kernels/comm_args.h>
#include <ubx/kernels/ep_memory_server_dedup_buffer_layout.h>
#include <ubx/kernels/ep_memory_server_dedup_combine_config.h>
#include <ubx/kernels/combine_server_dedup_partial.h>
#include <ubx/kernels/combine_stage_wire.h>
#include <ubx/kernels/combine_return_schedule.h>
#include <ubx/kernels/combine_server_dedup_source_aggregate.h>
#include <ubx/kernels/combine_server_dedup_select.h>
#include <ubx/kernels/combine_profile.h>
#include <ubx/kernels/combine_legacy_codec.h>

namespace UbxCombine {
using namespace AscendC;

// Member PUTs, DIRECT/partial returns and final per-source-token aggregation.
template <uint32_t Group, uint32_t Hidden, uint32_t UbBytes, bool WholeTable, bool RemoteFirst, bool Profile = false>
class CombineMemoryServerDedupKernel {
    static_assert(UbBytes > 0 && UbBytes <= kEpServerDedupCombineMaxUbBytes && UbBytes % 32U == 0,
                  "invalid Combine UB arena size");
    using Prof = StageProfile<Profile>;
    using RowCodec = LegacyPacked::Codec<Hidden>;
    static constexpr uint32_t kCompressedBytes = (RowCodec::wireBytes + 511U) / 512U * 512U;
    static constexpr uint32_t kRowStride = ((2U * Hidden + 479U) / 480U) * 512U;
    static_assert(RowCodec::Row::tiles == 1U && RowCodec::Row::width == Hidden,
                  "same-card codec expects one full 256-aligned tile");
    static_assert(kCompressedBytes <= kRowStride, "compressed packet exceeds source row stride");
    static constexpr uint32_t kSentinelWords =
        (kCompressedBytes / 4U - 1U) < 512U ? (kCompressedBytes / 4U - 1U) : 512U;

public:
    __aicore__ inline void Init(GM_ADDR commArgs, GM_ADDR expertOut, GM_ADDR assistInfoForCombine, GM_ADDR sendCounts,
                                GM_ADDR expertScales, GM_ADDR tokenType, GM_ADDR relayReadIndex, GM_ADDR sourceMask,
                                GM_ADDR yOut, uint32_t bs, uint32_t h, uint32_t topK,
                                uint32_t experts, uint8_t dtype, int64_t magic, bool enableDedup, uint32_t rowLimit,
                                Prof* profiler = nullptr)
    {
        prof_ = profiler;
        const uint32_t cores = GetBlockNum();
        cores_ = cores;
        recvCores_ = EpCombineRecvCoreCount(cores);
        if (recvCores_ == 0U) {
            Trap();
            return;
        }
        // Task partitions retain physical core ordering.

        core_ = CombineLogicalCore(GetBlockIdx(), cores);
        sendCores_ = cores - recvCores_;
        prof_->Set(UbxCombineProfile::role, core_ < sendCores_ ? 0U : 1U);
        args_ = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(commArgs);
        enableDedup_ = enableDedup;
        h_ = h;
        topK_ = topK;
        bs_ = bs;
        dtype_ = dtype;
        expertAddr_ = expertOut;
        tableAddr_ = assistInfoForCombine;
        relayAddr_ = relayReadIndex;
        typesAddr_ = tokenType;
        weightsAddr_ = expertScales;
        masksAddr_ = sourceMask;
        outputAddr_ = yOut;
        // Load the device-produced prefix through MTE2 rather than caching a
        // mutable GM scalar across launches.
        pipe_.InitBuffer(arena_, UbBytes);
        auto tokenCount = Allocate<int32_t>(32U);
        GlobalTensor<int32_t> prefix;
        prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sendCounts));

        DataCopyPad(tokenCount, prefix[experts - 1U], {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
        Sync<HardEvent::MTE2_S>();

        const int32_t tokens = tokenCount.GetValue(0U);
        if (tokens < 0 || uint32_t(tokens) > rowLimit) {
            Trap();  // Invalid device data must not become a truncated successful launch.
            return;
        }
        totalRows_ = uint32_t(tokens);
        // The split EP32 Group8 layout has two independent ten-core receive
        // pools.  Size the shared M4/M5 arena for the active pool instead of
        // the combined twenty-core role count, otherwise the final half would
        // request twice its reserved BS/20 metadata at runtime.
        const uint32_t layoutRecvCores = enableDedup_
                                             ? CombinePartialReceiverCount(uint32_t(args_->rankSize), Group, recvCores_)
                                             : recvCores_;
        returnCores_ = sendCores_ + layoutRecvCores;
        const auto plan = WholeTable ? FitPutRows(totalRows_, bs_, h_, topK_, layoutRecvCores, UbBytes)
                                     : PlanPutRows(totalRows_, bs_, h_, topK_, layoutRecvCores, UbBytes);
        tokens_ = plan.rows;
        lanes_ = plan.lanes;
        workspace_ = plan.receive;
        if (lanes_ == 0U || workspace_.inputLanes == 0U) {
            Trap();
            return;
        }

        blocks_ = (h_ * 2U + 479U) / 480U;
        laneBytes_ = blocks_ * 480U;
        resultStride_ = blocks_ * 512U;
        window_ = UbxDispatch::DispatchServerDedupWindowOffset(magic);
        stageBase_ = window_ + COMBINE_DEDUP_EP_SERVER_DEDUP_SHARED_DATA_OFFSET + uint64_t(bs) * topK * resultStride_;
        relayTag_ = CombineSameCardTag(uint32_t(magic));
        sameCard_ = enableDedup_ && CombineSameCardRelay(uint32_t(args_->rankSize), Group);
        relayPeerStride_ = CombineRelayPeerStride(uint32_t(args_->rankSize), Group);
        if (sameCard_) {
            relayPayloadBase_ = stageBase_ + uint64_t(args_->rankSize) * bs_ * topK_ * resultStride_;
            relayMarkerBase_ = relayPayloadBase_ + CombineSameCardPayloadBytes(bs_, topK_, resultStride_);
            relayDoneBase_ = relayMarkerBase_ + CombineSameCardMarkerBytes(bs_, topK_);
            inboundBase_ = relayDoneBase_ + CombineSameCardDoneBytes(Group, cores_);
            inboundSentinelBase_ = inboundBase_ + uint64_t(bs_) * topK_ * resultStride_;
        }
        // An exact-sized Dispatch may leave this rank with no expert storage.
        if (totalRows_ != 0U) expert_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertOut));
        table_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(assistInfoForCombine));
        types_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tokenType));
        directUpperMask_ = Allocate<uint8_t>(256U);
        returnBatch_.SetWorkspace(Allocate<uint8_t>(EpCombineRdmaBytes(h_)));
        const uint32_t rowBytes = EpCombineAlign(tokens_ == 0U ? 4U : tokens_ * 4U, 256U);
        typeUb_ = Allocate<int32_t>(rowBytes);
        indexUb_ = Allocate<int32_t>(rowBytes);
        packedUb_ = Allocate<int32_t>(rowBytes);
        const uint32_t maskBytes = EpCombineAlign((tokens_ + 7U) / 8U + 32U, 256U);
        maskUb_ = Allocate<uint8_t>(maskBytes);
        markerUb_ = maskUb_[maskBytes - 32U].ReinterpretCast<uint32_t>();
        if (sameCard_) {
            for (uint32_t i = 0U; i < 8U; ++i) markerUb_.SetValue(i, i == 0U ? relayTag_ : 0U);
            Sync<HardEvent::S_MTE3>();
        }
        tableUb_ = Allocate<int32_t>(kEpServerDedupCombineTableRows * 12U);
        payloadUb_ = Allocate<uint16_t>(lanes_ * laneBytes_);
        resultUb_ = Allocate<uint8_t>(lanes_ * resultStride_);
        prof_->Set(UbxCombineProfile::tokens, tokens_);
        prof_->Set(UbxCombineProfile::total_rows, totalRows_);
        prof_->Mark(UbxCombineProfile::init_done);
    }

    __aicore__ inline void DebugExtra(uint32_t a, uint32_t b = 0U, uint32_t c = 0U)
    {
        Sync<HardEvent::MTE3_S>();
        for (uint32_t i = 0U; i < 8U; ++i)
            markerUb_.SetValue(i, i == 0U ? a : (i == 1U ? b : (i == 2U ? c : 0U)));
        Sync<HardEvent::S_MTE3>();
        GlobalTensor<uint32_t> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(outputAddr_ + 2048U + core_ * 32U));
        DataCopy(dst, markerUb_, 8U);
        Sync<HardEvent::MTE3_S>();
        for (uint32_t i = 0U; i < 8U; ++i) markerUb_.SetValue(i, i == 0U ? relayTag_ : 0U);
        Sync<HardEvent::S_MTE3>();
    }
    __aicore__ inline void Process()
    {
        DebugState(0U, sendCores_, totalRows_, lanes_);
        const uint32_t tile = tokens_;
        // Senders push TERMINAL rows before DIRECT returns. Reducers can plan
        // and poll their own inbox while these independent writes are in flight.
        if (enableDedup_ && core_ < sendCores_) {
            prof_->Mark(UbxCombineProfile::push_begin);
            if (WholeTable || tile == totalRows_) PushMembers();
            else ForEachTile<RowPhase::Member>(tile);
            if (!debugTimeout_) DebugState(1U);
            prof_->Mark(UbxCombineProfile::push_end);
        }
        // Keep NIC staging slots live across tiles until retirement.
        returnBatch_.Init(args_, resultStride_);
        if (core_ < sendCores_) {
            prof_->Mark(UbxCombineProfile::direct_begin);
            if (sameCard_) {
                const uint32_t hostGroup = relayPeerStride_;
                const uint32_t ownHost = uint32_t(args_->rank) / hostGroup;
                const uint32_t remoteHost = ownHost ^ 1U;
                const uint32_t remoteFirst = remoteHost * hostGroup / Group;
                const uint32_t localFirst = ownHost * hostGroup / Group;
                const uint32_t relayWorkers = CombineRemoteRelayWorkers(uint32_t(args_->rankSize), Group, sendCores_);
                // Cross-host sources first: only these rows populate the paired
                // same-card gateway payload, so the relay barrier only waits for
                // them. Eight dedicated relay workers enqueue the cross-host
                // batch, while the remaining senders continue local direct work.
                if (core_ < relayWorkers)
                    for (uint32_t i = 0U; i < hostGroup / Group; ++i)
                        ForEachTileServerDirect(tile, remoteFirst + i, core_, relayWorkers);
                if (!debugTimeout_) DebugState(2U);
                MarkSendDone();
                if (!debugTimeout_) DebugState(3U);
                prof_->Mark(UbxCombineProfile::direct_end);
                RelaySameCardReturns(relayWorkers);
                if (!debugTimeout_) DebugState(4U);
                for (uint32_t i = 0U; i < hostGroup / Group; ++i)
                    ForEachTileServerDirect(tile, localFirst + i, core_, sendCores_);
                if (!debugTimeout_) DebugState(5U);
                DecodeSameCardInbound(relayWorkers);
                if (!debugTimeout_) DebugState(6U);
            } else {
                if (WholeTable || tile == totalRows_) ReturnDirectTokens();
                else ForEachTile<RowPhase::Direct>(tile);
                prof_->Mark(UbxCombineProfile::direct_end);
            }
        } else if (enableDedup_) {
            const uint32_t recvIndex = core_ - sendCores_;
            const uint32_t partialCores = CombinePartialReceiverCount(uint32_t(args_->rankSize), Group, recvCores_);
            const uint32_t finalCores = CombineFinalReceiverCount(uint32_t(args_->rankSize), Group, recvCores_);
            if (partialCores == recvCores_) {
                if (WholeTable || tile == totalRows_) ReturnPartialTokens(0U, recvIndex, recvCores_);
                else ForEachTile<RowPhase::Partial>(tile, recvIndex, recvCores_);
                if (sameCard_) {
                    MarkSendDone();
                    RelaySameCardReturns();
                }
                uint32_t retired = AggregateSourceTokens(recvIndex, recvCores_, partialTasks_);
                DrainSharedOutputs(retired);
            } else if (recvIndex < partialCores) {
                // The first half owns member reduction and subtotal return.
                // It never enters final aggregation, so the two compute phases
                // can overlap on EP32 without sharing the same scan queue.
                DebugState(10U, recvIndex, partialCores, finalCores);
                if (WholeTable || tile == totalRows_) ReturnPartialTokens(0U, recvIndex, partialCores);
                else ForEachTile<RowPhase::Partial>(tile, recvIndex, partialCores);
                if (!debugTimeout_) DebugState(11U, partialTasks_, tokens_);
                if (sameCard_) MarkSendDone();
                if (!debugTimeout_) DebugState(12U);
                DrainSharedOutputs();
                if (!debugTimeout_) DebugState(13U);
            } else {
                // The second half consumes DIRECT and subtotal rows while the
                // first half is still producing them. M4 never runs on these
                // cores, so seed their M5 output events before final aggregation.
                DebugState(20U, recvIndex, finalCores, partialTasks_);
                for (uint32_t lane = 0U; lane < workspace_.outputLanes; ++lane) (void)lane;
                uint32_t retired = AggregateSourceTokens(recvIndex - partialCores, finalCores, 0U);
                if (!debugTimeout_) DebugState(21U, retired);
                DrainSharedOutputs(retired);
                if (!debugTimeout_) DebugState(22U, retired);
            }
            prof_->Mark(UbxCombineProfile::drain_end);
        } else {
            AggregateSourceTokensM6();
            prof_->Mark(UbxCombineProfile::drain_end);
        }
        PipeBarrier<PIPE_ALL>();
        prof_->Mark(UbxCombineProfile::output_done);
        returnBatch_.Flush();
    }

private:
    enum class RowPhase { Member, Direct, Partial };

    template <RowPhase Phase>
    __aicore__ inline void ForEachTile(uint32_t tile, uint32_t participant = 0U, uint32_t participants = 0U)
    {
        for (uint32_t first = 0U; first < totalRows_;) {
            tokens_ = totalRows_ - first < tile ? totalRows_ - first : tile;
            const uint64_t row = first;
            if constexpr (Phase == RowPhase::Partial) {
                ReturnPartialTokens(first, participant, participants ? participants : recvCores_);
                if (first + tokens_ < totalRows_) DrainSharedOutputs();
            } else {
                expert_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr_) + row * h_);
                table_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tableAddr_) + row * 3U);
                types_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(typesAddr_) + row);
                if constexpr (Phase == RowPhase::Member) PushMembers();
                else ReturnDirectTokens();
            }
            first += tokens_;
        }
    }

    __aicore__ inline void AggregateSourceTokensM6()
    {
        ServerDedupSourceAggregate<Profile> aggregate;
        prof_->Mark(UbxCombineProfile::source_begin);
        // Count DMA has retired. Direct mode uses the same final-stage scratch view as
        // M5, but owns its output events because M4 did not run on this launch.
        aggregate.InitDirectShared(
            arena_.Get<uint8_t>()[workspace_.residentBytes],
            args_->peerMems[args_->rank] + window_ + COMBINE_DEDUP_EP_SERVER_DEDUP_SHARED_DATA_OFFSET, weightsAddr_,
            outputAddr_, bs_, h_, topK_, dtype_, core_ - sendCores_, recvCores_, workspace_, prof_);

        aggregate.Process();

        aggregate.DrainM6();
        prof_->Mark(UbxCombineProfile::source_end);
    }
    __aicore__ inline uint32_t AggregateSourceTokens(uint32_t participant, uint32_t participants,
                                                     uint32_t partialTasks)
    {
        ServerDedupSourceAggregate<Profile> aggregate;
        prof_->Mark(UbxCombineProfile::source_begin);
        aggregate.Init(arena_.Get<uint8_t>()[workspace_.residentBytes],
                       args_->peerMems[args_->rank] + window_ + COMBINE_DEDUP_EP_SERVER_DEDUP_SHARED_DATA_OFFSET,
                       masksAddr_, weightsAddr_, outputAddr_, bs_, h_, topK_, dtype_, participant, participants,
                       workspace_, partialTasks, enableDedup_, prof_);

        const uint32_t retired = aggregate.Process();
        if (aggregate.TimedOut()) {
            debugTimeout_ = true;
            DebugState(43U, participant, retired,
                       (aggregate.DebugProbeSum() & 0xffffU) | (aggregate.DebugExpected() << 16U));
        }
        prof_->Mark(UbxCombineProfile::source_end);
        return retired;
    }
    __aicore__ inline void DrainSharedOutputs(uint32_t retiredOutputs = 0U)
    {
        // DEBUG: skip event waits so instrumented kernel always returns.
        (void)retiredOutputs;
    }
    template <class T>
    __aicore__ inline LocalTensor<T> Allocate(uint32_t bytes)
    {
        auto result = arena_.Get<uint8_t>()[usedBytes_].template ReinterpretCast<T>();
        usedBytes_ += bytes;
        return result;
    }
    template <HardEvent E>
    __aicore__ inline void Sync()
    {
        const TEventID id = pipe_.FetchEventID(E);
        SetFlag<E>(id);
        WaitFlag<E>(id);
    }
    __aicore__ inline void DebugState(uint32_t state, uint32_t a = 0U, uint32_t b = 0U, uint32_t c = 0U)
    {
        Sync<HardEvent::MTE3_S>();
        for (uint32_t i = 0U; i < 8U; ++i) markerUb_.SetValue(i, i == 0U ? state : (i == 1U ? a : (i == 2U ? b : (i == 3U ? c : 0U))));
        Sync<HardEvent::S_MTE3>();
        GlobalTensor<uint32_t> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(outputAddr_ + core_ * 32U));
        DataCopy(dst, markerUb_, 8U);
        Sync<HardEvent::MTE3_S>();
        for (uint32_t i = 0U; i < 8U; ++i) markerUb_.SetValue(i, i == 0U ? relayTag_ : 0U);
        Sync<HardEvent::S_MTE3>();
    }
    __aicore__ inline void SelectRows(int32_t type)
    {
        selected_ = 0U;
        if (tokens_ != 0U) {
            DataCopyPad(typeUb_, types_, {1U, tokens_ * 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
            Sync<HardEvent::MTE2_V>();

            Compares(maskUb_, typeUb_, type, CMPMODE::EQ, EpCombineAlign(tokens_, 64U));
            CreateVecIndex(indexUb_, int32_t(0), tokens_);
            PipeBarrier<PIPE_V>();
            GatherMask(packedUb_, indexUb_, maskUb_.ReinterpretCast<uint32_t>(), true, tokens_, {1U, 1U, 0U, 0U},
                       selected_);
            Sync<HardEvent::V_S>();
        }
    }
    __aicore__ inline void PushMembers()
    {
        SelectRows(int32_t(deep_ep::EpServerDedupTokenType::Terminal));
        const auto owned = EpCombineSenderRows(uint32_t(selected_), core_, sendCores_);
        uint64_t mask[2] = {0xffU, 0U};
        for (uint32_t lane = 0; lane < lanes_; ++lane)
            Duplicate<float>(resultUb_[lane * resultStride_].ReinterpretCast<float>()[120U],
                             1.0f, mask, uint8_t(blocks_), 1U, 16U);
        Sync<HardEvent::V_MTE2>();
        Sync<HardEvent::V_MTE3>();
        for (uint32_t lane = 0; lane < lanes_; ++lane) SetFlag<HardEvent::MTE3_MTE2>(lane);
        uint32_t cacheBegin = 0U, cacheEnd = 0U;
        for (uint32_t task = 0; task < owned.count; ++task) {
            const uint32_t row = uint32_t(packedUb_.GetValue(owned.start + task));
            CacheTableRows(row, owned.start, task, owned.count, cacheBegin, cacheEnd);
            const uint32_t index = (row - cacheBegin) * 3U;
            const uint32_t owner = uint32_t(tableUb_.GetValue(index + 1U));
            const uint32_t slot = uint32_t(tableUb_.GetValue(index + 2U));
            if (owner >= uint32_t(args_->rankSize) || owner / Group != uint32_t(args_->rank) / Group ||
                slot >= uint64_t(args_->rankSize) * bs_ * topK_ || slot % topK_ == 0U ||
                !UbxTransport::SameHost(args_, owner) || !args_->peerMems[owner]) {
                Trap();
                return;
            }
            const uint64_t offset = stageBase_ + uint64_t(slot) * resultStride_;
            UbxTransport::Check(args_, owner, offset, resultStride_);
            const uint32_t lane = task % lanes_;
            WaitFlag<HardEvent::MTE3_MTE2>(lane);
            auto packet = resultUb_[lane * resultStride_];
            LoadDirectWire(packet.ReinterpretCast<uint16_t>(), expert_[uint64_t(row) * h_], h_ * 2U);
            prof_->First(UbxCombineProfile::expert_first_read);
            prof_->Last(UbxCombineProfile::expert_last_read);
            prof_->Add(UbxCombineProfile::expert_read_bytes, h_ * 2U);
            UbxTransport::Sync<HardEvent::MTE2_MTE3>(lane);
            DataCopy(UbxTransport::Tensor(args_->peerMems[owner] + offset, true), packet, resultStride_);
            prof_->Add(UbxCombineProfile::local_mte_bytes, resultStride_);
            prof_->Add(UbxCombineProfile::same_host_peer_mte_bytes, resultStride_);
            prof_->Add(UbxCombineProfile::members_pushed);
            SetFlag<HardEvent::MTE3_MTE2>(lane);
        }
        for (uint32_t lane = 0; lane < lanes_; ++lane) WaitFlag<HardEvent::MTE3_MTE2>(lane);
    }
    __aicore__ inline void CacheTableRows(uint32_t row, uint32_t start, uint32_t task, uint32_t count,
                                          uint32_t& cacheBegin, uint32_t& cacheEnd)
    {
        if (row >= cacheEnd) {
            cacheBegin = row;
            cacheEnd = row + 1U;
            for (uint32_t next = task + 1U; next < count; ++next) {
                const uint32_t nextRow = uint32_t(packedUb_.GetValue(start + next));
                if (nextRow - cacheBegin >= kEpServerDedupCombineTableRows) break;
                cacheEnd = nextRow + 1U;
            }
            // The old metadata has no users after its scalar offset is read.
            // Payload DMA owns separate lanes, so changing this cache needs
            // no payload drain and preserves the lane sequence across batches.
            DataCopyPad(tableUb_, table_[uint64_t(cacheBegin) * 3U], {1U, (cacheEnd - cacheBegin) * 12U, 0U, 0U, 0U},
                        {false, 0U, 0U, 0});
            Sync<HardEvent::MTE2_S>();
        }
    }
    // The small-table read is issued after type DMA completes, then overlaps
    // the type filter and row-index Vector work. M3 only read this table cache;
    // preserve its original Vector->MTE2 ownership fence before overwriting it.
    __aicore__ inline bool PreloadDirectRoutes()
    {
        if (tokens_ > kEpServerDedupCombineTableRows) return false;

        Sync<HardEvent::V_MTE2>();
        DataCopyPad(tableUb_, table_, {1U, tokens_ * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});

        return true;
    }
    __aicore__ inline void WaitDirectRoutePreload()
    {
        Sync<HardEvent::MTE2_V>();
    }
    __aicore__ inline void PrepareDirectRows()
    {
        selected_ = 0U;
        directRoutesCached_ = false;
        if (tokens_ == 0U) return;
        bool preloaded = false;
        if (enableDedup_) {
            DataCopyPad(typeUb_, types_, {1U, tokens_ * 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
            Sync<HardEvent::MTE2_V>();

            preloaded = PreloadDirectRoutes();

            Compares(maskUb_, typeUb_, int32_t(deep_ep::EpServerDedupTokenType::Direct), CMPMODE::EQ, EpCombineAlign(tokens_, 64U));
            CreateVecIndex(indexUb_, int32_t(0), tokens_);
            PipeBarrier<PIPE_V>();
            GatherMask(packedUb_, indexUb_, maskUb_.ReinterpretCast<uint32_t>(), true, tokens_, {1U, 1U, 0U, 0U},
                       selected_);
            Sync<HardEvent::V_S>();

        } else {
            preloaded = PreloadDirectRoutes();
            // Every row is a direct row without the dedup token type table.
            CreateVecIndex(packedUb_, int32_t(0), tokens_);
            selected_ = tokens_;
            Sync<HardEvent::V_S>();
        }

        if (selected_ == 0U) {
            // An eager read must retire even on a type2/type3-only rank.
            if (preloaded) WaitDirectRoutePreload();
            return;
        }
        if (preloaded) {
            // packedUb_ already contains the selected original rows. Gather
            // their ranks directly instead of gathering the whole table and
            // compacting the rank array a second time. No payload lane aliases.
            Muls(indexUb_, packedUb_, int32_t(12), uint32_t(selected_));
            PipeBarrier<PIPE_V>();
            WaitDirectRoutePreload();

            Gather(typeUb_, tableUb_, indexUb_.ReinterpretCast<uint32_t>(), 0U, uint32_t(selected_));

            Sync<HardEvent::V_S>();
        } else {
            const uint32_t chunk = tokens_ < kEpServerDedupCombineTableRows ? tokens_ : kEpServerDedupCombineTableRows;
            CreateVecIndex(typeUb_, int32_t(0), chunk);
            PipeBarrier<PIPE_V>();
            Muls(typeUb_, typeUb_, int32_t(12), chunk);  // Table2 byte offsets
            for (uint32_t begin = 0U; begin < tokens_; begin += chunk) {
                const uint32_t span = tokens_ - begin < chunk ? tokens_ - begin : chunk;

                Sync<HardEvent::V_MTE2>();  // table cache is no longer a Gather source
                DataCopyPad(tableUb_, table_[uint64_t(begin) * 3U], {1U, span * 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
                Sync<HardEvent::MTE2_V>();

                Gather(indexUb_[begin], tableUb_, typeUb_.ReinterpretCast<uint32_t>(), 0U, span);
            }

            PipeBarrier<PIPE_V>();
            // Keep two persistent compact arrays: ranks in typeUb_, original rows
            // in packedUb_. indexUb_ becomes the per-server compact output list.
            if (enableDedup_) {
                GatherMask(typeUb_, indexUb_, maskUb_.ReinterpretCast<uint32_t>(), true, tokens_, {1U, 1U, 0U, 0U},
                           selected_);
            } else {
                Muls(typeUb_, indexUb_, int32_t(1), tokens_);
            }
            Sync<HardEvent::V_S>();
        }
        // Preserve the single-tile route table by placing its comparison mask in separate UB.
        directRoutesCached_ = tokens_ <= kEpServerDedupCombineTableRows;
        auto upper = tableUb_.ReinterpretCast<uint8_t>();
        if (directRoutesCached_) upper = directUpperMask_;
        ServerDedupRankMask(maskUb_, upper, typeUb_, 0, int32_t(args_->rankSize), uint32_t(selected_));
        uint64_t valid = 0U;
        GatherMask(indexUb_, packedUb_, maskUb_.ReinterpretCast<uint32_t>(), true, uint32_t(selected_),
                   {1U, 1U, 0U, 0U}, valid);
        Sync<HardEvent::V_S>();
        if (valid != selected_) Trap();
    }
    __aicore__ inline uint32_t SelectDirectServer(uint32_t server)
    {
        auto upper = tableUb_.ReinterpretCast<uint8_t>();
        if (directRoutesCached_) upper = directUpperMask_;
        ServerDedupRankMask(maskUb_, upper, typeUb_, int32_t(server * Group), int32_t((server + 1U) * Group),
                            uint32_t(selected_));
        uint64_t count = 0U;
        GatherMask(indexUb_, packedUb_, maskUb_.ReinterpretCast<uint32_t>(), true, uint32_t(selected_),
                   {1U, 1U, 0U, 0U}, count);
        Sync<HardEvent::V_S>();
        return uint32_t(count);
    }
    __aicore__ inline void SeedDirectLanes(uint32_t activeLanes)
    {
        uint64_t flagMask[2] = {0xffU, 0U};
        for (uint32_t lane = 0; lane < activeLanes; ++lane) {
            // The entire 32B Flag is initialized once and is not touched by Copy.
            Duplicate<float>(resultUb_[lane * resultStride_].ReinterpretCast<float>()[120U], 1.0f, flagMask,
                             uint8_t(blocks_), 1U, 16U);
            SetFlag<HardEvent::V_MTE2>(lane);
            SetFlag<HardEvent::MTE3_V>(lane);
        }
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void DrainDirectLanes(uint32_t activeLanes)
    {
        // Final retirement includes unused seeded lanes, never a per-token drain.
        for (uint32_t lane = 0; lane < activeLanes; ++lane) {
            WaitFlag<HardEvent::V_MTE2>(lane);
            WaitFlag<HardEvent::MTE3_V>(lane);
        }
    }
    __aicore__ inline void ReturnDirectServerRows(uint32_t server, uint32_t worker, uint32_t workers, uint32_t& owner,
                                                  uint32_t& sendSequence, uint32_t activeLanes)
    {
        const uint32_t count = SelectDirectServer(server);
        const uint32_t first = ServerDedupFirstOwned(worker, owner, workers);
        owner = (owner + count) % workers;
        for (uint32_t task = first; task < count; task += workers) {
            const uint32_t row = uint32_t(indexUb_.GetValue(task));
            // Reuse a complete resident snapshot when available; otherwise
            // reload only owned rows. Persistent rank/row lists stay intact.
            auto route = tableUb_;
            if (directRoutesCached_) {
                route = tableUb_[row * 3U];

            } else {
                DataCopyPad(tableUb_, table_[uint64_t(row) * 3U], {1U, 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
                Sync<HardEvent::MTE2_S>();
            }
            const uint32_t source = uint32_t(route.GetValue(0U));
            const uint32_t token = uint32_t(route.GetValue(1U));
            const uint32_t topk = uint32_t(route.GetValue(2U));
            if (token >= bs_ || topk >= topK_) { Trap(); return; }
            const uint32_t lane = sendSequence++ % activeLanes;

            // Input lifetime ends after Vector has consumed its last block.

            WaitFlag<HardEvent::V_MTE2>(lane);

            auto input = payloadUb_[lane * laneBytes_ / 2U];
            DataCopyPad(input, expert_[uint64_t(row) * h_], {1U, h_ * 2U, 0U, 0U, 0U},
                        {false, 0U, 0U, uint16_t(0)});
            prof_->First(UbxCombineProfile::expert_first_read);
            prof_->Last(UbxCombineProfile::expert_last_read);
            prof_->Add(UbxCombineProfile::expert_read_bytes, h_ * 2U);
            SetFlag<HardEvent::MTE2_V>(lane);

            WaitFlag<HardEvent::MTE2_V>(lane);

            // Output lifetime ends only after the previous send has read it.

            WaitFlag<HardEvent::MTE3_V>(lane);

            auto output = resultUb_[lane * resultStride_];
            auto dstWords = output.ReinterpretCast<int32_t>();
            auto srcWords = input.ReinterpretCast<int32_t>();
            // Same nonquantized vector packing as Dispatch, without its tail.
            // Input UB covers blocks_*480B even though GM reads exactly 2H.
            Copy(dstWords, srcWords, uint64_t(64U), uint8_t(blocks_), {1U, 1U, 16U, 15U});
            Copy(dstWords[64U], srcWords[64U], uint64_t(56U), uint8_t(blocks_), {1U, 1U, 16U, 15U});
            SetFlag<HardEvent::V_MTE2>(lane);
            SetFlag<HardEvent::V_MTE3>(lane);
            WaitFlag<HardEvent::V_MTE3>(lane);

            const uint64_t offset = window_ + COMBINE_DEDUP_EP_SERVER_DEDUP_SHARED_DATA_OFFSET +
                                    (uint64_t(token) * topK_ + topk) * resultStride_;

            const bool remote = UbxTransport::RemoteWrite(args_, source);
            if (sameCard_ && remote) {
                const uint32_t pair = source ^ relayPeerStride_;
                const uint32_t slot = token * topK_ + topk;
                SendReturnPacket(returnBatch_, args_, pair, relayPayloadBase_ + uint64_t(slot) * resultStride_,
                                 output, resultStride_);
                WriteRelayMarker(pair, slot);
                prof_->Add(UbxCombineProfile::local_mte_bytes, resultStride_);
                prof_->Add(UbxCombineProfile::same_host_peer_mte_bytes, resultStride_);
            } else {
                SendReturnPacket(returnBatch_, args_, source, offset, output, resultStride_);
                if (remote) {
                    prof_->Add(UbxCombineProfile::cross_host_rdma_bytes, resultStride_);
                    prof_->Add(UbxCombineProfile::rdma_packets);
                } else {
                    prof_->Add(UbxCombineProfile::local_mte_bytes, resultStride_);
                    if (UbxTransport::SameHost(args_, source))
                        prof_->Add(UbxCombineProfile::same_host_peer_mte_bytes, resultStride_);
                }
            }
            prof_->Add(UbxCombineProfile::direct_rows_sent);

            SetFlag<HardEvent::MTE3_V>(lane);
        }
    }
    __aicore__ inline void ReturnDirectTokens()
    {
        const uint32_t directCores = sendCores_;
        PrepareDirectRows();

        if (selected_ == 0U) return;

        const uint32_t servers = uint32_t(args_->rankSize) / Group;
        const uint32_t ownServer = uint32_t(args_->rank) / Group;
        uint32_t owner = 0U, sendSequence = 0U;
        const uint32_t activeLanes = lanes_;

        SeedDirectLanes(activeLanes);
        for (uint32_t visit = 0U; visit < servers; ++visit) {
            const uint32_t server =
                CombineDirectServerForCore<Group, RemoteFirst>(servers, ownServer, visit, core_, directCores);
            // The next server scan can overlap pending output DMA.
            ReturnDirectServerRows(server, core_, directCores, owner, sendSequence, activeLanes);
        }
        DrainDirectLanes(activeLanes);
    }
    __aicore__ inline void ReturnDirectTokensServer(uint32_t server, uint32_t worker, uint32_t workers)
    {
        PrepareDirectRows();
        if (selected_ == 0U) return;
        uint32_t owner = 0U, sendSequence = 0U;
        const uint32_t activeLanes = lanes_;
        SeedDirectLanes(activeLanes);
        ReturnDirectServerRows(server, worker, workers, owner, sendSequence, activeLanes);
        DrainDirectLanes(activeLanes);
    }
    __aicore__ inline void ForEachTileServerDirect(uint32_t tile, uint32_t server, uint32_t worker,
                                                   uint32_t workers)
    {
        for (uint32_t first = 0U; first < totalRows_;) {
            tokens_ = totalRows_ - first < tile ? totalRows_ - first : tile;
            const uint64_t row = first;
            expert_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expertAddr_) + row * h_);
            table_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tableAddr_) + row * 3U);
            types_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(typesAddr_) + row);
            ReturnDirectTokensServer(server, worker, workers);
            first += tokens_;
        }
    }
    __aicore__ inline void WriteRelayMarker(uint32_t pair, uint32_t slot)
    {
        GlobalTensor<uint32_t> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args_->peerMems[pair] + relayMarkerBase_ +
                                                              uint64_t(slot) * CombineSameCardSlotBytes()));
        DataCopy(dst, markerUb_, CombineSameCardSlotBytes() / 4U);
    }
    __aicore__ inline void MarkSendDone()
    {
        Sync<HardEvent::MTE3_S>();
        // Partial aggregation aliases this UB slot through its float scratch,
        // so refresh the marker words before publishing completion tags.
        for (uint32_t i = 0U; i < 8U; ++i) markerUb_.SetValue(i, i == 0U ? relayTag_ : 0U);
        Sync<HardEvent::S_MTE3>();
        const uint32_t hostGroup = relayPeerStride_;
        const uint32_t hostFirst = (uint32_t(args_->rank) / hostGroup) * hostGroup;
        const uint32_t localRank = uint32_t(args_->rank) - hostFirst;
        for (uint32_t pr = 0U; pr < hostGroup; ++pr) {
            const uint32_t peer = hostFirst + pr;
            GlobalTensor<uint32_t> dst;
            dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args_->peerMems[peer] + relayDoneBase_ +
                                                                  (uint64_t(localRank) * returnCores_ + core_) *
                                                                      CombineSameCardSlotBytes()));
            DataCopy(dst, markerUb_, CombineSameCardSlotBytes() / 4U);
        }
        Sync<HardEvent::MTE3_S>();
    }
    __aicore__ inline void RelaySameCardReturns(uint32_t relayWorkers = 0U)
    {
        if (!sameCard_) return;
        // Receivers go straight to source aggregation so M5 can poll while
        // sender cores drain the relay queue.
        if (core_ >= sendCores_) return;
        const uint32_t workers = relayWorkers != 0U ? relayWorkers : sendCores_;
        if (core_ >= workers) return;
        const uint32_t doneCount = relayPeerStride_ * returnCores_;
        constexpr uint32_t kSlotWords = CombineSameCardSlotBytes() / 4U;
        auto scanUb = payloadUb_.ReinterpretCast<uint32_t>();
        GlobalTensor<uint32_t> doneGm;
        doneGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args_->peerMems[args_->rank] + relayDoneBase_));
        doneGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        uint32_t chunkSlots = uint32_t(lanes_ * laneBytes_ / CombineSameCardSlotBytes());
        if (chunkSlots == 0U) chunkSlots = 1U;
        if (chunkSlots > 64U) chunkSlots = 64U;
        uint32_t spins = 0U;
        uint32_t missingSlot = 0U, missingVal = 0U;
        while (true) {
            bool allDone = true;
            for (uint32_t doneChunk = 0U; doneChunk < doneCount && allDone; doneChunk += chunkSlots) {
                const uint32_t count = doneCount - doneChunk < chunkSlots ? doneCount - doneChunk : chunkSlots;
                DataCopy(scanUb, doneGm[doneChunk * kSlotWords], count * kSlotWords);
                Sync<HardEvent::MTE2_S>();
                for (uint32_t i = 0U; i < count; ++i)
                    if (scanUb.GetValue(i * kSlotWords) != relayTag_) {
                        allDone = false;
                        missingSlot = doneChunk + i;
                        missingVal = scanUb.GetValue(i * kSlotWords);
                        break;
                    }
            }
            if (allDone) break;
            if (++spins > 50000U) {
                debugTimeout_ = true;
                DebugState(40U, missingSlot, missingVal, spins);
                return;
            }
        }

        const uint32_t slots = bs_ * topK_;
        const uint32_t slotBegin = uint32_t(uint64_t(slots) * core_ / workers);
        const uint32_t slotEnd = uint32_t(uint64_t(slots) * (core_ + 1U) / workers);
        const uint32_t source = uint32_t(args_->rank) ^ relayPeerStride_;
        uint32_t present[512] = {};
        returnBatch_.EnablePrepare();
        for (uint32_t chunk = slotBegin; chunk < slotEnd; chunk += chunkSlots) {
            const uint32_t count = slotEnd - chunk < chunkSlots ? slotEnd - chunk : chunkSlots;
            GlobalTensor<uint32_t> markerGm;
            markerGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(
                args_->peerMems[args_->rank] + relayMarkerBase_ + uint64_t(chunk) * CombineSameCardSlotBytes()));
            markerGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            DataCopy(scanUb, markerGm, count * kSlotWords);
            Sync<HardEvent::MTE2_S>();
            uint32_t matched[64];
            uint32_t matchedCount = 0U;
            for (uint32_t i = 0U; i < count; ++i) {
                if (scanUb.GetValue(i * kSlotWords) != relayTag_) continue;
                const uint32_t slot = chunk + i;
                matched[matchedCount++] = slot;
                const uint32_t word = slot >> 5U;
                if (word < 512U && word < kSentinelWords) present[word] |= 1U << (slot & 31U);
            }
            for (uint32_t m = 0U; m < matchedCount; ++m) {
                const uint32_t slot = matched[m];
                const uint64_t relayOffset = relayPayloadBase_ + uint64_t(slot) * resultStride_;
                UbxTransport::Check(args_, args_->rank, relayOffset, resultStride_);
                LoadStageWire(reinterpret_cast<GM_ADDR>(args_->peerMems[args_->rank] + relayOffset),
                              payloadUb_.ReinterpretCast<uint16_t>(), h_ * 2U);
                Sync<HardEvent::MTE2_V>();
                RowCodec::EncodeRowRaw(reinterpret_cast<__ubuf__ uint8_t*>(payloadUb_.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ uint8_t*>(resultUb_.GetPhyAddr()));
                Sync<HardEvent::V_MTE3>();
                returnBatch_.EnqueueBytes(source, inboundBase_ + uint64_t(slot) * resultStride_, resultUb_,
                                          kCompressedBytes);
                prof_->Add(UbxCombineProfile::cross_host_rdma_bytes, kCompressedBytes);
                prof_->Add(UbxCombineProfile::rdma_packets);
            }
        }
        DebugExtra(0x1000U | core_, present[0], present[1]);
        Sync<HardEvent::V_S>();
        auto words = resultUb_.ReinterpretCast<uint32_t>();
        words.SetValue(0U, relayTag_);
        for (uint32_t w = 0U; w < kSentinelWords; ++w) words.SetValue(1U + w, present[w]);
        DebugExtra(0x5000U | core_, present[0], words.GetValue(1U));
        Sync<HardEvent::S_MTE3>();
        returnBatch_.Flush();
        returnBatch_.EnqueueBytes(source, inboundSentinelBase_ + uint64_t(core_) * resultStride_, resultUb_,
                                  kCompressedBytes);
        returnBatch_.Flush();
    }
    __aicore__ inline void DecodeInboundSlot(uint32_t slot)
    {
        const uint64_t compOffset = inboundBase_ + uint64_t(slot) * resultStride_;
        const uint64_t rawOffset =
            window_ + COMBINE_DEDUP_EP_SERVER_DEDUP_SHARED_DATA_OFFSET + uint64_t(slot) * resultStride_;
        UbxTransport::Check(args_, args_->rank, compOffset, kCompressedBytes);
        UbxTransport::Check(args_, args_->rank, rawOffset, resultStride_);
        Sync<HardEvent::MTE3_MTE2>();
        auto compressed = UbxTransport::Tensor(
            reinterpret_cast<GM_ADDR>(args_->peerMems[args_->rank] + compOffset), true);
        DataCopy(resultUb_, compressed, kCompressedBytes);
        Sync<HardEvent::MTE2_V>();
        RowCodec::DecodeRowRaw(reinterpret_cast<__ubuf__ uint8_t*>(resultUb_.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ uint8_t*>(payloadUb_.GetPhyAddr()));
        PipeBarrier<PIPE_V>();
        auto dstWords = resultUb_.ReinterpretCast<int32_t>();
        auto srcWords = payloadUb_.ReinterpretCast<int32_t>();
        Copy(dstWords, srcWords, uint64_t(64U), uint8_t(blocks_), {1U, 1U, 16U, 15U});
        Copy(dstWords[64U], srcWords[64U], uint64_t(56U), uint8_t(blocks_), {1U, 1U, 16U, 15U});
        uint64_t flagMask[2] = {0xffU, 0U};
        Duplicate<float>(resultUb_.ReinterpretCast<float>()[120U], 1.0f, flagMask, uint8_t(blocks_), 1U, 16U);
        Sync<HardEvent::V_MTE3>();
        DataCopy(UbxTransport::Tensor(reinterpret_cast<GM_ADDR>(args_->peerMems[args_->rank] + rawOffset), false),
                 resultUb_, resultStride_);
        Sync<HardEvent::MTE3_MTE2>();
    }
    __aicore__ inline void DecodeSameCardInbound(uint32_t relayWorkers)
    {
        if (!sameCard_ || core_ >= sendCores_) return;
        const uint32_t workers = relayWorkers != 0U ? relayWorkers : 8U;
        const uint32_t slots = bs_ * topK_;
        const uint32_t slotBegin = uint32_t(uint64_t(slots) * core_ / sendCores_);
        const uint32_t slotEnd = uint32_t(uint64_t(slots) * (core_ + 1U) / sendCores_);
        if (slotBegin == slotEnd) return;
        const uint32_t wordBegin = slotBegin >> 5U;
        const uint32_t wordEnd = (slotEnd - 1U) >> 5U;
        const uint32_t wordCount = wordEnd - wordBegin + 1U;
        if (wordCount > 64U || wordEnd >= kSentinelWords) {
            Trap();
            return;
        }
        uint32_t localBits[64];
        for (uint32_t w = 0U; w < workers; ++w) {
            GlobalTensor<uint32_t> sentGm;
            sentGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(
                args_->peerMems[args_->rank] + inboundSentinelBase_ + uint64_t(w) * resultStride_));
            sentGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            uint32_t spins = 0U;
            while (true) {
                DataCopy(markerUb_, sentGm, 8U);
                Sync<HardEvent::MTE2_S>();
                if (markerUb_.GetValue(0U) == relayTag_) break;
                if (++spins > 50000U) {
                    debugTimeout_ = true;
                    DebugState(41U, w, markerUb_.GetValue(0U), spins);
                    return;
                }
            }
            if (1U + wordBegin + wordCount <= 8U) {
                for (uint32_t q = 0U; q < wordCount; ++q) localBits[q] = markerUb_.GetValue(1U + wordBegin + q);
            } else {
                GlobalTensor<uint32_t> sentBitsGm;
                sentBitsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(
                    args_->peerMems[args_->rank] + inboundSentinelBase_ + uint64_t(w) * resultStride_) +
                                              1U + wordBegin);
                sentBitsGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                Sync<HardEvent::V_MTE2>();
                DataCopy(payloadUb_.ReinterpretCast<uint32_t>(), sentBitsGm, wordCount);
                Sync<HardEvent::MTE2_S>();
                auto bitmap = payloadUb_.ReinterpretCast<uint32_t>();
                for (uint32_t q = 0U; q < wordCount; ++q) localBits[q] = bitmap.GetValue(q);
                Sync<HardEvent::S_V>();
            }
            for (uint32_t q = 0U; q < wordCount; ++q) {
                const uint32_t bits = localBits[q];
                for (uint32_t b = 0U; b < 32U; ++b) {
                    if ((bits & (1U << b)) == 0U) continue;
                    const uint32_t slot = ((wordBegin + q) << 5U) + b;
                    if (slot < slotBegin || slot >= slotEnd) continue;
                    DecodeInboundSlot(slot);
                }
            }
        }
        if (wordBegin < 2U) DebugExtra(0x2000U | core_, localBits[wordBegin], (wordBegin + 1U < wordCount) ? localBits[wordBegin + 1U] : 0U);
        for (uint32_t i = 0U; i < 8U; ++i) markerUb_.SetValue(i, i == 0U ? relayTag_ : 0U);
        Sync<HardEvent::S_MTE3>();
    }
    // M4→M5交接需保留尚未完成的MTE3输出槽；只等待当前要复用的输入/向量资源。
    // 修改此处同步必须联查Partial与SourceAggregate的槽位生命周期，避免提前覆盖发送数据。
    __aicore__ inline void ReturnPartialTokens(uint32_t first, uint32_t localCore, uint32_t activeRecvCores)
    {
        prof_->Mark(UbxCombineProfile::partial_begin);
        // Retire local pipeline work before reusing the reduction scratch for this tile.
        PipeBarrier<PIPE_ALL>();
        // DEBUG: skip output event seeding in diagnostic build.
        for (uint32_t lane = 0; lane < workspace_.outputLanes; ++lane) (void)lane;
        // An empty expert rank still consumes returns for its source tokens.
        // Leave the events for final aggregation without forming an expert address.
        if (tokens_ == 0U) return;
        ServerDedupPartial<Group, Profile> partial;
        partial.Init(args_, &pipe_, arena_.Get<uint8_t>()[workspace_.residentBytes],
                     expertAddr_ + uint64_t(first) * h_ * 2U,
                     tableAddr_ + uint64_t(first) * 12U, relayAddr_ + uint64_t(first) * topK_ * 8U,
                     typesAddr_ + uint64_t(first) * 4U, tokens_, bs_, h_, topK_, dtype_, window_, workspace_,
                     &returnBatch_, prof_, sameCard_, relayPayloadBase_, relayMarkerBase_, relayTag_, localCore,
                     activeRecvCores);

        partialTasks_ = partial.Process();
        DebugExtra(0x3000U | localCore, partialTasks_, tokens_);
        if (partial.TimedOut()) {
            debugTimeout_ = true;
            DebugState(42U, partialTasks_, tokens_, localCore);
        }
        prof_->Mark(UbxCombineProfile::partial_end);

        // Retire only input and Vector users before scalar metadata reuse.
        // M4 output slots and MTE3_V events stay live for M5's per-slot waits.
        Sync<HardEvent::MTE2_S>();
        Sync<HardEvent::V_S>();
    }
    Prof* prof_ = nullptr;
    bool debugTimeout_ = false;
    EpCombineM45WorkspaceLayout workspace_{};
    ReturnBatch returnBatch_;
    uint32_t partialTasks_ = 0U;
    uint32_t sendCores_ = 0, recvCores_ = 0, returnCores_ = 0;
    TPipe pipe_;
    TBuf<> arena_;
    const __gm__ UbxDispatch::CommArgs* args_ = nullptr;
    GM_ADDR expertAddr_ = nullptr;
    GM_ADDR typesAddr_ = nullptr;
    GM_ADDR tableAddr_ = nullptr;
    GM_ADDR relayAddr_ = nullptr;
    GM_ADDR weightsAddr_ = nullptr;
    GM_ADDR masksAddr_ = nullptr;
    GM_ADDR outputAddr_ = nullptr;
    bool enableDedup_ = false;
    bool sameCard_ = false;
    uint32_t bs_ = 0, totalRows_ = 0;
    uint8_t dtype_ = 0;
    bool directRoutesCached_ = false;
    uint32_t core_ = 0, h_ = 0, topK_ = 0, blocks_ = 0, resultStride_ = 0, tokens_ = 0, lanes_ = 0, laneBytes_ = 0,
             usedBytes_ = 0;
    uint64_t selected_ = 0, window_ = 0, stageBase_ = 0;
    uint64_t relayPayloadBase_ = 0, relayMarkerBase_ = 0, relayDoneBase_ = 0;
    uint64_t inboundBase_ = 0, inboundSentinelBase_ = 0;
    uint32_t relayTag_ = 0, cores_ = 0;
    uint32_t relayPeerStride_ = Group;
    GlobalTensor<uint16_t> expert_;
    GlobalTensor<int32_t> table_, types_;
    LocalTensor<int32_t> typeUb_, indexUb_, packedUb_, tableUb_;
    LocalTensor<uint8_t> maskUb_, resultUb_;
    LocalTensor<uint16_t> payloadUb_;
    LocalTensor<uint32_t> markerUb_;
    LocalTensor<uint8_t> directUpperMask_;
};
}  // namespace UbxCombine
#endif
