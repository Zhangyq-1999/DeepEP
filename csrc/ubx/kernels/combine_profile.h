// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include <shmem.h>
#include <ubx/kernels/combine_profile_layout.h>

namespace UbxCombine {
namespace prof = UbxCombineProfile;

// Observational profiling: no new pipeline fences, events, or UB reservations.
// Durations around asynchronous instructions measure scalar issue/backpressure,
// not exclusive Vector/MTE execution. Nested counters must not be added together.
template <bool Enabled> class StageProfile;
template <> class StageProfile<false> {
public:
    __aicore__ inline void Init(GM_ADDR, uint32_t, uint32_t, uint32_t) {}
    __aicore__ inline bool Enabled() const { return false; }
    __aicore__ inline uint64_t Clock() const { return 0U; }
    __aicore__ inline void Set(prof::Field, uint64_t) {}
    __aicore__ inline void Add(prof::Field, uint64_t = 1U) {}
    __aicore__ inline void Mark(prof::Field) {}
    __aicore__ inline void First(prof::Field) {}
    __aicore__ inline void Last(prof::Field) {}
    __aicore__ inline void Elapsed(prof::Field, uint64_t) {}
    __aicore__ inline void Save() {}
};
template <> class StageProfile<true> {
    __gm__ uint64_t* record_ = nullptr;
    uint64_t values_[prof::kWords]{};
public:
    __aicore__ inline void Init(GM_ADDR address, uint32_t rank, uint32_t world, uint32_t bs) {
        if (address == nullptr) return;
        record_ = reinterpret_cast<__gm__ uint64_t*>(address) + AscendC::GetBlockIdx() * prof::kWords;
        Mark(prof::entry);
        Set(prof::schema, prof::kSchema);
        Set(prof::rank, rank);
        Set(prof::core, AscendC::GetBlockIdx());
        Set(prof::cores, AscendC::GetBlockNum());
        Set(prof::world, world);
        Set(prof::bs, bs);
        Set(prof::clock_hz, prof::kClockHz);
    }
    __aicore__ inline bool Enabled() const { return record_ != nullptr; }
    __aicore__ inline uint64_t Clock() const { return AscendC::GetSystemCycle(); }
    __aicore__ inline void Set(prof::Field field, uint64_t value) { if (record_ != nullptr) values_[field] = value; }
    __aicore__ inline void Add(prof::Field field, uint64_t value = 1U) { if (record_ != nullptr) values_[field] += value; }
    __aicore__ inline void Mark(prof::Field field) { Set(field, Clock()); }
    __aicore__ inline void First(prof::Field field) {
        if (record_ != nullptr && !values_[field]) Mark(field);
    }
    __aicore__ inline void Last(prof::Field field) { if (record_ != nullptr) Mark(field); }
    __aicore__ inline void Elapsed(prof::Field field, uint64_t begin) { Add(field, Clock() - begin); }
    __aicore__ inline void Save() {
        if (record_ == nullptr) return;
        // Export only after business DMA/Quiet retirement. Kernel completion,
        // followed by host stream synchronization, is the publication boundary.
        for (uint32_t i = 1U; i < prof::kWords; ++i) record_[i] = values_[i];
        record_[prof::magic] = prof::kMagic;
        dcci_cachelines(reinterpret_cast<__gm__ uint8_t*>(record_), prof::kWords * sizeof(uint64_t) - 1U);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
};
}  // namespace UbxCombine
