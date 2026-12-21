// Copyright (c) 2026, Lu Lu
#pragma once
// Included inside UbxCombine::Pair8Urma. One sender owns one SQ for a tile.
// The SO write at every wave boundary is a remote protocol message. Requesting
// a local CQE for it is independent of the receiver's ready check.
inline constexpr aclshmemx_udma_op_config_t kSoDefer{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_SO};
constexpr uint32_t kMaxWaveWrites = kWaveTokens * kSlots;
constexpr uint32_t kQueuePrefix = 4U * kWriteBytes; // RO, SO, SO+CQE, counters
template<uint32_t Mode>
__simt_vf__ __launch_bounds__(32) inline void BuildExpertWave(
    __ubuf__ uint64_t* out, __ubuf__ const uint64_t* header, __ubuf__ const uint64_t* marker,
    __ubuf__ const uint32_t* rows, uint64_t src, uint64_t dst, uint64_t ready, uint32_t n,
      __ubuf__ const uint32_t* formats)
{
    const uint32_t lane = threadIdx.x;
    for (uint32_t i = lane; i < n; i += 32U) {
        auto* w = out + i * 8U;
        w[0] = header[0];
        w[1] = header[1];
        w[2] = header[2];
        w[3] = header[3];
        w[4] = header[4];
        const uint32_t row = rows[i];
        w[5] = header[5] + dst + uint64_t(row & 4095U) * kRowBytes;
        if constexpr (Mode != 0U) {
            // The scratch is in SQ order, the format mask in destination order.
            const uint32_t key = row & 511U;
            const bool packed = Mode == 4U || (Mode >= 2U && ((formats[key >> 5U] >> (key & 31U)) & 1U));
            w[6] = packed ? WaveCodec::wireBytes : kRowBytes;
            w[7] = src + uint64_t(i) * kRowBytes;
            continue;
        }
        w[6] = kRowBytes;
        // Bucket order is unrelated to the original expert row order.
        w[7] = src + uint64_t(row >> 12U) * kRowBytes;
    }
    if (lane < 8U) out[8U * n + lane] = marker[lane] + (lane == 5U ? ready : 0ULL);
}
// One warp per (source, receiver, plane, wave). The short path uses no
// padding between rows. The last descriptor never includes the next bucket.
static_assert(8 * WaveCodec::wireBytes <= 48U*1024U);
__simt_vf__ __launch_bounds__(32) inline void PrepareJoined(
    __ubuf__ uint64_t* out, __ubuf__ const uint64_t* header, __ubuf__ const uint64_t* marker,
    uint64_t src, uint64_t dst, uint64_t ready, uint32_t rows)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t count = (rows + 8 - 1U) / 8;
    for (uint32_t i = lane; i < count; i += 32U) {
        auto* w = out + i*8U;
#pragma unroll
        for (uint32_t j = 0U; j < 5U; ++j) w[j] = header[j];
        const uint32_t left = rows - i*8;
        const uint32_t off = i*8*WaveCodec::wireBytes;
        w[5] = header[5] + dst + off;
        w[6] = (left < 8 ? left : 8)*WaveCodec::wireBytes;
        w[7] = src + off;
    }
    if (lane < 8U) out[8U*count+lane] = marker[lane] + (lane == 5U ? ready : 0ULL);
}
// No DB has been rung. On an escape, replace the entire speculative image
// with reads from the original expert tensor, including its sole SO suffix.
template<bool FromHelper>
__simt_vf__ __launch_bounds__(32) inline void FinishJoined(
    __ubuf__ uint64_t* out, __ubuf__ const uint64_t* header, __ubuf__ const uint64_t* marker,
    __ubuf__ const uint32_t* rows, __ubuf__ const uint16_t* status, __ubuf__ uint32_t* bitmap,
    uint64_t expert, uint64_t dst, uint64_t ready, uint32_t n, uint64_t epoch, uint64_t packedMask)
{
    const uint32_t lane = threadIdx.x;
    bool fits = n <= kWaveTokens;
    if constexpr (FromHelper) {
        // The producer sets exactly the bits for valid rows that fit. Never
        // read local encoder status when another core wrote the payload.
        fits = __popc(uint32_t(packedMask)) + __popc(uint32_t(packedMask >> 32U)) == n;
    } else if (fits) {
        const auto a = asc_ballot(lane < n && status[16U*lane] > WaveCodec::wireBytes-WaveCodec::body);
        const auto b = asc_ballot(lane+32U < n && status[16U*(lane+32U)] > WaveCodec::wireBytes-WaveCodec::body);
        fits = !(a|b);
    }
    auto* map = reinterpret_cast<__ubuf__ uint64_t*>(bitmap - 8U);
    if (lane < 4U) map[lane] = lane == 0U ? epoch : lane == 1U ? uint64_t(fits) : 0ULL;
    if (fits) {
        for (uint32_t i = lane; i < n; i += 32U) {
            const uint32_t key = rows[i] & 511U;
            asc_atomic_or(bitmap + (key >> 5U), 1U << (key & 31U));
        }
    } else {
        for (uint32_t i = lane; i < n; i += 32U) {
            const uint32_t row = rows[i];
            auto* w = out + i*8U;
#pragma unroll
            for (uint32_t j = 0U; j < 5U; ++j) w[j] = header[j];
            w[5] = header[5] + dst + uint64_t(row & 4095U)*kRowBytes;
            w[6] = kRowBytes;
            w[7] = expert + uint64_t(row >> 12U)*kRowBytes;
        }
        if (lane < 8U) out[8U*n+lane] = marker[lane] + (lane == 5U ? ready : 0ULL);
    }
    if (!lane) bitmap[16U] = fits ? n : 0U;
}
// One warp per writer. Prefix popcount reconstructs the ordinal of each
// short row in slot order. RoCE keeps the old inbox and only sets bit 15.
__simt_vf__ __launch_bounds__(256) inline void FoldJoined(
    __ubuf__ uint16_t* keys, __ubuf__ uint64_t* lines, __ubuf__ const uint64_t* maps,
    uint64_t epoch, uint64_t raw)
{
    constexpr uint32_t writers = 7U;
    const uint32_t tid = threadIdx.x, writer = tid >> 5U, lane = tid & 31U;
    keys[tid] = 0U;
    keys[tid + 256U] = 0U;
    asc_threadfence();
    asc_syncthreads();
    if (writer < writers) {
        const auto* map = maps + writer*12U;
        const uint32_t bits = lane < 16U && map[0] == epoch ?
            reinterpret_cast<__ubuf__ const uint32_t*>(map+4U)[lane] : 0U;
        uint32_t prefix = __popc(bits);
#pragma unroll
        for (uint32_t d = 1U; d < 16U; d <<= 1U) {
            const uint32_t v = asc_shfl_up(prefix, d, 32);
            if (lane >= d) prefix += v;
        }
        uint32_t row = 1U + writer*kWaveTokens + prefix - __popc(bits);
        for (uint32_t x = bits; x; x &= x-1U) {
            keys[lane*32U + __builtin_ctz(x)] = uint16_t(0x8000U | (map[1] ? row : 0U));
            ++row;
        }
    }
    asc_threadfence();
    asc_syncthreads();
    if (tid >= kReducers) return;
    // Each reducer still polls exactly one 32 B line. Two tokens x eight
    // indices, one high bit and one compression bit per slot, two raw bits.
    auto* line = lines + tid*4U;
    uint64_t flags = 0U;
#pragma unroll
    for (uint32_t halfId = 0U; halfId < 2U; ++halfId) {
        const uint32_t t = tid + halfId*kReducers;
        flags |= ((raw >> t) & 1ULL) << (32U + halfId);
        uint64_t bytes = 0U;
#pragma unroll
        for (uint32_t k = 0U; k < kSlots; ++k) {
            const uint32_t v = keys[t*kSlots+k];
            bytes |= uint64_t(v & 255U) << (8U*k);
            flags |= uint64_t(((v >> 8U) & 1U) | ((v >> 15U) << 16U)) << (halfId*8U+k);
        }
        line[2U+halfId] = bytes;
    }
    line[1] = flags;
    line[0] = epoch;
}
// Only the two reserved 64-row FM spans use a local completion line.
// Keep row order here. The SQ owner maps to destination bits once.
__simt_vf__ __launch_bounds__(32) inline void PackFmStatus(
    __ubuf__ uint64_t* line, __ubuf__ const uint16_t* status, uint32_t n, uint64_t epoch)
{
    const uint32_t i = threadIdx.x;
    const uint32_t lo = asc_ballot(i < n && status[16U*i] <= WaveCodec::wireBytes - WaveCodec::body);
    const uint32_t hi = asc_ballot(i + 32U < n && status[16U*(i+32U)] <= WaveCodec::wireBytes - WaveCodec::body);
    if (!i) {
        line[0] = epoch;
        line[1] = (uint64_t(hi) << 32U) | lo;
        line[2] = 0;
        line[3] = 0;
    }
}
template<bool FromHelper>
// A fallback reads immutable expert GM. No scalar flag controls a store.
__simt_vf__ __launch_bounds__(32) inline void PatchExpertRows(
    __ubuf__ uint64_t* out, __ubuf__ const uint32_t* rows, __ubuf__ const uint16_t* status,
    __ubuf__ uint32_t* records, uint64_t expert, uint32_t begin, uint32_t end, uint64_t epoch, uint32_t n,
      uint64_t packedMask)
{
    const uint32_t lane = threadIdx.x;
    auto* header = reinterpret_cast<__ubuf__ uint64_t*>(records - 8U);
    // One SIMT patch per bucket. Multiple keys can share the same mask word.
    if (lane < 4U) header[lane] = lane == 0U ? epoch : 0ULL;
    for (uint32_t group = 0; group < n; group += 32U) {
        const uint32_t i = group + lane;
        const bool fits = FromHelper ? ((packedMask >> i) & 1ULL) != 0U
                                     : i < n && status[16U*i] <= WaveCodec::wireBytes - WaveCodec::body;
        if (i >= n) continue;
        const uint32_t row = rows[i];
        if (fits) {
            const uint32_t key = row & 511U;
            asc_atomic_or(records + (key >> 5U), 1U << (key & 31U));
        } else {
            out[8U*i + 6U] = kRowBytes;
            out[8U*i + 7U] = expert + uint64_t(row >> 12U)*kRowBytes;
        }
    }
}
// One lane owns two *adjacent token indices*, not the next two set bits.
// The return arena is token-major at both ends. A hole must never be
// overwritten or sent as part of the previous row, even on a masked replay.
__simt_vf__ __launch_bounds__(32) inline void BuildReturnWave(
    __ubuf__ uint64_t* out, __ubuf__ const uint64_t* header, __ubuf__ const uint64_t* marker,
    __ubuf__ const uint32_t* plan, __ubuf__ uint32_t* stats, uint64_t src, uint64_t dst,
    uint64_t ready, uint32_t n,
      uint32_t owner,
      uint64_t maskLine,
      uint32_t plain, uint64_t packedDelta)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t i = 2U * lane;
    // Fold the two remote-presence tests into the existing WQE builder.
    const uint32_t first = (1U - (owner >> 3U)) * (EP16_EXPERTS / 2U);
    bool a = false, b = false;
#pragma unroll
    for (uint32_t k = 0; k < kSlots; ++k) {
        a |= i < n && plan[16U * i + 2U * k] - first < EP16_EXPERTS / 2U;
        b |= i + 1U < n && plan[16U * (i + 1U) + 2U * k] - first < EP16_EXPERTS / 2U;
    }
    const uint32_t even = asc_ballot(a);
    const uint32_t odd = asc_ballot(b);
    const uint32_t prior = (1U << lane) - 1U;
    const uint32_t active = __popc(even) + __popc(odd);
    const uint32_t pairs = __popc(even & odd);
    // Coalesce only full waves in one format. Never transmit a hole.
    if (active == 64U) {
        if (lane == 0U) {
            stats[0] = active;
            stats[1] = 8U;
            stats[2] = pairs;
        }
        if (lane < 8U) {
            auto* w = out + lane * 8U;
            const uint32_t span = 8U * (plain ? kRowBytes : WaveCodec::wireBytes);
            const uint64_t off = (plain ? 0ULL : packedDelta) + uint64_t(lane) * span;
            w[0] = header[0];
            w[1] = header[1];
            w[2] = header[2];
            w[3] = header[3];
            w[4] = header[4];
            w[5] = header[5] + dst + off;
            w[6] = span;
            w[7] = src + off;
            out[64U + lane] = lane == 7U ? maskLine : lane == 6U ? 32ULL :
                              marker[lane] + (lane == 5U ? ready : 0ULL);
        }
        return;
    }
    const uint32_t bb = active;
    const uint32_t index = __popc(even & prior) + __popc(odd & prior);
    if (lane == 0U) {
        stats[0] = active;
        stats[1] = bb;
        stats[2] = pairs;
    }
    // The immutable, local ready line already contains the epoch and raw
    // exceptions for this wave. Reuse the existing ordered notification.
    if (lane < 8U) out[8U * bb + lane] = lane == 7U ? maskLine : lane == 6U ? 32ULL :
                                           marker[lane] + (lane == 5U ? ready : 0ULL);
    const uint32_t entries = uint32_t(a) + uint32_t(b);
    for (uint32_t j = 0U; j < entries; ++j) {
        auto* w = out + 8U * (index + j);
        const uint32_t token = i + uint32_t(!a) + j;
        const uint32_t bytes = plain ? kRowBytes : WaveCodec::wireBytes;
        const uint64_t off = (plain ? 0ULL : packedDelta) + uint64_t(token) * bytes;
        w[0] = header[0];
        w[1] = header[1];
        w[2] = header[2];
        w[3] = header[3];
        w[4] = header[4];
        w[5] = header[5] + dst + off;
        w[6] = bytes;
        w[7] = src + off;
    }
}
// The writer reserves the complete batch before posting unsignaled work.
class WaveQueue {
public:
    __aicore__ inline void Reserve(uint32_t slot, uint32_t maxBlocks)
    {
        // Reserve a whole tile before the first unsignaled post. No credit
        // poll is allowed between that post and its terminal SO checkpoint.
        aclshmemi_udma_poll_cq_when_sq_overflow(state_, slot, qp_, maxBlocks);
        if (!aclshmemi_udma_sq_has_credit(state_, maxBlocks)) { Trap(); return; }
        head_ = state_->sq_head;
        target_ = state_->cqe_cnt;
    }
    // Header fields depend on the peer, not on the selected row count.
    // Preparation alone never consumes SQ space or issues a write.
    template <bool PrepareOnly = false>
    __aicore__ inline uint32_t Init(uint64_t base, uint64_t epochSrc, uint32_t peer, uint32_t qp,
                                   LocalTensor<uint8_t> scratch, uint32_t maxBlocks)
    {
        static_assert(sizeof(aclshmemi_sqe_ctx_t) == 48U && sizeof(aclshmemi_sge_ctx_t) == 16U);
        static_assert(ACLSHMEM_UDMA_DATA_MOVER_WQE_SIZE == kWriteBytes);
        static_assert(kStageRingRows + 2U * kMaxWaves + ACLSHMEM_UDMA_AGGREGATE_CREDIT_GUARD <
                      shm::UDMA_SQ_BASKBLK_CNT);
        peer_ = peer;
        qp_ = qp;
        const uint32_t slot = aclshmemi_udma_compute_slot(peer, static_cast<uint32_t>(-1));
        auto* info = aclshmemi_udma_qp_info_fetch();
        ctx_ = aclshmemi_udma_get_qp_ctx(info, slot, qp);
        state_ = reinterpret_cast<__gm__ aclshmemi_udma_queue_state_t*>(ctx_->state_addr);
        if constexpr (!PrepareOnly) Reserve(slot, maxBlocks);
        auto* memory = aclshmemi_udma_get_mem_info(info, slot, qp);
        const aclshmemi_udma_addr_ctx_t translation{
            reinterpret_cast<uint64_t>(aclshmemi_get_state()->heap_base), memory->addr};
        auto* target = reinterpret_cast<__gm__ uint8_t*>(base);
        hdr_ = reinterpret_cast<__ubuf__ uint64_t*>(scratch.GetPhyAddr());
        out_ = hdr_ + kQueuePrefix / sizeof(uint64_t);
        aclshmemi_udma_fill_sqe_base_ctx<uint8_t, aclshmemi_udma_opcode_t::UDMA_OP_WRITE,
            __ubuf__ aclshmemi_sqe_ctx_t*, kRoDefer>(
            reinterpret_cast<__ubuf__ aclshmemi_sqe_ctx_t*>(hdr_), target, memory, 0U, translation);
        aclshmemi_udma_fill_sqe_base_ctx<uint8_t, aclshmemi_udma_opcode_t::UDMA_OP_WRITE,
            __ubuf__ aclshmemi_sqe_ctx_t*, kSoDefer>(
            reinterpret_cast<__ubuf__ aclshmemi_sqe_ctx_t*>(hdr_ + 8U), target, memory, 0U, translation);
        aclshmemi_udma_fill_sqe_base_ctx<uint8_t, aclshmemi_udma_opcode_t::UDMA_OP_WRITE,
            __ubuf__ aclshmemi_sqe_ctx_t*, kSoSubmit>(
            reinterpret_cast<__ubuf__ aclshmemi_sqe_ctx_t*>(hdr_ + 16U), target, memory, 0U, translation);
        hdr_[22] = sizeof(uint64_t);
        hdr_[23] = epochSrc;
        hdr_[14] = sizeof(uint64_t);
        hdr_[15] = epochSrc;
        // All waves reuse immutable SQ headers. The non-SIMT skew builder
        // publishes its own scalar writes to the row list separately.
        Fence<HardEvent::S_V>(EVENT_ID5);
        return slot;
    }
    __aicore__ inline void Experts(__ubuf__ const uint32_t* rows, uint32_t n, uint64_t src,
                                  uint64_t dst, uint64_t ready, bool last)
    {
        asc_vf_call<BuildExpertWave<0U>>(dim3(32), out_, hdr_, Marker(last), rows, src, dst, ready, n, rows);
        blocks_ = n + 1U;
    }
    __aicore__ inline void Join(uint32_t n, uint64_t src, uint64_t dst, uint64_t ready, bool last)
    {
        asc_vf_call<PrepareJoined>(dim3(32), out_, hdr_, Marker(last), src, dst, ready,
                                   n <= kWaveTokens ? n : 0U);
    }
    template<bool FromHelper = false>
    __aicore__ inline void ResolveJoin(__ubuf__ const uint32_t* rows, __ubuf__ const uint16_t* status,
        __ubuf__ uint32_t* bitmap, uint64_t expert, uint64_t dst, uint64_t ready, uint32_t n,
        uint64_t epoch, uint64_t mask = 0ULL)
    {
        asc_vf_call<FinishJoined<FromHelper>>(dim3(32), out_, hdr_, hdr_ + (signal_ ? 16U : 8U), rows,
                                              status, bitmap, expert, dst, ready, n, epoch, mask);
    }
    __aicore__ inline void PostJoined(uint32_t n, uint32_t packed)
    {
        const uint32_t count = packed ? (n + 8 - 1U)/8 : n;
        target_ += uint32_t(signal_);
        Post(0U, count+1U);
    }
    template<uint32_t Mode>
    __aicore__ inline void Staged(__ubuf__ const uint32_t* rows, uint32_t n, uint64_t src,
                                  uint64_t dst, uint64_t ready, __ubuf__ const uint32_t* formats,
                                  bool last = false)
    {
        asc_vf_call<BuildExpertWave<Mode>>(dim3(32), out_, hdr_, Marker(last), rows, src, dst, ready, n, formats);
        blocks_ = n + uint32_t(Mode != 3U);
    }
    template<bool FromHelper>
    __aicore__ inline void Patch(__ubuf__ const uint32_t* rows, __ubuf__ const uint16_t* status,
                                  __ubuf__ uint32_t* records, uint64_t expert, uint32_t begin, uint32_t end,
                                  uint64_t epoch, uint32_t n,
                                    uint64_t mask)
    {
        asc_vf_call<PatchExpertRows<FromHelper>>(dim3(32), out_, rows, status, records, expert, begin, end, epoch, n, mask);
    }
    __aicore__ inline uint32_t Returns(LocalTensor<uint32_t> plan, uint32_t n, uint64_t src,
                                      uint64_t dst, uint64_t ready, bool last,
                                        uint64_t maskLine,
                                        uint32_t plain, uint64_t packedDelta)
    {
        auto* stats = reinterpret_cast<__ubuf__ uint32_t*>(hdr_ + 24U);
        Fence<HardEvent::MTE2_V>(EVENT_ID5);
        asc_vf_call<BuildReturnWave>(dim3(32), out_, hdr_, Marker(last),
            reinterpret_cast<__ubuf__ const uint32_t*>(plan.GetPhyAddr()), stats, src, dst, ready, n,
              peer_,
              maskLine,
              plain, packedDelta);
        Fence<HardEvent::V_S>(EVENT_ID5);
        blocks_ = stats[1] + 1U;
        return stats[0];
    }
    // Returns already fenced V -> S. Only split runs crossing a format
    // boundary. Short and raw use different planes AND different strides.
    __aicore__ inline void RepairReturns(uint64_t raw, uint32_t active, uint64_t src,
                                        uint64_t dst, uint64_t delta)
    {
        if (active == kWaveTokens) {
            const uint64_t cuts = (raw ^ (raw << 1U)) & 0xfefefefefefefefeULL;
            const uint32_t extra = __builtin_popcountll(cuts);
            if (extra) {
                // Move the ordered notification before reusing its old slot.
#pragma unroll
                for (uint32_t j = 0; j < 8U; ++j) out_[64U + 8U * extra + j] = out_[64U + j];
                blocks_ += extra;
            }
            uint32_t next = 8U;
            for (uint64_t todo = raw; todo;) {
                const uint32_t first = __builtin_ctzll(todo) & ~7U;
                todo &= ~(255ULL << first);
                uint32_t starts = 1U | ((cuts >> first) & 255U);
                do {
                    const uint32_t pos = __builtin_ctz(starts);
                    starts &= starts - 1U;
                    const uint32_t t = first + pos;
                    const bool plain = (raw >> t) & 1U;
                    const uint32_t stride = plain ? kRowBytes : WaveCodec::wireBytes;
                    const uint64_t off = (plain ? 0ULL : delta) + uint64_t(t) * stride;
                    auto* w = out_ + 8U * (pos ? next++ : first / 8U);
                    if (pos) {
#pragma unroll
                        for (uint32_t j = 0; j < 5U; ++j) w[j] = hdr_[j];
                    }
                    w[5] = hdr_[5] + dst + off;
                    w[6] = (__builtin_ctz(starts | 256U) - pos) * stride;
                    w[7] = src + off;
                } while (starts);
            }
        } else {
            // Sparse descriptors are already one per live token, in token order.
            for (uint32_t i = 0; i < active && raw; ++i) {
                auto* w = out_ + 8U * i;
                const uint32_t t = (w[7] - src - delta) / WaveCodec::wireBytes;
                if ((raw >> t) & 1U) {
                    w[5] = hdr_[5] + dst + uint64_t(t) * kRowBytes;
                    w[6] = kRowBytes;
                    w[7] = src + uint64_t(t) * kRowBytes;
                    raw &= raw - 1U;
                }
            }
        }
    }
    // Returns waited for V -> S before reading the descriptor count. Order
    // that list and any scalar edits with one S -> MTE3 edge before SQ copy.
    __aicore__ inline void SubmitReturns()
    {
        Fence<HardEvent::S_MTE3>(EVENT_ID5);
        target_ += uint32_t(signal_);
        Post(0U, blocks_);
    }
    // Patch -> map copy already fenced V_MTE3. Post retires the payload,
    // map and SQ writes before DB. Only the suffix includes the SO.
    __aicore__ inline void PostPrepared(uint32_t begin, uint32_t end)
    {
        const bool suffix = end + 1U == blocks_;
        target_ += uint32_t(suffix && signal_);
        Post(begin, end - begin + uint32_t(suffix));
    }
    // Wave zero can expose a ready prefix while its stager is still busy.
    // The marker is always the very last BB, including for empty waves.
    __aicore__ inline void PostPrefix(uint32_t begin, uint32_t end)
    {
        Fence<HardEvent::V_MTE3>(EVENT_ID5);
        Post(begin, end - begin);
    }
    __aicore__ inline void Submit(uint32_t begin = 0U)
    {
        Fence<HardEvent::V_MTE3>(EVENT_ID5);
        target_ += uint32_t(signal_);
        Post(begin, blocks_ - begin);
    }
    __aicore__ inline void Complete()
    {
        Quiet();
    }
    __aicore__ inline void Quiet()
    {
        aclshmemx_udma_qp_quiet(peer_, qp_);
    }
private:
    __aicore__ inline __ubuf__ const uint64_t* Marker(bool last)
    {
        signal_ = last;
        return hdr_ + (signal_ ? 16U : 8U);
    }
    __aicore__ inline void Copy(uint32_t index, uint32_t start, uint32_t blocks)
    {
        LocalTensor<uint8_t> view;
        view.address_.logicPos = static_cast<uint8_t>(TPosition::VECOUT);
        view.address_.bufferAddr = reinterpret_cast<uint64_t>(out_ + start * 8U);
        aclshmemi_udma_copy_wqe_from_ub_async(
            reinterpret_cast<__gm__ uint8_t*>(ctx_->buf_addr + uint64_t(index) * kWriteBytes),
            view, blocks * kWriteBytes, EVENT_ID5);
    }
    __aicore__ inline void Post(uint32_t begin, uint32_t count)
    {
        const uint32_t index = head_ % shm::UDMA_SQ_BASKBLK_CNT;
        const uint32_t room = shm::UDMA_SQ_BASKBLK_CNT - index;
        const uint32_t first = count < room ? count : room;
        Copy(index, begin, first);
        if (first != count) {
            aclshmemi_udma_wait_wqe_copy_from_ub(EVENT_ID5);
            Copy(0U, begin + first, count - first);
        }
        // Publish state while MTE3 copies the last span. Ring once after
        // both spans, even if a two-BB descriptor straddles the SQ boundary.
        head_ += count;
        aclshmemi_udma_publish_queue_state(state_, head_, target_);
        aclshmemi_udma_wait_wqe_copy_from_ub(EVENT_ID5);
        aclshmemi_udma_ring_sq_doorbell(head_, ctx_);
    }
    __gm__ aclshmemi_udma_wq_ctx_t* ctx_;
    __gm__ aclshmemi_udma_queue_state_t* state_;
    __ubuf__ uint64_t *hdr_, *out_;
    uint32_t peer_, qp_, head_, target_, blocks_;
    bool signal_;
};
