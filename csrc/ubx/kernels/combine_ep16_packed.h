// Lossless BF16 packets with MTE transport and per-fragment readiness.
#pragma once
#include <c_api/sync/sync.h>
#include <c_api/reg_compute/reg_compute.h>
namespace UbxCombine::Pair8Codec {
inline constexpr uint32_t encodedCountOffset = 512U - sizeof(uint32_t);
static_assert(5704U + 4096U <= 9984U);
// A pair of 32-bit words at byte 504 in each 512-byte frame.
__simd_callee__ inline vector_uint32_t FrameTailOffsets(vector_uint32_t lane, vector_bool all)
{
    vector_uint32_t frames, offset, index;
    asc_shiftright_scalar(frames, lane, int16_t(1), all);
    asc_mul_scalar(offset, frames, 126U, all);
    asc_add_scalar(index, lane, 126U, all);
    asc_add(index, index, offset, all);
    return index;
}
__simd_callee__ inline void StampFrameTails(__ubuf__ uint8_t* packet, uint32_t epoch, uint32_t frames)
{
    const auto words = asc_create_mask_b32(PAT_ALL);
    asc_mem_bar(VST_VLD);
    auto lane32 = asc_arange(int32_t(-6));
    const auto tail = asc_lt_scalar(reinterpret_cast<vector_uint32_t&>(lane32), 2U, words);
    // Lanes 0..31 save displaced words, 32..63 replace the same words
    // with epoch/count. At most 16 nonterminal frames, including raw rows.
    auto* base = reinterpret_cast<__ubuf__ uint32_t*>(packet);
    vector_int32_t ids = asc_arange(0);
    auto lane = reinterpret_cast<vector_uint32_t&>(ids);
    const auto slot = asc_and(lane, asc_duplicate_scalar(31U), words);
    const auto offsets = FrameTailOffsets(slot, words);
    const uint32_t used = 2U * (frames - 1U);
    const auto save = asc_lt_scalar(lane, used, words);
    const auto live = asc_lt_scalar(slot, used, words);
    const auto odd = asc_eq_scalar(asc_and(slot, asc_duplicate_scalar(1U), words), 1U, words);
    const auto marker = asc_select(asc_duplicate_scalar(frames), asc_duplicate_scalar(epoch), odd);
    const auto spill = asc_add_scalar(slot, frames * 126U, words);
    const auto dst = asc_select(spill, offsets, save);
    const auto original = asc_gather(base, offsets, save);
    // A single dependent scatter cannot overwrite the tails before the gather.
    asc_scatter(base, asc_select(original, marker, save), dst, live);
    asc_storealign(base + frames * 128U - 8U, marker, tail);
}
constexpr uint32_t lowPitch = 256U, maskStart = 4096U, maskPitch = 32U, maskStep = 512U;
static_assert(maskStart + 15U * maskPitch + 2U * maskStep + 32U == 5632U);
template<bool Window, uint16_t SampleBlocks>
__simd_callee__ inline void SamplePalette(__ubuf__ uint8_t* raw,
                                          vector_uint8_t& a, vector_uint8_t& b,
                                          vector_uint8_t& c, vector_uint8_t& palette)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    const auto magnitude = asc_duplicate_scalar(uint8_t(127));
    const auto bins = asc_create_mask_b16(PAT_ALL);
    const auto one = asc_duplicate_scalar(uint16_t(1));
    vector_uint16_t hist = one;
    for (uint16_t i = 0; i < SampleBlocks; ++i) {
        vector_uint8_t low, high;
        asc_loadalign_deintlv(low, high, raw + i * 512U);
        asc_frequency_histogram_bin0(hist, asc_and(high, magnitude, bytes), bytes);
    }
    vector_uint8_t d;
    if constexpr (Window) {
        // One maximum over four-bin windows, weighted by the number of signs
        // encoded per bin. The fourth bin's negative values remain literals.
        const auto mask = asc_duplicate_scalar(uint16_t(127));
        auto prev = asc_arange(int16_t(-1));
        auto next = asc_arange(int16_t(1));
        auto last = asc_arange(int16_t(2));
        const auto h0 = asc_gather(hist, asc_and(reinterpret_cast<vector_uint16_t&>(prev), mask, bins));
        const auto h2 = asc_gather(hist, asc_and(reinterpret_cast<vector_uint16_t&>(next), mask, bins));
        const auto h3 = asc_gather(hist, asc_and(reinterpret_cast<vector_uint16_t&>(last), mask, bins));
        const auto hits = asc_add(asc_add(hist, h2, bins), h3, bins);
        auto best = asc_reduce_max(asc_add(asc_add(hits, hits, bins), h0, bins), bins);
        a = asc_gather(reinterpret_cast<vector_uint8_t&>(best), asc_duplicate_scalar(uint8_t(2)));
        b = asc_and(asc_add_scalar(a, uint8_t(1), bytes), magnitude, bytes);
        c = asc_and(asc_add_scalar(a, uint8_t(2), bytes), magnitude, bytes);
        // Window indices in wire order. Keep the four padding bytes zero.
        auto offsets = asc_duplicate_scalar(0x7f020100U);
        const auto indices = asc_add(a, reinterpret_cast<vector_uint8_t&>(offsets), bytes);
        uint32_t count = 4U;
        palette = asc_select(asc_and(indices, magnitude, bytes), asc_duplicate_scalar(uint8_t(0)),
                             asc_update_mask_b8(count));
        return;
    } else {
        auto lane16 = asc_arange(int16_t(0));
        const auto zero = asc_duplicate_scalar(uint16_t(0));
        auto best0 = asc_reduce_max(hist, bins);
        auto hit0 = asc_eq(reinterpret_cast<vector_uint16_t&>(lane16), asc_gather(best0, one), bins);
        hist = asc_select(zero, hist, hit0);
        auto best1 = asc_reduce_max(hist, bins);
        auto hit1 = asc_eq(reinterpret_cast<vector_uint16_t&>(lane16), asc_gather(best1, one), bins);
        hist = asc_select(zero, hist, hit1);
        auto best2 = asc_reduce_max(hist, bins);
        const auto hit2 = asc_eq(reinterpret_cast<vector_uint16_t&>(lane16), asc_gather(best2, one), bins);
        auto best3 = asc_reduce_max(asc_select(zero, hist, hit2), bins);
        const auto indexByte = asc_duplicate_scalar(uint8_t(2));
        a = asc_gather(reinterpret_cast<vector_uint8_t&>(best0), indexByte);
        b = asc_gather(reinterpret_cast<vector_uint8_t&>(best1), indexByte);
        c = asc_gather(reinterpret_cast<vector_uint8_t&>(best2), indexByte);
        d = asc_gather(reinterpret_cast<vector_uint8_t&>(best3), indexByte);
    }
    auto lane8 = asc_arange(int8_t(0));
    palette = asc_duplicate_scalar(uint8_t(0));
    palette = asc_select(a, palette, asc_eq_scalar(lane8, int8_t(0), bytes));
    palette = asc_select(b, palette, asc_eq_scalar(lane8, int8_t(1), bytes));
    palette = asc_select(c, palette, asc_eq_scalar(lane8, int8_t(2), bytes));
    palette = asc_select(d, palette, asc_eq_scalar(lane8, int8_t(3), bytes));
}
// Each 256-element block uses 256 low bytes and three 32-byte masks.
// Keep the complete 5632-byte prefix and the frame spill protocol unchanged.
__simd_callee__ inline vector_bool StoreHighMasks(__ubuf__ uint8_t* packet, uint16_t i, vector_uint8_t high,
                                                  vector_uint8_t a, vector_uint8_t b, vector_uint8_t c,
                                                  vector_uint8_t fourth)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    const auto magnitude = asc_duplicate_scalar(uint8_t(127));
    const auto bias = asc_duplicate_scalar(uint8_t(0x80));
    const auto lowMask = asc_duplicate_scalar(uint8_t(0x7d));
    auto sign = asc_lt_scalar(reinterpret_cast<vector_int8_t&>(high), int8_t(0), bytes);
    // The three consecutive bins encode as 0,1,2. Set the high bit
    // to keep subtraction in [1,255], then ignore bit 7 for modulo 128.
    const auto delta = asc_sub(asc_or(high, bias, bytes), a, bytes);
    // Masking out bit 1 leaves zero only at offsets 0 and 2.
    const auto lo = asc_ne_scalar(asc_and(delta, lowMask, bytes), uint8_t(0), bytes);
    const auto offset = asc_and(delta, magnitude, bytes);
    const auto hi = asc_ge_scalar(offset, uint8_t(2), bytes);
    const auto miss = asc_ge_scalar(offset, uint8_t(3), bytes);
    const auto literal = asc_and(miss, asc_ne(high, fourth, bytes), bytes);
    asc_storealign(packet + maskStart + i * maskPitch, asc_or(sign, literal, bytes));
    asc_storealign(packet + maskStart + i * maskPitch + maskStep, lo);
    asc_storealign(packet + maskStart + i * maskPitch + 2U * maskStep, hi);
    return literal;
}
template<bool Window, uint16_t SampleBlocks = 2>
__simd_callee__ inline void EncodeBody(__ubuf__ uint8_t* raw, __ubuf__ uint8_t* packet, uint32_t epoch)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    uint32_t frames = 17U;
    vector_uint8_t a, b, c, palette;
    SamplePalette<Window, SampleBlocks>(raw, a, b, c, palette);
    uint32_t paletteBytes = 8U;
    asc_storealign(packet + 5632U, palette, asc_update_mask_b8(paletteBytes));
    auto* ends = reinterpret_cast<__ubuf__ uint32_t*>(packet + 5640U);
    auto* residual = packet + 5704U;
    static_assert(Window);
    const auto fourth = asc_and(asc_add_scalar(a, uint8_t(127), bytes), asc_duplicate_scalar(uint8_t(127)), bytes);
    vector_store_unalign residualState;
    asc_squeeze_and_storeunalign_init();
    constexpr uint16_t firstUncached = 0;
    for (uint16_t i = firstUncached; i < 16; ++i) {
        vector_uint8_t low, high, packed;
        asc_loadalign_deintlv(low, high, raw + i * 512U);
        asc_storealign(packet + i * lowPitch, low, bytes);
        const auto literal = StoreHighMasks(packet, i, high, a, b, c, fourth);
        asc_squeeze_and_storeunalign(residual, packed, residualState, high, literal);
        asc_storealign_squeeze_status(ends + i);
    }
    asc_squeeze_and_storeunalign_finalize(residual, residualState);
    asc_mem_bar(VST_LD);
    const uint32_t candidate = 1U + (5703U + ends[15]) / 504U;
    frames = candidate < 17U ? candidate : 17U;
    if (frames == 17U) {
        asc_mem_bar(VST_VST);
        for (uint16_t i = 0; i < 32; ++i) {
            vector_uint8_t v;
            asc_loadalign(v, raw + 256U * i);
            asc_storealign(packet + 256U * i, v, bytes);
        }
    }
    StampFrameTails(packet, epoch, frames);
}
__simd_vf__ inline void EncodeRow(__ubuf__ uint8_t* raw, __ubuf__ uint8_t* packet, uint32_t epoch)
{
    EncodeBody<true>(raw, packet, epoch);
}
__simd_vf__ inline void EncodeSubtotal(__ubuf__ uint8_t* raw, __ubuf__ uint8_t* packet, uint32_t epoch)
{
    EncodeBody<true>(raw, packet, epoch);
}
__aicore__ inline void EncodeStart(AscendC::LocalTensor<uint8_t> raw,
                                   AscendC::LocalTensor<uint8_t> packet, uint32_t epoch)
{
    EncodeRow(reinterpret_cast<__ubuf__ uint8_t*>(raw.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint8_t*>(packet.GetPhyAddr()), epoch);
}
__aicore__ inline uint32_t EncodeFinish(AscendC::LocalTensor<uint8_t> packet)
{
    return packet.ReinterpretCast<uint32_t>().GetValue(encodedCountOffset / 4U);
}
}
namespace UbxCombine::Pair8Codec {
template<bool Flush = true>
__simd_callee__ inline void RestoreFrameTails(__ubuf__ uint8_t* packet, uint32_t n)
{
    uint32_t words = 2U * (n - 1U);
    const auto active = asc_update_mask_b32(words);
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t saved;
    asc_load(saved, reinterpret_cast<__ubuf__ uint32_t*>(packet + 504U * n));
    vector_int32_t lanes = asc_arange(0);
    auto lane = reinterpret_cast<vector_uint32_t&>(lanes);
    const auto index = FrameTailOffsets(lane, all);
    asc_scatter(reinterpret_cast<__ubuf__ uint32_t*>(packet), saved, index, active);
    if constexpr (Flush) asc_mem_bar(VST_VLD);
}
__simd_callee__ inline void LoadPalette(__ubuf__ uint8_t* packet, vector_uint8_t& p0,
                                         vector_uint8_t& p1, vector_uint8_t& p2)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    const uint32_t palette = reinterpret_cast<__ubuf__ uint32_t*>(packet + 5632U)[0];
    asc_duplicate_scalar(p0, uint8_t(palette), bytes);
    asc_duplicate_scalar(p1, uint8_t(palette >> 8U), bytes);
    asc_duplicate_scalar(p2, uint8_t(palette >> 16U), bytes);
}
__simd_callee__ inline void DecodePacked256(__ubuf__ uint8_t* packet, uint32_t g, uint32_t& begin,
                                            vector_uint8_t p0, vector_uint8_t p1, vector_uint8_t p2,
                                            vector_uint8_t sign, vector_uint8_t zero,
                                            vector_uint8_t fourth,
                                            vector_uint8_t& left, vector_uint8_t& right)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    auto* masks = reinterpret_cast<__ubuf__ uint32_t*>(packet + maskStart + g * maskPitch);
    auto* table = reinterpret_cast<__ubuf__ uint32_t*>(packet + 5632U);
    vector_bool negative, bit0, bit1;
    asc_loadalign(negative, masks);
    asc_loadalign(bit0, masks + maskStep / 4U);
    asc_loadalign(bit1, masks + maskStep / 2U);
    const auto miss = asc_and(asc_and(bit0, bit1, bytes), negative, bytes);
    vector_uint8_t residuals, positions, values, high, signs, low;
    asc_load(residuals, packet + 5704U + begin);
    begin = table[2U + g];
    asc_unsqueeze(positions, miss);
    asc_gather(values, residuals, positions);
    asc_select(high, p1, p0, bit0);
    const auto upper = asc_select(fourth, p2, bit0);
    asc_select(high, upper, high, bit1);
    asc_select(signs, sign, zero, negative);
    high = asc_select(values, asc_or(high, signs, bytes), miss);
    asc_loadalign(low, packet + lowPitch * g);
    asc_intlv(left, right, low, high);
}
template<bool Unit>
__simd_callee__ inline void AddBF16x128(vector_float& even, vector_float& odd, vector_bfloat16_t data,
                                       vector_float weight)
{
    const auto halfs = asc_create_mask_b16(PAT_ALL);
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_float x, y;
    asc_bfloat162float(x, data, halfs, ASC_POSITION_EVEN);
    asc_bfloat162float(y, data, halfs, ASC_POSITION_ODD);
    if constexpr (!Unit) {
        asc_mul(x, x, weight, all);
        asc_mul(y, y, weight, all);
    }
    asc_add(even, even, x, all);
    asc_add(odd, odd, y, all);
}
template<bool First>
__simd_callee__ inline void FoldReadyPair(__ubuf__ float* accum, vector_uint8_t a, vector_uint8_t b,
                                          vector_float wa, vector_float wb)
{
    vector_float even, odd;
    if constexpr (First) {
        asc_duplicate_scalar(even, 0.0f, asc_create_mask_b32(PAT_ALL));
        odd = even;
    } else {
        asc_loadalign_deintlv(even, odd, accum);
    }
    // Two ordered FP32 adds. No intermediate BF16 rounding or reassociation.
    AddBF16x128<false>(even, odd, reinterpret_cast<vector_bfloat16_t&>(a), wa);
    AddBF16x128<false>(even, odd, reinterpret_cast<vector_bfloat16_t&>(b), wb);
    asc_storealign_intlv(reinterpret_cast<__ubuf__ uint32_t*>(accum),
                         reinterpret_cast<vector_uint32_t&>(even), reinterpret_cast<vector_uint32_t&>(odd));
}
template<bool First>
__simd_vf__ inline void DecodeReadyPair(__ubuf__ uint8_t* a, __ubuf__ uint8_t* b, __ubuf__ float* accum,
                                       uint32_t na, uint32_t nb, float wa, float wb)
{
    RestoreFrameTails<false>(a, na);
    RestoreFrameTails(b, nb);
    vector_float fa, fb;
    const auto all = asc_create_mask_b32(PAT_ALL);
    asc_duplicate_scalar(fa, wa, all);
    asc_duplicate_scalar(fb, wb, all);
    vector_uint8_t a0, a1, a2, b0, b1, b2;
    LoadPalette(a, a0, a1, a2);
    LoadPalette(b, b0, b1, b2);
    const auto a3 = asc_duplicate_scalar(uint8_t(reinterpret_cast<__ubuf__ uint32_t*>(a + 5632U)[0] >> 24U));
    const auto b3 = asc_duplicate_scalar(uint8_t(reinterpret_cast<__ubuf__ uint32_t*>(b + 5632U)[0] >> 24U));
    const auto sign = asc_duplicate_scalar(uint8_t(128));
    const auto zero = asc_duplicate_scalar(uint8_t(0));
    uint32_t posA = 0U, posB = 0U;
    for (uint16_t g = 0; g < 16; ++g) {
        vector_uint8_t al, ar, bl, br;
        DecodePacked256(a, g, posA, a0, a1, a2, sign, zero, a3, al, ar);
        DecodePacked256(b, g, posB, b0, b1, b2, sign, zero, b3, bl, br);
        FoldReadyPair<First>(accum + g * 256U, al, bl, fa, fb);
        FoldReadyPair<First>(accum + g * 256U + 128U, ar, br, fa, fb);
    }
}
template<bool First, bool Unit, bool Last>
__simd_callee__ inline void DecodeFold128(__ubuf__ float* accum, vector_bfloat16_t data, vector_float weight,
                                           __ubuf__ uint16_t* output)
{
    vector_float even, odd;
    if constexpr (First) {
        asc_duplicate_scalar(even, 0.0f, asc_create_mask_b32(PAT_ALL));
        odd = even;
    } else {
        asc_loadalign_deintlv(even, odd, accum);
    }
    AddBF16x128<Unit>(even, odd, data, weight);
    {
        asc_storealign_intlv(reinterpret_cast<__ubuf__ uint32_t*>(accum),
                             reinterpret_cast<vector_uint32_t&>(even), reinterpret_cast<vector_uint32_t&>(odd));
    }
}
template<bool First, bool Unit, bool Last>
__simd_callee__ inline void DecodeBody(__ubuf__ uint8_t* packet, __ubuf__ float* accum, float weight, uint32_t n,
                                       __ubuf__ uint16_t* output)
{
    if (n >= 18U) n = 17U;
    else RestoreFrameTails(packet, n);
    vector_float factors;
    asc_duplicate_scalar(factors, weight, asc_create_mask_b32(PAT_ALL));
    if (n != 17U) {
        const auto bytes = asc_create_mask_b8(PAT_ALL);
        vector_uint8_t p0, p1, p2, sign, zero;
        LoadPalette(packet, p0, p1, p2);
        const auto fourth = asc_duplicate_scalar(uint8_t(
            reinterpret_cast<__ubuf__ uint32_t*>(packet + 5632U)[0] >> 24U));
        asc_duplicate_scalar(sign, uint8_t(128), bytes);
        asc_duplicate_scalar(zero, uint8_t(0), bytes);
        uint32_t begin = 0U;
        for (uint16_t g = 0; g < 16; ++g) {
            const uint32_t col = 256U * g;
            vector_uint8_t left, right;
            DecodePacked256(packet, g, begin, p0, p1, p2, sign, zero,
                            fourth,
                            left, right);
            DecodeFold128<First, Unit, Last>(accum + col, reinterpret_cast<vector_bfloat16_t&>(left), factors, output + col);
            DecodeFold128<First, Unit, Last>(accum + col + 128U, reinterpret_cast<vector_bfloat16_t&>(right), factors, output + col + 128U);
        }
    } else {
        auto* raw = reinterpret_cast<__ubuf__ bfloat16_t*>(packet);
        for (uint16_t i = 0; i < 32; ++i) {
            vector_bfloat16_t data;
            asc_loadalign(data, raw + 128U * i);
            DecodeFold128<First, Unit, Last>(accum + 128U * i, data, factors, output + 128U * i);
        }
    }
}
template<bool First = false, bool Unit = false>
__simd_vf__ inline void DecodeAddRow(__ubuf__ uint8_t* packet, __ubuf__ float* accum, float weight, uint32_t n)
{
    DecodeBody<First, Unit, false>(packet, accum, weight, n, reinterpret_cast<__ubuf__ uint16_t*>(accum));
}
template<bool First, bool Unit>
__aicore__ inline void DecodeAddFused(AscendC::LocalTensor<uint8_t> packet, AscendC::LocalTensor<float> accum,
                                     float weight, uint32_t n)
{
    DecodeAddRow<First, Unit>(reinterpret_cast<__ubuf__ uint8_t*>(packet.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr()), weight, n);
}
}
namespace UbxCombine::Pair8Codec {
using namespace AscendC;
constexpr uint32_t width = 4096U, slotBytes = 17U * 512U, cap = 512U;
constexpr uint32_t stages = 6U;
constexpr uint32_t rxStride = 9216U;
constexpr uint32_t txStride = 9984U, minFrames = 12U;
constexpr uint32_t txCores = 24U;
constexpr uint32_t reducers = (56U - txCores) / 2U;
__aicore__ inline bool ExpertSender(uint32_t core)
{
    return core < txCores;
}
constexpr uint32_t memberBase = cap * 8U, subtotalBase = 2U * memberBase;
constexpr uint32_t probeFrames = 17U, rowPitch = slotBytes;
constexpr uint32_t tileRows = 256U;
constexpr uint32_t bucketsPerRole = 1U;
constexpr uint32_t classes = 16U * bucketsPerRole;
constexpr uint32_t rxSlots = 4U;
// Two RoCE writers each take two Clos peers. Limit the bypass to three
// 64-token waves. K6 uses slots 0..63 and K7 uses 64..255, even on a
// longer replay. The rest of the rows stay on MTE.
constexpr uint32_t peersPerCore = 2U, netFirst = 64U, tailFirst = 192U, netEnd = 256U;
constexpr uint32_t peerRows = netEnd, peerMask = 12U;
__aicore__ inline constexpr uint32_t NicSlot(uint32_t token, uint32_t k)
{
    return k == 6U ? token - tailFirst : token;
}
constexpr uint32_t ubBytes = 192U * 1024U;
constexpr uint32_t rawSlots = 4U;
constexpr uint32_t txBase = rawSlots * 8192U;
constexpr uint32_t tableBase = txBase + stages * txStride;
constexpr uint32_t routeWords = 8U;
constexpr uint32_t maskBase = tableBase + tileRows * routeWords * 4U;
// The helper cores use the route table as their receive queue after sending.
// Keep their input and output slots below the probes for both load depths.
constexpr uint32_t rxBase = 4U * width * 4U + (rawSlots - 2U) * 8192U;
constexpr uint32_t outBase = rxBase + rxSlots * rxStride;
constexpr uint32_t tmp = outBase + 2U * txStride;
constexpr uint32_t flagsBase = tmp, readyBase = flagsBase + 4U * 9U * 17U * 32U;
constexpr uint32_t planBase = readyBase + 256U;
constexpr uint32_t stateReserve = 2048U;
constexpr uint32_t localState = ubBytes - stateReserve, scan = localState + 256U;
constexpr uint64_t control = deep_ep::kEp16CombineMemBase + (256ULL << 10U);
constexpr uint64_t planePitch = deep_ep::kPair8ShapeStripe;
constexpr uint64_t plane = Pair8Layout::BankOffset(0U) + 2U * planePitch;
static_assert(control + 56U * 32U <= deep_ep::kEp16CombineMemBase + deep_ep::kEpServerDedupControlBytes);
static_assert(uint64_t(subtotalBase + cap) * slotBytes <= planePitch);
static_assert(plane + 2U * planePitch + deep_ep::kEp16MaxPeerBiasBytes <= Pair8Layout::BankOffset(1U));
static_assert(readyBase + 256U <= localState && maskBase + tileRows * classes <= localState);
static_assert(planBase + 32U * 64U <= localState);
static_assert(scan + 3U * 32U <= ubBytes);
static_assert(DEEPEP_PAIR8_ROW_HIDDEN == width && !DEEPEP_PAIR8_FP16);
__aicore__ inline void PrefetchEpoch(GM_ADDR local, uint32_t core)
{
    LocalTensor<uint8_t> state(TPosition::VECCALC, localState, 32U);
    DataCopy(state, UbxTransport::Tensor(local + control + core * 32U, true), 32U);
}
__simd_callee__ inline void OffloadWindow(vector_bool& selected, vector_uint32_t owner, vector_uint32_t token,
                                          uint32_t rank, vector_bool live)
{
    auto pair = asc_and(owner, asc_duplicate_scalar(2U), live);
    auto early = asc_eq_scalar(pair, rank & 2U, live);
    auto open = asc_or(early, asc_ge_scalar(token, netFirst + 64U, live), live);
    auto inside = asc_and(asc_ge_scalar(token, netFirst, live), asc_lt_scalar(token, netEnd, live), live);
    selected = asc_and(open, inside, live);
}
__simd_callee__ inline void IncludeTail(vector_bool& selected, vector_uint32_t token, vector_uint32_t k,
                                        vector_bool live)
{
    auto extra = asc_and(asc_eq_scalar(k, 6U, live), asc_ge_scalar(token, tailFirst, live), live);
    selected = asc_or(selected, extra, live);
}
__simd_vf__ inline void NetworkMask(__ubuf__ uint32_t* out, __ubuf__ uint32_t* routes,
                                    uint32_t n, uint32_t peer)
{
    vector_int32_t lane = asc_arange(0);
    uint32_t one = 1U;
    const auto first = asc_update_mask_b32(one);
    for (uint16_t b = 0; b < (n + 31U) / 32U; ++b) {
        uint32_t count = n - b * 32U;
        if (count > 32U) count = 32U;
        const auto live = asc_update_mask_b32(count);
        vector_uint32_t offsets, ones, bits, zeros, choice, sum;
        asc_mul_scalar(offsets, reinterpret_cast<vector_uint32_t&>(lane), routeWords, live);
        auto owner = asc_gather(routes + b * 32U * routeWords, offsets, live);
        auto t = asc_gather(routes + b * 32U * routeWords + 1U, offsets, live);
        asc_add_scalar(offsets, offsets, 2U, live);
        auto k = asc_gather(routes + b * 32U * routeWords, offsets, live);
        asc_duplicate_scalar(ones, 1U, live);
        asc_duplicate_scalar(zeros, 0U, live);
        asc_shiftleft(bits, ones, lane, live);
        auto channel = asc_and(owner, asc_duplicate_scalar(13U), live);
        auto remoteK = asc_eq_scalar(k, 7U, live);
        IncludeTail(remoteK, t, k, live);
        auto remote = asc_and(asc_eq_scalar(channel, peer & 13U, live), remoteK, live);
        vector_bool window;
        OffloadWindow(window, owner, t, peer, live);
        auto match = asc_and(remote, window, live);
        asc_select(choice, bits, zeros, match);
        asc_reduce_sum(sum, choice, live);
        asc_storealign(out + b * 8U, sum, first);
    }
}
template<bool hasNic>
__simd_vf__ inline void Classify(__ubuf__ uint32_t* out, __ubuf__ uint32_t* routes,
                                uint32_t n, uint32_t sender, uint32_t bands)
{
    const uint32_t halfRank = sender / 8U;
    vector_int32_t lane = asc_arange(0);
    uint32_t one = 1;
    const auto first = asc_update_mask_b32(one);
    for (uint16_t b = 0; b < (n + 31U) / 32U; ++b) {
        uint32_t count = n - b * 32U;
        if (count > 32U) count = 32U;
        const auto live = asc_update_mask_b32(count);
        vector_uint32_t offsets, half, wave, ones, bits, zeros, key, direct, choice, sum;
        asc_mul_scalar(offsets, reinterpret_cast<vector_uint32_t&>(lane), routeWords, live);
        auto owner = asc_gather(routes + b * 32U * routeWords, offsets, live);
        asc_shiftright_scalar(half, owner, int16_t(3), live);
        asc_add_scalar(offsets, offsets, 1U, live);
        auto token = asc_gather(routes + b * 32U * routeWords, offsets, live);
        asc_shiftright_scalar(wave, token, int16_t(6), live);
        asc_duplicate_scalar(ones, 1U, live);
        asc_duplicate_scalar(zeros, 0U, live);
        asc_shiftleft(bits, ones, lane, live);
        asc_select(direct, ones, zeros, asc_eq_scalar(half, halfRank, live));
        asc_mul_scalar(key, wave, 2U, live);
        asc_add(key, key, direct, live);
        asc_add_scalar(offsets, offsets, 1U, live);
        auto slotK = asc_gather(routes + b * 32U * routeWords, offsets, live);
        static_assert(maskBase + tileRows * (classes + 2U) <= localState);
        asc_select(choice, bits, zeros, asc_lt_scalar(slotK, 4U, live));
        asc_reduce_sum(sum, choice, live);
        asc_storealign(out + tileRows * (classes + 1U) / 4U + b * 8U, sum, first);
        if constexpr (hasNic) {
            auto group = asc_and(owner, asc_duplicate_scalar(peerMask), live);
            auto eligibleK = asc_eq_scalar(slotK, 7U, live);
            IncludeTail(eligibleK, token, slotK, live);
            auto eligible = asc_and(asc_eq_scalar(group, (sender ^ 4U) & peerMask, live), eligibleK, live);
            vector_bool window;
            OffloadWindow(window, owner, token, sender, live);
            const auto net = asc_and(eligible, window, live);
            asc_select(key, asc_duplicate_scalar(bands), key, net);
            asc_select(choice, bits, zeros, net);
            asc_reduce_sum(sum, choice, live);
            asc_storealign(out + tileRows * classes / 4U + b * 8U, sum, first);
        }
        const uint32_t buckets = bands;
        for (uint16_t band = 0; band < buckets; ++band) {
            asc_select(choice, bits, zeros, asc_eq_scalar(key, uint32_t(band), live));
            asc_reduce_sum(sum, choice, live);
            asc_storealign(out + (b * classes + band) * 8U, sum, first);
        }
    }
}
__simd_vf__ inline void ReadyLengths(__ubuf__ uint32_t* out, __ubuf__ uint32_t* words,
                                    uint32_t count, uint32_t epoch)
{
    const auto live = asc_update_mask_b32(count);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t offsets, stampIndex, countIndex, lengths, zero;
    asc_mul_scalar(offsets, reinterpret_cast<vector_uint32_t&>(lane), probeFrames * 8U, live);
    asc_add_scalar(stampIndex, offsets, 6U, live);
    asc_add_scalar(countIndex, offsets, 7U, live);
    auto wire = asc_gather(words, countIndex, live);
    auto n = wire;
    asc_duplicate_scalar(zero, 0U, live);
    auto bad = asc_or(asc_lt_scalar(n, minFrames, live), asc_gt_scalar(n, 17U, live), live);
    auto head = asc_gather(words, stampIndex, live);
    bad = asc_or(bad, asc_ne_scalar(head, epoch, live), live);
    for (uint16_t i = 1; i < minFrames; ++i) {
        auto stamp = asc_gather(words + i * 8U, stampIndex, live);
        bad = asc_or(bad, asc_ne_scalar(stamp, epoch, live), live);
    }
    asc_select(lengths, zero, n, bad);
    asc_storealign(out, lengths, live);
}
__simd_vf__ inline void PendingFourFrames(__ubuf__ uint32_t* out, __ubuf__ uint32_t* flags,
                                          uint32_t valid, uint32_t epoch, uint32_t offset)
{
    uint32_t n = 40U, one = 1U;
    const auto live = asc_update_mask_b32(n);
    auto pos = asc_arange(0);
    const auto lane = reinterpret_cast<vector_uint32_t&>(pos);
    vector_uint32_t offsets, bits, pending, sum;
    asc_mul_scalar(offsets, lane, 8U, live);
    asc_add_scalar(offsets, offsets, 6U, live);
    const auto stale = asc_ne_scalar(asc_gather(flags, offsets, live), epoch, live);
    auto k = asc_and(lane, asc_duplicate_scalar(7U), live);
    asc_shiftleft(bits, asc_duplicate_scalar(1U), reinterpret_cast<vector_int32_t&>(k), live);
    const auto active = asc_and(bits, asc_duplicate_scalar(valid), live);
    asc_select(pending, active, asc_duplicate_scalar(0U), stale);
    asc_reduce_sum(sum, pending, live);
    asc_storealign(out, sum, asc_update_mask_b32(one));
}
__simd_vf__ inline void PendingSlice(__ubuf__ uint32_t* out, __ubuf__ uint32_t* flags,
                                     uint32_t frames, uint32_t epoch)
{
    uint32_t n = 8U, one = 1U;
    const auto live = asc_update_mask_b32(n);
    auto lane = asc_arange(0);
    vector_uint32_t off, bits, missing, sum;
    asc_mul_scalar(off, reinterpret_cast<vector_uint32_t&>(lane), 8U, live);
    asc_add_scalar(off, off, 6U, live);
    auto bad = asc_ne_scalar(asc_gather(flags, off, live), epoch, live);
    for (uint16_t f = 1; f <= frames; ++f) {
        auto tag = asc_gather(flags + f * 64U, off, live);
        bad = asc_or(bad, asc_ne_scalar(tag, epoch, live), live);
    }
    asc_shiftleft(bits, asc_duplicate_scalar(1U), lane, live);
    asc_select(missing, bits, asc_duplicate_scalar(0U), bad);
    asc_reduce_sum(sum, missing, live);
    asc_storealign(out, sum, asc_update_mask_b32(one));
}
template<bool hasNic>
class CodecKernel {
    const __gm__ UbxDispatch::CommArgs* comm_;
    LocalTensor<uint8_t> mem_;
    uint32_t rank_, core_, epoch_;
    uint64_t bank_;
    static constexpr uint32_t rawBase = readyBase + 256U, rawLimit = ((cap + reducers - 1U) / reducers) * 96U;
    static_assert(rawBase + rawLimit <= localState);
    GM_ADDR weights_;
    uint32_t halfExperts_, weightBase_;
    Pair8Reduce::InputQueue<rxSlots> inputs_;
    uint32_t inputBase_ = rxBase;
    __aicore__ inline GM_ADDR Ptr(uint32_t peer, uint64_t offset) const
    {
        return comm_->peerMems[peer] + offset;
    }
    __aicore__ inline GM_ADDR Slot(uint32_t peer, uint32_t row) const
    {
        return Ptr(peer, bank_ + uint64_t(row) * rowPitch);
    }
    __aicore__ inline void SendBody(uint32_t peer, uint32_t row, LocalTensor<uint8_t> packet, uint32_t event)
    {
        WaitFlag<HardEvent::V_MTE3>(event);
        static_assert(minFrames == 12U);
        DataCopy(UbxTransport::Tensor(Slot(peer, row), true), packet, minFrames * 512U);
    }
    __aicore__ inline void Put(uint32_t peer, uint32_t row, LocalTensor<uint8_t> packet, uint32_t frames,
                                bool whole = false)
    {
        if (whole) {
            DataCopy(UbxTransport::Tensor(Slot(peer, row), true), packet, slotBytes);
        } else if (frames > minFrames) {
            constexpr uint32_t prefix = minFrames * 512U;
            DataCopy(UbxTransport::Tensor(Slot(peer, row) + prefix, true), packet[prefix],
                     (frames - minFrames) * 512U);
        }
    }
    static constexpr uint32_t mteSenders = hasNic ? txCores - 2U : txCores;
    static constexpr uint64_t inbox = planePitch - cap * slotBytes;
    static constexpr uint32_t netProbe = localState - 160U, netReset = localState - 32U;
    static_assert(rowPitch == slotBytes && cap == 512U && txCores == 24U);
    static_assert(rawBase + rawLimit <= netProbe);
    static constexpr uint32_t net6Probe = netProbe - 9U * 32U;
    static_assert(rawBase + rawLimit <= net6Probe);
    __aicore__ inline GM_ADDR Inbox(uint32_t t) const
    {
        return Ptr(rank_, bank_ + inbox + t * slotBytes);
    }
    __aicore__ inline void SendRoce(GM_ADDR expert, GM_ADDR dest, uint32_t rows)
    {
        constexpr uint32_t tile = 256U, tasksAt = tile * 32U + 256U;
        constexpr uint32_t masksAt = tile * 32U, tableAt = 0U;
        constexpr uint32_t pad = tasksAt + peersPerCore * peerRows * 4U, raw = pad + 512U, chunk = 6U;
        constexpr uint32_t scratchAt = raw + chunk * 8192U + 64U;
        static_assert(scratchAt + 64U + cap * 128U <= localState && routeWords == 8U);
        const uint32_t lane = core_ - mteSenders, peer = rank_ ^ (4U + lane);
        constexpr uint32_t queues = 4U / peersPerCore, stride = (peerRows / queues) * 128U + 512U;
        static_assert(peerRows % queues == 0 && scratchAt + 4U * stride <= localState);
        constexpr uint64_t storage = Pair8Layout::BankOffset(1U) + 2U * planePitch;
        static_assert(storage + 2ULL * peersPerCore * cap * slotBytes + deep_ep::kEp16MaxPeerBiasBytes <
                      deep_ep::kEp16CombineUrmaBase);
        auto table = mem_[tableAt].template ReinterpretCast<uint32_t>();
        auto masks = mem_[masksAt].template ReinterpretCast<uint32_t>();
        auto tasks = mem_[tasksAt].template ReinterpretCast<uint32_t>();
        GlobalTensor<uint32_t> routes;
        routes.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dest));
        uint32_t sizes[peersPerCore]{};
        for (uint32_t start = 0; start < rows; start += tile) {
            const uint32_t n = rows - start < tile ? rows - start : tile;
            if (start) UbxTransport::Sync<HardEvent::S_MTE2>(7);
            DataCopyPad(table, routes[3U * start], {uint16_t(n), 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
            UbxTransport::Sync<HardEvent::MTE2_V>(7);
            NetworkMask(reinterpret_cast<__ubuf__ uint32_t*>(masks.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t*>(table.GetPhyAddr()), n, peer);
            UbxTransport::Sync<HardEvent::V_S>(7);
            for (uint32_t g = 0U; g < (n + 31U) / 32U; ++g) {
                for (uint32_t bits = masks.GetValue(g * 8U); bits; bits &= bits - 1U) {
                    const uint32_t i = g * 32U + __builtin_ctz(bits);
                    const uint32_t list = ((table.GetValue(i * routeWords) ^ peer) >> 1U) & 1U;
                    uint32_t slot = table.GetValue(i * routeWords + 1U);
                    slot = NicSlot(slot, table.GetValue(i * routeWords + 2U));
                    tasks.SetValue(list * peerRows + sizes[list]++, ((start + i) << 9U) | slot);
                }
            }
        }
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(mem_[scratchAt].GetPhyAddr());
        if (sizes[0] | sizes[1]) {
            Duplicate(mem_[pad].template ReinterpretCast<uint32_t>(), 1U, 128U);
            UbxTransport::Sync<HardEvent::V_MTE3>(7);
        } else {
            return;
        }
        for (uint32_t list = 0U; list < peersPerCore; ++list) {
            const uint32_t active = sizes[list], dst = peer ^ (list * 2U);
            auto stage = Ptr(rank_, storage + (lane + 2U * list) * cap * slotBytes);
            auto* inboxBase = Ptr(rank_, bank_ + inbox) - uint64_t(rank_) * 1024U + uint64_t(dst) * 1024U;
            auto jobs = tasks[list * peerRows];
            aclshmemx_submit_state_t state[queues]{};
            for (uint32_t start = 0U; start < active; start += chunk) {
                const uint32_t n = active - start < chunk ? active - start : chunk;
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t row = jobs.GetValue(start + j) >> 9U;
                    DataCopy(mem_[raw + j * 8192U], UbxTransport::Tensor(expert + uint64_t(row) * 8192U), 8192U);
                }
                UbxTransport::Sync<HardEvent::MTE2_S>(7);
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t t = jobs.GetValue(start + j) & (cap - 1U);
                    auto data = mem_[raw + j * 8192U];
                    // Reserve 0 for not-ready and 1 for the padded raw row.
                    // A payload ending with either value gets a separate trailer.
                    const uint32_t skip = uint32_t(data.template ReinterpretCast<uint32_t>().GetValue(2047U) > 1U) * 512U;
                    auto local = stage + t * slotBytes;
                    DataCopy(UbxTransport::Tensor(local + skip, true), data, 8192U);
                    if (!skip) DataCopy(UbxTransport::Tensor(local + 8192U, true), mem_[pad], 512U);
                    jobs.SetValue(start + j, t | skip);
                }
                const uint32_t limit = start + n;
                const uint32_t terminal = active > queues ? active - queues : 0U;
                for (uint32_t i = start; i < limit && i < terminal; ++i) {
                    const uint32_t q = i % queues;
                    const uint32_t task = jobs.GetValue(i), skip = task & 512U;
                    const uint32_t off = (task & (cap - 1U)) * slotBytes + skip;
                    aclshmemx_roce_qp_put_nbi(inboxBase + off, stage + off, scratch + (list * queues + q) * stride,
                                              slotBytes - skip, dst, 1U + q, 6U, aclshmemx_defer_t(state[q]));
                }
                UbxTransport::Sync<HardEvent::MTE3_S>(7);
                for (uint32_t i = start > terminal ? start : terminal; i < limit; ++i) {
                    const uint32_t q = i % queues;
                    const uint32_t task = jobs.GetValue(i), skip = task & 512U;
                    const uint32_t off = (task & (cap - 1U)) * slotBytes + skip;
                    aclshmemx_roce_qp_put_nbi(inboxBase + off, stage + off, scratch + (list * queues + q) * stride,
                                              slotBytes - skip, dst, 1U + q, 6U, aclshmemx_submit_t(state[q]));
                }
            }
        }
        for (uint32_t list = 0U; list < peersPerCore; ++list) {
            for (uint32_t q = 0; q < queues && q < sizes[list]; ++q) {
                const uint32_t sq = list * queues + q;
                aclshmemx_roce_qp_quiet(peer ^ (list * 2U), 1U + q, scratch + sq * stride, 6U);
            }
        }
    }
    __aicore__ inline uint32_t SendWidth() const
    {
        return mteSenders;
    }
    __aicore__ inline uint32_t SendLane() const
    {
        return core_;
    }
    struct Transfer { uint32_t peer, row; };
    struct Sender {
        Transfer loaded[rawSlots];
        Transfer encoded;
        uint32_t slot;
        uint32_t loadedCount, total;
    };
    template<bool last = false>
    __aicore__ inline void Submit(Sender& q, uint32_t index)
    {
        const uint32_t p = q.slot;
        const auto& packetRoute = q.encoded;
        auto packet = mem_[txBase + p * txStride];
        SendBody(packetRoute.peer, packetRoute.row, packet, p);
        WaitFlag<HardEvent::V_S>(p);
        const uint32_t n = EncodeFinish(packet);
        Put(packetRoute.peer, packetRoute.row, packet, n);
        if (index + stages < q.total) SetFlag<HardEvent::MTE3_V>(p);
    }
    __aicore__ inline void Pack(Sender& q, uint32_t index)
    {
        const uint32_t raw = index % rawSlots, p = index % stages;
        WaitFlag<HardEvent::MTE2_V>(raw);
        if (index >= stages) WaitFlag<HardEvent::MTE3_V>(p);
        EncodeStart(mem_[raw * 8192U], mem_[txBase + p * txStride], epoch_);
        if (index + rawSlots < q.total) SetFlag<HardEvent::V_MTE2>(raw);
        SetFlag<HardEvent::V_S>(p);
        SetFlag<HardEvent::V_MTE3>(p);
        if (index) Submit(q, index - 1U);
        q.encoded = q.loaded[raw];
        q.slot = p;
    }
    __aicore__ inline uint32_t LoadExpert(Sender& q, GlobalTensor<uint16_t>& src, uint32_t row)
    {
        const uint32_t r = q.loadedCount % rawSlots;
        if (q.loadedCount >= rawSlots) WaitFlag<HardEvent::V_MTE2>(r);
        DataCopy(mem_[r * 8192U].template ReinterpretCast<uint16_t>(), src[uint64_t(row) * width], width);
        SetFlag<HardEvent::MTE2_V>(r);
        return r;
    }
    __aicore__ inline void QueueExpert(Sender& q, uint32_t r, Transfer batch)
    {
        q.loaded[r] = batch;
        ++q.loadedCount;
        if (q.loadedCount >= rawSlots) Pack(q, q.loadedCount - rawSlots);
    }
    __aicore__ inline void FinishSend(Sender& q)
    {
        if (q.loadedCount) {
            const uint32_t firstPending = q.loadedCount >= rawSlots ? q.loadedCount - rawSlots + 1U : 0U;
            for (uint32_t index = firstPending; index < q.loadedCount; ++index) Pack(q, index);
            Submit<true>(q, q.loadedCount - 1U);
        }
    }
    __aicore__ inline uint32_t StripeRow(uint32_t s, uint32_t full, uint32_t tailLane) const
    {
        if constexpr (hasNic) return s * SendWidth() + (s < full ? (s + SendLane()) % SendWidth() : tailLane);
        return s * SendWidth() + SendLane();
    }
    __aicore__ inline void StageStripes(LocalTensor<uint32_t> table, GlobalTensor<uint32_t> routes,
                                        uint32_t tile, uint32_t n, uint32_t full, uint32_t tailLane)
    {
        if constexpr (!hasNic) {
            DataCopyPad(table, routes[3U * StripeRow(tile, full, tailLane)],
                        {uint16_t(n), 12U, (SendWidth() - 1U) * 12U, 0U, 0U}, {false, 0U, 0U, 0});
            return;
        }
        // Rotate the sender assignment one lane per stripe. A run ends at
        // the wrap, where the next row is no longer width + 1 rows away.
        for (uint32_t i = 0; i < n;) {
            const uint32_t s = tile + i, row = StripeRow(s, full, tailLane);
            uint32_t run = 1U;
            if (s < full) {
                run = SendWidth() - (row - s * SendWidth());
                if (run > full - s) run = full - s;
                if (run > n - i) run = n - i;
            }
            DataCopyPad(table[i * routeWords], routes[3U * row],
                        {uint16_t(run), 12U, SendWidth() * 12U, 0U, 0U}, {false, 0U, 0U, 0});
            i += run;
        }
    }
    __aicore__ inline void Send(GM_ADDR expert, GM_ADDR dest, uint32_t rows, uint32_t high)
    {
        const uint32_t full = rows / SendWidth(), tail = rows % SendWidth();
        const uint32_t first = 0U, end = full + uint32_t(SendLane() < tail);
        const uint32_t tailLane = hasNic && SendLane() < tail ? (full + SendLane()) % tail : 0U;
        if (first == end) return;
        GlobalTensor<uint16_t> src;
        GlobalTensor<uint32_t> routes;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expert));
        routes.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dest));
        auto table = mem_[tableBase].template ReinterpretCast<uint32_t>();
        Sender q{};
        q.total = end - first;
        auto masks = mem_[maskBase].template ReinterpretCast<uint32_t>();
        const uint32_t bands = 2U * bucketsPerRole * ((high + 63U) / 64U);
        for (uint32_t tile = first; tile < end; tile += tileRows) {
            const uint32_t n = end - tile < tileRows ? end - tile : tileRows;
            if (tile != first) UbxTransport::Sync<HardEvent::S_MTE2>(7);
            StageStripes(table, routes, tile, n, full, tailLane);
            UbxTransport::Sync<HardEvent::MTE2_V>(7);
            Classify<hasNic>(reinterpret_cast<__ubuf__ uint32_t*>(masks.GetPhyAddr()),
                     reinterpret_cast<__ubuf__ uint32_t*>(table.GetPhyAddr()), n, rank_, bands);
            UbxTransport::Sync<HardEvent::V_S>(7);
            static_assert(maskBase + tileRows * (classes + 1U) <= localState);
            // For a multi-tile scan the final drain consumes unused credits.
            if (hasNic && n == end - first) {
                for (uint32_t g = 0U; g < (n + 31U) / 32U; ++g)
                    q.total -= __builtin_popcount(masks.GetValue(tileRows * classes / 4U + g * 8U));
            }
            // Keep the input and packet rings running across the two passes.
            for (uint32_t pass = 0; pass < bands * 2U; ++pass) {
                const uint32_t b = pass >> 1U;
                const uint32_t invert = 0U - (pass & 1U);
                const uint32_t bucket = b;
                for (uint32_t g = 0; g < (n + 31U) / 32U; ++g) {
                    uint32_t bits = masks.GetValue((g * classes + bucket) * 8U);
                    bits &= masks.GetValue(tileRows * (classes + 1U) / 4U + g * 8U) ^ invert;
                    while (bits) {
                        const uint32_t i = 32U * g + __builtin_ctz(bits);
                        bits &= bits - 1U;
                        const uint32_t owner = table.GetValue(routeWords * i);
                        const uint32_t t = table.GetValue(routeWords * i + 1U), k = table.GetValue(routeWords * i + 2U);
                        const uint32_t row = StripeRow(tile + i, full, tailLane);
                        const uint32_t r = LoadExpert(q, src, row);
                        const bool relay = (b & bucketsPerRole) == 0U;
                        const Transfer batch{relay ? owner ^ 8U : owner, (relay ? memberBase : 0U) + t * 8U + k};
                        QueueExpert(q, r, batch);
                    }
                }
            }
        }
        FinishSend(q);
        for (uint32_t i = q.loadedCount; i < q.total && i < q.loadedCount + rawSlots; ++i)
            if (i >= rawSlots) WaitFlag<HardEvent::V_MTE2>(i % rawSlots);
        for (uint32_t i = q.loadedCount; i < q.total && i < q.loadedCount + stages; ++i)
            if (i >= stages) WaitFlag<HardEvent::MTE3_V>(i % stages);
    }
    struct Token {
        uint32_t index, remaining, net;
        uint32_t seen;
        uint64_t lengths;
        uint32_t subtotalLength;
        bool subtotal, active;
        uint32_t probe, subtotalProbe;
        bool first;
    };
    struct Input { uint32_t lane, frames; float weight; };
    __aicore__ inline void Open(Token& x, uint32_t c, bool relay, uint32_t t)
    {
        auto ids = mem_[rawBase + x.index * 64U].template ReinterpretCast<uint32_t>();
        const uint32_t first = (rank_ >> 3U) * halfExperts_;
        uint32_t todo = 0U, other = 0U;
        for (uint32_t k = 0; k < 8U; ++k) {
            const uint32_t id = ids.GetValue(2U * k);
            const uint32_t mine = uint32_t(id - first < halfExperts_);
            todo |= mine << k;
            other |= uint32_t(id < halfExperts_ * 2U) & (1U - mine);
        }
        x.subtotalLength = 0U;
        x.seen = 0U;
        x.lengths = 0U;
        if constexpr (hasNic) {
            const uint32_t target = ((rank_ ^ 4U) & peerMask) * (halfExperts_ / 8U);
            const uint32_t delta = ids.GetValue(14U) - target;
            const uint32_t second = (delta >= halfExperts_ / 4U) ^ ((rank_ >> 1U) & 1U);
            const bool eligible = !relay && t < netEnd;
            x.net = eligible && delta < halfExperts_ / 2U && t >= netFirst + 64U * second ? 128U : 0U;
            x.net |= uint32_t(eligible && t >= tailFirst && ids.GetValue(12U) - target < halfExperts_ / 2U) << 6U;
        }
        x.remaining = todo;
        x.subtotal = !relay && other;
        if (relay && !x.remaining) return;
        x.first = true;
        if (!x.remaining && !x.subtotal)
        {
            Duplicate(mem_[c * width * 4U].template ReinterpretCast<float>(), 0.0f, width);
            PipeBarrier<PIPE_V>();
        }
        x.active = true;
    }
    __aicore__ inline void IssueProbe(uint32_t offset, GM_ADDR addr, uint32_t rows, uint32_t last = minFrames)
    {
        const uint32_t frames = (rows - 1U) * probeFrames + last;
        DataCopy(mem_[flagsBase + offset * probeFrames * 32U], UbxTransport::Tensor(addr + 480U, true),
                 {uint16_t(frames), 1U, 15U, 0U});
    }
    __aicore__ inline void IssueSpans(uint32_t& rows, uint32_t base, uint32_t todo)
    {
        while (todo) {
            const uint32_t first = __builtin_ctz(todo);
            const uint32_t span = __builtin_ctz(~(todo >> first));
            IssueProbe(rows, Slot(rank_, base + first), span);
            rows += span;
            todo &= todo + (1U << first);
        }
    }
    __aicore__ inline void ProbeFour(Token* tok, uint32_t count, uint32_t worker, bool relay)
    {
        uint32_t rows = 0U, tails = 0U;
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        for (uint32_t c = 0; c < 4U; ++c) {
            auto& x = tok[c];
            if (x.index >= count) continue;
            const uint32_t t = worker + x.index * reducers;
            if (!x.active) Open(x, c, relay, t);
            x.probe = rows;
            uint32_t todo = x.remaining & ~x.seen;
            if (hasNic && (todo & x.net & 64U)) {
                DataCopy(mem_[net6Probe + c * 32U], UbxTransport::Tensor(Inbox(t & 63U) + slotBytes - 32U, true), 32U);
                todo ^= 64U;
                ++tails;
            }
            if (hasNic && (todo & x.net)) {
                DataCopy(mem_[netProbe + c * 32U], UbxTransport::Tensor(Inbox(t) + slotBytes - 32U, true), 32U);
                todo ^= 128U;
                ++tails;
            }
            IssueSpans(rows, (relay ? memberBase : 0U) + t * 8U, todo);
            if (x.subtotal && !x.subtotalLength) {
                x.subtotalProbe = rows;
                IssueProbe(rows++, Slot(rank_, subtotalBase + t), 1U);
            }
        }
        if (!rows && tails) UbxTransport::Sync<HardEvent::MTE2_S>(7);
        if (!rows) return;
        UbxTransport::Sync<HardEvent::MTE2_V>(7);
        ReadyLengths(reinterpret_cast<__ubuf__ uint32_t*>(mem_[readyBase].GetPhyAddr()),
                     reinterpret_cast<__ubuf__ uint32_t*>(mem_[flagsBase].GetPhyAddr()), rows, epoch_);
        UbxTransport::Sync<HardEvent::V_S>(7);
    }
    __aicore__ inline uint32_t VerifyExtra(LocalTensor<uint8_t> marks, uint32_t n)
    {
        auto words = marks.ReinterpretCast<uint32_t>();
        for (uint32_t i = 0; i < n - minFrames; ++i) {
            if (words.GetValue(i * 8U + 6U) != epoch_) return 0U;
        }
        return n;
    }
    __aicore__ inline uint32_t CompleteFrames(uint32_t row, uint32_t n)
    {
        constexpr uint32_t prefix = minFrames;
        static_assert(prefix == 12U);
        if (n <= prefix) return n;
        // A longer expert row can be checked while another token still
        // references the last five marks in its cached subtotal probe.
        constexpr uint32_t scratch = netProbe - 5U * 32U;
        static_assert(rawBase + rawLimit <= scratch);
        auto marks = mem_[scratch];
        const uint32_t extra = n - prefix;
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        const auto suffix = Slot(rank_, row) + prefix * 512U;
        DataCopy(marks, UbxTransport::Tensor(suffix + 480U, true),
                 {uint16_t(extra), 1U, 15U, 0U});
        UbxTransport::Sync<HardEvent::MTE2_S>(7);
        return VerifyExtra(marks, n);
    }
    __aicore__ inline Input Load(GM_ADDR addr, uint32_t n, float w)
    {
        const uint32_t lane = inputs_.Acquire();
        DataCopy(mem_[inputBase_ + lane * rxStride], UbxTransport::Tensor(addr, true),
                 hasNic && n >= 18U ? 8192U : n * 512U);
        inputs_.Loaded(lane);
        return {lane, n, w};
    }
    __aicore__ inline Input LoadReady(GM_ADDR start, LocalTensor<float> weights, uint32_t t,
                                      uint32_t k, uint32_t n)
    {
        auto source = hasNic && n >= 18U ? Inbox(NicSlot(t, k)) + (n == 18U ? 512U : 0U) : start + k * rowPitch;
        return Load(source, n, weights.GetValue(k));
    }
    template <bool unit = false, bool last = false>
    __aicore__ inline void Add(Input row, LocalTensor<float> accum, Token& x, uint32_t outputOffset = 0U)
    {
        inputs_.WaitLoaded(row.lane);
        auto packet = mem_[inputBase_ + row.lane * rxStride];
        {
            if (x.first) DecodeAddFused<true, unit>(packet, accum, row.weight, row.frames);
            else DecodeAddFused<false, unit>(packet, accum, row.weight, row.frames);
        }
        x.first = false;
        PipeBarrier<PIPE_V>();
        inputs_.Release(row.lane);
    }
    static_assert(rxSlots == 4U);
    struct ReadyPair { Input a, b; };
    __aicore__ inline ReadyPair LoadPair(uint32_t& prefix, const Token& x, GM_ADDR start,
                                         LocalTensor<float> weights, uint32_t t)
    {
        uint32_t k = __builtin_ctz(prefix);
        prefix &= prefix - 1U;
        const auto a = LoadReady(start, weights, t, k, (x.lengths >> (k * 8U)) & 255U);
        if (!prefix) return {a, {}};
        k = __builtin_ctz(prefix);
        prefix &= prefix - 1U;
        return {a, LoadReady(start, weights, t, k, (x.lengths >> (k * 8U)) & 255U)};
    }
    __aicore__ inline void Add(ReadyPair rows, LocalTensor<float> accum, Token& x, bool ahead = false)
    {
        const auto a = rows.a;
        const auto b = rows.b;
        if (!b.frames || a.frames >= 17U || b.frames >= 17U) {
            Add(a, accum, x);
            if (b.frames) Add(b, accum, x);
            return;
        }
        inputs_.WaitLoaded(a.lane);
        inputs_.WaitLoaded(b.lane);
        auto* pa = reinterpret_cast<__ubuf__ uint8_t*>(mem_[inputBase_ + a.lane * rxStride].GetPhyAddr());
        auto* pb = reinterpret_cast<__ubuf__ uint8_t*>(mem_[inputBase_ + b.lane * rxStride].GetPhyAddr());
        auto* sum = reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr());
        if (x.first) DecodeReadyPair<true>(pa, pb, sum, a.frames, b.frames, a.weight, b.weight);
        else DecodeReadyPair<false>(pa, pb, sum, a.frames, b.frames, a.weight, b.weight);
        x.first = false;
        PipeBarrier<PIPE_V>();
        inputs_.Release(a.lane);
        inputs_.Release(b.lane);
    }
    uint32_t writes_ = 0U;
    uint32_t pendingToken_ = cap;
    __aicore__ inline void SubmitSubtotal()
    {
        if (pendingToken_ == cap) return;
        const uint32_t slot = (writes_ - 1U) & 1U;
        auto packet = mem_[outBase + slot * txStride];
        SendBody(rank_ ^ 8U, subtotalBase + pendingToken_, packet, 6U);
        WaitFlag<HardEvent::V_S>(6);
        const uint32_t frames = EncodeFinish(packet);
        Put(rank_ ^ 8U, subtotalBase + pendingToken_, packet, frames);
        SetFlag<HardEvent::MTE3_V>(slot);
        pendingToken_ = cap;
    }
    template<bool fold = false>
    __aicore__ inline void Finish(LocalTensor<float> accum, uint32_t t, GM_ADDR dest, bool relay, Token& x,
                                  Input last = {})
    {
        if (relay) SubmitSubtotal();
        const uint32_t slot = writes_ & 1U;
        if (writes_ >= 2U) {
            WaitFlag<HardEvent::MTE3_V>(slot);
        }
        auto packet = mem_[inputBase_ + rxSlots * rxStride + slot * txStride];
        if (relay) {
            auto local = mem_[tmp];
            {
                Cast(local.template ReinterpretCast<Pair8Reduce::Element>(), accum, RoundMode::CAST_RINT, width);
                PipeBarrier<PIPE_V>();
            }
            EncodeSubtotal(reinterpret_cast<__ubuf__ uint8_t*>(local.GetPhyAddr()),
                           reinterpret_cast<__ubuf__ uint8_t*>(packet.GetPhyAddr()), epoch_);
            SetFlag<HardEvent::V_S>(6);
            SetFlag<HardEvent::V_MTE3>(6);
            pendingToken_ = t;
        } else {
            {
                Cast(packet.template ReinterpretCast<Pair8Reduce::Element>(), accum, RoundMode::CAST_RINT, width);
            }
            UbxTransport::Sync<HardEvent::V_MTE3>(7);
            DataCopy(UbxTransport::Tensor(dest + uint64_t(t) * 8192U), packet, 8192U);
            if (hasNic && (x.net & 64U))
                DataCopy(UbxTransport::Tensor(Inbox(t & 63U) + slotBytes - 32U, true), mem_[netReset], 32U);
            if (hasNic && (x.net & 128U))
                DataCopy(UbxTransport::Tensor(Inbox(t) + slotBytes - 32U, true), mem_[netReset], 32U);
            SetFlag<HardEvent::MTE3_V>(slot);
        }
        ++writes_;
    }
    __aicore__ inline void ObserveExperts(Token& x, uint32_t c, uint32_t t, bool relay,
                                            LocalTensor<uint32_t> ready)
    {
        uint32_t probe = x.probe;
        for (uint32_t todo = x.remaining & ~x.seen; todo; todo &= todo - 1U) {
            const uint32_t bit = __builtin_ctz(todo);
            uint32_t frames;
            if (hasNic && ((1U << bit) & x.net)) {
                const uint32_t witness = bit == 6U ? net6Probe : netProbe;
                const auto last = mem_[witness + c * 32U].template ReinterpretCast<uint32_t>().GetValue(7U);
                frames = last ? 18U + uint32_t(last == 1U) : 0U;
            } else {
                frames = CompleteFrames((relay ? memberBase : 0U) + t * 8U + bit, ready.GetValue(probe++));
            }
            x.lengths |= uint64_t(frames) << (bit * 8U);
            x.seen |= uint32_t(frames != 0U) << bit;
        }
    }
    template<bool observed = false>
    __aicore__ inline bool Advance(Token& x, uint32_t c, uint32_t t, bool relay, GM_ADDR output,
                                    uint32_t readyOffset = readyBase)
    {
        auto accum = mem_[c * width * 4U].template ReinterpretCast<float>();
        if (!x.active) return true;
        auto ready = mem_[readyOffset].template ReinterpretCast<uint32_t>();
        if (x.subtotal && !x.subtotalLength) {
            x.subtotalLength = ready.GetValue(x.subtotalProbe);
            {
                x.subtotalLength = CompleteFrames(subtotalBase + t, x.subtotalLength);
            }
        }
        if (x.remaining) {
            auto start = Slot(rank_, (relay ? memberBase : 0U) + t * 8U);
            auto weights = mem_[weightBase_ + x.index * 32U].template ReinterpretCast<float>();
            if constexpr (!observed) ObserveExperts(x, c, t, relay, ready);
            // Only take the ready K prefix. An isolated row never waits for a partner.
            const uint32_t missing = x.remaining & ~x.seen;
            uint32_t prefix = x.remaining & ((missing & (0U - missing)) - 1U);
            if (!prefix) {
                return false;
            }
            x.remaining ^= prefix;
            ReadyPair pending = LoadPair(prefix, x, start, weights, t);
            while (prefix) {
                // Both slots of the following pair can fill before this VF retires.
                const auto next = LoadPair(prefix, x, start, weights, t);
                Add(pending, accum, x, true);
                pending = next;
            }
            constexpr bool issued = true;
            // The last DIRECT row is still queued. Enqueue the already
            // observed subtotal in the next slot, never wait for it here.
            if (!x.remaining && x.subtotalLength) {
                const Input partial = Load(Slot(rank_, subtotalBase + t), x.subtotalLength, 1.0f);
                Add(pending, accum, x);
                Add<true>(partial, accum, x);
                x.subtotal = false;
            } else if (issued) Add(pending, accum, x);
            if (x.remaining) {
                return false;
            }
        }
        if (x.subtotal) {
            auto addr = Slot(rank_, subtotalBase + t);
            const uint32_t n = x.subtotalLength;
            if (!n) {
                return false;
            }
            {
                Add<true>(Load(addr, n, 1.0f), accum, x);
            }
        }
        Finish(accum, t, output, relay, x);
        return true;
    }
    __aicore__ inline void AdvanceBatch(Token* tok, uint32_t count, uint32_t worker, bool relay, GM_ADDR output)
    {
        bool again;
        do {
            again = false;
            ProbeFour(tok, count, worker, relay);
            for (uint32_t c = 0; c < 4U; ++c) {
                auto& x = tok[c];
                if (x.index >= count) continue;
                const uint32_t t = worker + x.index * reducers;
                if (Advance(x, c, t, relay, output)) {
                    x.index += 4U;
                    x.active = false;
                }
                again |= x.index < count;
            }
            if (relay) SubmitSubtotal();
        } while (again);
    }
    static constexpr uint32_t routerPitch = 9U * 512U, routerTag = routerPitch - 32U;
    static_assert(rawLimit <= routerTag && routerTag + 32U <= routerPitch);
    __aicore__ inline GM_ADDR RouterInbox(uint32_t rank, uint32_t worker)
    {
        constexpr uint64_t base = uint64_t(subtotalBase + cap) * slotBytes;
        static_assert(base + reducers * routerPitch <= planePitch && (base % 512U) == 0U);
        static_assert(base + reducers * routerPitch <= inbox);
        return Ptr(rank, bank_ + base + worker * routerPitch);
    }
    __aicore__ inline void SourceInputs(GM_ADDR ids, uint32_t worker, uint32_t count, bool publish)
    {
        if (publish && count <= 5U) {
            Duplicate(mem_[rawBase].template ReinterpretCast<uint32_t>(), epoch_, 128U);
            UbxTransport::Sync<HardEvent::V_MTE2>(7);
        }
        DataCopy(mem_[rawBase], UbxTransport::Tensor(ids + worker * 64U),
                 {uint16_t(count), 2U, uint16_t((reducers - 1U) * 2U), 0U});
        DataCopy(mem_[weightBase_], UbxTransport::Tensor(weights_ + worker * 32U),
                 {uint16_t(count), 1U, uint16_t(reducers - 1U), 0U});
        if (publish) {
            auto wire = UbxTransport::Tensor(RouterInbox(rank_ ^ 8U, worker), true);
            UbxTransport::Sync<HardEvent::MTE2_MTE3>(7);
            if (count <= 5U) {
                DataCopy(wire[routerPitch - 512U], mem_[rawBase], 512U);
                UbxTransport::Sync<HardEvent::MTE2_S>(7);
                return;
            }
            DataCopy(wire, mem_[rawBase], count * 96U);
            UbxTransport::Sync<HardEvent::MTE3_S>(7);
            asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
            DataCopy(wire[routerTag], mem_[localState], 32U);
        }
        else {
            UbxTransport::Sync<HardEvent::MTE2_S>(7);
        }
    }
    __aicore__ inline void PairedInputs(uint32_t worker, uint32_t count)
    {
        auto wire = UbxTransport::Tensor(RouterInbox(rank_, worker), true);
        if (count <= 5U) {
            auto local = mem_[rawBase].template ReinterpretCast<uint32_t>();
            do {
                UbxTransport::Sync<HardEvent::S_MTE2>(7);
                DataCopy(mem_[rawBase], wire[routerPitch - 512U], 512U);
                UbxTransport::Sync<HardEvent::MTE2_S>(7);
            } while (local.GetValue(120U) != epoch_);
            return;
        }
        auto tag = mem_[scan].template ReinterpretCast<uint32_t>();
        do {
            UbxTransport::Sync<HardEvent::S_MTE2>(7);
            DataCopy(mem_[scan], wire[routerTag], 32U);
            UbxTransport::Sync<HardEvent::MTE2_S>(7);
        } while (tag.GetValue(0U) != epoch_);
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        DataCopy(mem_[rawBase], wire, count * 96U);
        UbxTransport::Sync<HardEvent::MTE2_S>(7);
    }
    __aicore__ inline void Receive(GM_ADDR routes, GM_ADDR output, uint32_t own, uint32_t peer)
    {
        const uint32_t end = own > reducers ? own - reducers : own;
        const bool helper = core_ < txCores;
        const uint32_t worker = helper ? end + core_ : (core_ - txCores) % reducers;
        const bool relay = !helper && core_ < txCores + reducers;
        const uint32_t bs = relay ? peer : (helper ? own : end);
        if (hasNic && !relay) Duplicate(mem_[netReset].template ReinterpretCast<uint32_t>(), 0U, 8U);
        const uint32_t sourceN = relay ? peer : own;
        if (worker >= sourceN) return;
        const uint32_t sourceRows = 1U + (sourceN - 1U - worker) / reducers;
        weightBase_ = rawBase + sourceRows * 64U;
        if (relay) PairedInputs(worker, sourceRows);
        else SourceInputs(routes, worker, sourceRows, !helper);
        if (worker >= bs) return;
        const uint32_t count = 1U + (bs - 1U - worker) / reducers;
        Token tok[4]{};
        for (uint32_t i = 0; i < 4U; ++i) tok[i].index = i;
        AdvanceBatch(tok, count, worker, relay, output);
        inputs_.Drain();
        for (uint32_t i = 0U; i < 2U && i < writes_; ++i) WaitFlag<HardEvent::MTE3_V>(i);
    }
public:
    __aicore__ inline void Run(GM_ADDR comm, GM_ADDR expert, GM_ADDR dest, GM_ADDR routes, GM_ADDR output,
                               uint32_t own, uint32_t peer, uint32_t high, uint32_t rows,
                               GM_ADDR routerWeights, uint32_t experts)
    {
        comm_ = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(comm);
        rank_ = comm_->rank;
        weights_ = routerWeights;
        halfExperts_ = experts / 2U;
        core_ = GetBlockIdx();
        mem_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, ubBytes);
        auto state = mem_[localState].template ReinterpretCast<uint32_t>();
        const uint64_t mine = control + core_ * 32U;
        epoch_ = state.GetValue(0U) + 1U;
        if (epoch_ == 0U) { Trap(); return; }
        state.SetValue(0U, epoch_);
        bank_ = plane + (epoch_ & 1U) * planePitch;
        UbxTransport::Sync<HardEvent::S_MTE3>(7);
        DataCopy(UbxTransport::Tensor(Ptr(rank_, mine), true), mem_[localState], 32U);
        if (core_ < txCores) {
            if (hasNic && core_ >= mteSenders) SendRoce(expert, dest, rows);
            else Send(expert, dest, rows, high);
            if (core_ < reducers && own > reducers) {
                static_assert(tableBase + rxSlots * rxStride + width * 2U <= flagsBase);
                inputBase_ = tableBase;
                Receive(routes, output, own, peer);
            }
        } else {
            Receive(routes, output, own, peer);
        }
        PipeBarrier<PIPE_ALL>();
    }
};
}
