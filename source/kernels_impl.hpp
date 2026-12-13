// SIMD kernels, compiled once per instruction set: the including file defines FRFUN7_SIMD_SSE2, _SSE41, _AVX2 or _NEON and FRFUN7_PLANE_FN.
#include "Core.h"
#include "Driver.hpp"

#if defined(FRFUN7_SIMD_AVX2)
#include <immintrin.h>
#elif defined(FRFUN7_SIMD_SSE41)
#include <smmintrin.h>
#elif defined(FRFUN7_SIMD_SSE2)
#include <emmintrin.h>
#elif defined(FRFUN7_SIMD_NEON)
#include <arm_neon.h>
#endif

namespace frfun7 {
namespace {

// Operation set types: Row = one pixel row of all blocks, V = four 16 bit values per block, B = one 32 bit value per block, D = V widened to 32 bit for one block of each pair.

#if defined(FRFUN7_SIMD_SSE2) || defined(FRFUN7_SIMD_SSE41) || defined(FRFUN7_SIMD_AVX2)
// Two blocks in 128 bits; B keeps its value in the low half of the block's 64 bits, zero above.
struct OpsSse {
    enum { Blocks = 2 };
    typedef __m128i V;
    typedef __m128i Row;
    typedef __m128i B;
    typedef __m128i D;
    typedef __m128i Mask;
    struct Ref {
        __m128i rows01, rows23;
    };

    static FRFUN7_INLINE Row load(const uint8_t * p) { return _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)); }
    // per block: its 4 pixels of row a, then its 4 pixels of row b
    static FRFUN7_INLINE __m128i rows2(Row a, Row b) { return _mm_unpacklo_epi32(a, b); }
    static FRFUN7_INLINE Ref loadRef(const uint8_t * p, ptrdiff_t pitch) {
        Ref r;
        r.rows01 = rows2(load(p), load(p + pitch));
        r.rows23 = rows2(load(p + 2 * pitch), load(p + 3 * pitch));
        return r;
    }
    // SAD of every 4x4 block against the reference
    static FRFUN7_INLINE B sad4(const Ref & ref, Row r0, Row r1, Row r2, Row r3) {
        return _mm_add_epi32(_mm_sad_epu8(rows2(r0, r1), ref.rows01), _mm_sad_epu8(rows2(r2, r3), ref.rows23));
    }
    // per block: sum of absolute differences of its four values, which are below 256
    static FRFUN7_INLINE B sadWords(V a, V b) { return _mm_sad_epu8(a, b); }

    static FRFUN7_INLINE B zeroB() { return _mm_setzero_si128(); }
    static FRFUN7_INLINE B loadB(const int * v) { return _mm_setr_epi32(v[0], 0, v[1], 0); }
    static FRFUN7_INLINE void getB(B v, int * out) {
        out[0] = _mm_cvtsi128_si32(v);
#if defined(FRFUN7_SIMD_SSE2)
        out[1] = _mm_cvtsi128_si32(_mm_srli_si128(v, 8));
#else
        out[1] = _mm_extract_epi32(v, 2);
#endif
    }
    static FRFUN7_INLINE B addB(B a, B b) { return _mm_add_epi32(a, b); }
    static FRFUN7_INLINE B subB(B a, B b) { return _mm_sub_epi32(a, b); }
    static FRFUN7_INLINE B andB(B a, B b) { return _mm_and_si128(a, b); }
    // all-ones where a > b
    static FRFUN7_INLINE B gtB(B a, B b) { return _mm_cmpgt_epi32(a, b); }
    static FRFUN7_INLINE bool anyB(B m) { return _mm_movemask_epi8(m) != 0; }
    static FRFUN7_INLINE B selectB(B mask, B a, B b) { return select(mask, a, b); }

    // comparison result spread over the block's pixels of a row, and over the block's 16 bit values
    static FRFUN7_INLINE Mask rowMask(B m) { return _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 2, 0, 0)); }
    static FRFUN7_INLINE V blockMask(B m) { return _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 2, 0, 0)); }

    static FRFUN7_INLINE V zero() { return _mm_setzero_si128(); }
    static FRFUN7_INLINE V widen(Row a) {
#if defined(FRFUN7_SIMD_SSE2)
        return _mm_unpacklo_epi8(a, _mm_setzero_si128());
#else
        return _mm_cvtepu8_epi16(a);
#endif
    }
    // sum plus the row's pixels where the mask is set
    static FRFUN7_INLINE V addMasked(V sum, Row row, Mask m) { return _mm_add_epi16(sum, _mm_and_si128(widen(row), m)); }
    // mask ? a : b
    static FRFUN7_INLINE V select(V mask, V a, V b) {
#if defined(FRFUN7_SIMD_SSE2)
        return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
#else
        return _mm_blendv_epi8(b, a, mask);
#endif
    }
    static FRFUN7_INLINE V splat16(int v) { return _mm_set1_epi16(static_cast<short>(v)); }
    // per block: v[block] in all four values
    static FRFUN7_INLINE V blockSplat16(const int * v) {
        return _mm_unpacklo_epi64(_mm_set1_epi16(static_cast<short>(v[0])), _mm_set1_epi16(static_cast<short>(v[1])));
    }
    template<int N> static FRFUN7_INLINE V shl16(V v) { return _mm_slli_epi16(v, N); }
    template<int N> static FRFUN7_INLINE V shr16(V v) { return _mm_srli_epi16(v, N); }
    // upper half of the 16 bit products, unsigned and signed
    static FRFUN7_INLINE V mulhiU16(V a, V b) { return _mm_mulhi_epu16(a, b); }
    static FRFUN7_INLINE V mulhiS16(V a, V b) { return _mm_mulhi_epi16(a, b); }
    static FRFUN7_INLINE V addsU16(V a, V b) { return _mm_adds_epu16(a, b); }

    // v[half] of every block pair
    static FRFUN7_INLINE D pairSplat32(const int * v, int half) { return _mm_set1_epi32(v[half]); }
    // (((sums * recip + 256) >> 9) * weight) >> 16 for block half (0 or 1) of every pair
    static FRFUN7_INLINE D scaleHalf(V sums, int half, D recip, D weight) {
        const __m128i round = _mm_set1_epi16(256);
        const __m128i s = half ? _mm_unpackhi_epi16(sums, round) : _mm_unpacklo_epi16(sums, round);
        const __m128i scaled = _mm_srli_epi32(_mm_madd_epi16(s, _mm_add_epi32(recip, _mm_set1_epi32(1 << 16))), 9);
        return _mm_mulhi_epi16(scaled, weight);
    }
    // both halves back to one row of 16 bit values
    static FRFUN7_INLINE V pack32(D lo, D hi) { return _mm_packs_epi32(lo, hi); }
    // 16 bit values to pixels with unsigned saturation
    static FRFUN7_INLINE void store(uint8_t * p, V v) { _mm_storel_epi64(reinterpret_cast<__m128i *>(p), _mm_packus_epi16(v, v)); }
};
#endif

#if defined(FRFUN7_SIMD_AVX2)
// Four blocks in 256 bits: two adjacent block pairs, one per 128 bit lane, each laid out as in OpsSse.
struct OpsAvx2 {
    enum { Blocks = 4 };
    typedef __m256i V;
    typedef __m128i Row;
    typedef __m256i B;
    typedef __m256i D;
    typedef __m256i Mask;
    struct Ref {
        __m256i rows01, rows23;
    };

    static FRFUN7_INLINE Row load(const uint8_t * p) { return _mm_loadu_si128(reinterpret_cast<const __m128i *>(p)); }
    static FRFUN7_INLINE __m256i rows2(Row a, Row b) {
        return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi32(a, b)), _mm_unpackhi_epi32(a, b), 1);
    }
    static FRFUN7_INLINE Ref loadRef(const uint8_t * p, ptrdiff_t pitch) {
        Ref r;
        r.rows01 = rows2(load(p), load(p + pitch));
        r.rows23 = rows2(load(p + 2 * pitch), load(p + 3 * pitch));
        return r;
    }
    static FRFUN7_INLINE B sad4(const Ref & ref, Row r0, Row r1, Row r2, Row r3) {
        return _mm256_add_epi32(_mm256_sad_epu8(rows2(r0, r1), ref.rows01), _mm256_sad_epu8(rows2(r2, r3), ref.rows23));
    }
    static FRFUN7_INLINE B sadWords(V a, V b) { return _mm256_sad_epu8(a, b); }

    static FRFUN7_INLINE B zeroB() { return _mm256_setzero_si256(); }
    static FRFUN7_INLINE B loadB(const int * v) { return _mm256_setr_epi32(v[0], 0, v[1], 0, v[2], 0, v[3], 0); }
    static FRFUN7_INLINE void getB(B v, int * out) {
        const __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v, 1);
        out[0] = _mm_cvtsi128_si32(lo);
        out[1] = _mm_extract_epi32(lo, 2);
        out[2] = _mm_cvtsi128_si32(hi);
        out[3] = _mm_extract_epi32(hi, 2);
    }
    static FRFUN7_INLINE B addB(B a, B b) { return _mm256_add_epi32(a, b); }
    static FRFUN7_INLINE B subB(B a, B b) { return _mm256_sub_epi32(a, b); }
    static FRFUN7_INLINE B andB(B a, B b) { return _mm256_and_si256(a, b); }
    static FRFUN7_INLINE B gtB(B a, B b) { return _mm256_cmpgt_epi32(a, b); }
    static FRFUN7_INLINE bool anyB(B m) { return _mm256_movemask_epi8(m) != 0; }
    static FRFUN7_INLINE B selectB(B mask, B a, B b) { return select(mask, a, b); }

    static FRFUN7_INLINE Mask rowMask(B m) { return _mm256_shuffle_epi32(m, _MM_SHUFFLE(2, 2, 0, 0)); }
    static FRFUN7_INLINE V blockMask(B m) { return _mm256_shuffle_epi32(m, _MM_SHUFFLE(2, 2, 0, 0)); }

    static FRFUN7_INLINE V zero() { return _mm256_setzero_si256(); }
    static FRFUN7_INLINE V widen(Row a) { return _mm256_cvtepu8_epi16(a); }
    static FRFUN7_INLINE V addMasked(V sum, Row row, Mask m) { return _mm256_add_epi16(sum, _mm256_and_si256(widen(row), m)); }
    static FRFUN7_INLINE V select(V mask, V a, V b) { return _mm256_blendv_epi8(b, a, mask); }
    static FRFUN7_INLINE V splat16(int v) { return _mm256_set1_epi16(static_cast<short>(v)); }
    static FRFUN7_INLINE V blockSplat16(const int * v) {
        const __m128i lo = _mm_unpacklo_epi64(_mm_set1_epi16(static_cast<short>(v[0])), _mm_set1_epi16(static_cast<short>(v[1])));
        const __m128i hi = _mm_unpacklo_epi64(_mm_set1_epi16(static_cast<short>(v[2])), _mm_set1_epi16(static_cast<short>(v[3])));
        return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    }
    template<int N> static FRFUN7_INLINE V shl16(V v) { return _mm256_slli_epi16(v, N); }
    template<int N> static FRFUN7_INLINE V shr16(V v) { return _mm256_srli_epi16(v, N); }
    static FRFUN7_INLINE V mulhiU16(V a, V b) { return _mm256_mulhi_epu16(a, b); }
    static FRFUN7_INLINE V mulhiS16(V a, V b) { return _mm256_mulhi_epi16(a, b); }
    static FRFUN7_INLINE V addsU16(V a, V b) { return _mm256_adds_epu16(a, b); }

    static FRFUN7_INLINE D pairSplat32(const int * v, int half) {
        return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32(v[half])), _mm_set1_epi32(v[2 + half]), 1);
    }
    static FRFUN7_INLINE D scaleHalf(V sums, int half, D recip, D weight) {
        const __m256i round = _mm256_set1_epi16(256);
        const __m256i s = half ? _mm256_unpackhi_epi16(sums, round) : _mm256_unpacklo_epi16(sums, round);
        const __m256i scaled = _mm256_srli_epi32(_mm256_madd_epi16(s, _mm256_add_epi32(recip, _mm256_set1_epi32(1 << 16))), 9);
        return _mm256_mulhi_epi16(scaled, weight);
    }
    static FRFUN7_INLINE V pack32(D lo, D hi) { return _mm256_packs_epi32(lo, hi); }
    static FRFUN7_INLINE void store(uint8_t * p, V v) {
        const __m256i bytes = _mm256_permute4x64_epi64(_mm256_packus_epi16(v, v), _MM_SHUFFLE(3, 1, 2, 0));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(p), _mm256_castsi256_si128(bytes));
    }
};
#endif

#if defined(FRFUN7_SIMD_NEON)
// Two blocks in 128 bits.
struct OpsNeon {
    enum { Blocks = 2 };
    typedef uint16x8_t V;
    typedef uint8x8_t Row;
    typedef uint32x2_t B;
    typedef uint32x4_t D;
    typedef uint8x8_t Mask;
    struct Ref {
        uint8x16_t rows01, rows23;
    };

    static FRFUN7_INLINE Row load(const uint8_t * p) { return vld1_u8(p); }
    static FRFUN7_INLINE Ref loadRef(const uint8_t * p, ptrdiff_t pitch) {
        Ref r;
        r.rows01 = vcombine_u8(load(p), load(p + pitch));
        r.rows23 = vcombine_u8(load(p + 2 * pitch), load(p + 3 * pitch));
        return r;
    }
    static FRFUN7_INLINE B sad4(const Ref & ref, Row r0, Row r1, Row r2, Row r3) {
        const uint8x16_t d01 = vabdq_u8(vcombine_u8(r0, r1), ref.rows01);
        const uint8x16_t d23 = vabdq_u8(vcombine_u8(r2, r3), ref.rows23);
        // per row pair and block, then both row pairs added
        const uint32x4_t s = vpaddlq_u16(vpadalq_u8(vpaddlq_u8(d01), d23));
        return vadd_u32(vget_low_u32(s), vget_high_u32(s));
    }
    static FRFUN7_INLINE B sadWords(V a, V b) {
        const uint32x4_t s = vpaddlq_u16(vabdq_u16(a, b));
        return vpadd_u32(vget_low_u32(s), vget_high_u32(s));
    }

    static FRFUN7_INLINE B zeroB() { return vdup_n_u32(0); }
    static FRFUN7_INLINE B loadB(const int * v) { return vreinterpret_u32_s32(vld1_s32(v)); }
    static FRFUN7_INLINE void getB(B v, int * out) { vst1_s32(out, vreinterpret_s32_u32(v)); }
    static FRFUN7_INLINE B addB(B a, B b) { return vadd_u32(a, b); }
    static FRFUN7_INLINE B subB(B a, B b) { return vsub_u32(a, b); }
    static FRFUN7_INLINE B andB(B a, B b) { return vand_u32(a, b); }
    static FRFUN7_INLINE B gtB(B a, B b) { return vcgt_s32(vreinterpret_s32_u32(a), vreinterpret_s32_u32(b)); }
    static FRFUN7_INLINE bool anyB(B m) { return vget_lane_u64(vreinterpret_u64_u32(m), 0) != 0; }
    static FRFUN7_INLINE B selectB(B mask, B a, B b) { return vbsl_u32(mask, a, b); }

    static FRFUN7_INLINE Mask rowMask(B m) { return vreinterpret_u8_u32(m); }
    static FRFUN7_INLINE V blockMask(B m) { return vreinterpretq_u16_s64(vmovl_s32(vreinterpret_s32_u32(m))); }

    static FRFUN7_INLINE V zero() { return vdupq_n_u16(0); }
    static FRFUN7_INLINE V widen(Row a) { return vmovl_u8(a); }
    static FRFUN7_INLINE V addMasked(V sum, Row row, Mask m) { return vaddw_u8(sum, vand_u8(row, m)); }
    static FRFUN7_INLINE V select(V mask, V a, V b) { return vbslq_u16(mask, a, b); }
    static FRFUN7_INLINE V splat16(int v) { return vdupq_n_u16(static_cast<uint16_t>(v)); }
    static FRFUN7_INLINE V blockSplat16(const int * v) {
        return vcombine_u16(vdup_n_u16(static_cast<uint16_t>(v[0])), vdup_n_u16(static_cast<uint16_t>(v[1])));
    }
    template<int N> static FRFUN7_INLINE V shl16(V v) { return vshlq_n_u16(v, N); }
    template<int N> static FRFUN7_INLINE V shr16(V v) { return vshrq_n_u16(v, N); }
    static FRFUN7_INLINE V mulhiU16(V a, V b) {
        const uint32x4_t lo = vmull_u16(vget_low_u16(a), vget_low_u16(b));
        const uint32x4_t hi = vmull_high_u16(a, b);
        return vuzp2q_u16(vreinterpretq_u16_u32(lo), vreinterpretq_u16_u32(hi));
    }
    static FRFUN7_INLINE V mulhiS16(V a, V b) {
        const int16x8_t sa = vreinterpretq_s16_u16(a), sb = vreinterpretq_s16_u16(b);
        const int32x4_t lo = vmull_s16(vget_low_s16(sa), vget_low_s16(sb));
        const int32x4_t hi = vmull_high_s16(sa, sb);
        return vreinterpretq_u16_s16(vuzp2q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi)));
    }
    static FRFUN7_INLINE V addsU16(V a, V b) { return vqaddq_u16(a, b); }

    static FRFUN7_INLINE D pairSplat32(const int * v, int half) { return vdupq_n_u32(static_cast<uint32_t>(v[half])); }
    static FRFUN7_INLINE D scaleHalf(V sums, int half, D recip, D weight) {
        const uint16x4_t s = half ? vget_high_u16(sums) : vget_low_u16(sums);
        const uint32x4_t scaled = vshrq_n_u32(vmlaq_u32(vdupq_n_u32(256), vmovl_u16(s), recip), 9);
        return vshrq_n_u32(vmulq_u32(scaled, weight), 16);
    }
    static FRFUN7_INLINE V pack32(D lo, D hi) { return vcombine_u16(vqmovn_u32(lo), vqmovn_u32(hi)); }
    static FRFUN7_INLINE void store(uint8_t * p, V v) { vst1_u8(p, vqmovun_s16(vreinterpretq_s16_u16(v))); }
};
#endif

const int kRing2Thresh = 16 * 9;
const int kRing3Thresh = 16 * 25;

// Kernels for Ops::Blocks adjacent 4x4 blocks per call.
template<class Ops>
struct SimdKernels {
    enum { Blocks = Ops::Blocks };
    typedef typename Ops::V V;
    typedef typename Ops::Row Row;
    typedef typename Ops::B B;
    typedef typename Ops::D D;
    typedef typename Ops::Mask Mask;
    typedef typename Ops::Ref Ref;

    // Match counts and pixel sums of all blocks.
    struct Acc {
        B count;
        V sum[4];
    };

    static FRFUN7_INLINE Acc zeroAcc() {
        Acc a;
        a.count = Ops::zeroB();
        a.sum[0] = a.sum[1] = a.sum[2] = a.sum[3] = Ops::zero();
        return a;
    }

    static FRFUN7_INLINE B sadAt(const Ref & ref, const uint8_t * cand, ptrdiff_t pitch) {
        return Ops::sad4(ref, Ops::load(cand), Ops::load(cand + pitch), Ops::load(cand + 2 * pitch), Ops::load(cand + 3 * pitch));
    }

    // Adds the candidate blocks to the sums where their SAD against the reference is below the threshold; returns the SADs.
    static FRFUN7_INLINE B check(const Ref & ref, const uint8_t * cand, ptrdiff_t pitch, B thresh, Acc & acc) {
        const Row r0 = Ops::load(cand), r1 = Ops::load(cand + pitch), r2 = Ops::load(cand + 2 * pitch), r3 = Ops::load(cand + 3 * pitch);
        const B sad = Ops::sad4(ref, r0, r1, r2, r3);
        const B match = Ops::gtB(thresh, sad);
        // a match is all-ones, i.e. -1
        acc.count = Ops::subB(acc.count, match);
        const Mask m = Ops::rowMask(match);
        acc.sum[0] = Ops::addMasked(acc.sum[0], r0, m);
        acc.sum[1] = Ops::addMasked(acc.sum[1], r1, m);
        acc.sum[2] = Ops::addMasked(acc.sum[2], r2, m);
        acc.sum[3] = Ops::addMasked(acc.sum[3], r3, m);
        return sad;
    }

    static FRFUN7_INLINE Acc selectAcc(B mask, const Acc & a, const Acc & b) {
        const V m = Ops::blockMask(mask);
        Acc r;
        r.count = Ops::selectB(mask, a.count, b.count);
        for (int i = 0; i < 4; i++)
            r.sum[i] = Ops::select(m, a.sum[i], b.sum[i]);
        return r;
    }

    static FRFUN7_INLINE void reciprocals(const Acc & acc, const int * invTable, int * recip) {
        int count[Blocks];
        Ops::getB(acc.count, count);
        for (int b = 0; b < Blocks; b++)
            recip[b] = invTable[count[b]];
    }

    // Writes the average of the matched candidates.
    static FRFUN7_INLINE void storeAverage(uint8_t * dst, ptrdiff_t pitch, const Acc & acc, const int * invTable) {
        int recip[Blocks];
        reciprocals(acc, invTable, recip);
        const V scale = Ops::blockSplat16(recip);
        const V one = Ops::splat16(1);
        for (int y = 0; y < 4; y++) {
            V v = Ops::mulhiU16(Ops::template shl16<2>(acc.sum[y]), scale);
            v = Ops::template shr16<1>(Ops::addsU16(v, one));
            Ops::store(dst + y * pitch, v);
        }
    }

    // Blends the average of the matched candidates into dst where mask is set; returns the summed absolute change per block.
    static FRFUN7_INLINE B blendAverage(uint8_t * dst, ptrdiff_t pitch, const Acc & acc, const int * invTable, const int * weight, V mask) {
        int recip[Blocks], weightNew[Blocks], weightOld[Blocks];
        reciprocals(acc, invTable, recip);
        for (int b = 0; b < Blocks; b++) {
            weightNew[b] = weight[b] & 0xFFFF;
            weightOld[b] = weight[b] >> 16;
        }
        const D recip0 = Ops::pairSplat32(recip, 0), recip1 = Ops::pairSplat32(recip, 1);
        const D new0 = Ops::pairSplat32(weightNew, 0), new1 = Ops::pairSplat32(weightNew, 1);
        const V old = Ops::blockSplat16(weightOld);
        const V round = Ops::splat16(16);
        B change = Ops::zeroB();
        for (int y = 0; y < 4; y++) {
            V v = Ops::pack32(Ops::scaleHalf(acc.sum[y], 0, recip0, new0), Ops::scaleHalf(acc.sum[y], 1, recip1, new1));
            const V before = Ops::widen(Ops::load(dst + y * pitch));
            v = Ops::addsU16(v, Ops::mulhiS16(Ops::template shl16<6>(before), old));
            v = Ops::template shr16<5>(Ops::addsU16(v, round));
            v = Ops::select(mask, v, before);
            Ops::store(dst + y * pitch, v);
            change = Ops::addB(change, Ops::sadWords(v, before));
        }
        return change;
    }

    // Smaller SAD of every block against its two diagonal neighbours one row down.
    static FRFUN7_INLINE void deviation(const uint8_t * src, ptrdiff_t pitch, int * dev) {
        const Ref ref = Ops::loadRef(src, pitch);
        int a[Blocks], b[Blocks];
        Ops::getB(sadAt(ref, src + pitch - 1, pitch), a);
        Ops::getB(sadAt(ref, src + pitch + 1, pitch), b);
        for (int i = 0; i < Blocks; i++)
            dev[i] = minInt(a[i], b[i]);
    }

    static FRFUN7_INLINE void blockSad(const uint8_t * a, ptrdiff_t pitchA, const uint8_t * b, ptrdiff_t pitchB, int * sad) {
        Ops::getB(sadAt(Ops::loadRef(a, pitchA), b, pitchB), sad);
    }

    // Average of all candidates within radius R around src that match the reference block.
    template<int R>
    static FRFUN7_INLINE void filter(const uint8_t * ref, ptrdiff_t pitchRef, const uint8_t * src, ptrdiff_t pitch, uint8_t * dst, ptrdiff_t pitchDst,
                                     const int * thresh, const int * invTable) {
        const Ref r = Ops::loadRef(ref, pitchRef);
        const B t = Ops::loadB(thresh);
        const uint8_t * c = src - R * pitch - R;
        Acc acc = zeroAcc();
        for (int dy = 0; dy <= 2 * R; dy++)
            for (int dx = 0; dx <= 2 * R; dx++)
                check(r, c + dy * pitch + dx, pitch, t, acc);
        storeAverage(dst, pitchDst, acc, invTable);
    }

    // Like filter, but the search grows ring by ring while the summed SAD stays above the ring thresholds.
    template<int R>
    static FRFUN7_INLINE void adaptive(const uint8_t * ref, ptrdiff_t pitchRef, const uint8_t * src, ptrdiff_t pitch, uint8_t * dst, ptrdiff_t pitchDst,
                                       const int * thresh, const int * invTable) {
        const Ref r = Ops::loadRef(ref, pitchRef);
        const B t = Ops::loadB(thresh);
        // the rings are centred on column 3 of this window
        const uint8_t * c = src - R;
        Acc acc = zeroAcc();
        B sadSum = Ops::zeroB();
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = 2; dx <= 4; dx++)
                sadSum = Ops::addB(sadSum, check(r, c + dy * pitch + dx, pitch, t, acc));

        // sum >= limit as sum > limit - 1
        int limit[Blocks];
        for (int b = 0; b < Blocks; b++)
            limit[b] = kRing2Thresh - 1;
        B grow = Ops::gtB(sadSum, Ops::loadB(limit));
        if (Ops::anyB(grow)) {
            Acc wide = acc;
            for (int dy = -2; dy <= 2; dy++)
                for (int dx = 1; dx <= 5; dx += (dy == -2 || dy == 2) ? 1 : 4)
                    sadSum = Ops::addB(sadSum, check(r, c + dy * pitch + dx, pitch, t, wide));
            acc = selectAcc(grow, wide, acc);
            sadSum = Ops::andB(sadSum, grow);

            if (R >= 3) {
                for (int b = 0; b < Blocks; b++)
                    limit[b] = kRing3Thresh - 1;
                grow = Ops::gtB(sadSum, Ops::loadB(limit));
                if (Ops::anyB(grow)) {
                    wide = acc;
                    for (int dy = -3; dy <= 3; dy++)
                        for (int dx = 0; dx <= 6; dx += (dy == -3 || dy == 3) ? 1 : 6)
                            check(r, c + dy * pitch + dx, pitch, t, wide);
                    acc = selectAcc(grow, wide, acc);
                }
            }
        }
        storeAverage(dst, pitchDst, acc, invTable);
    }

    // Blends the radius R estimate into dst for the blocks flagged in process.
    template<int R>
    static FRFUN7_INLINE void overlap(const uint8_t * ref, ptrdiff_t pitchRef, const uint8_t * src, ptrdiff_t pitch, uint8_t * dst, ptrdiff_t pitchDst,
                                      const int * thresh, const int * invTable, const int * weight, const int * process) {
        const Ref r = Ops::loadRef(ref, pitchRef);
        const B t = Ops::loadB(thresh);
        const uint8_t * c = src - R * pitch - R;
        Acc acc = zeroAcc();
        for (int dy = 0; dy <= 2 * R; dy++)
            for (int dx = 0; dx <= 2 * R; dx++)
                check(r, c + dy * pitch + dx, pitch, t, acc);
        int mask[Blocks];
        for (int b = 0; b < Blocks; b++)
            mask[b] = process[b] ? -1 : 0;
        blendAverage(dst, pitchDst, acc, invTable, weight, Ops::blockSplat16(mask));
    }

    // Blends the radius 1 estimate into dst; change gets the mean absolute change of each block.
    static FRFUN7_INLINE void diff(const uint8_t * ref, ptrdiff_t pitchRef, const uint8_t * src, ptrdiff_t pitch, uint8_t * dst, ptrdiff_t pitchDst,
                                   const int * thresh, const int * invTable, int weight, int * change) {
        const Ref r = Ops::loadRef(ref, pitchRef);
        const B t = Ops::loadB(thresh);
        const uint8_t * c = src - pitch - 1;
        Acc acc = zeroAcc();
        for (int dy = 0; dy <= 2; dy++)
            for (int dx = 0; dx <= 2; dx++)
                check(r, c + dy * pitch + dx, pitch, t, acc);
        int weights[Blocks];
        for (int b = 0; b < Blocks; b++)
            weights[b] = weight;
        Ops::getB(blendAverage(dst, pitchDst, acc, invTable, weights, Ops::splat16(-1)), change);
        for (int b = 0; b < Blocks; b++)
            change[b] >>= 4;
    }
};

}

void FRFUN7_PLANE_FN(const Params & prm, const PlaneIO & io, int tmax, uint8_t * weights, ptrdiff_t weightStride) {
#if defined(FRFUN7_SIMD_AVX2)
    processPlane<SimdKernels<OpsSse>, SimdKernels<OpsAvx2>>(prm, io, tmax, weights, weightStride);
#elif defined(FRFUN7_SIMD_NEON)
    processPlane<SimdKernels<OpsNeon>, SimdKernels<OpsNeon>>(prm, io, tmax, weights, weightStride);
#else
    processPlane<SimdKernels<OpsSse>, SimdKernels<OpsSse>>(prm, io, tmax, weights, weightStride);
#endif
}

}
