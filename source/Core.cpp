// Parameter setup, the C kernels and the frame loop.
#include <vector>

#include "Core.h"
#include "Driver.hpp"

namespace frfun7 {

std::string makeParams(const Args & a, Params * p) {
    *p = Params{};
    // 10 bit fixed point
    p->lambda = static_cast<int>(a.lambda * 1024);
    // a block has 16 pixels
    p->threshLuma = static_cast<int>(a.t * 16);
    p->threshChroma = static_cast<int>(a.tuv * 16);
    p->overlapping = (a.p & 1) != 0;
    p->temporal = (a.p & 2) != 0;
    p->adaptiveRadius = (a.p & 4) != 0;
    p->tp1 = a.tp1;
    p->r1 = a.r1;

    if (p->lambda < 0)
        return "lambda cannot be negative";
    if (p->threshLuma < 0 || p->threshChroma < 0)
        return "threshold cannot be negative";
    if (p->r1 != 2 && p->r1 != 3)
        return "r1 (1st pass radius) must be 2 or 3";

    // 1/x in 15 bit fixed point
    for (int i = 1; i < 1024; i++)
        p->invTable[i] = static_cast<int>((1 << 15) / static_cast<double>(i));
    p->invTable[1] = 32767;
    return {};
}

namespace {

const int kRing2Thresh = 16 * 9;
const int kRing3Thresh = 16 * 25;

FRFUN7_INLINE int absInt(int v) {
    return v < 0 ? -v : v;
}

FRFUN7_INLINE int sad4x4(const uint8_t * a, ptrdiff_t pitchA, const uint8_t * b, ptrdiff_t pitchB) {
    int sad = 0;
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            sad += absInt(a[y * pitchA + x] - b[y * pitchB + x]);
    return sad;
}

// Match count and pixel sums of one 4x4 block.
struct BlockAcc {
    int count = 0;
    int sum[16] = {};
};

// Adds the candidate block to the sums if its SAD against the reference is below the threshold; returns the SAD.
FRFUN7_INLINE int check(const uint8_t * ref, ptrdiff_t pitchRef, const uint8_t * cand, ptrdiff_t pitch, int thresh, BlockAcc & acc) {
    const int sad = sad4x4(ref, pitchRef, cand, pitch);
    if (sad < thresh) {
        acc.count++;
        for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++)
                acc.sum[y * 4 + x] += cand[y * pitch + x];
    }
    return sad;
}

// Writes the average of the matched candidates.
FRFUN7_INLINE void storeAverage(uint8_t * dst, ptrdiff_t pitch, const BlockAcc & acc, const int * invTable) {
    const int recip = invTable[acc.count];
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
            dst[y * pitch + x] = static_cast<uint8_t>((((acc.sum[y * 4 + x] * recip) >> 14) + 1) >> 1);
}

// Blends the average of the matched candidates into dst; returns the summed absolute change.
FRFUN7_INLINE int blendAverage(uint8_t * dst, ptrdiff_t pitch, const BlockAcc & acc, const int * invTable, int weight) {
    const int recip = invTable[acc.count];
    const int weightNew = weight & 0xFFFF;
    const int weightOld = weight >> 16;
    int change = 0;
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            int v = (acc.sum[y * 4 + x] * recip + 256) >> 9;
            v = (v * weightNew) >> 16;
            const int old = dst[y * pitch + x];
            v = (v + ((old * weightOld) >> 10) + 16) >> 5;
            dst[y * pitch + x] = static_cast<uint8_t>(v);
            change += absInt(v - old);
        }
    }
    return change;
}

// C kernels, two 4x4 blocks per call.
struct ScalarKernels {
    enum { Blocks = 2 };

    // Smaller SAD of the block against its two diagonal neighbours one row down.
    static FRFUN7_INLINE void deviation(const uint8_t * src, ptrdiff_t pitch, int * dev) {
        for (int b = 0; b < Blocks; b++) {
            const uint8_t * s = src + 4 * b;
            dev[b] = minInt(sad4x4(s, pitch, s + pitch - 1, pitch), sad4x4(s, pitch, s + pitch + 1, pitch));
        }
    }

    static FRFUN7_INLINE void blockSad(const uint8_t * a, ptrdiff_t pitchA, const uint8_t * b, ptrdiff_t pitchB, int * sad) {
        for (int i = 0; i < Blocks; i++)
            sad[i] = sad4x4(a + 4 * i, pitchA, b + 4 * i, pitchB);
    }

    // Average of all candidates within radius R around src that match the reference block.
    template<int R>
    static FRFUN7_INLINE void filter(const uint8_t * ref, ptrdiff_t pitchRef, const uint8_t * src, ptrdiff_t pitch, uint8_t * dst, ptrdiff_t pitchDst,
                                     const int * thresh, const int * invTable) {
        for (int b = 0; b < Blocks; b++) {
            const uint8_t * r = ref + 4 * b;
            const uint8_t * c = src + 4 * b - R * pitch - R;
            BlockAcc acc;
            for (int dy = 0; dy <= 2 * R; dy++)
                for (int dx = 0; dx <= 2 * R; dx++)
                    check(r, pitchRef, c + dy * pitch + dx, pitch, thresh[b], acc);
            storeAverage(dst + 4 * b, pitchDst, acc, invTable);
        }
    }

    // Like filter, but the search grows ring by ring while the summed SAD stays above the ring thresholds.
    template<int R>
    static FRFUN7_INLINE void adaptive(const uint8_t * ref, ptrdiff_t pitchRef, const uint8_t * src, ptrdiff_t pitch, uint8_t * dst, ptrdiff_t pitchDst,
                                       const int * thresh, const int * invTable) {
        for (int b = 0; b < Blocks; b++) {
            const uint8_t * r = ref + 4 * b;
            // the rings are centred on column 3 of this window
            const uint8_t * c = src + 4 * b - R;
            BlockAcc acc;
            int sadSum = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = 2; dx <= 4; dx++)
                    sadSum += check(r, pitchRef, c + dy * pitch + dx, pitch, thresh[b], acc);
            if (sadSum >= kRing2Thresh) {
                for (int dy = -2; dy <= 2; dy++)
                    for (int dx = 1; dx <= 5; dx += (dy == -2 || dy == 2) ? 1 : 4)
                        sadSum += check(r, pitchRef, c + dy * pitch + dx, pitch, thresh[b], acc);
                if (R >= 3 && sadSum >= kRing3Thresh) {
                    for (int dy = -3; dy <= 3; dy++)
                        for (int dx = 0; dx <= 6; dx += (dy == -3 || dy == 3) ? 1 : 6)
                            check(r, pitchRef, c + dy * pitch + dx, pitch, thresh[b], acc);
                }
            }
            storeAverage(dst + 4 * b, pitchDst, acc, invTable);
        }
    }

    // Blends the radius R estimate into dst for the blocks flagged in process.
    template<int R>
    static FRFUN7_INLINE void overlap(const uint8_t * ref, ptrdiff_t pitchRef, const uint8_t * src, ptrdiff_t pitch, uint8_t * dst, ptrdiff_t pitchDst,
                                      const int * thresh, const int * invTable, const int * weight, const int * process) {
        for (int b = 0; b < Blocks; b++) {
            if (!process[b])
                continue;
            const uint8_t * r = ref + 4 * b;
            const uint8_t * c = src + 4 * b - R * pitch - R;
            BlockAcc acc;
            for (int dy = 0; dy <= 2 * R; dy++)
                for (int dx = 0; dx <= 2 * R; dx++)
                    check(r, pitchRef, c + dy * pitch + dx, pitch, thresh[b], acc);
            blendAverage(dst + 4 * b, pitchDst, acc, invTable, weight[b]);
        }
    }

    // Blends the radius 1 estimate into dst; change gets the mean absolute change of each block.
    static FRFUN7_INLINE void diff(const uint8_t * ref, ptrdiff_t pitchRef, const uint8_t * src, ptrdiff_t pitch, uint8_t * dst, ptrdiff_t pitchDst,
                                   const int * thresh, const int * invTable, int weight, int * change) {
        for (int b = 0; b < Blocks; b++) {
            const uint8_t * r = ref + 4 * b;
            const uint8_t * c = src + 4 * b - pitch - 1;
            BlockAcc acc;
            for (int dy = 0; dy <= 2; dy++)
                for (int dx = 0; dx <= 2; dx++)
                    check(r, pitchRef, c + dy * pitch + dx, pitch, thresh[b], acc);
            change[b] = blendAverage(dst + 4 * b, pitchDst, acc, invTable, weight) / 16;
        }
    }
};

}

void processPlaneC(const Params & prm, const PlaneIO & io, int tmax, uint8_t * weights, ptrdiff_t weightStride) {
    processPlane<ScalarKernels, ScalarKernels>(prm, io, tmax, weights, weightStride);
}

Filter::Filter(const Params & p, Isa isa) : prm(p), fn(getPlaneFn(isa)) {}

std::string Filter::checkPlaneSize(int width, int height) const {
    const int minWidth = 2 * prm.r1 + 8, minHeight = 2 * prm.r1 + 4;
    if (width < minWidth || height < minHeight)
        return "every processed plane must be at least " + std::to_string(minWidth) + "x" + std::to_string(minHeight);
    return {};
}

void Filter::processFrame(const PlaneIO * planes, int numPlanes, int frameWidth, int frameHeight) const {
    // One weight per 4x4 block, shared by the planes of the frame.
    const ptrdiff_t weightStride = ((frameWidth / 4) + 31) & ~31;
    std::vector<uint8_t> weights;
    if (prm.overlapping)
        weights.assign(static_cast<size_t>(weightStride) * (frameHeight / 4) + 32, 0);

    for (int plane = 0; plane < numPlanes; plane++) {
        if (processes(plane))
            fn(prm, planes[plane], plane ? prm.threshChroma : prm.threshLuma, weights.data(), weightStride);
    }
}

}
