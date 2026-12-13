// Plane loops shared by all instruction sets; included by every kernel translation unit, which supplies the kernel sets.
#ifndef FRFUN7_DRIVER_HPP_
#define FRFUN7_DRIVER_HPP_

#include "Core.h"

#if defined(_MSC_VER)
#define FRFUN7_INLINE __forceinline
#else
#define FRFUN7_INLINE inline __attribute__((always_inline))
#endif

namespace frfun7 {
namespace {

// Blend weights for the k-th overlapping estimate: old share in the upper 16 bits, new share in the lower 16 bits.
FRFUN7_INLINE int blendWeight(int k) {
    const int a = (k * (1 << 15)) / (k + 1);
    const int b = (1 << 15) / (k + 1);
    return (a << 16) | b;
}

FRFUN7_INLINE int minInt(int a, int b) {
    return a < b ? a : b;
}

// Matching threshold of each block from its local deviation.
template<int N>
FRFUN7_INLINE void makeThresholds(const int * dev, int lambda, int tmax, int * thresh) {
    for (int i = 0; i < N; i++) {
        int t = (dev[i] * lambda) >> 10;
        t = t > tmax ? tmax : t;
        thresh[i] = t < 1 ? 1 : t;
    }
}

template<int N>
FRFUN7_INLINE bool anySet(const int * flags) {
    int any = 0;
    for (int i = 0; i < N; i++)
        any |= flags[i];
    return any != 0;
}

template<int N>
FRFUN7_INLINE void copyBlocks(const uint8_t * src, ptrdiff_t srcPitch, uint8_t * dst, ptrdiff_t dstPitch) {
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4 * N; x++)
            dst[y * dstPitch + x] = src[y * srcPitch + x];
}

// First pass for K::Blocks adjacent 4x4 blocks: output block at (bx, by), search window centred on (sx, sy).
template<class K, int R>
FRFUN7_INLINE void firstPassBlocks(const Params & prm, const PlaneIO & io, int tmax, int sx, int sy, int bx, int by, bool adapt) {
    enum { N = K::Blocks };
    const uint8_t * srcS = io.src + io.srcStride * sy + sx;
    const uint8_t * srcB = io.src + io.srcStride * by + bx;
    uint8_t * dstB = io.dst + io.dstStride * by + bx;

    int dev[N], thresh[N];
    K::deviation(srcS, io.srcStride, dev);

    if (prm.temporal) {
        const uint8_t * prevS = io.prev + io.prevStride * sy + sx;
        const uint8_t * nextS = io.next + io.nextStride * sy + sx;
        uint8_t * dstS = io.dst + io.dstStride * sy + sx;
        int devPrev[N], devNext[N];
        K::blockSad(srcS, io.srcStride, prevS, io.prevStride, devPrev);
        K::blockSad(srcS, io.srcStride, nextS, io.nextStride, devNext);
        for (int i = 0; i < N; i++)
            dev[i] = minInt(minInt(dev[i], devNext[i]), devPrev[i]);
        makeThresholds<N>(dev, prm.lambda, tmax, thresh);

        // The spatial estimate of the temporal mode is the source block itself.
        copyBlocks<N>(srcB, io.srcStride, dstB, io.dstStride);

        // The estimate from each neighbouring frame is blended in where that frame is close enough.
        int process[N], weight[N], k[N];
        for (int i = 0; i < N; i++) {
            process[i] = devPrev[i] < thresh[i];
            k[i] = 1;
        }
        if (anySet<N>(process)) {
            for (int i = 0; i < N; i++)
                weight[i] = blendWeight(k[i]);
            K::template overlap<R>(srcS, io.srcStride, prevS, io.prevStride, dstS, io.dstStride, thresh, prm.invTable, weight, process);
            for (int i = 0; i < N; i++)
                k[i] += process[i];
        }
        for (int i = 0; i < N; i++)
            process[i] = devNext[i] < thresh[i];
        if (anySet<N>(process)) {
            for (int i = 0; i < N; i++)
                weight[i] = blendWeight(k[i]);
            K::template overlap<R>(srcS, io.srcStride, nextS, io.nextStride, dstS, io.dstStride, thresh, prm.invTable, weight, process);
        }
    } else {
        makeThresholds<N>(dev, prm.lambda, tmax, thresh);
        if (adapt)
            K::template adaptive<R>(srcB, io.srcStride, srcS, io.srcStride, dstB, io.dstStride, thresh, prm.invTable);
        else
            K::template filter<R>(srcB, io.srcStride, srcS, io.srcStride, dstB, io.dstStride, thresh, prm.invTable);
    }
}

// K1 handles one pair of blocks, KB a batch of adjacent pairs (the same type as K1 if the instruction set has no batch).
template<class K1, class KB, int R>
void firstPass(const Params & prm, const PlaneIO & io, int tmax) {
    const int B = 4;
    const int W = K1::Blocks * B;
    const int WB = KB::Blocks * B;
    const int dimX = io.width, dimY = io.height;

    for (int y = 0; y < dimY + B - 1; y += B) {
        int sy = y, by = y;
        if (sy < R) sy = R;
        if (sy > dimY - R - B) sy = dimY - R - B;
        if (by > dimY - B) by = dimY - B;

        int x = 0;
        while (x < dimX + B - 1) {
            // A batch needs all its pairs unclamped, so that source, reference and output blocks are adjacent.
            if (WB > W && x >= R && x + WB <= dimX - R) {
                firstPassBlocks<KB, R>(prm, io, tmax, x, sy, x, by, prm.adaptiveRadius && sy == y);
                x += WB;
                continue;
            }
            int sx = x, bx = x;
            if (sx < R) sx = R;
            if (sx > dimX - R - W) sx = dimX - R - W;
            if (bx > dimX - W) bx = dimX - W;
            firstPassBlocks<K1, R>(prm, io, tmax, sx, sy, bx, by, prm.adaptiveRadius && sx == x && sy == y);
            x += W;
        }
    }
}

// Second estimate at (x, y) offset by (2, 2); stores how much each block changed in the weight plane.
template<class K>
FRFUN7_INLINE void diffBlocks(const Params & prm, const PlaneIO & io, int tmax, int x, int y, int sx, int sy, uint8_t * weights) {
    enum { N = K::Blocks };
    const uint8_t * srcS = io.src + io.srcStride * sy + sx;
    const uint8_t * srcXY = io.src + io.srcStride * y + x;
    uint8_t * dst = io.dst + io.dstStride * y + x;

    int dev[N], thresh[N], change[N];
    K::deviation(srcS, io.srcStride, dev);
    makeThresholds<N>(dev, prm.lambda, tmax, thresh);
    K::diff(srcXY, io.srcStride, srcS, io.srcStride, dst, io.dstStride, thresh, prm.invTable, blendWeight(1), change);
    for (int i = 0; i < N; i++)
        weights[i] = static_cast<uint8_t>(change[i] < 0 ? 0 : change[i] > 255 ? 255 : change[i]);
}

// k-th further estimate at (x, y) for the blocks whose weight reaches tp1.
template<class K>
FRFUN7_INLINE void overlapBlocks(const Params & prm, const PlaneIO & io, int tmax, int x, int y, int sx, int sy, int k, const uint8_t * weights) {
    enum { N = K::Blocks };
    int process[N];
    for (int i = 0; i < N; i++)
        process[i] = weights[i] >= prm.tp1;
    if (!anySet<N>(process))
        return;

    const uint8_t * srcS = io.src + io.srcStride * sy + sx;
    const uint8_t * srcXY = io.src + io.srcStride * y + x;
    uint8_t * dst = io.dst + io.dstStride * y + x;

    int dev[N], thresh[N], weight[N];
    K::deviation(srcS, io.srcStride, dev);
    makeThresholds<N>(dev, prm.lambda, tmax, thresh);
    for (int i = 0; i < N; i++)
        weight[i] = blendWeight(k);
    K::template overlap<2>(srcXY, io.srcStride, srcS, io.srcStride, dst, io.dstStride, thresh, prm.invTable, weight, process);
}

// Blends up to nine estimates from shifted block grids into the first pass result.
template<class K1, class KB>
void overlappingPass(const Params & prm, const PlaneIO & io, int tmax, uint8_t * weights, ptrdiff_t weightStride) {
    const int B = 4;
    const int W = K1::Blocks * B;
    const int WB = KB::Blocks * B;
    const int dimX = io.width, dimY = io.height;

    for (int y = 2; y < dimY - B; y += B) {
        const int R = 1;
        int sy = y;
        if (sy < R) sy = R;
        if (sy > dimY - R - B) sy = dimY - R - B;
        uint8_t * w = weights + weightStride * (y / 4);

        int x = 2;
        while (x < dimX - W) {
            if (WB > W && x + WB - W < dimX - W) {
                diffBlocks<KB>(prm, io, tmax, x, y, x, sy, w + x / 4);
                x += WB;
                continue;
            }
            int sx = x;
            if (sx < R) sx = R;
            if (sx > dimX - R - B) sx = dimX - R - W;
            diffBlocks<K1>(prm, io, tmax, x, y, sx, sy, w + x / 4);
            x += W;
        }
    }

    for (int k = 1; k < 9; k++) {
        const int R = 2;
        for (int y = (k / 3) + 1; y < dimY - B; y += B) {
            int sy = y;
            if (sy < R) sy = R;
            if (sy > dimY - R - B) sy = dimY - R - B;
            const uint8_t * w = weights + weightStride * (y / 4);

            int x = (k % 3) + 1;
            while (x < dimX - W) {
                if (WB > W && x >= R && x + WB - W < dimX - W) {
                    overlapBlocks<KB>(prm, io, tmax, x, y, x, sy, k, w + x / 4);
                    x += WB;
                    continue;
                }
                int sx = x;
                if (sx < R) sx = R;
                if (sx > dimX - R - B) sx = dimX - R - W;
                overlapBlocks<K1>(prm, io, tmax, x, y, sx, sy, k, w + x / 4);
                x += W;
            }
        }
    }
}

template<class K1, class KB>
void processPlane(const Params & prm, const PlaneIO & io, int tmax, uint8_t * weights, ptrdiff_t weightStride) {
    if (prm.r1 == 2)
        firstPass<K1, KB, 2>(prm, io, tmax);
    else
        firstPass<K1, KB, 3>(prm, io, tmax);
    if (prm.overlapping)
        overlappingPass<K1, KB>(prm, io, tmax, weights, weightStride);
}

}
}

#endif
