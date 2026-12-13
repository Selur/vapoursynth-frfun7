/*
**   Frfun7 - spatial fractal denoising
**
**   Copyright (C) 2002-2006, 2013 Marc Fauconneau (prunedtree)
**   Copyright (C) 2021 Ferenc Pintér
**
**   This program is free software; you can redistribute it and/or modify
**   it under the terms of the GNU General Public License as published by
**   the Free Software Foundation; either version 2 of the License, or
**   (at your option) any later version.
**
**   This program is distributed in the hope that it will be useful,
**   but WITHOUT ANY WARRANTY; without even the implied warranty of
**   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
**   GNU General Public License for more details.
*/

#ifndef FRFUN7_CORE_H_
#define FRFUN7_CORE_H_

#include <cstddef>
#include <cstdint>
#include <string>

namespace frfun7 {

enum class Isa { C, SSE2, SSE41, AVX, AVX2, NEON };

// Maps the "opt" value to an instruction set; false if this CPU or build lacks it.
bool selectIsa(int opt, Isa * isa);
const char * isaName(Isa isa);

// User arguments, already defaulted by the host glue.
struct Args {
    double lambda = 1.1, t = 6.0, tuv = 2.0;
    int p = 0, tp1 = 0, r1 = 3;
};

// Fixed point thresholds, mode flags and the reciprocal table derived from Args.
struct Params {
    int lambda = 0, threshLuma = 0, threshChroma = 0;
    bool overlapping = false, temporal = false, adaptiveRadius = false;
    int tp1 = 0, r1 = 3;
    int invTable[1024] = {};
};

// Checks the arguments; returns the error message, empty on success.
std::string makeParams(const Args & a, Params * p);

// One 8 bit plane; prev and next are only read in the temporal mode.
struct PlaneIO {
    const uint8_t * src = nullptr;
    const uint8_t * prev = nullptr;
    const uint8_t * next = nullptr;
    uint8_t * dst = nullptr;
    ptrdiff_t srcStride = 0, prevStride = 0, nextStride = 0, dstStride = 0;
    int width = 0, height = 0;
};

// Filters one plane; weights holds one byte per 4x4 block for the overlapping mode.
typedef void (*PlaneFn)(const Params & prm, const PlaneIO & io, int tmax, uint8_t * weights, ptrdiff_t weightStride);

void processPlaneC(const Params & prm, const PlaneIO & io, int tmax, uint8_t * weights, ptrdiff_t weightStride);
#if defined(FRFUN7_X86)
void processPlaneSse2(const Params & prm, const PlaneIO & io, int tmax, uint8_t * weights, ptrdiff_t weightStride);
void processPlaneSse41(const Params & prm, const PlaneIO & io, int tmax, uint8_t * weights, ptrdiff_t weightStride);
void processPlaneAvx(const Params & prm, const PlaneIO & io, int tmax, uint8_t * weights, ptrdiff_t weightStride);
void processPlaneAvx2(const Params & prm, const PlaneIO & io, int tmax, uint8_t * weights, ptrdiff_t weightStride);
#elif defined(FRFUN7_NEON)
void processPlaneNeon(const Params & prm, const PlaneIO & io, int tmax, uint8_t * weights, ptrdiff_t weightStride);
#endif

PlaneFn getPlaneFn(Isa isa);

// Runs the filter on the planes of one frame; thread safe.
class Filter {
public:
    Filter(const Params & p, Isa isa);

    // Plane 0 is luma; a plane with a zero threshold is left to the host to copy.
    bool processes(int plane) const noexcept { return (plane ? prm.threshChroma : prm.threshLuma) != 0; }

    // Smallest plane size the search window fits in; returns the error message, empty if the size is fine.
    std::string checkPlaneSize(int width, int height) const;

    // planes[i] is ignored where processes(i) is false; frameWidth and frameHeight are those of plane 0.
    void processFrame(const PlaneIO * planes, int numPlanes, int frameWidth, int frameHeight) const;

    const Params & params() const noexcept { return prm; }

private:
    Params prm;
    PlaneFn fn;
};

}

#endif
