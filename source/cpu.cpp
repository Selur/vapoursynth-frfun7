// Runtime instruction set selection.
#include "Core.h"

#if defined(FRFUN7_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace frfun7 {

#if defined(FRFUN7_X86)
namespace {

void cpuid(int leaf, int sub, unsigned r[4]) {
#if defined(_MSC_VER)
    int t[4];
    __cpuidex(t, leaf, sub);
    for (int i = 0; i < 4; i++)
        r[i] = static_cast<unsigned>(t[i]);
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

unsigned long long xgetbv0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
}

struct Features {
    bool sse2 = false, sse41 = false, avx = false, avx2 = false;
};

Features detect() {
    Features f;
    unsigned r[4];
    cpuid(0, 0, r);
    const unsigned maxLeaf = r[0];
    cpuid(1, 0, r);
    f.sse2 = (r[3] >> 26) & 1;
    const bool ssse3 = (r[2] >> 9) & 1;
    f.sse41 = f.sse2 && ssse3 && ((r[2] >> 19) & 1);
    const bool osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    // OS saves XMM and YMM state
    f.avx = f.sse41 && osxsave && avx && (xgetbv0() & 0x6) == 0x6;
    if (f.avx && maxLeaf >= 7) {
        cpuid(7, 0, r);
        f.avx2 = (r[1] >> 5) & 1;
    }
    return f;
}

}
#endif

bool selectIsa(int opt, Isa * isa) {
    if (opt == 0) {
        *isa = Isa::C;
        return true;
    }
#if defined(FRFUN7_X86)
    static const Features f = detect();
    switch (opt) {
    case -1:
        *isa = f.avx2 ? Isa::AVX2 : f.avx ? Isa::AVX : f.sse41 ? Isa::SSE41 : f.sse2 ? Isa::SSE2 : Isa::C;
        return true;
    case 1: *isa = Isa::SSE2; return f.sse2;
    case 2: *isa = Isa::SSE41; return f.sse41;
    case 3: *isa = Isa::AVX; return f.avx;
    case 4: *isa = Isa::AVX2; return f.avx2;
    default: return false;
    }
#elif defined(FRFUN7_NEON)
    if (opt == -1 || opt == 5) {
        *isa = Isa::NEON;
        return true;
    }
    return false;
#else
    if (opt == -1) {
        *isa = Isa::C;
        return true;
    }
    return false;
#endif
}

PlaneFn getPlaneFn(Isa isa) {
    switch (isa) {
#if defined(FRFUN7_X86)
    case Isa::SSE2: return processPlaneSse2;
    case Isa::SSE41: return processPlaneSse41;
    case Isa::AVX: return processPlaneAvx;
    case Isa::AVX2: return processPlaneAvx2;
#elif defined(FRFUN7_NEON)
    case Isa::NEON: return processPlaneNeon;
#endif
    default: return processPlaneC;
    }
}

const char * isaName(Isa isa) {
    switch (isa) {
    case Isa::SSE2: return "SSE2";
    case Isa::SSE41: return "SSE4.1";
    case Isa::AVX: return "AVX";
    case Isa::AVX2: return "AVX2";
    case Isa::NEON: return "NEON";
    default: return "C";
    }
}

}
