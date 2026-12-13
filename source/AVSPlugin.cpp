// Frfun7 - AviSynth+ interface.
#include <algorithm>
#include <memory>
#include <new>
#include <string>

#include <avisynth.h>

#include "Core.h"
#include "Version.h"

namespace {

// Argument list of the AviSynth frfun7 plugin, plus opt.
const char * const kSignature = "c[lambda]f[T]f[Tuv]f[P]i[TP1]i[R1]i[opt]i";

class Frfun7Avs : public GenericVideoFilter {
    std::unique_ptr<frfun7::Filter> filter;
    int planeCount = 0;
    bool hasAlpha = false;
    bool hasV8 = false;

public:
    Frfun7Avs(PClip clip, const AVSValue & args, IScriptEnvironment * env) : GenericVideoFilter(clip) {
        if (vi.BitsPerComponent() != 8 || !(vi.IsY() || (vi.IsPlanar() && (vi.IsYUV() || vi.IsYUVA()))))
            env->ThrowError("Frfun7: only 8 bit Y or planar YUV colorspaces are accepted.");
        planeCount = vi.IsY() ? 1 : 3;
        hasAlpha = vi.IsYUVA();

        frfun7::Args a;
        a.lambda = args[1].AsFloat(static_cast<float>(a.lambda));
        a.t = args[2].AsFloat(static_cast<float>(a.t));
        a.tuv = args[3].AsFloat(static_cast<float>(a.tuv));
        a.p = args[4].AsInt(a.p);
        a.tp1 = args[5].AsInt(a.tp1);
        a.r1 = args[6].AsInt(a.r1);
        const int opt = args[7].AsInt(-1);

        frfun7::Params prm;
        const std::string error = frfun7::makeParams(a, &prm);
        if (!error.empty())
            env->ThrowError("Frfun7: %s", error.c_str());

        frfun7::Isa isa;
        if (!frfun7::selectIsa(opt, &isa))
            env->ThrowError("Frfun7: opt=%d is not supported by this CPU or build", opt);

        filter.reset(new frfun7::Filter(prm, isa));

        static const int planeIds[3] = { PLANAR_Y, PLANAR_U, PLANAR_V };
        for (int i = 0; i < planeCount; i++) {
            if (!filter->processes(i))
                continue;
            const int id = planeIds[i];
            const std::string sizeError = filter->checkPlaneSize(vi.width >> vi.GetPlaneWidthSubsampling(id), vi.height >> vi.GetPlaneHeightSubsampling(id));
            if (!sizeError.empty())
                env->ThrowError("Frfun7: %s", sizeError.c_str());
        }

        try {
            env->CheckVersion(8);
            hasV8 = true;
        } catch (const AvisynthError &) {
            hasV8 = false;
        }
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment * env) override {
        const bool temporal = filter->params().temporal;
        PVideoFrame cur = child->GetFrame(n, env);
        PVideoFrame prev, next;
        if (temporal) {
            prev = child->GetFrame(std::max(0, n - 1), env);
            next = child->GetFrame(std::min(n + 1, vi.num_frames - 1), env);
        }
        PVideoFrame dst = hasV8 ? env->NewVideoFrameP(vi, &cur) : env->NewVideoFrame(vi);

        static const int planeIds[4] = { PLANAR_Y, PLANAR_U, PLANAR_V, PLANAR_A };
        frfun7::PlaneIO io[3];
        for (int i = 0; i < planeCount + (hasAlpha ? 1 : 0); i++) {
            const int id = planeIds[i < planeCount ? i : 3];
            if (i >= planeCount || !filter->processes(i)) {
                // Alpha and planes with a zero threshold are copied.
                env->BitBlt(dst->GetWritePtr(id), dst->GetPitch(id), cur->GetReadPtr(id), cur->GetPitch(id), cur->GetRowSize(id), cur->GetHeight(id));
                continue;
            }
            io[i].src = cur->GetReadPtr(id);
            io[i].srcStride = cur->GetPitch(id);
            if (temporal) {
                io[i].prev = prev->GetReadPtr(id);
                io[i].prevStride = prev->GetPitch(id);
                io[i].next = next->GetReadPtr(id);
                io[i].nextStride = next->GetPitch(id);
            }
            io[i].dst = dst->GetWritePtr(id);
            io[i].dstStride = dst->GetPitch(id);
            io[i].width = cur->GetRowSize(id);
            io[i].height = cur->GetHeight(id);
        }

        try {
            filter->processFrame(io, planeCount, vi.width, vi.height);
        } catch (const std::bad_alloc &) {
            env->ThrowError("Frfun7: out of memory");
        }

        return dst;
    }

    int __stdcall SetCacheHints(int cachehints, int frame_range) override {
        (void)frame_range;
        return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
    }
};

AVSValue __cdecl frfun7Create(AVSValue args, void * userData, IScriptEnvironment * env) {
    (void)userData;
    return new Frfun7Avs(args[0].AsClip(), args, env);
}

}

#ifdef _WIN32
#define FRFUN7_AVS_EXPORT extern "C" __declspec(dllexport)
#else
#define FRFUN7_AVS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

const AVS_Linkage * AVS_linkage = nullptr;

FRFUN7_AVS_EXPORT const char * __stdcall AvisynthPluginInit3(IScriptEnvironment * env, const AVS_Linkage * const vectors) {
    AVS_linkage = vectors;
    env->AddFunction("frfun7", kSignature, frfun7Create, nullptr);
    return "Frfun7 " FRFUN7_VERSION;
}
