// Frfun7 - VapourSynth interface.
#include <algorithm>
#include <memory>
#include <new>
#include <string>

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "Core.h"
#include "Version.h"

namespace {

struct Frfun7Data {
    VSNode * node = nullptr;
    const VSVideoInfo * vi = nullptr;
    std::unique_ptr<frfun7::Filter> filter;
};

// Empty if the filter can process this format.
std::string checkFormat(const VSVideoFormat & f) {
    if (f.sampleType != stInteger || f.bitsPerSample != 8)
        return "only 8 bit video is allowed";
    if (f.colorFamily != cfGray && f.colorFamily != cfYUV)
        return "only gray or YUV video is allowed";
    return {};
}

// Empty if every processed plane of a frame with these dimensions is large enough.
std::string checkSize(const frfun7::Filter & filter, const VSVideoFormat & f, int width, int height) {
    for (int plane = 0; plane < f.numPlanes; plane++) {
        if (!filter.processes(plane))
            continue;
        const std::string error = filter.checkPlaneSize(plane ? width >> f.subSamplingW : width, plane ? height >> f.subSamplingH : height);
        if (!error.empty())
            return error;
    }
    return {};
}

const VSFrame * VS_CC frfun7GetFrame(int n, int activationReason, void * instanceData, void ** frameData, VSFrameContext * frameCtx, VSCore * core, const VSAPI * vsapi) {
    (void)frameData;
    const Frfun7Data * d = static_cast<const Frfun7Data *>(instanceData);
    const bool temporal = d->filter->params().temporal;
    const int prevN = std::max(0, n - 1);
    const int nextN = std::min(n + 1, d->vi->numFrames - 1);

    if (activationReason == arInitial) {
        if (temporal)
            vsapi->requestFrameFilter(prevN, d->node, frameCtx);
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        if (temporal)
            vsapi->requestFrameFilter(nextN, d->node, frameCtx);
    } else if (activationReason == arAllFramesReady) {
        const VSFrame * cur = vsapi->getFrameFilter(n, d->node, frameCtx);
        const VSVideoFormat * fmt = vsapi->getVideoFrameFormat(cur);
        const int width = vsapi->getFrameWidth(cur, 0), height = vsapi->getFrameHeight(cur, 0);

        // Clips with a variable format or size are checked frame by frame.
        std::string error = checkFormat(*fmt);
        if (error.empty())
            error = checkSize(*d->filter, *fmt, width, height);
        if (!error.empty()) {
            vsapi->setFilterError(("Frfun7: " + error).c_str(), frameCtx);
            vsapi->freeFrame(cur);
            return nullptr;
        }

        const VSFrame * prev = temporal ? vsapi->getFrameFilter(prevN, d->node, frameCtx) : nullptr;
        const VSFrame * next = temporal ? vsapi->getFrameFilter(nextN, d->node, frameCtx) : nullptr;

        // Planes that are not processed are taken from the source frame.
        const VSFrame * planeSrc[3];
        const int planes[3] = { 0, 1, 2 };
        for (int plane = 0; plane < 3; plane++)
            planeSrc[plane] = d->filter->processes(plane) ? nullptr : cur;
        VSFrame * dst = vsapi->newVideoFrame2(fmt, width, height, planeSrc, planes, cur, core);

        frfun7::PlaneIO io[3];
        for (int plane = 0; plane < fmt->numPlanes; plane++) {
            if (!d->filter->processes(plane))
                continue;
            io[plane].src = vsapi->getReadPtr(cur, plane);
            io[plane].srcStride = vsapi->getStride(cur, plane);
            if (temporal) {
                io[plane].prev = vsapi->getReadPtr(prev, plane);
                io[plane].prevStride = vsapi->getStride(prev, plane);
                io[plane].next = vsapi->getReadPtr(next, plane);
                io[plane].nextStride = vsapi->getStride(next, plane);
            }
            io[plane].dst = vsapi->getWritePtr(dst, plane);
            io[plane].dstStride = vsapi->getStride(dst, plane);
            io[plane].width = vsapi->getFrameWidth(cur, plane);
            io[plane].height = vsapi->getFrameHeight(cur, plane);
        }

        try {
            d->filter->processFrame(io, fmt->numPlanes, width, height);
        } catch (const std::bad_alloc &) {
            vsapi->setFilterError("Frfun7: out of memory", frameCtx);
            vsapi->freeFrame(dst);
            dst = nullptr;
        }

        vsapi->freeFrame(cur);
        vsapi->freeFrame(prev);
        vsapi->freeFrame(next);
        return dst;
    }

    return nullptr;
}

void VS_CC frfun7Free(void * instanceData, VSCore * core, const VSAPI * vsapi) {
    (void)core;
    Frfun7Data * d = static_cast<Frfun7Data *>(instanceData);
    vsapi->freeNode(d->node);
    delete d;
}

void VS_CC frfun7Create(const VSMap * in, VSMap * out, void * userData, VSCore * core, const VSAPI * vsapi) {
    (void)userData;
    std::unique_ptr<Frfun7Data> d{ new Frfun7Data };
    int err;

    auto getFloat = [&](const char * name, double def) {
        const double v = vsapi->mapGetFloat(in, name, 0, &err);
        return err ? def : v;
    };
    auto getInt = [&](const char * name, int def) {
        const int v = vsh::int64ToIntS(vsapi->mapGetInt(in, name, 0, &err));
        return err ? def : v;
    };

    frfun7::Args a;
    a.lambda = getFloat("l", a.lambda);
    a.t = getFloat("t", a.t);
    a.tuv = getFloat("tuv", a.tuv);
    a.p = getInt("p", a.p);
    a.tp1 = getInt("tp1", a.tp1);
    a.r1 = getInt("r1", a.r1);
    const int opt = getInt("opt", -1);

    frfun7::Params prm;
    std::string error = frfun7::makeParams(a, &prm);

    frfun7::Isa isa = frfun7::Isa::C;
    if (error.empty() && !frfun7::selectIsa(opt, &isa))
        error = "opt=" + std::to_string(opt) + " is not supported by this CPU or build";

    if (!error.empty()) {
        vsapi->mapSetError(out, ("Frfun7: " + error).c_str());
        return;
    }

    d->filter.reset(new frfun7::Filter(prm, isa));
    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);

    // An undefined format or size is checked frame by frame in frfun7GetFrame.
    if (d->vi->format.colorFamily != cfUndefined) {
        error = checkFormat(d->vi->format);
        if (error.empty() && d->vi->width > 0 && d->vi->height > 0)
            error = checkSize(*d->filter, d->vi->format, d->vi->width, d->vi->height);
        if (!error.empty()) {
            vsapi->mapSetError(out, ("Frfun7: " + error).c_str());
            vsapi->freeNode(d->node);
            return;
        }
    }

    // The temporal mode also reads the previous and the next frame.
    VSFilterDependency deps[] = { { d->node, prm.temporal ? rpGeneral : rpStrictSpatial } };
    vsapi->createVideoFilter(out, "Frfun7", d->vi, frfun7GetFrame, frfun7Free, fmParallel, deps, 1, d.get(), core);
    d.release();
}

}

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin * plugin, const VSPLUGINAPI * vspapi) {
    vspapi->configPlugin("com.nodame.frfun7", "frfun7", "A spatial denoising filter", VS_MAKE_VERSION(FRFUN7_VERSION_MAJOR, FRFUN7_VERSION_MINOR), VAPOURSYNTH_API_VERSION, 0, plugin);
    vspapi->registerFunction("Frfun7",
                             "clip:vnode;"
                             "l:float:opt;"
                             "t:float:opt;"
                             "tuv:float:opt;"
                             "p:int:opt;"
                             "tp1:int:opt;"
                             "r1:int:opt;"
                             "opt:int:opt;",
                             "clip:vnode;",
                             frfun7Create, nullptr, plugin);
}
