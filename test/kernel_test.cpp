// Every instruction set of this CPU and build against the C kernels on synthetic planes; --bench times them.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../source/Core.h"

namespace {

// Rows are stored without padding, so a read past a row end sees the next row; kGuard bytes surround the plane.
const int kGuard = 64;

struct Image {
    int width, height;
    std::vector<uint8_t> data;
    const uint8_t * pixels() const { return data.data() + kGuard; }
    uint8_t * pixels() { return data.data() + kGuard; }
};

Image makeImage(int width, int height, unsigned seed) {
    Image img{ width, height, std::vector<uint8_t>(static_cast<size_t>(width) * height + 2 * kGuard, 128) };
    // A fixed generator, so that every platform tests the same pixels.
    uint32_t rng = seed * 2654435761u + 12345u;
    const int slope10 = 3 + static_cast<int>(seed % 7) * 4;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int v = ((x + y * slope10 / 10) / 9) % 2 ? 180 : 60;
            if (((x / 23) + (y / 11)) % 3 == 0)
                v = 120 + ((x * 7 + y * 3) % 50);
            if ((x - y * 2) % 37 == 0)
                v = 250;
            rng = rng * 1664525u + 1013904223u;
            v += static_cast<int>((rng >> 16) % 11) - 5;
            img.pixels()[static_cast<size_t>(y) * width + x] = static_cast<uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v);
        }
    }
    return img;
}

struct Case {
    int width, height;
    frfun7::Args a;
};

// Filters the middle one of three frames as luma and returns the output plane.
std::vector<uint8_t> run(const Image img[3], const frfun7::Args & a, frfun7::Isa isa) {
    frfun7::Params p;
    const std::string err = frfun7::makeParams(a, &p);
    if (!err.empty()) {
        std::fprintf(stderr, "makeParams: %s\n", err.c_str());
        std::exit(2);
    }
    const frfun7::Filter filter(p, isa);
    const int width = img[1].width, height = img[1].height;
    Image out{ width, height, std::vector<uint8_t>(static_cast<size_t>(width) * height + 2 * kGuard, 77) };
    frfun7::PlaneIO io;
    io.prev = img[0].pixels();
    io.src = img[1].pixels();
    io.next = img[2].pixels();
    io.dst = out.pixels();
    io.srcStride = io.prevStride = io.nextStride = io.dstStride = width;
    io.width = width;
    io.height = height;
    filter.processFrame(&io, 1, width, height);
    return out.data;
}

std::vector<frfun7::Isa> availableIsas() {
    std::vector<frfun7::Isa> isas;
    for (int opt = 1; opt <= 5; opt++) {
        frfun7::Isa isa;
        if (frfun7::selectIsa(opt, &isa))
            isas.push_back(isa);
    }
    return isas;
}

int test() {
    std::vector<Case> cases;
    const int sizes[][2] = { { 720, 288 }, { 333, 113 }, { 14, 10 }, { 64, 40 }, { 351, 237 }, { 338, 230 }, { 340, 126 }, { 99, 50 }, { 30, 21 } };
    for (const auto & s : sizes) {
        for (int p = 0; p < 8; p++) {
            for (int r1 = 2; r1 <= 3; r1++) {
                frfun7::Args a;
                a.p = p;
                a.r1 = r1;
                cases.push_back(Case{ s[0], s[1], a });
                a.lambda = 3.0;
                a.t = 14.0;
                a.tp1 = 5;
                cases.push_back(Case{ s[0], s[1], a });
            }
        }
        frfun7::Args a;
        a.lambda = 0.0;
        a.p = 7;
        cases.push_back(Case{ s[0], s[1], a });
        a.lambda = 0.4;
        a.t = 1.0;
        a.tp1 = 40;
        cases.push_back(Case{ s[0], s[1], a });
    }

    const std::vector<frfun7::Isa> isas = availableIsas();
    std::printf("instruction sets:");
    for (frfun7::Isa isa : isas)
        std::printf(" %s", frfun7::isaName(isa));
    std::printf("\n");

    int failures = 0;
    unsigned seed = 1;
    uint32_t checksum = 2166136261u;
    for (const Case & k : cases) {
        const Image img[3] = { makeImage(k.width, k.height, seed), makeImage(k.width, k.height, seed + 1), makeImage(k.width, k.height, seed + 2) };
        seed += 3;
        const std::vector<uint8_t> ref = run(img, k.a, frfun7::Isa::C);
        for (uint8_t v : ref)
            checksum = (checksum ^ v) * 16777619u;
        for (frfun7::Isa isa : isas) {
            const std::vector<uint8_t> out = run(img, k.a, isa);
            size_t diff = 0;
            for (size_t i = 0; i < ref.size(); i++)
                diff += out[i] != ref[i];
            if (diff) {
                failures++;
                std::printf("FAIL %s %dx%d p=%d r1=%d lambda=%g t=%g tp1=%d: %zu bytes differ\n", frfun7::isaName(isa), k.width, k.height, k.a.p, k.a.r1,
                            k.a.lambda, k.a.t, k.a.tp1, diff);
            }
        }
    }
    // The checksum covers the C output of all cases and is the same on every platform.
    std::printf("%zu cases, %d failures, checksum %08x\n", cases.size(), failures, static_cast<unsigned>(checksum));
    return failures ? 1 : 0;
}

int bench() {
    std::vector<frfun7::Isa> isas = availableIsas();
    isas.insert(isas.begin(), frfun7::Isa::C);
    const Image img[3] = { makeImage(720, 576, 7), makeImage(720, 576, 8), makeImage(720, 576, 9) };
    for (int p : { 0, 1, 2, 4, 7 }) {
        frfun7::Args a;
        a.p = p;
        for (frfun7::Isa isa : isas) {
            run(img, a, isa);
            const int reps = 20;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; i++)
                run(img, a, isa);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("p=%d %-7s %7.2f ms per 720x576 plane\n", p, frfun7::isaName(isa), ms);
        }
    }
    return 0;
}

}

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
        return bench();
    return test();
}
