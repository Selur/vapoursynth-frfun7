// Kernels for one instruction set; meson.build passes the compiler flags.
#define FRFUN7_SIMD_SSE2
#define FRFUN7_PLANE_FN processPlaneSse2
#include "kernels_impl.hpp"
