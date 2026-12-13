// Kernels for one instruction set; meson.build passes the compiler flags.
#define FRFUN7_SIMD_NEON
#define FRFUN7_PLANE_FN processPlaneNeon
#include "kernels_impl.hpp"
