// Differences between AI Engine generations.
// Accumulator types:
//   AIE1 (VC1902): acc48, acc80
//   AIE-ML and AIE-MLv2 (VE2802, VE3858): acc32, acc64
// The convolution and dense layers sum up to about 2^38, so AIE-ML needs acc64; acc48
// covers them on AIE1.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>

// __AIE_ARCH__ is set by the AI Engine compiler (AIE1 = 10, AIE-ML = 20, AIE-MLv2 = 21);
// without it the AIE1 path is used.
#if defined(AIE_COMPAT_FORCE_ACC64)
  using mac_acc_t = acc64;                        // manual override
#elif defined(__AIE_ARCH__) && (__AIE_ARCH__ >= 20)
  using mac_acc_t = acc64;                        // AIE-ML / AIE-MLv2
#else
  using mac_acc_t = acc48;                        // AIE1
#endif

// Accumulator type of the convolution kernels
using conv_acc_t = mac_acc_t;

// Usable data memory per tile
#if defined(__AIE_ARCH__) && (__AIE_ARCH__ >= 20)
  static constexpr unsigned AIE_TILE_DATA_BYTES = 65536;   // AIE-ML / AIE-MLv2: 64 KB
#else
  static constexpr unsigned AIE_TILE_DATA_BYTES = 32768;   // AIE1: 32 KB
#endif