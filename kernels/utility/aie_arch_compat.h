// aie_arch_compat.h
// Single place where AIE-generation differences live, so the kernels themselves stay
// generation-neutral. This is a USER-PROVIDED file: retargeting touches this and the
// topology/Makefile, never the framework templates or the optimizer.
//
// Accumulator types differ by generation:
//   AIE1    (Versal AI Core, e.g. VC1902 / VCK190) : acc48, acc80
//   AIE-ML  (Versal AI Edge,  e.g. VE2802 / VEK280): acc32, acc64   -- NO acc48
//   AIE-MLv2(Versal AI Edge Gen2, 2VE3858/VEK385)  : acc32, acc64
//
// Width needed: every int16 x int16 product reaches 2^30, and each kernel accumulates
// many of them before the shift-down. Worst case per accumulator chain:
//     conv1d_w1        2 ch x 7 taps  =  14 terms -> ~2^34
//     conv1d_template  32 ch x 7 taps = 224 terms -> ~2^38
//     dense_w16        NSAMP = 256    = 256 terms -> ~2^38
//     dense_w17        NNODES = 64    =  64 terms -> ~2^36
// All exceed int32 (2^31), so on AIE-ML acc32 would OVERFLOW and acc64 is required --
// not merely preferred. acc48 covers all of them on AIE1.
//
// dense_w18 accumulates in a scalar int64_t and needs no alias; the max-pool and concat
// kernels have no accumulator at all.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>

// __AIE_ARCH__ is defined by the AI Engine compiler (AIE1 = 10, AIE-ML = 20, AIE-MLv2 = 21).
// VERIFY these values against your toolchain -- if the macro is absent or unexpected the
// fallback below selects the AIE1 path, which fails loudly on AIE-ML rather than silently.
#if defined(AIE_COMPAT_FORCE_ACC64)
  using mac_acc_t = acc64;                        // manual override
#elif defined(__AIE_ARCH__) && (__AIE_ARCH__ >= 20)
  using mac_acc_t = acc64;                        // AIE-ML / AIE-MLv2
#else
  using mac_acc_t = acc48;                        // AIE1
#endif

// Kept so the already-ported conv1d_template.cpp continues to compile unchanged.
using conv_acc_t = mac_acc_t;

// Usable data memory per AIE tile. Informational: kernels that size local buffers from the
// tile budget should read this rather than hardcoding 32768.
#if defined(__AIE_ARCH__) && (__AIE_ARCH__ >= 20)
  static constexpr unsigned AIE_TILE_DATA_BYTES = 65536;   // AIE-ML / AIE-MLv2: 64 KB
#else
  static constexpr unsigned AIE_TILE_DATA_BYTES = 32768;   // AIE1: 32 KB
#endif