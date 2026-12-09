//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Author: Faisal El-Shabani
// Modified for the AIE of the VC1902 (VCK190): 32 KB of data memory per tile, against
// 64 KB on the AIE-ML.
//
//    BUFFER_SIZE_MULTIPLE drives NSPLIT, which is the number of kernel invocations
//    needed to process one full input iteration while keeping every IO buffer within
//    the tile's local memory.
//
//    Buffer size accounting per direction (input or output):
//      bytes = (NSAMP / NSPLIT) × NNODES × 2 (bytes/int16) × 2 (ping-pong)
//    The ×2 margin below further ensures buffers occupy at most two memory banks,
//    leaving room for stack and other kernel data:
//      total_bytes = NSAMP × NNODES × 2 × 2 × 2 / NSPLIT ≤ 32768
//    → NSPLIT ≥ NSAMP × NNODES × 8 / 32768  (= BUFFER_SIZE_MULTIPLE)
//
//    Example — max_pool_w4 (NSAMP=512, NNODES=64):
//      BUFFER_SIZE_MULTIPLE = 512 × 64 × 8 / 32768 = 8.0  → NSPLIT = 8
//      Input  buffer per invocation: 512/8 × 64 × 2 × 2 = 16384 bytes (= 16 KB) ✓
//      Output buffer per invocation: 512/8/2 × 64 × 2 × 2 =  8192 bytes (=  8 KB) ✓
//
// NSPLIT is ceil(BUFFER_SIZE_MULTIPLE) rounded up to a power of two. The per-firing sizes
// divide NSAMP by NSPLIT, so NSPLIT must divide NSAMP (itself a power of two): at 24
// channels, w4 needs a multiple of 3, and 512/3 would truncate.
//
// NSPLIT_REQ, when nonzero, sets NSPLIT instead, and must be at least the split the memory
// budget asks for. The generators pass it when the layout contract with what follows the
// pool needs more firings than memory does: a convolution of 128 or more samples reads its
// input as 64-sample halves of 128-sample pool firings, and the dense head expects one firing
// per 128-sample chunk of the last convolution, so the pool taking N samples must fire
// N / 128 times. At 24 and 32 channels the memory budget gives exactly that and the
// argument is left out; at 8 channels it gives fewer firings (1,024 samples: 2, not 8).
//
// Requires ceil_constexpr.h (constexpr ceiling-division helper).

#pragma once

#include <adf.h>
#include "max_pool1d_template.h"
#include "ceil_constexpr.h"

using namespace adf;

template <unsigned NSAMP, unsigned NNODES, unsigned NSPLIT_REQ = 0>
class max_pool1d_graph_template : public graph {
public:
  kernel kk;

  port<input>  data_i;
  port<output> data_o;

  // AIE1 local tile = 32 KB (32768 bytes).
  // Factor breakdown:
  //   NSAMP*NNODES : total int16 elements for this pool layer
  //   ×2           : 2 bytes per int16
  //   ×2           : ping-pong double buffering
  //   ×2           : two-bank margin
  //   /32768       : tile capacity in bytes (AIE1)
  static constexpr double   BUFFER_SIZE_MULTIPLE = NSAMP * NNODES * 2.0 * 2.0 * 2.0 / 32768.0;
  static constexpr unsigned pow2_at_least(unsigned v) { unsigned p = 1; while (p < v) p <<= 1; return p; }
  static constexpr unsigned NSPLIT_MEM           = pow2_at_least(ceil_constexpr(BUFFER_SIZE_MULTIPLE));
  static constexpr unsigned NSPLIT               = NSPLIT_REQ ? NSPLIT_REQ : NSPLIT_MEM;
  static_assert(NSPLIT >= NSPLIT_MEM,      "a requested split must keep the buffers within the memory budget");
  static_assert(NSAMP % NSPLIT == 0,       "NSPLIT must divide NSAMP");
  static_assert((NSAMP / NSPLIT) % 2 == 0, "each firing must hold whole pairs of samples");
  static_assert(((NSAMP / NSPLIT) * NNODES) % 32 == 0, "per-firing size must be a multiple of 32 (kernel vector loop)");

  max_pool1d_graph_template( void )
  {
    kk = kernel::create_object<max_pool1d_template<NSAMP, NNODES, NSPLIT>>();
    source(kk) = "max_pool1d_template.cpp";
    runtime<ratio>(kk) = 0.9;

    // The kernel is invoked NSPLIT times per app-level run() call.
    // Each invocation handles (NSAMP/NSPLIT) input sample-rows and
    // produces (NSAMP/NSPLIT/2) output sample-rows.
    repetition_count(kk) = NSPLIT;

    connect<>( data_i,    kk.in[0] );   dimensions(kk.in[0])  = { (NSAMP / NSPLIT)     * NNODES };
    connect<>( kk.out[0], data_o   );   dimensions(kk.out[0]) = { (NSAMP / NSPLIT / 2) * NNODES };
  }
};