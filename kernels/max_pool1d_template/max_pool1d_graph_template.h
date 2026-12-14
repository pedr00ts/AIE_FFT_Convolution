//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Author: Faisal El-Shabani
// Modified for the AIE of the VC1902 (32 KB of data memory per tile).
//
// NSPLIT is the number of firings per inference that keeps every buffer within the tile:
// NSAMP * NNODES * 8 / 32768 (int16, ping-pong and a two-bank margin), rounded up to a power
// of two. NSPLIT_REQ, when nonzero, sets it instead, where the next layer needs more firings
// (a pool taking N samples must fire N / 128 times).
// Requires ceil_constexpr.h.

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

  // Bytes: NSAMP * NNODES * 2 (int16) * 2 (ping-pong) * 2 (two-bank margin), against the
  // 32 KB of an AIE1 tile.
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

    // NSPLIT firings per run(): each takes NSAMP/NSPLIT samples and gives half as many.
    repetition_count(kk) = NSPLIT;

    connect<>( data_i,    kk.in[0] );   dimensions(kk.in[0])  = { (NSAMP / NSPLIT)     * NNODES };
    connect<>( kk.out[0], data_o   );   dimensions(kk.out[0]) = { (NSAMP / NSPLIT / 2) * NNODES };
  }
};