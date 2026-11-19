//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Modified for VCK190 (AIE1): int16.
// Pure node-major flat processing.

#include <adf.h>
#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>
#include "max_pool1d_template.h"

template <unsigned NSAMP, unsigned NNODES, unsigned NSPLIT>
max_pool1d_template<NSAMP,NNODES,NSPLIT>::max_pool1d_template()
{
  aie::set_rounding(aie::rounding_mode::symmetric_inf);
  aie::set_saturation(aie::saturation_mode::saturate);
}

template <unsigned NSAMP, unsigned NNODES, unsigned NSPLIT>
void max_pool1d_template<NSAMP,NNODES,NSPLIT>::run(
    input_buffer<TT_DATA>&  __restrict data_i,
    output_buffer<TT_DATA>& __restrict data_o)
{
  auto p_data_i = aie::begin_vector<16>(data_i);
  auto p_data_o = aie::begin_restrict_vector<16>(data_o);

  // Total int16 elements per kernel firing
  static constexpr unsigned TOTAL_SAMPLES = (NSAMP / NSPLIT) * NNODES;
  static constexpr unsigned LOOP_ITERS    = TOTAL_SAMPLES / 32;

  for (unsigned i = 0; i < LOOP_ITERS; i++)
      chess_prepare_for_pipelining
  {
    aie::vector<TT_DATA, 16> v0 = *p_data_i++;
    aie::vector<TT_DATA, 16> v1 = *p_data_i++;
    
    // Unzip step=1 separates even/odd time samples
    auto [even, odd] = aie::interleave_unzip(v0, v1, 1);
    
    // Write sequentially to maintain node-major order
    *p_data_o++ = aie::max(even, odd);
  }
}