//
// Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Modified for VCK190 (AIE1): bfloat16 → int16.
// Pure node-major flat processing.

#pragma once

#include <adf.h>
#include <aie_api/aie.hpp>

using namespace adf;

template <unsigned NSAMP, unsigned NNODES, unsigned NSPLIT>
class max_pool1d_template {
public:
  typedef int16 TT_DATA; 

  max_pool1d_template( void );

  void run( input_buffer<TT_DATA>&  __restrict data_i,
            output_buffer<TT_DATA>& __restrict data_o);

  static void registerKernelClass( void )
  {
    REGISTER_FUNCTION( max_pool1d_template::run );
  }
};