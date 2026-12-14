// First dense layer (filters x 8 inputs, 64 outputs), SELU from a lookup table.
// Derived from the dense layers of the AMD RadioML reference design (MIT licence,
// Copyright (C) 2024, Advanced Micro Devices, Inc.).

#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include <cstdint>
using namespace adf;

template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES, unsigned NLUT,
         int ACT_SHIFT=0>
class dense_w16_lut {
public:
  typedef int16 TT_DATA;
  dense_w16_lut( void );
  void run( input_buffer<TT_DATA>&  __restrict data_i,
            const TT_DATA              (&weights_0)[NWEIGHTS/2],
            const TT_DATA              (&weights_1)[NWEIGHTS/2],
            const TT_DATA              (&biases)[NBIASES],
            const TT_DATA              (&lut)[NLUT],
            output_buffer<TT_DATA>& __restrict data_o);
  static void registerKernelClass( void ) { REGISTER_FUNCTION( dense_w16_lut::run ); }
};