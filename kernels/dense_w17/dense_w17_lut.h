// dense_w17_lut.h -- second dense layer (64 inputs, 64 outputs), SELU from a lookup table;
// see dense_w17_lut.cpp.
// Derived from the dense layers of the AMD RadioML reference design (MIT licence,
// Copyright (C) 2024, Advanced Micro Devices, Inc.).
//
// The pre-activation is int16 with a fixed scale, so SELU is a fixed function of it:
//   x >= 0 : y = round(SELU_SCALE * x)          -- exact integer multiply, Q30
//   x <  0 : y = lut[min(-x, NLUT) - 1]         -- table built on the host by gen_vectors.py
//            from float32 SELU; past NLUT the output has settled to its limit, so the
//            last entry covers every larger negative input.
// Evaluating expf in software took ~70% of the time of the layer; the table costs well
// under a microsecond per inference.

#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include <cstdint>
using namespace adf;

template<unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES, unsigned NLUT, int ACT_SHIFT=0>
class dense_w17_lut {
public:
  typedef int16 TT_DATA;
  dense_w17_lut( void );
  void run( input_buffer<TT_DATA>&  __restrict data_i,
            const TT_DATA              (&weights)[NWEIGHTS],
            const TT_DATA              (&biases)[NNODES],
            const TT_DATA              (&lut)[NLUT],
            output_buffer<TT_DATA>& __restrict data_o);
  static void registerKernelClass( void ) { REGISTER_FUNCTION( dense_w17_lut::run ); }
};