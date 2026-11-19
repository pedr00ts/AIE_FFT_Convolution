// dense_w18_lut.h -- output dense layer (64 inputs, 24 classes) with a table-based softmax;
// see dense_w18_lut.cpp.
// Derived from the dense layers of the AMD RadioML reference design (MIT licence,
// Copyright (C) 2024, Advanced Micro Devices, Inc.).
//
// Softmax through a lookup table, with the scale s of the logits (SCALE_ACT of this layer):
// softmax is shift-invariant but not scale-invariant. With d_i = max - l_i (an integer >= 0):
//     e_i = lut[d_i]  (= round(32767 * exp(-s * d_i)), built on the host)   or 0 past the table
//     p_i = round(32767 * e_i / sum_j e_j)            -- integer arithmetic only
// The largest logit always gets lut[0] = 32767 (> 0), so the sum is never zero, and the
// table is monotonic, so the argmax is that of the logits. Matches the exact float softmax
// to within ~3 LSB of 32767, and takes the same time for every frame.

#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>
#include <cstdint>
using namespace adf;

template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES, unsigned NLUT,
         int ACT_SHIFT=0>
class dense_w18_lut {
public:
  typedef int16 TT_DATA;
  dense_w18_lut( void );
  void run( input_buffer<TT_DATA>&  __restrict data_i,
            const TT_DATA              (&weights)[NWEIGHTS],
            const TT_DATA              (&biases)[NNODES],
            const TT_DATA              (&lut)[NLUT],
            output_buffer<TT_DATA>& __restrict data_o);
  static void registerKernelClass( void ) { REGISTER_FUNCTION( dense_w18_lut::run ); }
};