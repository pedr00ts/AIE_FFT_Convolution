// dense_w18_lut.cpp -- output dense layer with a table-based softmax.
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

#include <adf.h>
#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>
#include "dense_w18_lut.h"

template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES, unsigned NLUT, int ACT_SHIFT>
dense_w18_lut<NSAMP,NNODES,NWEIGHTS,NBIASES,NLUT,ACT_SHIFT>::dense_w18_lut(void)
{
  aie::set_rounding(aie::rounding_mode::symmetric_inf);
  aie::set_saturation(aie::saturation_mode::saturate);
}

template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES, unsigned NLUT, int ACT_SHIFT>
void dense_w18_lut<NSAMP,NNODES,NWEIGHTS,NBIASES,NLUT,ACT_SHIFT>::run(
    input_buffer<TT_DATA>&  __restrict data_i,
    const TT_DATA              (&weights)[NWEIGHTS],
    const TT_DATA              (&biases)[NNODES],
    const TT_DATA              (&lut)[NLUT],
    output_buffer<TT_DATA>& __restrict data_o)
{
  static_assert(NNODES % 8 == 0, "outputs are written 8 at a time");
  auto p_data = aie::begin_restrict_vector<16>(data_i);

  // ---- logits: int64 dot product, shift, saturate, + bias
  int16_t inp[NSAMP];
  for (unsigned j = 0; j < NSAMP / 16; j++) {
    aie::vector<TT_DATA,16> v = *p_data++;
    for (unsigned k = 0; k < 16; k++) inp[j*16 + k] = v.get(k);
  }
  int32_t logit[NNODES];
  int32_t lmax = -32768;
  for (unsigned i = 0; i < NNODES; i++) {
    int64_t acc = 0;
    for (unsigned j = 0; j < NSAMP; j++)
      acc += (int64_t)inp[j] * (int64_t)weights[i * NSAMP + j];
    int64_t sh = acc >> ACT_SHIFT;
    if (sh >  32767) sh =  32767;
    if (sh < -32768) sh = -32768;
    int32_t l = (int32_t)sh + (int32_t)biases[i];      // saturating add, as the integer
    if (l >  32767) l =  32767;                         // model of the network
    if (l < -32768) l = -32768;
    logit[i] = l;
    if (l > lmax) lmax = l;
  }

  // ---- softmax: table lookup on the distance from the largest logit, integer normalisation
  int32_t e[NNODES];
  int32_t sum = 0;
  for (unsigned i = 0; i < NNODES; i++) {
    const int32_t d = lmax - logit[i];                  // 0 .. 65535
    e[i] = (d < (int32_t)NLUT) ? (int32_t)lut[d] : 0;
    sum += e[i];                                        // >= 32767: lut[0] = 32767 for the max
  }
  auto itw = aie::begin_vector<8>(data_o);
  for (unsigned c = 0; c < NNODES / 8; c++) {
    aie::vector<TT_DATA,8> out;
    for (unsigned k = 0; k < 8; k++) {
      const int32_t i = c * 8 + k;
      out.set((TT_DATA)((e[i] * 32767 + sum / 2) / sum), k);   // e*32767 < 2^31
    }
    *itw++ = out;
  }
}