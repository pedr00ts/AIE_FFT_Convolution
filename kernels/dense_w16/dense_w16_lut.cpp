// First dense layer, SELU from a lookup table.
// Derived from the dense layers of the AMD RadioML reference design (MIT licence,
// Copyright (C) 2024, Advanced Micro Devices, Inc.).
//
// SELU of the int16 pre-activation x:
//   x >= 0: round(SELU_SCALE * x), an integer multiply
//   x <  0: lut[min(-x, NLUT) - 1], a table written by gen_vectors.py

#include <adf.h>
#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>
#include "dense_w16_lut.h"
#include "selu_lut.h"


template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES, unsigned NLUT, int ACT_SHIFT>
dense_w16_lut<NSAMP,NNODES,NWEIGHTS,NBIASES,NLUT,ACT_SHIFT>::dense_w16_lut(void)
{
  aie::set_rounding(aie::rounding_mode::symmetric_inf);
  aie::set_saturation(aie::saturation_mode::saturate);
}

template<unsigned NSAMP, unsigned NNODES, unsigned NWEIGHTS, unsigned NBIASES, unsigned NLUT, int ACT_SHIFT>
void dense_w16_lut<NSAMP,NNODES,NWEIGHTS,NBIASES,NLUT,ACT_SHIFT>::run(
    input_buffer<TT_DATA>&  __restrict data_i,
    const TT_DATA              (&weights_0)[NWEIGHTS/2],
    const TT_DATA              (&weights_1)[NWEIGHTS/2],
    const TT_DATA              (&biases)[NBIASES],
    const TT_DATA              (&lut)[NLUT],
    output_buffer<TT_DATA>& __restrict data_o)
{
  auto p_data_i   = aie::begin_vector_circular<16>(data_i);
  auto p_data_o   = aie::begin_restrict_vector<16>(data_o);
  auto p_biases   = aie::begin_restrict_vector<16>(biases);

  aie::vector<TT_DATA,16>  data_reg0, data_reg1, data_reg2;
  aie::vector<TT_DATA,16>  weights_reg;
  aie::accum<acc48,16>     acc_reg;

  static constexpr unsigned SG_SIZE   = NSAMP * 16;
  static constexpr unsigned N_SG_HALF = NNODES / 2 / 16;

  for (unsigned half = 0; half < 2; half++)
  {
    const TT_DATA* wbase = (half == 0) ? weights_0 : weights_1;
    for (unsigned sg = 0; sg < N_SG_HALF; sg++)
    {
      auto p_w = aie::begin_restrict_vector<16>(wbase + sg * SG_SIZE);
      acc_reg  = aie::zeros<acc48,16>();
      for (unsigned iter = 0; iter < NSAMP/16; iter++)
      {
        data_reg0 = *p_data_i++;
        data_reg1 = *p_data_i;
        for (unsigned n = 0; n < 8; n++)
            chess_loop_range(8,)
            chess_prepare_for_pipelining
        {
            data_reg2   = aie::shuffle_down_fill(data_reg0, data_reg1, n);
            weights_reg = *p_w++;
            acc_reg     = aie::mac(acc_reg, data_reg2, weights_reg);
        }
        for (unsigned n = 0; n < 8; n++)
            chess_loop_range(8,)
            chess_prepare_for_pipelining
        {
            data_reg2   = aie::shuffle_down_fill(data_reg0, data_reg1, n+8);
            weights_reg = *p_w++;
            acc_reg     = aie::mac(acc_reg, data_reg2, weights_reg);
        }
      }
      aie::vector<TT_DATA,16> vout = acc_reg.template to_vector<TT_DATA>(ACT_SHIFT);
      vout = aie::add(vout, *p_biases++);
      *p_data_o++ = selu_lut16<NLUT>(vout, lut);
    }
  }
}