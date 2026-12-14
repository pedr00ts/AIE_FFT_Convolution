// Graph of dense_w16_lut, with the lookup table as an extra RTP port.
// gen_vectors.py writes a copy into each design with the sizes of its network, and the
// table in data/w16_selu_lut-rtp.txt.
#pragma once

#include <adf.h>
#include "dense_w16_lut.h"
#include "act_shift.h"

using namespace adf;

class dense_w16_lut_graph : public graph {
public:
  kernel kk;

  port<input>         data_i;
  port<output>        data_o;
  port<direction::in> weights_0;
  port<direction::in> weights_1;
  port<direction::in> biases;
  port<direction::in> lut;

  static constexpr unsigned NSAMP    = 256;
  static constexpr unsigned NNODES   = 64;
  static constexpr unsigned NLUT     = 128;
  static constexpr unsigned NWEIGHTS = NSAMP * NNODES;
  static constexpr unsigned NBIASES  = NNODES;

  dense_w16_lut_graph( void )
  {
    kk = kernel::create_object<dense_w16_lut<NSAMP,NNODES,NWEIGHTS,NBIASES,NLUT,ACT_SHIFT>>();
    source(kk) = "dense_w16_lut.cpp";
    runtime<ratio>(kk) = 0.9;
    repetition_count(kk) = 1;

    single_buffer(kk.in[1]); single_buffer(kk.in[2]); single_buffer(kk.in[3]); single_buffer(kk.in[4]);

    connect<> ( data_i,              kk.in[0] );  dimensions(kk.in[0])  = {NSAMP};
    connect<parameter> ( weights_0,  async(kk.in[1]) );
    connect<parameter> ( weights_1,  async(kk.in[2]) );
    connect<parameter> ( biases,     async(kk.in[3]) );
    connect<parameter> ( lut,        async(kk.in[4]) );
    connect<> ( kk.out[0],           data_o );    dimensions(kk.out[0]) = {NNODES};
  }
};