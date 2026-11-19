// dense_w18_lut_graph.h -- graph of dense_w18_lut (one extra RTP port: lut).
// The generators of the designs (gen_vectors.py) write a copy of this header into each design
// with the activation shift and the table size of its network filled in, and
// the table itself in data/w18_softmax_lut-rtp.txt.
#pragma once

#include <adf.h>
#include "dense_w18_lut.h"
#include "act_shift.h"

using namespace adf;

class dense_w18_lut_graph : public graph {
public:
  kernel kk;

  port<input>         data_i;
  port<output>        data_o;
  port<direction::in> weights;
  port<direction::in> biases;
  port<direction::in> lut;

  static constexpr unsigned NSAMP    = 64;
  static constexpr unsigned NNODES   = 24;
  static constexpr unsigned NLUT     = 4432;
  static constexpr unsigned NWEIGHTS = NSAMP * NNODES;
  static constexpr unsigned NBIASES  = NNODES;

  dense_w18_lut_graph( void )
  {
    kk = kernel::create_object<dense_w18_lut<NSAMP,NNODES,NWEIGHTS,NBIASES,NLUT,ACT_SHIFT>>();
    source(kk) = "dense_w18_lut.cpp";
    runtime<ratio>(kk) = 0.9;
    repetition_count(kk) = 1;

    single_buffer(kk.in[1]); single_buffer(kk.in[2]); single_buffer(kk.in[3]);

    connect<> ( data_i,           kk.in[0] );  dimensions(kk.in[0])  = {NSAMP};
    connect<parameter> ( weights, async(kk.in[1]) );
    connect<parameter> ( biases,  async(kk.in[2]) );
    connect<parameter> ( lut,     async(kk.in[3]) );
    connect<> ( kk.out[0],        data_o );    dimensions(kk.out[0]) = {NNODES};
  }
};