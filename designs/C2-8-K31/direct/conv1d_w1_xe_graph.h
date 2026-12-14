// Graph of conv1d_w1_xe (input: payload + right context).
#pragma once

#include <adf.h>
#include "conv1d_w1_xe.h"
using namespace adf;

template<unsigned NSAMP, unsigned NNODES, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT, int ACT_SHIFT, int ACT_SHIFT_BIAS = 0>
class conv1d_w1_xe_graph : public graph {
public:
  kernel kk;

  port<input>         data_iq;
  port<direction::in> weights;
  port<direction::in> biases;
  port<output>        data_o;

  // Sizes for the host application
  static constexpr unsigned NUM_WEIGHTS = NWEIGHTS; 
  static constexpr unsigned NUM_BIASES  = NNODES;
  static constexpr unsigned INPUT_SIZE  = NSAMP / NSPLIT + 32;   // payload + 16 I/Q pairs of right context

  conv1d_w1_xe_graph( void )
  {
    kk = kernel::create_object<conv1d_w1_xe<NSAMP, NNODES, KERNEL_SIZE, NWEIGHTS, NSPLIT, ACT_SHIFT, ACT_SHIFT_BIAS>>();
    source(kk) = "conv1d_w1_xe.cpp";
    runtime<ratio>(kk) = 0.9;
    stack_size(kk) = 2048;
    repetition_count(kk) = NSPLIT;     // fed by a stream, so it cannot be inferred

    single_buffer(kk.in[1]);
    single_buffer(kk.in[2]);

    connect<> ( data_iq,           kk.in[0] );    dimensions(kk.in[0])  = {INPUT_SIZE};
    connect<parameter> ( weights,  async(kk.in[1]) );
    connect<parameter> ( biases,   async(kk.in[2]) );

    connect<> ( kk.out[0],         data_o );      dimensions(kk.out[0]) = {NSAMP / 2 / NSPLIT * NNODES};
  }
};