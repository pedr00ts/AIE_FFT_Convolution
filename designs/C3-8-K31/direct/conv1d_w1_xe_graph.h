// conv1d_w1_xe_graph.h -- conv1d_w1_graph for conv1d_w1_xe (input = payload + right context)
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

  // Expose these for host applications
  static constexpr unsigned NUM_WEIGHTS = NWEIGHTS; 
  static constexpr unsigned NUM_BIASES  = NNODES;
  static constexpr unsigned INPUT_SIZE  = NSAMP / NSPLIT + 32;   // xe: payload + 16 IQ pairs of right context  

  conv1d_w1_xe_graph( void )
  {
    // Pass the template parameters directly into the kernel
    kk = kernel::create_object<conv1d_w1_xe<NSAMP, NNODES, KERNEL_SIZE, NWEIGHTS, NSPLIT, ACT_SHIFT, ACT_SHIFT_BIAS>>();
    source(kk) = "conv1d_w1_xe.cpp";
    runtime<ratio>(kk) = 0.9;
    stack_size(kk) = 2048;
    repetition_count(kk) = NSPLIT;     // explicit: fr_w1 (1/frame) feeds it by stream, so it can't be inferred

    single_buffer(kk.in[1]);
    single_buffer(kk.in[2]);

    connect<> ( data_iq,           kk.in[0] );    dimensions(kk.in[0])  = {INPUT_SIZE};
    connect<parameter> ( weights,  async(kk.in[1]) );
    connect<parameter> ( biases,   async(kk.in[2]) );

    connect<> ( kk.out[0],         data_o );      dimensions(kk.out[0]) = {NSAMP / 2 / NSPLIT * NNODES};
  }
};