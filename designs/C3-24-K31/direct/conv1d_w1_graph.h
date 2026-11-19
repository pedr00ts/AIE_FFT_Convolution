// conv1d_w1_graph.h -- graph of the first convolution layer. This design keeps a copy so
// that its #include "conv1d_w1.h" resolves to the K <= 31 header next to it.
#pragma once

#include <adf.h>
#include "conv1d_w1.h"
using namespace adf;

template<unsigned NSAMP, unsigned NNODES, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT, int ACT_SHIFT, int ACT_SHIFT_BIAS = 0>
class conv1d_w1_graph : public graph {
public:
  kernel kk;

  port<input>         data_iq;
  port<direction::in> weights;
  port<direction::in> biases;
  port<output>        data_o;

  // Expose these for host applications
  static constexpr unsigned NUM_WEIGHTS = NWEIGHTS; 
  static constexpr unsigned NUM_BIASES  = NNODES;
  static constexpr unsigned INPUT_SIZE  = NSAMP / NSPLIT;  

  conv1d_w1_graph( void )
  {
    // Pass the template parameters directly into the kernel
    kk = kernel::create_object<conv1d_w1<NSAMP, NNODES, KERNEL_SIZE, NWEIGHTS, NSPLIT, ACT_SHIFT, ACT_SHIFT_BIAS>>();
    source(kk) = "conv1d_w1.cpp";
    runtime<ratio>(kk) = 0.9;
    stack_size(kk) = 2048;

    single_buffer(kk.in[1]);
    single_buffer(kk.in[2]);

    connect<> ( data_iq,           kk.in[0] );    dimensions(kk.in[0])  = {INPUT_SIZE};
    connect<parameter> ( weights,  async(kk.in[1]) );
    connect<parameter> ( biases,   async(kk.in[2]) );

    connect<> ( kk.out[0],         data_o );      dimensions(kk.out[0]) = {NSAMP / 2 / NSPLIT * NNODES};
  }
};