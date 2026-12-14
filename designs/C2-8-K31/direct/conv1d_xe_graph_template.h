// Graph of one conv1d_template_xe instance (input: payload + 16 right-context samples per channel).
#pragma once
#include <adf.h>
#include "conv1d_template_xe.h"

using namespace adf;

// DOUBLE_BUF_IO: ping-pong the data input and output, so the DMA of the next input overlaps
// the compute of the current firing (gen_direct_graph.py --double-buffer).
template<unsigned NSAMP, unsigned IN_CHANNELS, unsigned OUT_CHANNELS, unsigned KERNEL_SIZE,
         unsigned NSPLIT=1, int ACT_SHIFT=0, bool DOUBLE_BUF_IO=false>
class conv1d_xe_graph_template : public graph {
public:
  kernel kk;

  port<input>         data_i;
  port<direction::in> weights;
  port<direction::in> biases;
  port<output>        data_o;

  static constexpr unsigned NWEIGHTS = IN_CHANNELS * OUT_CHANNELS * KERNEL_SIZE;
  static constexpr unsigned NBIASES  = OUT_CHANNELS;
  static constexpr unsigned NSAMP_S  = NSAMP / NSPLIT;

  conv1d_xe_graph_template( void )
  {
    kk = kernel::create_object<
      conv1d_template_xe<NSAMP,IN_CHANNELS,OUT_CHANNELS,KERNEL_SIZE,NWEIGHTS,NSPLIT,ACT_SHIFT>>();
    source(kk) = "conv1d_template_xe.cpp";
    runtime<ratio>(kk) = 0.9;
    repetition_count(kk) = NSPLIT;

    connect<> ( data_i,    kk.in[0] );  dimensions(kk.in[0])  = {IN_CHANNELS * (NSAMP_S + 16)};   // xe: + right context
    connect<> ( kk.out[0], data_o );    dimensions(kk.out[0]) = {OUT_CHANNELS * NSAMP_S};

    connect<parameter> ( weights, async(kk.in[1]) );
    connect<parameter> ( biases,  async(kk.in[2]) );

    single_buffer(kk.in[1]);
    single_buffer(kk.in[2]);

    if (!DOUBLE_BUF_IO) {
      single_buffer(kk.in[0]);
      single_buffer(kk.out[0]);
    }
  }
};