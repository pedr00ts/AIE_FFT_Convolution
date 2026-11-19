#pragma once
#include <adf.h>
#include "fft_save_regroup_async.h"
using namespace adf;

// fft_save_regroup_graph with per-block input and per-chunk output (see
// fft_save_regroup_async.h). Both data ports are one block / one chunk and ping-pong by
// default, in place of the DOUBLE_BUF option of fft_save_regroup_graph: the input of w1 is
// 2 x OUT_CH*NFFT*4 bytes (6 KB for the 3 x 256 of C3-24-K31) instead of one 18 KB buffer.
template<unsigned OUT_CH, unsigned NSAMP, unsigned K, unsigned NFFT, unsigned NBLOCKS,
         unsigned NCHUNK = 8, int OUT_SHIFT = 0>
class fft_save_regroup_async_graph : public graph {
public:
  typedef fft_save_regroup_async<OUT_CH, NSAMP, K, NFFT, NBLOCKS, NCHUNK, OUT_SHIFT> KT;
  kernel kk;
  port<input>         in_blocks;
  port<direction::in> biases;
  port<output>        data_o;

  fft_save_regroup_async_graph() {
    kk = kernel::create_object<KT>();
    source(kk) = "fft_save_regroup_async.cpp";
    runtime<ratio>(kk) = 0.6;
    repetition_count(kk) = 1;              // one firing: NBLOCKS in, NCHUNK out

    connect<>(in_blocks, kk.in[0]);
    dimensions(kk.in[0]) = { OUT_CH * NFFT };
    connect<parameter>(biases, async(kk.in[1]));
    connect<>(kk.out[0], data_o);
    dimensions(kk.out[0]) = { OUT_CH * KT::CHUNK };
    single_buffer(kk.in[1]);
  }
};
