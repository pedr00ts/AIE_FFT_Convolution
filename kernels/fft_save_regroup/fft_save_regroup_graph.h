#pragma once
#include <adf.h>
#include "fft_save_regroup.h"
using namespace adf;

// DOUBLE_BUF: ping-pong the data buffers, so the inverse FFT can deliver the next inference
// while this kernel regroups the current one. Only where two input buffers fit
// (gen_fft_graph.py --regroup-db).
template<unsigned OUT_CH, unsigned NSAMP, unsigned K, unsigned NFFT, unsigned NBLOCKS,
         unsigned NCHUNK = 8, int OUT_SHIFT = 0, bool DOUBLE_BUF = false>
class fft_save_regroup_graph : public graph {
public:
  kernel kk;
  port<input>         in_blocks;
  port<direction::in> biases;
  port<output>        data_o;

  fft_save_regroup_graph() {
    kk = kernel::create_object<
             fft_save_regroup<OUT_CH, NSAMP, K, NFFT, NBLOCKS, NCHUNK, OUT_SHIFT>>();
    source(kk) = "fft_save_regroup.cpp";
    runtime<ratio>(kk) = 0.6;
    repetition_count(kk) = 1;              // one firing consumes all blocks

    connect<>(in_blocks, kk.in[0]);
    dimensions(kk.in[0]) = { NBLOCKS * OUT_CH * NFFT };
    connect<parameter>(biases, async(kk.in[1]));
    connect<>(kk.out[0], data_o);
    dimensions(kk.out[0]) = { OUT_CH * NSAMP };

    // Without DOUBLE_BUF both data ports are single-buffered: for w1 the input is 18 KB.
    if (!DOUBLE_BUF) {
      single_buffer(kk.in[0]);
      single_buffer(kk.out[0]);
    }
    single_buffer(kk.in[1]);
  }
};