#pragma once
#include <adf.h>
#include "fft_save_regroup.h"
using namespace adf;

// DOUBLE_BUF: ping-pong the data buffers, so the inverse FFT can deliver the blocks of the
// NEXT inference while this kernel is still regrouping the current one. Single buffering
// costs nothing for a single inference, but between inferences it couples regroup ->
// inverse FFT -> pointwise -> spectrum broadcast, and the event trace of C4-24 showed every
// FFT layer moving in that lockstep. Enable it only where two input buffers fit
// (gen_fft_graph.py --regroup-db does: <= 8 KB each, i.e. w3/w5/w7 of C4-24, not the 18 KB
// of w1).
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
    repetition_count(kk) = 1;              // one firing consumes ALL blocks

    connect<>(in_blocks, kk.in[0]);
    dimensions(kk.in[0]) = { NBLOCKS * OUT_CH * NFFT };
    connect<parameter>(biases, async(kk.in[1]));
    connect<>(kk.out[0], data_o);
    dimensions(kk.out[0]) = { OUT_CH * NSAMP };

    // Without DOUBLE_BUF both data ports are single-buffered: for w1 the input holds every
    // block of the inference, NBLOCKS*OUT_CH*NFFT*4 = 18*4*64*4 = 18 KB, and ping-pong
    // would need 36 KB.
    // Within one inference nothing is lost (the inverse FFT must finish all blocks before
    // this kernel starts), but BETWEEN inferences it is: see DOUBLE_BUF above.
    if (!DOUBLE_BUF) {
      single_buffer(kk.in[0]);
      single_buffer(kk.out[0]);
    }
    single_buffer(kk.in[1]);
  }
};