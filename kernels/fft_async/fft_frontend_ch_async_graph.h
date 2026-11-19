#pragma once
#include <adf.h>
#include "fft_frontend_ch_async.h"
using namespace adf;

// fft_frontend_ch_graph with a per-block asynchronous output (see fft_frontend_ch_async.h).
// The output port is one block, ping-pong by default; the forward FFT behind it fires
// NBLOCKS times per inference as before.
template<unsigned CH, unsigned CH_OFF, unsigned IN_CH, unsigned NSAMP,
         unsigned K, unsigned NFFT, unsigned NBLOCKS, unsigned IN_NCHUNK>
class fft_frontend_ch_async_graph : public graph {
public:
  typedef fft_frontend_ch_async<CH,CH_OFF,IN_CH,NSAMP,K,NFFT,NBLOCKS,IN_NCHUNK> KT;
  kernel kk;
  port<input>  data_i;          // STREAM, as in fft_frontend_ch_graph
  port<output> out_blocks;

  fft_frontend_ch_async_graph() {
    kk = kernel::create_object<KT>();
    source(kk) = "fft_frontend_ch_async.cpp";
    runtime<ratio>(kk) = 0.7;
    repetition_count(kk) = 1;          // one firing drains an inference, NBLOCKS releases

    connect<stream>(data_i, kk.in[0]);
    connect<>(kk.out[0], out_blocks);
    dimensions(kk.out[0]) = { CH * NFFT };
    stack_size(kk) = KT::RING_BYTES + 2048;   // the ring lives on the stack
  }
};
