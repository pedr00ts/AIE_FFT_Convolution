#pragma once
#include <adf.h>
#include "fft_frontend_ch.h"
using namespace adf;

template<unsigned CH, unsigned CH_OFF, unsigned IN_CH, unsigned NSAMP,
         unsigned K, unsigned NFFT, unsigned NBLOCKS, unsigned IN_NCHUNK>
class fft_frontend_ch_graph : public graph {
public:
  kernel kk;
  port<input>  data_i;          // STREAM -- see the note in fft_frontend_ch.h
  port<output> out_blocks;

  fft_frontend_ch_graph() {
    kk = kernel::create_object<
             fft_frontend_ch<CH,CH_OFF,IN_CH,NSAMP,K,NFFT,NBLOCKS,IN_NCHUNK>>();
    source(kk) = "fft_frontend_ch.cpp";
    runtime<ratio>(kk) = 0.7;
    repetition_count(kk) = 1;          // one firing drains an inference and frames it

    connect<stream>(data_i, kk.in[0]);
    connect<>(kk.out[0], out_blocks);
    dimensions(kk.out[0]) = { NBLOCKS * CH * NFFT };
    single_buffer(kk.out[0]);          // 18 KB for w3 -- ping-pong would not fit
  }
};