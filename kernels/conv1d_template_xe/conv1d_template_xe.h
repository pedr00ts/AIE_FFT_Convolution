// conv1d_template_xe.h -- convolution layer after w1 with EXACT firing edges (xe).
//
// A firing's input buffer carries IN_CHANNELS x 16 values after the payload: for each
// channel, the first 16 samples of the NEXT firing (zeros after the last one), written by
// framer_blk (overlap_framer/). The right padding of each firing reads them, so the result
// is a continuous 'same' convolution across firings; the left padding is the context kept
// from the previous firing. Without them (conv1d_template) the right edge of every firing
// is padded with zeros.
// Input per firing: IN_CHANNELS*NSAMP_S payload + IN_CHANNELS*16 right context.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>

using namespace adf;

template<unsigned NSAMP, unsigned IN_CHANNELS, unsigned OUT_CHANNELS, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT, int ACT_SHIFT=0>
class conv1d_template_xe {
public:
  typedef int16 TT_DATA;
private:
  static constexpr unsigned NSAMP_S       = NSAMP / NSPLIT;
  static constexpr unsigned NZERO_PAD     = (KERNEL_SIZE - 1) / 2;
  static constexpr unsigned NSAMP_PAD_RAW = NSAMP_S + KERNEL_SIZE - 1;
  static constexpr unsigned NSAMP_PAD     = ((NSAMP_PAD_RAW + 15) / 16) * 16;
  static_assert(NSAMP_PAD == NSAMP_S + 16, "xe: the tail must be exactly one vector per channel");
  
  alignas(32) TT_DATA local_padded_buf[IN_CHANNELS * NSAMP_PAD];
  alignas(16) TT_DATA left_ctx[IN_CHANNELS * NZERO_PAD];
  int invoke_cnt;

public:
  conv1d_template_xe( void );
  void run( input_buffer<TT_DATA>&        __restrict data_i,
            const TT_DATA              (&weights)[NWEIGHTS],
            const TT_DATA              (&biases)[OUT_CHANNELS],
            output_buffer<TT_DATA>&       __restrict data_o);

  static void registerKernelClass( void ) { REGISTER_FUNCTION( conv1d_template_xe::run ); }
};