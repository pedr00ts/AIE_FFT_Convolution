// Convolution layer after w1 with exact firing edges (xe).
// Each firing's input carries, after the payload, the first 16 samples of the next firing
// for every channel (zeros after the last), written by framer_blk, so the firings together
// compute the 'same' convolution of the whole frame.
// Input per firing: IN_CHANNELS * NSAMP_S payload + IN_CHANNELS * 16 right context.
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