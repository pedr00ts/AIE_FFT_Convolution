// conv1d_template.h -- convolution layer after w1, for odd kernel sizes up to 31; see
// conv1d_template.cpp.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>

using namespace adf;

template<unsigned NSAMP, unsigned IN_CHANNELS, unsigned OUT_CHANNELS, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT, int ACT_SHIFT=0>
class conv1d_template {
public:
  typedef int16 TT_DATA;
private:
  static constexpr unsigned NSAMP_S       = NSAMP / NSPLIT;
  static constexpr unsigned NZERO_PAD     = (KERNEL_SIZE - 1) / 2;
  // For K > 16 the row holds NSAMP_S + 32 so the second 32-sample load (at s + 16) of the
  // last block stays inside it.
  static constexpr unsigned NSAMP_PAD_RAW = NSAMP_S + (KERNEL_SIZE > 16 ? 32 : KERNEL_SIZE - 1);
  static constexpr unsigned NSAMP_PAD     = ((NSAMP_PAD_RAW + 15) / 16) * 16;
  
  alignas(32) TT_DATA local_padded_buf[IN_CHANNELS * NSAMP_PAD];
  alignas(16) TT_DATA left_ctx[IN_CHANNELS * NZERO_PAD];
  int invoke_cnt;

public:
  conv1d_template( void );
  void run( input_buffer<TT_DATA>&        __restrict data_i,
            const TT_DATA              (&weights)[NWEIGHTS],
            const TT_DATA              (&biases)[OUT_CHANNELS],
            output_buffer<TT_DATA>&       __restrict data_o);

  static void registerKernelClass( void ) { REGISTER_FUNCTION( conv1d_template::run ); }
};