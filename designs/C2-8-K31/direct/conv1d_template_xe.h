// conv1d_template_xe.h -- convolution layer after w1 with EXACT firing edges (xe), for odd
// kernel sizes up to 31.
//
// This copy serves C3-24-K31: the design directory comes first in the include path, so it
// replaces the shared kernel for this design only. It takes odd K up to 31 and computes
// as the shared kernel for K <= 15.
//
// The input of a firing carries IN_CHANNELS x 16 right-context samples after the payload,
// written by framer_blk; see kernels/conv1d_template_xe/conv1d_template_xe.h.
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
  // For K > 16 the row holds NSAMP_S + 32 so the second 32-sample load (at s + 16) of the
  // last block stays inside it.
  static constexpr unsigned NSAMP_PAD_RAW = NSAMP_S + (KERNEL_SIZE > 16 ? 32 : KERNEL_SIZE - 1);
  static constexpr unsigned NSAMP_PAD     = ((NSAMP_PAD_RAW + 15) / 16) * 16;
  static_assert(NSAMP_PAD == NSAMP_S + (KERNEL_SIZE > 16 ? 32 : 16),
                "xe: the tail must be one vector (K <= 16) or two (K > 16) per channel");
  static_assert(NZERO_PAD <= 16, "xe: framer_blk supplies 16 right-context samples per channel");
  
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