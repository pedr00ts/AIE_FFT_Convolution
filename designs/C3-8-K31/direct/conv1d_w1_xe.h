// conv1d_w1_xe.h -- first convolution layer with EXACT firing edges (xe), for odd kernel
// sizes up to 31.
//
// This copy serves C3-24-K31: the design directory comes first in the include path, so it
// replaces the shared kernel for this design only. It takes odd K up to 31 and computes
// as the shared kernel for K <= 15.
//
// A firing's input holds 16 IQ pairs after its payload: the first samples of the NEXT
// firing, or zeros after the last one, written by framer_w1. The right padding of each
// firing reads them. For K > 16 each row holds NSAMP_REAL + 32 samples, so the second
// 32-sample load of the last block stays inside it.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>

using namespace adf;

// First layer: 2 input channels (I, Q) arriving INTERLEAVED, NNODES output channels.
// De-interleaved once per firing into two channel-major padded buffers using aligned
// stores only, then aie::sliding_mac per (node, 16-sample block, channel); see the .cpp.
template<unsigned NSAMP, unsigned NNODES, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT,
         int ACT_SHIFT=0, int ACT_SHIFT_BIAS=0>
class conv1d_w1_xe {
public:
  typedef int16 TT_DATA;
private:
  static constexpr int NSAMP_REAL = NSAMP / (2 * NSPLIT);  // IQ pairs per firing
  static constexpr int NZERO_PAD  = (KERNEL_SIZE - 1) / 2;  // centred: 3 for K=7, 7 for K=15
  // Per-channel buffer: payload shifted right by NZERO_PAD, rounded up to whole vectors,
  // plus one vector so a 32-element load at the last block stays in bounds.
  static constexpr int NSAMP_PADV = NSAMP_REAL + (KERNEL_SIZE > 16 ? 32 : 16);

  static_assert(NSAMP_REAL % 16 == 0, "samples per firing must be a multiple of 16");
  static_assert(KERNEL_SIZE % 2 == 1 && KERNEL_SIZE <= 31, "odd kernel sizes up to 31");
  static_assert(NZERO_PAD <= 16, "xe: framer_w1 supplies 16 right-context IQ pairs");

  alignas(32) TT_DATA local_pad[2 * NSAMP_PADV];     // [I channel | Q channel]
  alignas(16) TT_DATA left_ctx[2 * NZERO_PAD];       // [I_-3 I_-2 I_-1 | Q_-3 Q_-2 Q_-1]
  int invoke_cnt;

public:
  conv1d_w1_xe( void );
  void run( input_buffer<TT_DATA>&         __restrict data_iq,
            const TT_DATA                 (&weights)[NWEIGHTS],
            const TT_DATA                 (&biases)[NNODES],
            output_buffer<TT_DATA>&        __restrict data_o);

  static void registerKernelClass( void ) { REGISTER_FUNCTION( conv1d_w1_xe::run ); }
};