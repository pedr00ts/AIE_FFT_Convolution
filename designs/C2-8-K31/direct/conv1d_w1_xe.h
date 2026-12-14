// First convolution layer with exact firing edges (xe), for odd kernel sizes up to 31.
// This design's copy of the shared kernel. Each firing's input holds 16 I/Q pairs after its
// payload, written by framer_w1. For K > 16 each row holds NSAMP_REAL + 32 samples.
#pragma once
#include <adf.h>
#include <aie_api/aie.hpp>

using namespace adf;

// Input: I and Q interleaved. Output: NNODES channels.
template<unsigned NSAMP, unsigned NNODES, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT,
         int ACT_SHIFT=0, int ACT_SHIFT_BIAS=0>
class conv1d_w1_xe {
public:
  typedef int16 TT_DATA;
private:
  static constexpr int NSAMP_REAL = NSAMP / (2 * NSPLIT);  // IQ pairs per firing
  static constexpr int NZERO_PAD  = (KERNEL_SIZE - 1) / 2;  // centred: 3 for K=7, 7 for K=15
  // Per-channel buffer: payload offset by NZERO_PAD, rounded up to whole vectors, plus one
  // vector for the last 32-element load.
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