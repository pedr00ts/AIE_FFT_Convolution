// Convolution layer after w1 with exact firing edges, for odd kernel sizes up to 31.
// This design's copy of the shared kernel, with the convolution paths of conv1d_template.cpp
// here. For K > 16 each row has one more vector, of zeros.
#include <adf.h>
#include <aie_api/aie.hpp>
#include "conv1d_template_xe.h"
#include "aie_arch_compat.h"   // conv_acc_t: acc48 on AIE1, acc64 on AIE-ML

template<unsigned NSAMP, unsigned IN_CHANNELS, unsigned OUT_CHANNELS, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT, int ACT_SHIFT>
conv1d_template_xe<NSAMP,IN_CHANNELS,OUT_CHANNELS,KERNEL_SIZE,NWEIGHTS,NSPLIT,ACT_SHIFT>::conv1d_template_xe(void) {
  aie::set_rounding(aie::rounding_mode::symmetric_inf);
  aie::set_saturation(aie::saturation_mode::saturate);
  invoke_cnt = 0;
  for (int i = 0; i < (int)(IN_CHANNELS * NZERO_PAD); i++) left_ctx[i] = 0;

  // No buffer zeroing: run() writes every destination vector on every firing.
}

template<unsigned NSAMP, unsigned IN_CHANNELS, unsigned OUT_CHANNELS, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT, int ACT_SHIFT>
void conv1d_template_xe<NSAMP,IN_CHANNELS,OUT_CHANNELS,KERNEL_SIZE,NWEIGHTS,NSPLIT,ACT_SHIFT>::run(
    input_buffer<TT_DATA>&        __restrict data_i,
    const TT_DATA              (&weights)[NWEIGHTS],
    const TT_DATA              (&biases)[OUT_CHANNELS],
    output_buffer<TT_DATA>&       __restrict data_o)
{
  const TT_DATA* p_in = data_i.data();

  // Marshalling with aligned stores only (an unaligned store costs about 119 cycles).
  // Destination vector m is shuffle_down_fill(prev, cur, 16 - NZERO_PAD): the top NZERO_PAD
  // lanes of the previous source vector and the rest of the current one. For m = 0, prev
  // holds the left context; the last vector shuffles against the right context.
  {
    constexpr unsigned NSRC = NSAMP_S   / 16;      // source vectors per channel
    constexpr unsigned NDST = NSAMP_PAD / 16;      // destination vectors (NSRC + 1, or + 2 for K > 16)
    constexpr unsigned SH   = 16 - NZERO_PAD;

    constexpr unsigned chunk_len = (NSAMP >= 128) ? NSAMP_S / 2 : NSAMP_S;
    constexpr unsigned HALF      = (NSAMP >= 128) ? NSRC / 2    : NSRC;

    const TT_DATA* s0 = p_in;
    const TT_DATA* s1 = p_in + chunk_len * IN_CHANNELS;   // unused when NSAMP < 128
    const TT_DATA* sc = p_in + NSAMP_S * IN_CHANNELS;     // xe: right context, 16 per channel

    TT_DATA* base = this->local_padded_buf;

    for (unsigned k = 0; k < IN_CHANNELS; k++)
        chess_prepare_for_pipelining
    {
      // Left context in the top NZERO_PAD lanes; all zeros on the first firing.
      aie::vector<TT_DATA,16> prev = aie::zeros<TT_DATA,16>();
      if (this->invoke_cnt > 0) {
        const TT_DATA* ctx = this->left_ctx + k * NZERO_PAD;
        for (unsigned j = 0; j < NZERO_PAD; j++) prev[SH + j] = ctx[j];
      }

      for (unsigned m = 0; m < NDST; m++) {
        aie::vector<TT_DATA,16> cur;
        if (m < NSRC) {
          cur = (m < HALF) ? aie::load_v<16>(s0 + m * 16)
                           : aie::load_v<16>(s1 + (m - HALF) * 16);
        } else if (m == NSRC) {
          cur = aie::load_v<16>(sc);               // xe: tail = next firing's first 16 samples
        } else {
          cur = aie::zeros<TT_DATA,16>();          // K > 16 only: second tail vector
        }
        aie::store_v(base + m * 16, aie::shuffle_down_fill(prev, cur, SH));
        prev = cur;
      }

      s0   += chunk_len;
      s1   += chunk_len;
      sc   += 16;
      base += NSAMP_PAD;
    }
  }

  // Save the right edge as the left context of the next firing
  for (unsigned k = 0; k < IN_CHANNELS; k++) {
      const TT_DATA* b = this->local_padded_buf + k * NSAMP_PAD;
      TT_DATA* ctx = this->left_ctx + k * NZERO_PAD;
      for (unsigned j = 0; j < NZERO_PAD; j++) ctx[j] = b[NSAMP_S + j];
  }

  this->invoke_cnt = (this->invoke_cnt + 1) % NSPLIT;

  auto p_out = aie::begin_restrict_vector<16>(data_o);

  // Convolution with aie::sliding_mac<LANES, PTS>: PTS is a power of two >= KERNEL_SIZE, with
  // the extra taps set to zero. NSAMP_PAD leaves room for the 32-element data load of the
  // last output block.
  constexpr unsigned LANES = 16;
  static_assert(KERNEL_SIZE % 2 == 1 && KERNEL_SIZE <= 31, "odd kernel sizes up to 31");
  // Marshalling needs NZERO_PAD < 16, and for K > 16 the last block reads 32 samples at s + 16,
  // so the padded row holds NSAMP_S + 32.
  static_assert(NZERO_PAD < 16, "marshalling shift needs NZERO_PAD < 16");
  static_assert(KERNEL_SIZE <= 16 || NSAMP_PAD >= NSAMP_S + 32, "padded row too short for K > 16");

  if constexpr (KERNEL_SIZE <= 8) {
    // K <= 8: one sliding_mac of PTS taps
    constexpr unsigned PTS = (KERNEL_SIZE <= 2) ? 2 : (KERNEL_SIZE <= 4) ? 4 : 8;
    for (unsigned out_n = 0; out_n < OUT_CHANNELS; out_n++) {
      const TT_DATA* p_w_out = weights + out_n * IN_CHANNELS * KERNEL_SIZE;
      const aie::vector<TT_DATA,LANES> v_bias = aie::broadcast<TT_DATA,LANES>(biases[out_n]);

      for (unsigned s = 0; s < NSAMP_S; s += LANES) {
        aie::accum<conv_acc_t,LANES> acc = aie::zeros<conv_acc_t,LANES>();

        for (unsigned in_k = 0; in_k < IN_CHANNELS; in_k++) {
          // Taps of this (out_n, in_k) pair; unaligned because KERNEL_SIZE is odd
          aie::vector<TT_DATA,PTS> vc =
              aie::load_unaligned_v<PTS>(p_w_out + in_k * KERNEL_SIZE);
          for (unsigned t = KERNEL_SIZE; t < PTS; t++) vc.set(TT_DATA(0), t);  // pad taps

          aie::vector<TT_DATA,32> vd =
              aie::load_v<32>(this->local_padded_buf + in_k * NSAMP_PAD + s);

          acc = aie::sliding_mac<LANES, PTS>(acc, vc, 0, vd, 0);
        }

        aie::vector<TT_DATA,LANES> vout =
            aie::add(acc.template to_vector<TT_DATA>(ACT_SHIFT), v_bias);
        *p_out++ = aie::max(vout, TT_DATA(0));
      }
    }
  } else if constexpr (KERNEL_SIZE <= 16) {
    // 9 <= K <= 15: two 8-tap sliding_macs on the same data vector. The upper taps are loaded
    // from a window ending at tap K-1 and shifted down, so no load reads past the weights.
    for (unsigned out_n = 0; out_n < OUT_CHANNELS; out_n++) {
      const TT_DATA* p_w_out = weights + out_n * IN_CHANNELS * KERNEL_SIZE;
      const aie::vector<TT_DATA,LANES> v_bias = aie::broadcast<TT_DATA,LANES>(biases[out_n]);

      for (unsigned s = 0; s < NSAMP_S; s += LANES) {
        aie::accum<conv_acc_t,LANES> acc = aie::zeros<conv_acc_t,LANES>();

        for (unsigned in_k = 0; in_k < IN_CHANNELS; in_k++) {
          const TT_DATA* p_t = p_w_out + in_k * KERNEL_SIZE;
          aie::vector<TT_DATA,8> vlo = aie::load_unaligned_v<8>(p_t);
          aie::vector<TT_DATA,8> vhi = aie::shuffle_down_fill(
              aie::load_unaligned_v<8>(p_t + KERNEL_SIZE - 8), aie::zeros<TT_DATA,8>(), 16 - KERNEL_SIZE);

          aie::vector<TT_DATA,32> vd =
              aie::load_v<32>(this->local_padded_buf + in_k * NSAMP_PAD + s);

          acc = aie::sliding_mac<LANES, 8>(acc, vlo, 0, vd, 0);
          acc = aie::sliding_mac<LANES, 8>(acc, vhi, 0, vd, 8);
        }

        aie::vector<TT_DATA,LANES> vout =
            aie::add(acc.template to_vector<TT_DATA>(ACT_SHIFT), v_bias);
        *p_out++ = aie::max(vout, TT_DATA(0));
      }
    }
  } else {
    // 17 <= K <= 31: NP = ceil(K/8) 8-tap passes. Pass p uses taps 8p..8p+7 on the data from 8p
    // after s: passes 0 and 1 on the vector at s, 2 and 3 on the vector at s + 16. The last pass
    // loads the window ending at tap K-1 and shifts it down, so no load reads past the weights.
    constexpr unsigned NP  = (KERNEL_SIZE + 7) / 8;     // 3 for K = 17..23, 4 for K = 25..31
    constexpr unsigned SHL = 8 * NP - KERNEL_SIZE;      // zero-filled lanes of the last pass
    for (unsigned out_n = 0; out_n < OUT_CHANNELS; out_n++) {
      const TT_DATA* p_w_out = weights + out_n * IN_CHANNELS * KERNEL_SIZE;
      const aie::vector<TT_DATA,LANES> v_bias = aie::broadcast<TT_DATA,LANES>(biases[out_n]);

      for (unsigned s = 0; s < NSAMP_S; s += LANES) {
        aie::accum<conv_acc_t,LANES> acc = aie::zeros<conv_acc_t,LANES>();

        for (unsigned in_k = 0; in_k < IN_CHANNELS; in_k++) {
          const TT_DATA* p_t = p_w_out + in_k * KERNEL_SIZE;
          const TT_DATA* p_d = this->local_padded_buf + in_k * NSAMP_PAD + s;
          const aie::vector<TT_DATA,8> c0 = aie::load_unaligned_v<8>(p_t);
          const aie::vector<TT_DATA,8> c1 = aie::load_unaligned_v<8>(p_t + 8);
          const aie::vector<TT_DATA,8> cl = aie::shuffle_down_fill(
              aie::load_unaligned_v<8>(p_t + KERNEL_SIZE - 8), aie::zeros<TT_DATA,8>(), SHL);

          const aie::vector<TT_DATA,32> vd0 = aie::load_v<32>(p_d);
          acc = aie::sliding_mac<LANES, 8>(acc, c0, 0, vd0, 0);
          acc = aie::sliding_mac<LANES, 8>(acc, c1, 0, vd0, 8);

          const aie::vector<TT_DATA,32> vd1 = aie::load_v<32>(p_d + 16);
          if constexpr (NP == 3) {
            acc = aie::sliding_mac<LANES, 8>(acc, cl, 0, vd1, 0);
          } else {
            const aie::vector<TT_DATA,8> c2 = aie::load_unaligned_v<8>(p_t + 16);
            acc = aie::sliding_mac<LANES, 8>(acc, c2, 0, vd1, 0);
            acc = aie::sliding_mac<LANES, 8>(acc, cl, 0, vd1, 8);
          }
        }

        aie::vector<TT_DATA,LANES> vout =
            aie::add(acc.template to_vector<TT_DATA>(ACT_SHIFT), v_bias);
        *p_out++ = aie::max(vout, TT_DATA(0));
      }
    }
  }
}