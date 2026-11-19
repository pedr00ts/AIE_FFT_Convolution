// conv1d_template_xe.cpp -- convolution layer after w1, with exact firing edges; see
    // conv1d_template_xe.h.
    //
    // Each firing runs in two steps:
    //   1. Marshalling. The input of the firing is copied into IN_CHANNELS padded rows of
    //      NSAMP_PAD samples: the left context kept from the previous firing, the payload, and
    //      the right context that framer_blk appends to the input. The copy uses aligned
    //      vector stores only.
    //   2. Convolution with aie::sliding_mac, the taps of each (output, input) channel pair as
    //      one coefficient vector, then shift, bias and ReLU.
    // The accumulator type comes from aie_arch_compat.h (acc48 on the AIE).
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

  // No buffer zeroing: run() writes every one of the NSAMP_PAD/16 destination vectors of
  // each channel (head, payload and tail) on every firing.
}

template<unsigned NSAMP, unsigned IN_CHANNELS, unsigned OUT_CHANNELS, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT, int ACT_SHIFT>
void conv1d_template_xe<NSAMP,IN_CHANNELS,OUT_CHANNELS,KERNEL_SIZE,NWEIGHTS,NSPLIT,ACT_SHIFT>::run(
    input_buffer<TT_DATA>&        __restrict data_i,
    const TT_DATA              (&weights)[NWEIGHTS],
    const TT_DATA              (&biases)[OUT_CHANNELS],
    output_buffer<TT_DATA>&       __restrict data_o)
{
  const TT_DATA* p_in = data_i.data();

  // ---- marshalling: every store aligned ----------------------------------------------
  //
  // An unaligned vector store costs ~119 cycles here (a read-modify-write of two aligned
  // words, which also prevents pipelining); an unaligned load costs only ~6 more than an
  // aligned one. So every STORE is aligned and the NZERO_PAD offset is absorbed with a
  // shuffle.
  //
  // Destination vector m covers base[16m .. 16m+16), which is payload P[16m - NZERO_PAD
  // .. 16m + 16 - NZERO_PAD). Building it as
  //     shuffle_down_fill(prev, cur, 16 - NZERO_PAD)
  // takes the top NZERO_PAD lanes of the previous source vector and the bottom
  // (16 - NZERO_PAD) of the current one -- exactly that window.
  //
  // m = 0 uses a "previous" vector holding the left context in its top lanes (zeros on the
  // first firing of an inference), and m = NDST-1 shuffles against the right context.
  {
    constexpr unsigned NSRC = NSAMP_S   / 16;      // source vectors per channel
    constexpr unsigned NDST = NSAMP_PAD / 16;      // destination vectors (= NSRC + 1)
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
      // previous-vector seed: left context in the top NZERO_PAD lanes, zeros elsewhere.
      // invoke_cnt == 0 means no history, so it stays all zeros.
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
        } else {
          cur = aie::load_v<16>(sc);               // xe: tail = next firing's first samples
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

  // ---- save the right edge as next firing's left context -----------------------------
  for (unsigned k = 0; k < IN_CHANNELS; k++) {
      const TT_DATA* b = this->local_padded_buf + k * NSAMP_PAD;
      TT_DATA* ctx = this->left_ctx + k * NZERO_PAD;
      for (unsigned j = 0; j < NZERO_PAD; j++) ctx[j] = b[NSAMP_S + j];
  }

  this->invoke_cnt = (this->invoke_cnt + 1) % NSPLIT;

  auto p_out = aie::begin_restrict_vector<16>(data_o);

  // ---- convolution via aie::sliding_mac -----------------------------------------------
  //
  // One sliding_mac<LANES, PTS> takes a coefficient vector and a data vector and produces
  // LANES outputs over PTS taps. The shift of the data between taps happens inside the
  // operation, and the weights are a vector operand rather than a scalar load and
  // broadcast per tap, so each (out_n, s, in_k) costs one coefficient load, one data load
  // and one sliding_mac.
  //
  // PTS must be a power of two >= KERNEL_SIZE, so K=7 uses 8 taps with the last coefficient
  // forced to zero. The data vector needs (LANES-1) + (PTS-1) + 1 = 23 elements for
  // LANES=16, PTS=8; a 32-element load covers it, and NSAMP_PAD is sized so that the last
  // s = NSAMP_S-16 still has 32 elements available.
  constexpr unsigned LANES = 16;
  static_assert(KERNEL_SIZE % 2 == 1 && KERNEL_SIZE <= 15, "odd kernel sizes up to 15");

  if (KERNEL_SIZE <= 8) {
    // ---- K <= 8: one sliding_mac of PTS taps -----------------------------------------
    constexpr unsigned PTS = (KERNEL_SIZE <= 2) ? 2 : (KERNEL_SIZE <= 4) ? 4 : 8;
    for (unsigned out_n = 0; out_n < OUT_CHANNELS; out_n++) {
      const TT_DATA* p_w_out = weights + out_n * IN_CHANNELS * KERNEL_SIZE;
      const aie::vector<TT_DATA,LANES> v_bias = aie::broadcast<TT_DATA,LANES>(biases[out_n]);

      for (unsigned s = 0; s < NSAMP_S; s += LANES) {
        aie::accum<conv_acc_t,LANES> acc = aie::zeros<conv_acc_t,LANES>();

        for (unsigned in_k = 0; in_k < IN_CHANNELS; in_k++) {
          // taps for this (out_n, in_k); unaligned because KERNEL_SIZE is odd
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
  } else {
    // ---- 9 <= K <= 15: two 8-tap sliding_macs on the same data vector ----------------
    // Uses the sliding_mac<16,8> shape of the K <= 8 path twice. Taps 0..7 come from
    // an 8-wide load at the channel's first tap; taps 8..K-1 from an 8-wide load that ENDS
    // at tap K-1 (taps K-8..K-1), shifted down by 16-K lanes with zero fill -- so no load
    // ever reads past the weight array, even for the last (out_n, in_k). The second
    // sliding_mac starts 8 samples into the 32-sample data vector: it reads lanes up to
    // 8 + 15 + 7 = 30 of 31. Verified against exact convolution for K = 9, 11, 15.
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
  }
}