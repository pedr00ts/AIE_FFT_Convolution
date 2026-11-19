// conv1d_w1_xe.cpp -- first convolution layer, with exact firing edges, for odd kernel
// sizes up to 31; see conv1d_w1_xe.h.
//
// This copy serves C3-24-K31: the design directory comes first in the include path, so it
// replaces the shared kernel for this design only. It takes odd K up to 31 and computes
// as the shared kernel for K <= 15.
//
// Each firing runs in two steps:
//   1. One pass de-interleaves 16 IQ pairs per aligned 32-element load into an I row and
//      a Q row. The NZERO_PAD offset is absorbed with shuffle_down_fill so every store is
//      aligned (an unaligned store costs ~119 cycles here, an aligned one 1-2). The left
//      context enters as the top lanes of the "previous" vector and the right padding is the
//      right context that framer_w1 appends to the input, so nothing needs pre-zeroing.
//   2. The convolution is an aie::sliding_mac<16, 8> per channel for every 16 outputs of
//      a node, with the weights of the node as vector operands loaded once per node.
//   For 9 <= K <= 15 each channel takes two 8-tap passes, and for 17 <= K <= 31 ceil(K/8)
//   passes over two 32-sample vectors (at s and s+16); the rows then hold one more
//   vector, of zeros.
// The products are accumulated in acc48 without intermediate rounding, then shifted, and
// the bias and ReLU applied.
#include <adf.h>
#include <aie_api/aie.hpp>
#include "conv1d_w1_xe.h"

// W1_REFERENCE = 1 selects a slow but plainly correct path for any kernel size, one tap at a
// time with the weight broadcast, on the same padded I/Q buffers, to cross-check the
// sliding_mac paths below. Define it with --aie.Xpreproc=-DW1_REFERENCE=1 among the
// compiler options.
#ifndef W1_REFERENCE
#define W1_REFERENCE 0
#endif

template<unsigned NSAMP, unsigned NNODES, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT, int ACT_SHIFT, int ACT_SHIFT_BIAS>
conv1d_w1_xe<NSAMP,NNODES,KERNEL_SIZE,NWEIGHTS,NSPLIT,ACT_SHIFT,ACT_SHIFT_BIAS>::conv1d_w1_xe(void) {
    aie::set_rounding(aie::rounding_mode::symmetric_inf);
    aie::set_saturation(aie::saturation_mode::saturate);
    invoke_cnt = 0;
    for (int i = 0; i < 2 * NZERO_PAD; i++) left_ctx[i] = 0;
    // No buffer zeroing: run() writes every destination vector of both channels.
}

template<unsigned NSAMP, unsigned NNODES, unsigned KERNEL_SIZE, unsigned NWEIGHTS, unsigned NSPLIT, int ACT_SHIFT, int ACT_SHIFT_BIAS>
void conv1d_w1_xe<NSAMP,NNODES,KERNEL_SIZE,NWEIGHTS,NSPLIT,ACT_SHIFT,ACT_SHIFT_BIAS>::run(
    input_buffer<TT_DATA>&         __restrict data_iq,
    const TT_DATA                 (&weights)[NWEIGHTS],
    const TT_DATA                 (&biases)[NNODES],
    output_buffer<TT_DATA>&        __restrict data_o)
{
    constexpr unsigned NSRC = NSAMP_REAL / 16;      // source vectors per channel
    constexpr unsigned NDST = NSAMP_PADV / 16;      // destination vectors = NSRC + 1 (+2 for K > 16)
    constexpr unsigned SH   = 16 - NZERO_PAD;       // shuffle amount absorbing the offset

    const TT_DATA* p_in = data_iq.data();
    TT_DATA* bufI = this->local_pad;
    TT_DATA* bufQ = this->local_pad + NSAMP_PADV;

    // ---- 1. de-interleave into padded channel buffers, aligned stores only ------------
    // Destination vector m of a channel holds x[16m-3 .. 16m+12], i.e.
    //     shuffle_down_fill(prev, cur, 13) = [prev[13..15], cur[0..12]].
    // m = 0: prev carries the left context in its top lanes (zeros on the first firing).
    // m = NSRC: cur is the appended right context (xe); m = NSRC+1 (K > 16 only): zeros.
    {
        aie::vector<TT_DATA,16> prevI = aie::zeros<TT_DATA,16>();
        aie::vector<TT_DATA,16> prevQ = aie::zeros<TT_DATA,16>();
        if (this->invoke_cnt > 0) {
            for (int j = 0; j < NZERO_PAD; j++) {
                prevI[SH + j] = this->left_ctx[j];
                prevQ[SH + j] = this->left_ctx[NZERO_PAD + j];
            }
        }
        for (unsigned m = 0; m < NDST; m++)
            chess_prepare_for_pipelining
        {
            aie::vector<TT_DATA,16> curI, curQ;
            if (m <= NSRC) {
                // xe: m = NSRC reads the 16 right-context pairs appended after the payload
                aie::vector<TT_DATA,32> viq = aie::load_v<32>(p_in + 32 * m);  // 16 IQ pairs
                curI = aie::filter_even(viq, 1);
                curQ = aie::filter_odd(viq, 1);
            } else {
                curI = aie::zeros<TT_DATA,16>();
                curQ = aie::zeros<TT_DATA,16>();
            }
            aie::store_v(bufI + 16 * m, aie::shuffle_down_fill(prevI, curI, SH));
            aie::store_v(bufQ + 16 * m, aie::shuffle_down_fill(prevQ, curQ, SH));
            prevI = curI;
            prevQ = curQ;
        }
    }

    // ---- save the last NZERO_PAD samples of each channel as the next left context -----
    // buf[i] holds x[i - NZERO_PAD], so the last payload samples sit at NSAMP_REAL .. +2.
    for (int j = 0; j < NZERO_PAD; j++) {
        this->left_ctx[j]             = bufI[NSAMP_REAL + j];
        this->left_ctx[NZERO_PAD + j] = bufQ[NSAMP_REAL + j];
    }
    this->invoke_cnt = (this->invoke_cnt + 1) % NSPLIT;

    // ---- 2. convolution: sliding_mac, weights hoisted per node --------------------------
    // out[s] = sum_t wI[t]*x_I[s+t-3] + wQ[t]*x_Q[s+t-3] = sum_t wI[t]*bufI[s+t] + ...
    // 8 taps with the 8th forced to zero. Weight layout per node: [I_t0..t6, Q_t0..t6].
    // The Q taps are loaded from one element EARLIER and shifted down, so the last node's
    // load never reads past the end of the weight array.
    constexpr unsigned LANES = 16, PTS = 8;
    auto p_out = aie::begin_restrict_vector<16>(data_o);

    if constexpr (W1_REFERENCE) {
        static_assert(KERNEL_SIZE <= 16, "the reference path shuffles by t < 16 only");
        // ---- reference: out[s] = sum_t wI[t]*bufI[s+t] + wQ[t]*bufQ[s+t], tap by tap --------
        for (unsigned out_n = 0; out_n < NNODES; out_n++) {
            const TT_DATA* p_wI = weights + out_n * 2 * KERNEL_SIZE;
            const TT_DATA* p_wQ = p_wI + KERNEL_SIZE;
            const aie::vector<TT_DATA,LANES> v_bias = aie::broadcast<TT_DATA,LANES>(biases[out_n]);
            for (unsigned s = 0; s < NSAMP_REAL; s += LANES) {
                aie::accum<acc48,LANES> acc = aie::zeros<acc48,LANES>();
                const aie::vector<TT_DATA,16> iLo = aie::load_v<16>(bufI + s), iHi = aie::load_v<16>(bufI + s + 16);
                const aie::vector<TT_DATA,16> qLo = aie::load_v<16>(bufQ + s), qHi = aie::load_v<16>(bufQ + s + 16);
                for (unsigned t = 0; t < KERNEL_SIZE; t++) {
                    aie::vector<TT_DATA,16> vi = iLo;   // no ?: -- the AIE compiler rejects mixed operand types
                    if (t) vi = aie::shuffle_down_fill(iLo, iHi, t);
                    aie::vector<TT_DATA,16> vq = qLo;
                    if (t) vq = aie::shuffle_down_fill(qLo, qHi, t);
                    acc = aie::mac(acc, vi, aie::broadcast<TT_DATA,16>(p_wI[t]));
                    acc = aie::mac(acc, vq, aie::broadcast<TT_DATA,16>(p_wQ[t]));
                }
                aie::vector<TT_DATA,LANES> vout =
                    aie::add(acc.template to_vector<TT_DATA>(ACT_SHIFT), v_bias);
                *p_out++ = aie::max(vout, TT_DATA(0));
            }
        }
    } else if constexpr (KERNEL_SIZE <= 8) {
        // ---- K <= 8: one 8-tap sliding_mac per channel -----------------------------------
        for (unsigned out_n = 0; out_n < NNODES; out_n++) {
            const TT_DATA* p_wI = weights + out_n * 2 * KERNEL_SIZE;
            const TT_DATA* p_wQ = p_wI + KERNEL_SIZE;

            aie::vector<TT_DATA,PTS> vcI = aie::load_unaligned_v<PTS>(p_wI);   // I_t0..t6, Q_t0
            for (unsigned t = KERNEL_SIZE; t < PTS; t++) vcI.set(TT_DATA(0), t);
            aie::vector<TT_DATA,PTS> vcQ = aie::shuffle_down_fill(
                aie::load_unaligned_v<PTS>(p_wQ - 1), aie::zeros<TT_DATA,PTS>(), 1);  // Q_t0..t6, 0

            const aie::vector<TT_DATA,LANES> v_bias = aie::broadcast<TT_DATA,LANES>(biases[out_n]);

            for (unsigned s = 0; s < NSAMP_REAL; s += LANES)
                chess_prepare_for_pipelining
            {
                aie::accum<acc48,LANES> acc = aie::zeros<acc48,LANES>();
                acc = aie::sliding_mac<LANES,PTS>(acc, vcI, 0, aie::load_v<32>(bufI + s), 0);
                acc = aie::sliding_mac<LANES,PTS>(acc, vcQ, 0, aie::load_v<32>(bufQ + s), 0);
                aie::vector<TT_DATA,LANES> vout =
                    aie::add(acc.template to_vector<TT_DATA>(ACT_SHIFT), v_bias);
                *p_out++ = aie::max(vout, TT_DATA(0));
            }
        }
    } else if constexpr (KERNEL_SIZE <= 16) {
        // ---- 9 <= K <= 15: taps 0..7 and 8..K-1 as two 8-tap sliding_macs per channel ----
        // Same construction as conv1d_template: the high taps are loaded from an 8-wide
        // window ENDING at tap K-1 and shifted down by 16-K with zero fill, so no load reads
        // past the weight array. Weights hoisted per node.
        for (unsigned out_n = 0; out_n < NNODES; out_n++) {
            const TT_DATA* p_wI = weights + out_n * 2 * KERNEL_SIZE;
            const TT_DATA* p_wQ = p_wI + KERNEL_SIZE;
            const aie::vector<TT_DATA,8> loI = aie::load_unaligned_v<8>(p_wI);
            const aie::vector<TT_DATA,8> hiI = aie::shuffle_down_fill(
                aie::load_unaligned_v<8>(p_wI + KERNEL_SIZE - 8), aie::zeros<TT_DATA,8>(), 16 - KERNEL_SIZE);
            const aie::vector<TT_DATA,8> loQ = aie::load_unaligned_v<8>(p_wQ);
            const aie::vector<TT_DATA,8> hiQ = aie::shuffle_down_fill(
                aie::load_unaligned_v<8>(p_wQ + KERNEL_SIZE - 8), aie::zeros<TT_DATA,8>(), 16 - KERNEL_SIZE);
            const aie::vector<TT_DATA,LANES> v_bias = aie::broadcast<TT_DATA,LANES>(biases[out_n]);

            for (unsigned s = 0; s < NSAMP_REAL; s += LANES)
                chess_prepare_for_pipelining
            {
                const aie::vector<TT_DATA,32> dI = aie::load_v<32>(bufI + s);
                const aie::vector<TT_DATA,32> dQ = aie::load_v<32>(bufQ + s);
                aie::accum<acc48,LANES> acc = aie::zeros<acc48,LANES>();
                acc = aie::sliding_mac<LANES,8>(acc, loI, 0, dI, 0);
                acc = aie::sliding_mac<LANES,8>(acc, hiI, 0, dI, 8);
                acc = aie::sliding_mac<LANES,8>(acc, loQ, 0, dQ, 0);
                acc = aie::sliding_mac<LANES,8>(acc, hiQ, 0, dQ, 8);
                aie::vector<TT_DATA,LANES> vout =
                    aie::add(acc.template to_vector<TT_DATA>(ACT_SHIFT), v_bias);
                *p_out++ = aie::max(vout, TT_DATA(0));
            }
        }
    } else {
        // ---- 17 <= K <= 31: NP = ceil(K/8) 8-tap passes per channel -------------------------
        // Pass p uses taps 8p..8p+7 on data starting 8p after s: passes 0,1 on the 32-sample
        // vector at s (lanes 0 and 8), passes 2,3 on the vector at s+16. Taps of all passes but
        // the last are full 8-wide loads; the last pass loads the window ending at tap K-1 and
        // shifts it down by 8*NP-K with zero fill. Weights hoisted per node.
        constexpr unsigned NP  = (KERNEL_SIZE + 7) / 8;
        constexpr unsigned SHL = 8 * NP - KERNEL_SIZE;
        static_assert(NSAMP_PADV >= NSAMP_REAL + 32, "row must hold the s+16 load of the last block");
        for (unsigned out_n = 0; out_n < NNODES; out_n++) {
            const TT_DATA* p_wI = weights + out_n * 2 * KERNEL_SIZE;
            const TT_DATA* p_wQ = p_wI + KERNEL_SIZE;
            const aie::vector<TT_DATA,8> i0 = aie::load_unaligned_v<8>(p_wI);
            const aie::vector<TT_DATA,8> i1 = aie::load_unaligned_v<8>(p_wI + 8);
            // taps 16..23 as a full pass only when NP == 4; for NP == 3 that load would read past
            // the last node's Q taps, so it is not issued
            aie::vector<TT_DATA,8> i2 = aie::zeros<TT_DATA,8>(), q2 = aie::zeros<TT_DATA,8>();
            if constexpr (NP == 4) {
                i2 = aie::load_unaligned_v<8>(p_wI + 16);
                q2 = aie::load_unaligned_v<8>(p_wQ + 16);
            }
            const aie::vector<TT_DATA,8> il = aie::shuffle_down_fill(
                aie::load_unaligned_v<8>(p_wI + KERNEL_SIZE - 8), aie::zeros<TT_DATA,8>(), SHL);
            const aie::vector<TT_DATA,8> q0 = aie::load_unaligned_v<8>(p_wQ);
            const aie::vector<TT_DATA,8> q1 = aie::load_unaligned_v<8>(p_wQ + 8);
            const aie::vector<TT_DATA,8> ql = aie::shuffle_down_fill(
                aie::load_unaligned_v<8>(p_wQ + KERNEL_SIZE - 8), aie::zeros<TT_DATA,8>(), SHL);
            const aie::vector<TT_DATA,LANES> v_bias = aie::broadcast<TT_DATA,LANES>(biases[out_n]);

            for (unsigned s = 0; s < NSAMP_REAL; s += LANES)
                chess_prepare_for_pipelining
            {
                aie::accum<acc48,LANES> acc = aie::zeros<acc48,LANES>();
                const aie::vector<TT_DATA,32> dI0 = aie::load_v<32>(bufI + s);
                acc = aie::sliding_mac<LANES,8>(acc, i0, 0, dI0, 0);
                acc = aie::sliding_mac<LANES,8>(acc, i1, 0, dI0, 8);
                const aie::vector<TT_DATA,32> dI1 = aie::load_v<32>(bufI + s + 16);
                if constexpr (NP == 3) {
                    acc = aie::sliding_mac<LANES,8>(acc, il, 0, dI1, 0);
                } else {
                    acc = aie::sliding_mac<LANES,8>(acc, i2, 0, dI1, 0);
                    acc = aie::sliding_mac<LANES,8>(acc, il, 0, dI1, 8);
                }
                const aie::vector<TT_DATA,32> dQ0 = aie::load_v<32>(bufQ + s);
                acc = aie::sliding_mac<LANES,8>(acc, q0, 0, dQ0, 0);
                acc = aie::sliding_mac<LANES,8>(acc, q1, 0, dQ0, 8);
                const aie::vector<TT_DATA,32> dQ1 = aie::load_v<32>(bufQ + s + 16);
                if constexpr (NP == 3) {
                    acc = aie::sliding_mac<LANES,8>(acc, ql, 0, dQ1, 0);
                } else {
                    acc = aie::sliding_mac<LANES,8>(acc, q2, 0, dQ1, 0);
                    acc = aie::sliding_mac<LANES,8>(acc, ql, 0, dQ1, 8);
                }
                aie::vector<TT_DATA,LANES> vout =
                    aie::add(acc.template to_vector<TT_DATA>(ACT_SHIFT), v_bias);
                *p_out++ = aie::max(vout, TT_DATA(0));
            }
        }
    }
}