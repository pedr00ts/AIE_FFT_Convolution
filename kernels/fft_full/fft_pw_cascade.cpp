#include "fft_pw_cascade.h"

// Kernel-side only: the graph compiler also reads the header, without the cascade API.
// one 8-lane accumulator over the cascade, in CL-lane transfers
template<unsigned CL>
inline void pw_cas_write(output_cascade<cacc48>* __restrict c, const aie::accum<cacc48, 8>& a)
{
  if constexpr (CL == 8) { writeincr(c, a); }
  else { writeincr(c, a.template extract<4>(0)); writeincr(c, a.template extract<4>(1)); }
}
template<unsigned CL>
inline aie::accum<cacc48, 8> pw_cas_read(input_cascade<cacc48>* __restrict c)
{
  if constexpr (CL == 8) { return readincr_v<8>(c); }
  else {
    const aie::accum<cacc48, 4> lo = readincr_v<4>(c);
    const aie::accum<cacc48, 4> hi = readincr_v<4>(c);
    return aie::concat(lo, hi);
  }
}


template<unsigned NFFT, unsigned OG, unsigned CL>
void fft_pw_cascade_first<NFFT, OG, CL>::run(input_buffer<cint16>& __restrict x,
                                        const cint16 (&H)[OG * NFFT],
                                        output_cascade<cacc48>* __restrict cout)
{
    constexpr unsigned V = 8;
    const cint16* X = x.data();
    for (unsigned j = 0; j < NFFT; j += V)
        chess_prepare_for_pipelining
    {
        const aie::vector<cint16, V> xv = aie::load_v<V>(X + j);
        for (unsigned o = 0; o < OG; o++) {
            aie::accum<cacc48, V> acc = aie::mul(xv, aie::load_v<V>(H + o * NFFT + j));
            pw_cas_write<CL>(cout, acc);
        }
    }
}

template<unsigned NFFT, unsigned OG, unsigned CL>
void fft_pw_cascade_mid<NFFT, OG, CL>::run(input_buffer<cint16>& __restrict x,
                                      const cint16 (&H)[OG * NFFT],
                                      input_cascade<cacc48>* __restrict cin,
                                      output_cascade<cacc48>* __restrict cout)
{
    constexpr unsigned V = 8;
    const cint16* X = x.data();
    for (unsigned j = 0; j < NFFT; j += V)
        chess_prepare_for_pipelining
    {
        const aie::vector<cint16, V> xv = aie::load_v<V>(X + j);
        for (unsigned o = 0; o < OG; o++) {
            aie::accum<cacc48, V> acc = pw_cas_read<CL>(cin);
            acc = aie::mac(acc, xv, aie::load_v<V>(H + o * NFFT + j));
            pw_cas_write<CL>(cout, acc);
        }
    }
}

template<unsigned NFFT, unsigned OG, unsigned SHIFT_MUL, unsigned CL, unsigned SAT>
void fft_pw_cascade_last<NFFT, OG, SHIFT_MUL, CL, SAT>::run(input_buffer<cint16>& __restrict x,
                                                  const cint16 (&H)[OG * NFFT],
                                                  input_cascade<cacc48>* __restrict cin,
                                                  output_buffer<cint16>& __restrict y)
{
    aie::set_rounding(aie::rounding_mode::symmetric_inf);   // round half away from zero, as the model
    if constexpr (SAT) aie::set_saturation(aie::saturation_mode::saturate);
    constexpr unsigned V = 8;
    const cint16* X = x.data();
    cint16* Y = y.data();
    for (unsigned j = 0; j < NFFT; j += V)
        chess_prepare_for_pipelining
    {
        const aie::vector<cint16, V> xv = aie::load_v<V>(X + j);
        for (unsigned o = 0; o < OG; o++) {
            aie::accum<cacc48, V> acc = pw_cas_read<CL>(cin);
            acc = aie::mac(acc, xv, aie::load_v<V>(H + o * NFFT + j));
            aie::store_v(Y + o * NFFT + j, acc.template to_vector<cint16>(SHIFT_MUL));
        }
    }
}

template<unsigned NFFT, unsigned OG, unsigned SHIFT_MUL, unsigned CL, unsigned SAT>
void fft_pw_cascade_last2<NFFT, OG, SHIFT_MUL, CL, SAT>::run(input_buffer<cint16>& __restrict x,
                                                            const cint16 (&H)[OG * NFFT],
                                                            input_cascade<cacc48>* __restrict cin,
                                                            output_buffer<cint16>& __restrict y0,
                                                            output_buffer<cint16>& __restrict y1)
{
    aie::set_rounding(aie::rounding_mode::symmetric_inf);   // round half away from zero, as the model
    if constexpr (SAT) aie::set_saturation(aie::saturation_mode::saturate);
    constexpr unsigned V = 8, HALF = OG / 2;
    const cint16* X = x.data();
    cint16* Y0 = y0.data();
    cint16* Y1 = y1.data();
    for (unsigned j = 0; j < NFFT; j += V)
        chess_prepare_for_pipelining
    {
        const aie::vector<cint16, V> xv = aie::load_v<V>(X + j);
        // same cascade order as every kernel of the chain: per vector of bins, outputs 0..OG-1
        for (unsigned o = 0; o < HALF; o++) {
            aie::accum<cacc48, V> acc = pw_cas_read<CL>(cin);
            acc = aie::mac(acc, xv, aie::load_v<V>(H + o * NFFT + j));
            aie::store_v(Y0 + o * NFFT + j, acc.template to_vector<cint16>(SHIFT_MUL));
        }
        for (unsigned o = HALF; o < OG; o++) {
            aie::accum<cacc48, V> acc = pw_cas_read<CL>(cin);
            acc = aie::mac(acc, xv, aie::load_v<V>(H + o * NFFT + j));
            aie::store_v(Y1 + (o - HALF) * NFFT + j, acc.template to_vector<cint16>(SHIFT_MUL));
        }
    }
}

template<unsigned NFFT, unsigned OG, unsigned SHIFT_MUL, unsigned CL, unsigned SAT>
void fft_pw_cascade_last4<NFFT, OG, SHIFT_MUL, CL, SAT>::run(input_buffer<cint16>& __restrict x,
                                                            const cint16 (&H)[OG * NFFT],
                                                            input_cascade<cacc48>* __restrict cin,
                                                            output_buffer<cint16>& __restrict y0,
                                                            output_buffer<cint16>& __restrict y1,
                                                            output_buffer<cint16>& __restrict y2,
                                                            output_buffer<cint16>& __restrict y3)
{
    aie::set_rounding(aie::rounding_mode::symmetric_inf);   // round half away from zero, as the model
    if constexpr (SAT) aie::set_saturation(aie::saturation_mode::saturate);
    constexpr unsigned V = 8, Q = OG / 4;
    const cint16* X = x.data();
    cint16* Y[4] = { y0.data(), y1.data(), y2.data(), y3.data() };
    for (unsigned j = 0; j < NFFT; j += V)
        chess_prepare_for_pipelining
    {
        const aie::vector<cint16, V> xv = aie::load_v<V>(X + j);
        // same cascade order as every kernel of the chain: per vector of bins, outputs 0..OG-1
        for (unsigned q = 0; q < 4; q++)
            for (unsigned o = 0; o < Q; o++) {
                aie::accum<cacc48, V> acc = pw_cas_read<CL>(cin);
                acc = aie::mac(acc, xv, aie::load_v<V>(H + (q * Q + o) * NFFT + j));
                aie::store_v(Y[q] + o * NFFT + j, acc.template to_vector<cint16>(SHIFT_MUL));
            }
    }
}

