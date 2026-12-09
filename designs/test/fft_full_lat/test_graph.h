// test_graph.h -- unit test of the kernels the latency-reduced full-FFT designs add
// (fft-full-s1024, fft-full-s512), each on its own PLIO ports, so that the x86 and AI Engine
// simulations can be compared with each other and with exact expected values (compare.py):
//   y4a..y4d  a chain of three pointwise kernels for 4 output channels ending in
//             fft_pw_cascade_last4, one output channel per port
//   yv0, yv1  fft_frontend_w1_chv, 1,024 samples, K = 7, NFFT = 2,048, channel I and Q
//   yv31      fft_frontend_w1_chv, K = 31 (the largest skew), channel Q
//   ys1       fft_frontend_w1_ch (the scalar version) on the same input, channel Q, K = 7
//   yi        DSP Library inverse FFT taking 4 blocks of 256 per firing, the one window of the
//             new designs not yet checked in designs/test/fft_windows (x86 against aiesim)
#pragma once
#include <adf.h>
#include "fft_ifft_dit_1ch_graph.hpp"
#include "fft_pw_cascade.h"
#include "fft_frontend_w1_ch.h"
#include "fft_frontend_w1_chv.h"
using namespace adf;
namespace dsplib = xf::dsp::aie::fft::dit_1ch;

static constexpr unsigned T_NFFT = 64, T_OG = 4, T_SM = 12;
static constexpr unsigned F_NS = 1024, F_NFFT = 2048;

class test_graph : public graph {
public:
  input_plio  px[3], pfin, pxi;
  output_plio py[4], pv0, pv1, pv31, ps1, pyi;
  port<direction::in> h[3];
  kernel k[3], fv0, fv1, fv31, fs1;
  dsplib::fft_ifft_dit_1ch_graph<cint16, cint16, 256, 0, 8, 1, 0, 4 * 256> I;

  test_graph() {
    k[0] = kernel::create_object<fft_pw_cascade_first<T_NFFT, T_OG, 8>>();
    k[1] = kernel::create_object<fft_pw_cascade_mid<T_NFFT, T_OG, 8>>();
    k[2] = kernel::create_object<fft_pw_cascade_last4<T_NFFT, T_OG, T_SM, 8, 1>>();
    for (unsigned c = 0; c < 3; c++) {
      source(k[c]) = "fft_pw_cascade.cpp"; runtime<ratio>(k[c]) = 0.6;
      px[c] = input_plio::create("x" + std::to_string(c), plio_64_bits, "data/x" + std::to_string(c) + ".txt");
      connect<>(px[c].out[0], k[c].in[0]); dimensions(k[c].in[0]) = { T_NFFT };
      connect<parameter>(h[c], async(k[c].in[1])); single_buffer(k[c].in[1]);
    }
    connect<>(k[0].out[0], k[1].in[2]);
    connect<>(k[1].out[0], k[2].in[2]);
    const char* q = "abcd";
    for (unsigned i = 0; i < 4; i++) {
      py[i] = output_plio::create(std::string("y4") + q[i], plio_64_bits, std::string("data/y4") + q[i] + ".txt");
      connect<>(k[2].out[i], py[i].in[0]); dimensions(k[2].out[i]) = { T_OG / 4 * T_NFFT };
    }

    fv0  = kernel::create_object<fft_frontend_w1_chv<F_NS, 7, F_NFFT, 0>>();
    fv1  = kernel::create_object<fft_frontend_w1_chv<F_NS, 7, F_NFFT, 1>>();
    fv31 = kernel::create_object<fft_frontend_w1_chv<F_NS, 31, F_NFFT, 1>>();
    fs1  = kernel::create_object<fft_frontend_w1_ch<F_NS, 7, F_NFFT, 1>>();
    source(fv0) = "fft_frontend_w1_chv.cpp"; source(fv1) = "fft_frontend_w1_chv.cpp";
    source(fv31) = "fft_frontend_w1_chv.cpp"; source(fs1) = "fft_frontend_w1_ch.cpp";
    runtime<ratio>(fv0) = 0.6; runtime<ratio>(fv1) = 0.6; runtime<ratio>(fv31) = 0.6; runtime<ratio>(fs1) = 0.6;
    pfin = input_plio::create("fin", plio_64_bits, "data/fin.txt");
    pv0  = output_plio::create("yv0",  plio_64_bits, "data/yv0.txt");
    pv1  = output_plio::create("yv1",  plio_64_bits, "data/yv1.txt");
    pv31 = output_plio::create("yv31", plio_64_bits, "data/yv31.txt");
    ps1  = output_plio::create("ys1",  plio_64_bits, "data/ys1.txt");
    connect<>(pfin.out[0], fv0.in[0]);  dimensions(fv0.in[0])  = { 2 * F_NS };
    connect<>(pfin.out[0], fv1.in[0]);  dimensions(fv1.in[0])  = { 2 * F_NS };
    connect<>(pfin.out[0], fv31.in[0]); dimensions(fv31.in[0]) = { 2 * F_NS };
    connect<>(pfin.out[0], fs1.in[0]);  dimensions(fs1.in[0])  = { 2 * F_NS };
    connect<>(fv0.out[0], pv0.in[0]);   dimensions(fv0.out[0])  = { F_NFFT };
    connect<>(fv1.out[0], pv1.in[0]);   dimensions(fv1.out[0])  = { F_NFFT };
    connect<>(fv31.out[0], pv31.in[0]); dimensions(fv31.out[0]) = { F_NFFT };
    connect<>(fs1.out[0], ps1.in[0]);   dimensions(fs1.out[0])  = { F_NFFT };

    pxi = input_plio::create("xi", plio_64_bits, "data/xi.txt");
    pyi = output_plio::create("yi", plio_64_bits, "data/yi.txt");
    connect<>(pxi.out[0], I.in[0]); connect<>(I.out[0], pyi.in[0]);
  }
};
