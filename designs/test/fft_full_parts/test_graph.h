// test_graph.h -- unit test of the kernels the full-FFT designs use in ways the overlap-save
// designs never did, each on its own PLIO input and output, so that the x86 and AI Engine
// simulations of every part can be compared directly (compare.py).
#pragma once
#include <adf.h>
#include "fft_ifft_dit_1ch_graph.hpp"
#include "fft_pw_cascade.h"
#include "fft_frontend_ch_async_graph.h"
#include "fft_save_regroup_async_graph.h"
using namespace adf;
namespace dsplib = xf::dsp::aie::fft::dit_1ch;

static constexpr unsigned T_NFFT = 64, T_OG = 2, T_SM = 12;

// a chain of three pointwise kernels (input channels 0, 1, 2) for 2 output channels
template<unsigned CL, unsigned SAT>
class chain3 : public graph {
public:
  port<input> x[3];
  port<direction::in> h[3];
  port<output> y;
  kernel k[3];
  chain3() {
    k[0] = kernel::create_object<fft_pw_cascade_first<T_NFFT, T_OG, CL>>();
    k[1] = kernel::create_object<fft_pw_cascade_mid<T_NFFT, T_OG, CL>>();
    k[2] = kernel::create_object<fft_pw_cascade_last<T_NFFT, T_OG, T_SM, CL, SAT>>();
    for (unsigned c = 0; c < 3; c++) {
      source(k[c]) = "fft_pw_cascade.cpp"; runtime<ratio>(k[c]) = 0.6;
      connect<>(x[c], k[c].in[0]); dimensions(k[c].in[0]) = { T_NFFT };
      connect<parameter>(h[c], async(k[c].in[1])); single_buffer(k[c].in[1]);
    }
    connect<>(k[0].out[0], k[1].in[2]);
    connect<>(k[1].out[0], k[2].in[2]);
    connect<>(k[2].out[0], y); dimensions(k[2].out[0]) = { T_OG * T_NFFT };
  }
};

// the same chain ending in fft_pw_cascade_last2: output 0 on y0, output 1 on y1
class chain3_split : public graph {
public:
  port<input> x[3];
  port<direction::in> h[3];
  port<output> y0, y1;
  kernel k[3];
  chain3_split() {
    k[0] = kernel::create_object<fft_pw_cascade_first<T_NFFT, T_OG, 8>>();
    k[1] = kernel::create_object<fft_pw_cascade_mid<T_NFFT, T_OG, 8>>();
    k[2] = kernel::create_object<fft_pw_cascade_last2<T_NFFT, T_OG, T_SM, 8, 1>>();
    for (unsigned c = 0; c < 3; c++) {
      source(k[c]) = "fft_pw_cascade.cpp"; runtime<ratio>(k[c]) = 0.6;
      connect<>(x[c], k[c].in[0]); dimensions(k[c].in[0]) = { T_NFFT };
      connect<parameter>(h[c], async(k[c].in[1])); single_buffer(k[c].in[1]);
    }
    connect<>(k[0].out[0], k[1].in[2]);
    connect<>(k[1].out[0], k[2].in[2]);
    connect<>(k[2].out[0], y0); dimensions(k[2].out[0]) = { T_OG / 2 * T_NFFT };
    connect<>(k[2].out[1], y1); dimensions(k[2].out[1]) = { T_OG / 2 * T_NFFT };
  }
};

class test_graph : public graph {
public:
  input_plio  px[3], pxf, pfin, pvin;
  output_plio pya, pyb, pys, pyt, pyc, pyf, pyv, py2a, py2b;
  port<direction::in> ha[3], hb[3], hs[3], ht[3], h2[3], bv;

  chain3<8, 0> A;      // as built
  chain3<4, 0> B;      // 4-lane cascade transfers
  chain3<8, 1> S;      // saturation set explicitly
  chain3<4, 1> T;      // both
  chain3_split P;      // last kernel with two outputs, saturating
  dsplib::fft_ifft_dit_1ch_graph<cint16, cint16, 1024, 0, 10, 1, 0, 4 * 1024> C;
  fft_frontend_ch_async_graph<1, 1, 2, 128, 7, 256, 1, 2> F;
  fft_save_regroup_async_graph<4, 128, 7, 256, 1, 1> V;

  test_graph() {
    for (unsigned c = 0; c < 3; c++) {
      px[c] = input_plio::create("x" + std::to_string(c), plio_64_bits, "data/x" + std::to_string(c) + ".txt");
      connect<>(px[c].out[0], A.x[c]); connect<>(px[c].out[0], B.x[c]);
      connect<>(px[c].out[0], S.x[c]); connect<>(px[c].out[0], T.x[c]);
      connect<parameter>(ha[c], A.h[c]); connect<parameter>(hb[c], B.h[c]);
      connect<parameter>(hs[c], S.h[c]); connect<parameter>(ht[c], T.h[c]);
      connect<>(px[c].out[0], P.x[c]); connect<parameter>(h2[c], P.h[c]);
    }
    pya = output_plio::create("ya", plio_64_bits, "data/ya.txt"); connect<>(A.y, pya.in[0]);
    pyb = output_plio::create("yb", plio_64_bits, "data/yb.txt"); connect<>(B.y, pyb.in[0]);
    pys = output_plio::create("ys", plio_64_bits, "data/ys.txt"); connect<>(S.y, pys.in[0]);
    pyt = output_plio::create("yt", plio_64_bits, "data/yt.txt"); connect<>(T.y, pyt.in[0]);
    py2a = output_plio::create("y2a", plio_64_bits, "data/y2a.txt"); connect<>(P.y0, py2a.in[0]);
    py2b = output_plio::create("y2b", plio_64_bits, "data/y2b.txt"); connect<>(P.y1, py2b.in[0]);

    pxf = input_plio::create("xf", plio_64_bits, "data/xf.txt");
    pyc = output_plio::create("yc", plio_64_bits, "data/yc.txt");
    connect<>(pxf.out[0], C.in[0]); connect<>(C.out[0], pyc.in[0]);

    pfin = input_plio::create("fin", plio_64_bits, "data/fin.txt");
    pyf  = output_plio::create("yf", plio_64_bits, "data/yf.txt");
    connect<stream>(pfin.out[0], F.data_i); connect<>(F.out_blocks, pyf.in[0]);

    pvin = input_plio::create("vin", plio_64_bits, "data/vin.txt");
    pyv  = output_plio::create("yv", plio_64_bits, "data/yv.txt");
    connect<>(pvin.out[0], V.in_blocks); connect<parameter>(bv, V.biases);
    connect<>(V.data_o, pyv.in[0]);
  }
};
