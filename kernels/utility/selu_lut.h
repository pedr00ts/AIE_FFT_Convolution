// selu_lut.h -- SELU for int16 pre-activations: exact integer multiply for x >= 0, host-built
// lookup table for x < 0. Shared by dense_w16_lut and dense_w17_lut; it lives in utility/ so
// there is exactly ONE copy (x86sim compiles all kernel sources into one translation unit,
// so a helper defined in each kernel's .cpp would be a redefinition there).
#pragma once
#include <aie_api/aie.hpp>
#include <cstdint>

// SELU_SCALE * 2^30, rounded: exact to far below 1 LSB for any int16 input
static constexpr int64_t SELU_LAMBDA_Q30 = 1128181595LL;

template<unsigned NLUT>
inline aie::vector<int16,16> selu_lut16(aie::vector<int16,16> v, const int16* __restrict lut)
{
  aie::vector<int16,16> r;
  for (unsigned i = 0; i < 16; i++)
    chess_prepare_for_pipelining
  {
    const int32_t x = v.get(i);
    int32_t y;
    if (x >= 0) {
      y = (int32_t)(((int64_t)x * SELU_LAMBDA_Q30 + (1LL << 29)) >> 30);   // round half away (x >= 0)
      if (y > 32767) y = 32767;
    } else {
      int32_t k = -x;                                                       // 1 .. 32768
      if (k > (int32_t)NLUT) k = (int32_t)NLUT;
      y = lut[k - 1];
    }
    r.set((int16)y, i);
  }
  return r;
}