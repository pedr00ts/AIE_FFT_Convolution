#include "concat_spectrum.h"

// Pure movement: aligned vector loads from each shard's window, written straight to the
// stream in shard order, so channels come out ascending and H needs no permutation.
template<unsigned SEG>
static inline void cs_copy(const cint16* __restrict s, output_stream<cint16>* __restrict o)
{
    static_assert(SEG % 8 == 0, "SEG must be a multiple of the cint16 vector width");
    constexpr unsigned VEC = 8;                     // 8 cint16 = 32 bytes
    for (unsigned j = 0; j < SEG; j += VEC)
        writeincr(o, aie::load_v<VEC>(s + j));
}

template<unsigned SEG>
void concat_spectrum<2, SEG>::run(
    input_buffer<cint16>& __restrict i0, input_buffer<cint16>& __restrict i1,
    output_stream<cint16>* __restrict o)
{
    cs_copy<SEG>(i0.data(), o); cs_copy<SEG>(i1.data(), o);
}

template<unsigned SEG>
void concat_spectrum<3, SEG>::run(
    input_buffer<cint16>& __restrict i0, input_buffer<cint16>& __restrict i1,
    input_buffer<cint16>& __restrict i2,
    output_stream<cint16>* __restrict o)
{
    cs_copy<SEG>(i0.data(), o); cs_copy<SEG>(i1.data(), o); cs_copy<SEG>(i2.data(), o);
}

template<unsigned SEG>
void concat_spectrum<4, SEG>::run(
    input_buffer<cint16>& __restrict i0, input_buffer<cint16>& __restrict i1,
    input_buffer<cint16>& __restrict i2, input_buffer<cint16>& __restrict i3,
    output_stream<cint16>* __restrict o)
{
    cs_copy<SEG>(i0.data(), o); cs_copy<SEG>(i1.data(), o);
    cs_copy<SEG>(i2.data(), o); cs_copy<SEG>(i3.data(), o);
}