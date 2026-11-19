#include "spectrum_stream.h"

template<unsigned N>
void spectrum_stream<N>::run(input_buffer<cint16>& __restrict in,
                             output_stream<cint16>* __restrict out)
{
    const cint16* p = in.data();
    for (unsigned j = 0; j < N; j += 8)
        writeincr(out, aie::load_v<8>(p + j));
}