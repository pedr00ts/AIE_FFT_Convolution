#include "concat_nway_template.h"

// pure data movement: SEG is a multiple of 16 and both ends are vector-aligned, so this
// is aligned load/store throughout -- no unaligned store, which measured ~119 cycles
// each elsewhere in this design.
template<unsigned SEG>
static inline void cn_copy(const int16* __restrict s, int16* __restrict d)
{
    static_assert(SEG % 16 == 0, "SEG must be a multiple of the vector width");
    for (unsigned j = 0; j < SEG; j += 16)
        aie::store_v(d + j, aie::load_v<16>(s + j));
}

template<unsigned SEG>
void concat_nway<2, SEG>::run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1,
                             output_buffer<TT>& __restrict o)
{
    int16* d = o.data();
    cn_copy<SEG>(i0.data(), d + 0 * SEG);
    cn_copy<SEG>(i1.data(), d + 1 * SEG);
}

template<unsigned SEG>
void concat_nway<3, SEG>::run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1, input_buffer<TT>& __restrict i2,
                             output_buffer<TT>& __restrict o)
{
    int16* d = o.data();
    cn_copy<SEG>(i0.data(), d + 0 * SEG);
    cn_copy<SEG>(i1.data(), d + 1 * SEG);
    cn_copy<SEG>(i2.data(), d + 2 * SEG);
}

template<unsigned SEG>
void concat_nway<4, SEG>::run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1, input_buffer<TT>& __restrict i2, input_buffer<TT>& __restrict i3,
                             output_buffer<TT>& __restrict o)
{
    int16* d = o.data();
    cn_copy<SEG>(i0.data(), d + 0 * SEG);
    cn_copy<SEG>(i1.data(), d + 1 * SEG);
    cn_copy<SEG>(i2.data(), d + 2 * SEG);
    cn_copy<SEG>(i3.data(), d + 3 * SEG);
}

template<unsigned SEG>
void concat_nway<5, SEG>::run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1, input_buffer<TT>& __restrict i2, input_buffer<TT>& __restrict i3, input_buffer<TT>& __restrict i4,
                             output_buffer<TT>& __restrict o)
{
    int16* d = o.data();
    cn_copy<SEG>(i0.data(), d + 0 * SEG);
    cn_copy<SEG>(i1.data(), d + 1 * SEG);
    cn_copy<SEG>(i2.data(), d + 2 * SEG);
    cn_copy<SEG>(i3.data(), d + 3 * SEG);
    cn_copy<SEG>(i4.data(), d + 4 * SEG);
}

template<unsigned SEG>
void concat_nway<6, SEG>::run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1, input_buffer<TT>& __restrict i2, input_buffer<TT>& __restrict i3, input_buffer<TT>& __restrict i4, input_buffer<TT>& __restrict i5,
                             output_buffer<TT>& __restrict o)
{
    int16* d = o.data();
    cn_copy<SEG>(i0.data(), d + 0 * SEG);
    cn_copy<SEG>(i1.data(), d + 1 * SEG);
    cn_copy<SEG>(i2.data(), d + 2 * SEG);
    cn_copy<SEG>(i3.data(), d + 3 * SEG);
    cn_copy<SEG>(i4.data(), d + 4 * SEG);
    cn_copy<SEG>(i5.data(), d + 5 * SEG);
}

template<unsigned SEG>
void concat_nway<7, SEG>::run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1, input_buffer<TT>& __restrict i2, input_buffer<TT>& __restrict i3, input_buffer<TT>& __restrict i4, input_buffer<TT>& __restrict i5, input_buffer<TT>& __restrict i6,
                             output_buffer<TT>& __restrict o)
{
    int16* d = o.data();
    cn_copy<SEG>(i0.data(), d + 0 * SEG);
    cn_copy<SEG>(i1.data(), d + 1 * SEG);
    cn_copy<SEG>(i2.data(), d + 2 * SEG);
    cn_copy<SEG>(i3.data(), d + 3 * SEG);
    cn_copy<SEG>(i4.data(), d + 4 * SEG);
    cn_copy<SEG>(i5.data(), d + 5 * SEG);
    cn_copy<SEG>(i6.data(), d + 6 * SEG);
}

template<unsigned SEG>
void concat_nway<8, SEG>::run(input_buffer<TT>& __restrict i0, input_buffer<TT>& __restrict i1, input_buffer<TT>& __restrict i2, input_buffer<TT>& __restrict i3, input_buffer<TT>& __restrict i4, input_buffer<TT>& __restrict i5, input_buffer<TT>& __restrict i6, input_buffer<TT>& __restrict i7,
                             output_buffer<TT>& __restrict o)
{
    int16* d = o.data();
    cn_copy<SEG>(i0.data(), d + 0 * SEG);
    cn_copy<SEG>(i1.data(), d + 1 * SEG);
    cn_copy<SEG>(i2.data(), d + 2 * SEG);
    cn_copy<SEG>(i3.data(), d + 3 * SEG);
    cn_copy<SEG>(i4.data(), d + 4 * SEG);
    cn_copy<SEG>(i5.data(), d + 5 * SEG);
    cn_copy<SEG>(i6.data(), d + 6 * SEG);
    cn_copy<SEG>(i7.data(), d + 7 * SEG);
}