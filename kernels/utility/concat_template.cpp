#include "concat_template.h"
#include <aie_api/aie.hpp>

// Append concat (channel-major layouts): copy the whole A window then the whole B window.
// Raw-pointer scalar copy via .data() -- exact for ANY ELEMENTS_PER_TILE, any datatype.
template <unsigned ELEMENTS_PER_TILE, typename TT_DATA>
void concat_template<ELEMENTS_PER_TILE, TT_DATA>::run(
    input_buffer<TT_DATA>& in_A, input_buffer<TT_DATA>& in_B, output_buffer<TT_DATA>& out)
{
    const TT_DATA* __restrict pA = in_A.data();
    const TT_DATA* __restrict pB = in_B.data();
    TT_DATA*       __restrict pO = out.data();
    for (unsigned i = 0; i < ELEMENTS_PER_TILE; i++) pO[i] = pA[i];                    // A
    for (unsigned i = 0; i < ELEMENTS_PER_TILE; i++) pO[ELEMENTS_PER_TILE + i] = pB[i]; // B
}