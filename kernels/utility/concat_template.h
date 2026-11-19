#pragma once
#include <adf.h>
using namespace adf;

// Concatenates two equal-size input windows (A then B) into one output window of 2x size.
// Templated on the element type so ONE kernel serves int16 (RadioML) and int8 (MobileNet).
// TT_DATA defaults to int16 so existing RadioML instantiations concat_template<N> are unchanged.
template <unsigned ELEMENTS_PER_TILE, typename TT_DATA = int16>
class concat_template {
public:
    void run(input_buffer<TT_DATA>& in_A, input_buffer<TT_DATA>& in_B, output_buffer<TT_DATA>& out);
    static void registerKernelClass( void ) {
        REGISTER_FUNCTION( concat_template::run );
    }
};