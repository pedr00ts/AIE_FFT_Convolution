#pragma once
#include <adf.h>
using namespace adf;

// Concatenates two equal-size windows (A then B) into one window of twice the size.
// TT_DATA defaults to int16.
template <unsigned ELEMENTS_PER_TILE, typename TT_DATA = int16>
class concat_template {
public:
    void run(input_buffer<TT_DATA>& in_A, input_buffer<TT_DATA>& in_B, output_buffer<TT_DATA>& out);
    static void registerKernelClass( void ) {
        REGISTER_FUNCTION( concat_template::run );
    }
};