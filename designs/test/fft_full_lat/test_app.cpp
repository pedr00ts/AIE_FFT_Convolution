#include <fstream>
#include <iostream>
#include "test_graph.h"

test_graph g;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main() {
  g.init();
  static cint16 h[T_OG * T_NFFT];
  for (unsigned c = 0; c < 3; c++) {
    std::ifstream f("data/h" + std::to_string(c) + ".txt");
    if (!f) { std::cerr << "MISSING data/h" << c << ".txt\n"; return 1; }
    for (unsigned i = 0; i < T_OG * T_NFFT; i++) { f >> h[i].real; f >> h[i].imag; }
    g.update(g.h[c], h, T_OG * T_NFFT);
  }
  g.run(4);
  g.end();
  return 0;
}
#endif
