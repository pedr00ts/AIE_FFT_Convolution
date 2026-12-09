#!/usr/bin/env bash
# trace_figure.sh -- kernel-state timelines of a few inferences, for slide figures like thesis
# Figure 4.9: each design is rebuilt to run ITER inferences (default 4, as Figure 4.9), simulated
# with a VCD dump to the end of the run, and every kernel's states (running / lock wait /
# stream wait / memory stall) written per BIN microseconds (default 0.1).
#
#   cd designs
#   ./trace_figure.sh C3-8/direct C3-8/fft-async C3-8/fft-full-s1024
#
# Per design D, in a sibling folder D-trace<ITER> (made once, its files refreshed each run):
#   1. the Makefile and aie.cfg of D, with the graph generator's --iterations set to ITER
#   2. make gen (needs RADIOML_DATA), then the simulation compile (make aiecom), with D's own
#      simulation placement (D/placement_sim.aiecst, else D/Work/temp/..._mapped.aiecst) when it
#      has one: the graph
#      is the same apart from the iteration count, so the placement fits and the compiler does not
#      have to place a design it once failed to place
#   3. aiesimulator with a VCD dump (trace.vcd), stopped at US microseconds if still running
#   4. vcd_tiles.py gantt over every kernel (analysis/trace_tiles.py names the tiles)
# D itself is not touched. Results: <copy>/trace_gantt.txt and logs, packed into OUT
# (default ~/mega/figure_traces.tgz). Delete each copy's trace.vcd (GBs) once the figure is made.
set -o pipefail
cd "$(dirname "$0")" || exit 1
TOOLS=${TOOLS:-$HOME/dissertacao/Radio-ML/Tutorial}
ITER=${ITER:-4}
US=${US:-600}
BIN=${BIN:-0.1}
OUT=${OUT:-$HOME/mega/figure_traces.tgz}
[ -f "$TOOLS/vcd_tiles.py" ] || { echo "no $TOOLS/vcd_tiles.py: set TOOLS"; exit 1; }
[ -n "$RADIOML_DATA" ] || { echo "set RADIOML_DATA (make gen needs calib.hdf5)"; exit 1; }
files=()
for d in "$@"; do
  d=${d%/}; t="$d-trace$ITER"
  [ -f "$d/Makefile" ] || { echo "$(date +%T) $d: no Makefile, skipping"; continue; }
  echo "=== $(date +%T) $d -> $t, $ITER inferences"
  mkdir -p "$t"
  cp "$d/aie.cfg" "$t/"
  sed -E "s/--iterations [0-9]+/--iterations $ITER/" "$d/Makefile" > "$t/Makefile"
  grep -q -- "--iterations $ITER" "$t/Makefile" || { echo "    no --iterations in $d/Makefile"; continue; }
  # D's simulation placement: placement_sim.aiecst (kept by board_build.sh before a board
  # compile), else Work/temp's mapped placement; a board (GMIO) one loses its port locations
  pins=""; src=""
  if [ -f "$d/placement_sim.aiecst" ]; then src="$d/placement_sim.aiecst"
  elif [ -f "$d/Work/temp/radioml_top_app_aie_mapped.aiecst" ]; then src="$d/Work/temp/radioml_top_app_aie_mapped.aiecst"; fi
  if [ -n "$src" ]; then
    if grep -q '"gmio_' "$src"; then
      python3 ../analysis/free_layer_placement.py "$src" "$t/placement_trace.aiecst" --drop-io | sed 's/^/    /'
    else cp "$src" "$t/placement_trace.aiecst"; fi
    pins=placement_trace.aiecst
  fi
  echo "--- $(date +%T) $t: make gen"
  make -C "$t" gen > "$t/trace_gen.out" 2>&1 || { tail -5 "$t/trace_gen.out" | sed 's/^/    /'; continue; }
  echo "--- $(date +%T) $t: compile for simulation, placement: ${pins:-none}"
  make -C "$t" aiecom PINS="$pins" > "$t/trace_compile.out" 2>&1
  if [ ! -f "$t/Work/temp/radioml_top_app_aie_mapped.aiecst" ]; then
    echo "    compile failed:"; grep -E "ERROR|Segmentation|placement failed" "$t/trace_compile.out" | head -4 | sed 's/^/      /'; continue
  fi
  echo "--- $(date +%T) $t: traced simulation (stops at $US us at the latest)"
  ( cd "$t" && aiesimulator --pkg-dir=./Work --dump-vcd=trace \
      --simulation-cycle-timeout=$(( US * 1250 )) > trace_sim.log 2>&1 )
  [ -s "$t/trace.vcd" ] || { echo "    no trace.vcd; the end of $t/trace_sim.log:"; tail -10 "$t/trace_sim.log" | sed 's/^/    /'; continue; }
  ls -lh "$t/trace.vcd" | sed 's/^/    /'
  grep -E "^T " "$t/aiesimulator_output/data/data_o.txt" 2>/dev/null | head -1 | sed 's/^/    first output: /'
  echo "--- $(date +%T) $t: timelines, $BIN us per column"
  python3 "$TOOLS/vcd_tiles.py" list "$t/trace.vcd" --match 'cm\.event_trace\.event28_active$' > "$t/trace_present.txt"
  tiles=$(python3 ../analysis/trace_tiles.py "$t/Work/temp/radioml_top_app_aie_mapped.aiecst" "$t/trace_present.txt" 2> "$t/trace_tiles.log")
  sed 's/^/    /' "$t/trace_tiles.log"
  [ -n "$tiles" ] || continue
  python3 "$TOOLS/vcd_tiles.py" gantt "$t/trace.vcd" --tiles "$tiles" --bin "$BIN" --to "$US" > "$t/trace_gantt.txt"
  echo "    $(grep -c . "$t/trace_gantt.txt") lines in $t/trace_gantt.txt"
  files+=("$t/trace_gantt.txt" "$t/trace_tiles.log" "$t/trace_sim.log" "$t/Work/temp/radioml_top_app_aie_mapped.aiecst" "$t/aiesimulator_output/data/data_o.txt")
done
[ ${#files[@]} -gt 0 ] && tar czf "$OUT" "${files[@]}" && ls -l "$OUT"
echo "=== $(date +%T) done"
