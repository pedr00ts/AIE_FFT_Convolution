#!/usr/bin/env bash
# trace_latency.sh -- trace the first inferences of built designs and turn each trace into a
# per-kernel timeline (run / lock wait / stream wait / memory stall), to see where latency goes.
#
#   cd designs
#   ./trace_latency.sh C4-8/direct C4-8/fft-full
#
# Uses each design's current Work/ as it is (build first with make timing or make simall; this
# does not recompile). Per design:
#   1. aiesimulator with a VCD dump, stopped after US microseconds (default 160: the first
#      output comes at ~52 us for direct C4-8 and ~113 us for full FFT C4-8)
#   2. the tiles the trace has, matched to the kernels of the build's placement (trace_tiles.py)
#   3. vcd_tiles.py gantt over all kernels, BIN us per column (default 0.25)
# The run overwrites the design's aiesimulator_output/ (only the first inferences), and leaves
# <design>/trace_lat.vcd (a few GB): delete it once the timelines are checked.
# Everything small goes to OUT (default ~/mega/latency_trace.tgz).
set -o pipefail
cd "$(dirname "$0")" || exit 1
TOOLS=${TOOLS:-$HOME/dissertacao/Radio-ML/Tutorial}
US=${US:-160}
BIN=${BIN:-0.25}
OUT=${OUT:-$HOME/mega/latency_trace.tgz}
[ -f "$TOOLS/vcd_tiles.py" ] || { echo "no $TOOLS/vcd_tiles.py: set TOOLS"; exit 1; }
files=()
for d in "$@"; do
  d=${d%/}
  map="$d/Work/temp/radioml_top_app_aie_mapped.aiecst"
  [ -f "$map" ] || { echo "$(date +%T) $d: no $map, build it first"; continue; }
  echo "=== $(date +%T) $d: traced simulation, first $US us"
  ( cd "$d" && aiesimulator --pkg-dir=./Work --dump-vcd=trace_lat \
      --simulation-cycle-timeout=$(( US * 1250 )) > trace_lat_sim.log 2>&1 )
  if [ ! -s "$d/trace_lat.vcd" ]; then
    echo "    no trace written; the end of $d/trace_lat_sim.log:"; tail -15 "$d/trace_lat_sim.log" | sed 's/^/    /'
    continue
  fi
  ls -lh "$d/trace_lat.vcd" | sed 's/^/    /'
  echo "--- $(date +%T) $d: kernels -> tiles"
  python3 "$TOOLS/vcd_tiles.py" list "$d/trace_lat.vcd" --match 'cm\.event_trace\.event28_active$' > "$d/trace_lat_present.txt"
  tiles=$(python3 ../analysis/trace_tiles.py "$map" "$d/trace_lat_present.txt" 2> "$d/trace_lat_tiles.log")
  sed 's/^/    /' "$d/trace_lat_tiles.log"
  [ -n "$tiles" ] || continue
  echo "--- $(date +%T) $d: timeline, $BIN us per column"
  python3 "$TOOLS/vcd_tiles.py" gantt "$d/trace_lat.vcd" --tiles "$tiles" --bin "$BIN" --to "$US" > "$d/trace_lat_gantt.txt"
  echo "    $(grep -c . "$d/trace_lat_gantt.txt") lines in $d/trace_lat_gantt.txt"
  files+=("$d/trace_lat_gantt.txt" "$d/trace_lat_tiles.log" "$d/trace_lat_sim.log")
done
[ ${#files[@]} -gt 0 ] && tar czf "$OUT" "${files[@]}" && ls -l "$OUT"
echo "=== $(date +%T) done"
