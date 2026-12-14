#!/usr/bin/env bash
# Compile and time designs whose saved placement no longer fits the graph.
#
#   cd designs
#   ./retry_full.sh C3-8/fft-full C2-8-K15/fft-full
#
# make timing is tried with each placement in turn until one compiles and simulates:
#   none   the compiler places everything
#   free   <design>/placement.aiecst without the layers in FREE (default w3)
#   tiles  only the kernel tiles of <design>/placement.aiecst, without the FREE layers
# ATTEMPTS="free tiles" skips the first. make gen and x86all must have been run by
# run_queue.sh. Outputs go to <design>/queue_timing_<attempt>.out; a design that succeeds
# gets a .queue_done marker.
set -o pipefail
cd "$(dirname "$0")" || exit 1
FREE=${FREE:-w3}
LOG=${LOG:-$PWD/retry_$(date +%Y%m%d_%H%M%S).log}
echo "log: $LOG"
for d in "$@"; do
  d=${d%/}
  if [ ! -f "$d/Makefile" ]; then echo "$(date +%T) $d: no Makefile, skipping"; continue; fi
  if [ -f "$d/.queue_done" ]; then echo "$(date +%T) $d: done before, skipping"; continue; fi
  impl=direct; [[ $d == *fft* ]] && impl=fft
  echo "=== $(date +%T) START $d"
  ok=""
  for att in ${ATTEMPTS:-none free tiles}; do
    pins=""
    if [ $att != none ]; then
      [ -f "$d/placement.aiecst" ] || { echo "    no $d/placement.aiecst: no '$att' attempt"; continue; }
      opt=""; [ $att = tiles ] && opt=--tiles-only
      python3 ../analysis/free_layer_placement.py "$d/placement.aiecst" "$d/placement_$att.aiecst" \
          --free $FREE $opt 2>&1 | sed 's/^/    /' || continue
      pins=placement_$att.aiecst
    fi
    echo "--- $(date +%T) $d: make timing, placement: $att"
    rm -f "$d/aiesimulator_output/data/data_o.txt"
    make -C "$d" timing PINS="$pins" > "$d/queue_timing_$att.out" 2>&1
    if [ -s "$d/aiesimulator_output/data/data_o.txt" ]; then ok=$att; break; fi
    echo "    no output; the errors in $d/queue_timing_$att.out:"
    grep -E "ERROR|Segmentation|free\(\)|core dumped|placement failed" "$d/queue_timing_$att.out" \
      | grep -v "Simulator config Json" | head -4 | sed 's/^/      /'
  done
  if [ -z "$ok" ]; then echo "=== $(date +%T) FAILED $d: no placement worked"; continue; fi
  ( cd "$d" && python3 ../../../analysis/compare_radioml_top.py --impl $impl \
      --got aiesimulator_output/data/data_o.txt ) 2>&1 | grep -E "inferences compared|vs numpy int16|differ from the int16|every frame agrees|CONFIDENT" | tail -6 | sed 's/^/    aiesim: /'
  python3 ../analysis/sim_interval.py "$d/aiesimulator_output/data/data_o.txt" 2>&1 | sed 's/^/    /'
  touch "$d/.queue_done"
  echo "=== $(date +%T) DONE $d (placement: $ok)"
done 2>&1 | tee -a "$LOG"
