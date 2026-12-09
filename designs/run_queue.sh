#!/usr/bin/env bash
# run_queue.sh -- generate, check and simulate designs one after another.
#
#   cd designs
#   ./run_queue.sh C3-8/direct C3-8/fft-sync C3-8/fft-async
#
# For each design: make gen, make x86all (functional simulation compared with the integer
# model), make timing (timing simulation of the interval), then the comparison of the timing
# simulation's outputs and its interval and latency (analysis/sim_interval.py). Each step's
# output goes to <design>/queue_<step>.out (not .log: make clean deletes *.log, and every
# simulation target starts with it); the terminal gets one line per step.
#
# A failing step moves on to the next design. A design that completes gets a .queue_done
# marker and is skipped when the queue is run again, so an interrupted queue can be restarted
# with the same command; delete the marker to redo a design.
#
# Needs RADIOML_DATA (calib.hdf5) for make gen, and the Vitis 2024.2 settings sourced.
set -o pipefail
cd "$(dirname "$0")" || exit 1
LOG=${LOG:-$PWD/queue_$(date +%Y%m%d_%H%M%S).log}
[ -n "$RADIOML_DATA" ] || { echo "RADIOML_DATA is not set"; exit 1; }
echo "log: $LOG"
for d in "$@"; do
  d=${d%/}
  if [ ! -f "$d/Makefile" ]; then echo "$(date +%T) $d: no Makefile, skipping"; continue; fi
  if [ -f "$d/.queue_done" ]; then echo "$(date +%T) $d: done before, skipping"; continue; fi
  impl=direct; [[ $d == *fft* ]] && impl=fft
  echo "=== $(date +%T) START $d"
  for step in gen x86all timing; do
    echo "--- $(date +%T) $d: make $step"
    if ! make -C "$d" $step > "$d/queue_$step.out" 2>&1; then
      echo "=== $(date +%T) FAILED $d at make $step; the end of $d/queue_$step.out:"
      tail -20 "$d/queue_$step.out" | sed 's/^/    /'
      continue 2
    fi
    if [ $step = x86all ]; then
      grep -E "inferences compared|vs numpy int16|differ from the int16|every frame agrees|CONFIDENT" "$d/queue_x86all.out" | tail -6 | sed 's/^/    x86: /'
    fi
  done
  if [ ! -s "$d/aiesimulator_output/data/data_o.txt" ]; then
    echo "=== $(date +%T) FAILED $d: the timing simulation wrote no output; the end of $d/queue_timing.out:"
    tail -20 "$d/queue_timing.out" | sed 's/^/    /'
    continue
  fi
  ( cd "$d" && python3 ../../../analysis/compare_radioml_top.py --impl $impl \
      --got aiesimulator_output/data/data_o.txt ) 2>&1 | grep -E "inferences compared|vs numpy int16|differ from the int16|every frame agrees|CONFIDENT" | tail -6 | sed 's/^/    aiesim: /'
  python3 ../analysis/sim_interval.py "$d/aiesimulator_output/data/data_o.txt" 2>&1 | sed 's/^/    /'
  touch "$d/.queue_done"
  echo "=== $(date +%T) DONE $d"
done 2>&1 | tee -a "$LOG"
