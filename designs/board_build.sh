#!/usr/bin/env bash
# board_build.sh -- the SD card image of each design for the VCK190, the Chapter 4 flow in one go.
#
#   cd designs
#   FRAMES=<board_set> FULL_FRAMES=<board_set_full> XRT_INCLUDE=<XRT>/src/runtime_src/core/include \
#     ./board_build.sh C3-8/direct C3-8/fft-full-s1024 ...
#
# Run it in the shell set up for system/Makefile: YOCTO_ARTIFACTS and PLATFORM_REPO_PATHS set,
# the SDK environment sourced first, then Vitis. It checks those before starting. Per design D:
#   1. the board compile, make hw (GMIO ports). Before it, D's last timing-simulation placement
#      (Work/temp/radioml_top_app_aie_mapped.aiecst) is kept as D/placement_sim.aiecst, as make hw
#      overwrites Work/.
#   2. if the compiler fails, again with that placement minus its PLIO port locations
#      (analysis/free_layer_placement.py --drop-io -> D/placement_board.aiecst). PLACE_FIRST=1
#      tries that placement first and the compiler's own placement second; BOARD_TRIES="sim"
#      (or "none") makes only that attempt.
#   3. Overlap-save FFT designs (not the full-length ones, whose simulations all ran with such
#      blocks): generate/pin_regroups.py on the build's Map_Report.csv (in D). If a save kernel's
#      input block ends at the last byte of a tile (the board deadlock of Chapter 4), it pins
#      them in the app and the compile is repeated with the same placement.
#   4. system/Makefile: frames, host-src, hosts, sd -> system/build/D/sd_card/sd_card.img
# A design that fails a step is reported and the next one starts. Logs: D/board_*.out and
# system/build/D/*.log. A summary line per design goes to BOARD_LOG (default board_<time>.log).
set -o pipefail
cd "$(dirname "$0")" || exit 1
: "${FRAMES:?set FRAMES (board_eval.py make --per-cell 2 output folder)}"
: "${FULL_FRAMES:?set FULL_FRAMES (board_eval.py make --per-cell 20 output folder)}"
: "${XRT_INCLUDE:?set XRT_INCLUDE}"
: "${YOCTO_ARTIFACTS:?set YOCTO_ARTIFACTS (the folder holding sdk/ and xilinx-versal-common-v2024.2/)}"
: "${PLATFORM_REPO_PATHS:?set PLATFORM_REPO_PATHS (the folder holding xilinx_vck190_base_202420_1/)}"
# The SDK environment can export a SYSROOT baked in on the machine that built the SDK; the host
# programs are compiled against this one, passed on the command line so it always wins.
SYSROOT_LOCAL="$YOCTO_ARTIFACTS/sdk/sysroots/cortexa72-cortexa53-xilinx-linux"
for f in "$SYSROOT_LOCAL" "$YOCTO_ARTIFACTS/xilinx-versal-common-v2024.2/rootfs.ext4" \
         "$PLATFORM_REPO_PATHS/xilinx_vck190_base_202420_1/xilinx_vck190_base_202420_1.xpfm" \
         "$XRT_INCLUDE/xrt/xrt_graph.h" "$FRAMES/data_iq_board.txt" "$FULL_FRAMES/data_iq_board.txt"; do
  [ -e "$f" ] || { echo "missing: $f"; exit 1; }
done
command -v aarch64-xilinx-linux-g++ >/dev/null || { echo "aarch64-xilinx-linux-g++ not on PATH: source the SDK environment first"; exit 1; }
command -v v++ >/dev/null || { echo "v++ not on PATH: source Vitis settings64.sh after the SDK environment"; exit 1; }
BOARD_LOG=${BOARD_LOG:-$PWD/board_$(date +%Y%m%d_%H%M%S).log}
SYS=$(cd ../system && pwd)
say() { echo "$(date +%T) $*" | tee -a "$BOARD_LOG"; }
for d in "$@"; do
  d=${d%/}
  [ -f "$d/Makefile" ] || { say "$d: no Makefile, skipped"; continue; }
  say "=== $d"
  map="$d/Work/temp/radioml_top_app_aie_mapped.aiecst"
  if [ -f "$map" ] && [ ! -f "$d/placement_sim.aiecst" ] && ! grep -q '"gmio_' "$map"; then
    cp "$map" "$d/placement_sim.aiecst"
  fi
  built() { [ -f "$d/libadf.a" ] && [ "$d/libadf.a" -nt "$d/.board_stamp" ]; }   # a fresh libadf.a
  order="none sim"; [ "${PLACE_FIRST:-0}" = 1 ] && order="sim none"
  order=${BOARD_TRIES:-$order}
  ok=""; pins=""
  for att in $order; do
    if [ $att = sim ]; then
      if [ ! -f "$d/placement_sim.aiecst" ]; then say "$d: no simulation placement to try"; continue; fi
      python3 ../analysis/free_layer_placement.py "$d/placement_sim.aiecst" "$d/placement_board.aiecst" --drop-io | tee -a "$BOARD_LOG"
      pins=placement_board.aiecst
      say "$d: make hw, placement from the simulation build"
    else
      pins=""
      say "$d: make hw, no placement"
    fi
    touch "$d/.board_stamp"; sleep 1
    if make -C "$d" hw PINS="$pins" > "$d/board_hw_$att.out" 2>&1 && built; then ok=1; break; fi
    grep -E "ERROR|Segmentation|placement failed" "$d/board_hw_$att.out" | head -3 | sed 's/^/      /' | tee -a "$BOARD_LOG"
  done
  if [ -z "$ok" ]; then say "$d: FAILED to compile for the board"; continue; fi
  if grep -q "fft_pw_cascade" "$d/radioml_top_graph.h" 2>/dev/null; then
    # full-length FFT designs: every simulated build ran with save blocks at the end of a tile
    # (the w1 pair fills its tile), so the Chapter 4 deadlock does not reach these save kernels
    say "$d: full-length FFT design, save blocks left where the compiler put them"
  elif grep -q "sav_w" "$d/radioml_top_graph.h" 2>/dev/null; then
    # the compiler writes Map_Report.csv into the design folder
    if ! out=$(cd "$d" && python3 ../../../generate/pin_regroups.py Map_Report.csv radioml_top_app.cpp 2>&1); then
      echo "$out" | tail -3 | sed 's/^/      /' | tee -a "$BOARD_LOG"
      say "$d: FAILED: pin_regroups.py could not check the save blocks"; continue
    fi
    echo "$out" | tail -3 | sed 's/^/      /' | tee -a "$BOARD_LOG"
    if ! echo "$out" | grep -q "no regroup block at the end of a tile"; then
      say "$d: save blocks moved off the end of their tiles; make hw again"
      touch "$d/.board_stamp"; sleep 1
      { make -C "$d" hw PINS="$pins" > "$d/board_hw3.out" 2>&1 && built; } || { say "$d: FAILED after pinning the save blocks"; continue; }
      chk=$(cd "$d" && python3 ../../../generate/pin_regroups.py Map_Report.csv radioml_top_app.cpp --dry-run 2>&1 | head -1)
      echo "      check: $chk" | tee -a "$BOARD_LOG"
      echo "$chk" | grep -q "no regroup block at the end of a tile" || { say "$d: FAILED: save blocks still at the end of a tile"; continue; }
    fi
  fi
  say "$d: frames, host programs, link and package"
  ( make -C "$SYS" frames DESIGN="$d" FRAMES="$FRAMES" FULL_FRAMES="$FULL_FRAMES" && \
    make -C "$SYS" host-src DESIGN="$d" && \
    make -C "$SYS" hosts DESIGN="$d" XRT_INCLUDE="$XRT_INCLUDE" SYSROOT="$SYSROOT_LOCAL" && \
    make -C "$SYS" sd DESIGN="$d" ) > "$d/board_system.out" 2>&1
  img="$SYS/build/$d/sd_card/sd_card.img"
  if [ -f "$img" ]; then say "$d: DONE $img"; else say "$d: FAILED in system/Makefile, see $d/board_system.out"; tail -5 "$d/board_system.out" | sed 's/^/      /'; fi
done
say "=== done"
