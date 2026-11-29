#!/usr/bin/env bash
# Build a design for the Tang Nano 20K (GW2AR-18C) with the open-source flow:
# yosys (synth_gowin) -> nextpnr-himbaechel -> gowin_pack.
#
#   bash hw/build.sh <top> <name> [-set PARAM VALUE ...]
#
#   bash hw/build.sh tllm_top tllm54 -set PLL_MHZ 54 -set RD_LAT 3 -set CAP_NEG 1
#   SRCS="hw/bringup/baudmeter_top.sv hw/rtl/board/pll.sv" FREQ=108 \
#       bash hw/build.sh baudmeter_top baudmeter -set PLL_MHZ 108
#
# Sources: $SRCS (files, or a .f list), default hw/rtl/chip.f (the TLLM chip).
# Env: FREQ    nextpnr timing target in MHz (default 54)
#      CST     constraints (default hw/constraints/board.cst)
#      SEED    nextpnr placement seed (try another when placement fails)
#      NOPACK  =1: stop after place & route (no bitstream)
# Output in build/: <name>.fs (bitstream), .synth.log, .stat (cell counts),
# .pnr.log (utilisation, timing). nextpnr prints "Max frequency" twice; the
# second, post-route value is the real one. DSP (multiplier) paths are not
# timed by nextpnr. A timing miss still packs (with a warning), a routing
# failure does not.
set -euo pipefail
cd "$(dirname "$0")/.."                       # the llm/ directory
source "${OSS_CAD_SUITE:-$HOME/Tools/oss-cad-suite}/environment"
top="$1"; name="$2"; shift 2
params="$*"
FREQ="${FREQ:-54}"
SRCS="${SRCS:-hw/rtl/chip.f}"
srcs=""
for s in $SRCS; do
  if [[ "$s" == *.f ]]; then srcs="$srcs $(grep -v '^ *//' "$s" | grep -v '^ *$' | tr '\n' ' ')"
  else srcs="$srcs $s"; fi
done
out=build; mkdir -p $out
chp=""; [ -n "$params" ] && chp="chparam $params $top"
# Block RAMs: hw/syn/brams_nodp.txt is yosys' Gowin BRAM library without the
# true-dual-port block, which nextpnr-himbaechel cannot place.
yosys -q -l $out/$name.synth.log -p "
  read_verilog -defer -sv -DSYNTH -I hw/rtl/include $srcs
  $chp
  hierarchy -top $top
  synth_gowin -top $top -run begin:map_ram
  memory_libmap -lib +/gowin/lutrams.txt -lib hw/syn/brams_nodp.txt
  techmap -map +/gowin/lutrams_map.v -map +/gowin/brams_map.v
  synth_gowin -top $top -run map_ffram: -json $out/$name.json
  tee -q -o $out/$name.stat stat"
set +e
nextpnr-himbaechel --json $out/$name.json --write $out/${name}_pnr.json \
  --device GW2AR-LV18QN88C8/I7 --vopt family=GW2A-18C --vopt cst=${CST:-hw/constraints/board.cst} \
  --freq "$FREQ" ${SEED:+--seed $SEED} > $out/$name.pnr.log 2>&1
rc=$?
set -e
grep -E "ERROR|LUT4:|DFF:|ALU:|BSRAM:|MULT18X18:|MULT9X9:|RAM16SDP4:|Max frequency for clock" $out/$name.pnr.log | tail -14 || true
if [ $rc -ne 0 ]; then
  if grep -q "Max frequency for clock" $out/$name.pnr.log && ! grep -qiE "failed|unable to route" $out/$name.pnr.log; then
    echo ">> WARNING: timing target ${FREQ} MHz not met; packing anyway"
  else echo "nextpnr failed rc=$rc ($out/$name.pnr.log)"; exit $rc; fi
fi
if [ -z "${NOPACK:-}" ]; then gowin_pack -d GW2A-18C -o $out/$name.fs $out/${name}_pnr.json && echo "PACKED build/$name.fs"; fi
