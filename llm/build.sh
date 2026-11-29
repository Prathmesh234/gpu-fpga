#!/usr/bin/env bash
# Build an llm/ design for the Tang Nano 20K with the open-source flow.
#   bash llm/build.sh <top> <name> [chparam args...]      e.g.
#   bash llm/build.sh linktest_top lt3m -set BAUD 3000000
# Env: FREQ (MHz, nextpnr target, default 72), SRCS (override source list),
#      SEED (nextpnr seed), NOPACK=1 to skip gowin_pack.
set -euo pipefail
cd "$(dirname "$0")"
source "${OSS_CAD_SUITE:-$HOME/Tools/oss-cad-suite}/environment"
top="$1"; name="$2"; shift 2
params="$*"
FREQ="${FREQ:-72}"
SRCS="${SRCS:-$(ls rtl/*.sv | tr '\n' ' ')}"
out=build; mkdir -p $out
chp=""; [ -n "$params" ] && chp="chparam $params $top"
yosys -q -l $out/$name.synth.log -p "
  read_verilog -defer -sv -DSYNTH $SRCS
  $chp
  hierarchy -top $top
  synth_gowin -top $top -run begin:map_ram
  memory_libmap -lib +/gowin/lutrams.txt -lib ../oss_build/gowin/brams_nodp.txt
  techmap -map +/gowin/lutrams_map.v -map +/gowin/brams_map.v
  synth_gowin -top $top -run map_ffram: -json $out/$name.json
  tee -q -o $out/$name.stat stat"
set +e
nextpnr-himbaechel --json $out/$name.json --write $out/${name}_pnr.json \
  --device GW2AR-LV18QN88C8/I7 --vopt family=GW2A-18C --vopt cst=${CST:-rtl/board.cst} \
  --freq "$FREQ" ${SEED:+--seed $SEED} > $out/$name.pnr.log 2>&1
rc=$?
set -e
grep -E "ERROR|LUT4:|DFF:|ALU:|BSRAM:|MULT18X18:|MULT9X9:|RAM16SDP4:|Max frequency for clock" $out/$name.pnr.log | tail -14 || true
if [ $rc -ne 0 ]; then
  if grep -q "Max frequency for clock" $out/$name.pnr.log && ! grep -qiE "failed|unable to route" $out/$name.pnr.log; then
    echo ">> WARNING: timing target ${FREQ} MHz not met; packing anyway"
  else echo "nextpnr failed rc=$rc ($out/$name.pnr.log)"; exit $rc; fi
fi
if [ -z "${NOPACK:-}" ]; then gowin_pack -d GW2A-18C -o $out/$name.fs $out/${name}_pnr.json && echo "PACKED llm/$out/$name.fs"; fi
