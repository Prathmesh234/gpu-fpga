# TLLM - build, verify and run. Run every target from this directory (llm/).
#
#   make help          list the targets
#   make test          everything that needs no board: Python tests + all RTL tests
#   make test-quick    Python tests + the fast RTL unit tests (~2 min)
#   make bitstream     the chip (54 MHz, 12.9 Mbaud link) -> build/tllm54.fs
#   make flash         load build/tllm54.fs into the FPGA (SRAM, until power-off)
#   make bitstream-fast, make flash-fast   the 72 MHz chip for resident models
#   make board-test    bit-exact checks on the board (needs the chip flashed)
#
# Tools: python venv in .venv (see README.md), iverilog/vvp, and the OSS CAD
# suite (yosys, nextpnr-himbaechel, gowin_pack, openFPGALoader) for bitstreams.
# Logs of every RTL test go to build/sim/<test>.log; test vectors to build/*_t/.

PY        ?= .venv/bin/python
export PYTHONPATH := $(CURDIR)$(if $(PYTHONPATH),:$(PYTHONPATH))   # the tllm package, without relying on an install
IVERILOG  ?= iverilog -g2012 -I hw/rtl/include
VVP       ?= vvp -n
CHIP      := $(shell grep -v '^ *//' hw/rtl/chip.f)
SDRAM     := hw/sim/models/sdram_model.sv
STORIES   ?= cache/tinyllamas/stories260K/stories260K.bin
TOKENIZER ?= cache/tinyllamas/stories260K/tok512.bin
OSS       ?= $(HOME)/Tools/oss-cad-suite/environment
SIM       := build/sim

# The streamed-model tests share build/ring_t/, so tests never run in parallel.
.NOTPARALLEL:
.PHONY: help test test-quick test-python lint test-rtl rtl-units rtl-system bitstream-fast flash-fast bitstream-sd flash-sd \
        sim-fifo sim-tern sim-mxu sim-mxu-fp sim-fp32 sim-vpu sim-baudmeter sim-hostrd sim-sd sim-card \
        sim-resident sim-streamed sim-prefill sim-spec sim-spec-split sim-spec-wide sim-hostkv sim-hostkv-y sim-tree \
        isa dsp-check bitstream flash board-test board-soak qualify

help:
	@grep -E '^#   make' Makefile | sed 's/^#   //'
	@echo; echo "RTL tests: sim-fifo sim-tern sim-mxu sim-mxu-fp sim-fp32 sim-vpu sim-baudmeter sim-hostrd"
	@echo "           sim-resident sim-streamed sim-prefill sim-spec sim-spec-split sim-spec-wide sim-hostkv sim-hostkv-y sim-tree"

test: test-python test-rtl
test-quick: test-python rtl-units
test-rtl: rtl-units rtl-system
rtl-units: sim-fifo sim-tern sim-mxu sim-mxu-fp sim-baudmeter sim-hostrd sim-sd sim-fp32 sim-vpu
rtl-system: sim-resident sim-streamed sim-prefill sim-spec sim-spec-split sim-spec-wide sim-hostkv sim-hostkv-y sim-tree sim-card

test-python:
	$(PY) -m pytest -q

lint:
	$(PY) -m pyflakes tllm scripts studies tests hw/sim | grep -v "tllm/iss/vpu.py.*undefined name" || true
	$(IVERILOG) -Wall -s tllm_top -o /dev/null $(CHIP) 2>&1 | grep -viE "timescale|implicit|inherit" || true

# Compile testbench $(1) with sources $(2) and defines $(3) into $(SIM)/$(4).vvp,
# run it and require a line starting with PASS.
define rtl_test
	@mkdir -p $(SIM)
	$(IVERILOG) -s tb $(3) -o $(SIM)/$(4).vvp hw/sim/tb/$(1).sv $(2)
	@$(VVP) $(SIM)/$(4).vvp > $(SIM)/$(4).log 2>&1; \
	 if grep -q '^PASS' $(SIM)/$(4).log; then echo "PASS  $(4)"; \
	 else echo "FAIL  $(4)  ($(SIM)/$(4).log)"; tail -5 $(SIM)/$(4).log; exit 1; fi
endef

# ---- unit tests
sim-fifo:                         # FWFT FIFO: random valid/ready, then 1 word/clock
	$(call rtl_test,tb_fifo,hw/rtl/memory/fifo_fwft.sv,,fifo)

sim-tern:                         # base-3 bytes -> 2-bit ternary words
	$(PY) hw/sim/vectors/gen_tern_test.py 4096
	$(call rtl_test,tb_tern,hw/rtl/compute/tern_unpack.sv,-DNB=4096,tern)

sim-mxu:                          # MXU raw int32 accumulation, all formats/strides
	@n=$$($(PY) hw/sim/vectors/gen_mxu_test.py 1 24 | awk '{print $$1}'); echo "$$n cases"; \
	 $(MAKE) --no-print-directory _mxu NCASES=$$n RAW=1 NAME=mxu
sim-mxu-fp:                       # ... and the fp32 post stage (row scale x activation scale)
	@n=$$($(PY) hw/sim/vectors/gen_mxu_test.py 2 24 fp | awk '{print $$1}'); echo "$$n cases"; \
	 $(MAKE) --no-print-directory _mxu NCASES=$$n RAW=0 NAME=mxu_fp
_mxu:
	$(call rtl_test,tb_mxu,$(CHIP) $(SDRAM),-DNCASES=$(NCASES) -DRAW=$(RAW),$(NAME))

sim-baudmeter:                    # bit-rate meter used to measure the USB bridge
	$(call rtl_test,tb_baudmeter,hw/bringup/baudmeter_top.sv hw/rtl/board/pll.sv,-DBIT_NS=100.0,baudmeter_10M)
	$(call rtl_test,tb_baudmeter,hw/bringup/baudmeter_top.sv hw/rtl/board/pll.sv,-DBIT_NS=77.49,baudmeter_12M9)

sim-hostrd:                       # host read-back ('R') with a full, slowly draining TX FIFO
	$(call rtl_test,tb_hostrd,$(CHIP) $(SDRAM),,hostrd)

sim-fp32:                         # fp32 units vs the bit-exact Python model (random + specials)
	$(PY) hw/sim/test_fp32.py --n 200000 --runs 2

sim-vpu:                          # VPU command streams vs the bit-exact Python model
	$(PY) hw/sim/test_vpu.py --cmds 400 --runs 2

# ---- full-chip tests (the chip's tokens must equal the reference simulator's)
sim-resident:                     # stories260K resident in SDRAM, 3 tokens
	$(PY) hw/sim/vectors/gen_sys_test.py $(STORIES) 3 --vpu ref
	$(call rtl_test,tb_tllm,$(CHIP) $(SDRAM),-DTIMEOUT_US=20000,resident)

sim-streamed:                     # tiny model streamed through the UART/ring, kmax 1
	$(PY) hw/sim/vectors/gen_ring_test.py 3 13 1
	$(call rtl_test,tb_ring,$(CHIP) $(SDRAM),-DTIMEOUT_US=200000 -DRING_LG=13,streamed)

sim-prefill:                      # ... prompt prefill, 3 positions per weight pass
	$(PY) hw/sim/vectors/gen_ring_test.py 6 13 3
	$(call rtl_test,tb_ring,$(CHIP) $(SDRAM),-DTIMEOUT_US=200000 -DRING_LG=13,prefill)

sim-spec:                         # speculative verification, drafts 2 right + 1 wrong
	$(PY) hw/sim/vectors/gen_spec_test.py 10
	$(call rtl_test,tb_ring,$(CHIP) $(SDRAM),-DTIMEOUT_US=200000 -DRING_LG=13 -DRAWB=2,spec)

sim-spec-split:                   # ... with the int8/int4 split classifier
	$(PY) hw/sim/vectors/gen_spec_test.py 10 --split 16
	$(call rtl_test,tb_ring,$(CHIP) $(SDRAM),-DTIMEOUT_US=200000 -DRING_LG=13 -DRAWB=2,spec_split)

sim-spec-wide:                    # batches of up to 12 positions, drafts 9 right + 1 wrong
	$(PY) hw/sim/vectors/gen_spec_test.py 16 --kmax 12 --right 9
	$(call rtl_test,tb_ring,$(CHIP) $(SDRAM),-DTIMEOUT_US=200000 -DRING_LG=13 -DRAWB=2,spec_wide)

sim-card:                         # weights from the microSD card model ('F' + 'K'); card set up via 'J' / 'X'
	$(PY) hw/sim/vectors/gen_card_test.py 3
	$(call rtl_test,tb_ring,$(CHIP) $(SDRAM) hw/sim/models/sd_card_model.sv,-DTIMEOUT_US=400000 -DRING_LG=13 -DRAWB=81 -DSD_CARD,card)

sim-sd:                           # the card reader against the card model: setup, 1/4-bit reads, hold, CRC errors
	$(call rtl_test,tb_sd,hw/rtl/io/sd_reader.sv hw/sim/models/sd_card_model.sv,,sd)

sim-hostkv:                       # long-context mode: host-held KV, a program per run, reads checked
	$(PY) hw/sim/vectors/gen_hostkv_test.py 10
	$(call rtl_test,tb_ring,$(CHIP) $(SDRAM),-DTIMEOUT_US=400000 -DRING_LG=13 -DRAWB=2,hostkv)

sim-hostkv-y:                     # the same, each run's K/V read back ('Y') during the next run
	$(PY) hw/sim/vectors/gen_hostkv_test.py 10 --overlap
	$(call rtl_test,tb_ring,$(CHIP) $(SDRAM),-DTIMEOUT_US=400000 -DRING_LG=13 -DRAWB=2,hostkv_y)

sim-tree:                         # tree verification: every slot's prediction, K/V from the accepted slots
	$(PY) hw/sim/vectors/gen_tree_test.py 12
	$(call rtl_test,tb_ring,$(CHIP) $(SDRAM),-DTIMEOUT_US=400000 -DRING_LG=13 -DRAWB=2,tree)

# ---- generated sources, bitstream, board
isa:                              # regenerate hw/rtl/include/isa_fields.svh from tllm/isa.py
	$(PY) -m tllm.isa

# Every multiplier must sit between registers: nextpnr does not time DSP paths
# (docs/bringup.md). Synthesis only, a few minutes.
DSP_SRCS := $(shell grep -v '^ *//' hw/rtl/chip.f)
dsp-check:
	@mkdir -p build
	. $(OSS) && yosys -q -p "read_verilog -defer -sv -DSYNTH -I hw/rtl/include $(DSP_SRCS); hierarchy -top tllm_top; synth_gowin -top tllm_top -run begin:map_ram; memory_libmap -lib +/gowin/lutrams.txt -lib hw/syn/brams_nodp.txt; techmap -map +/gowin/lutrams_map.v -map +/gowin/brams_map.v; synth_gowin -top tllm_top -run map_ffram: -json build/dsp_check.json"
	$(PY) hw/syn/dsp_paths.py build/dsp_check.json --check

# The chip: 54 MHz, where every netlist so far has had a placement that passes
# make qualify. Streamed models (the 3B) are link-bound and lose nothing here.
# SEED=1 is the placement of this netlist that passed make qualify.
bitstream:
	SEED=1 FREQ=54 bash hw/build.sh tllm_top tllm54 -set PLL_MHZ 54 -set RD_LAT 3 -set CAP_NEG 1 -set BAUD 12904800 -set TX_GAP 800

# The fast chip for resident models: 72 MHz (+33%; the SDRAM's limit) or 67.5
# (+25%). Above 54 MHz most placements fail on the board although nextpnr
# passes them (docs/bringup.md), so a fast build is used only after make
# qualify. For the netlist with tree mode no 72 MHz placement has qualified
# yet (seed 2 hangs in the long-context runs); build/tllm_fast.fs is the
# previous netlist's qualified 72 MHz chip (seed 2: no tree mode, which the
# resident models do not use).
FAST_MHZ ?= 72
FAST_SEED ?= 2
FAST_PLL := $(if $(filter 67,$(FAST_MHZ)),67,$(FAST_MHZ))
FAST_GAP := $(if $(filter 67,$(FAST_MHZ)),1000,1067)
bitstream-fast:
	@test -n "$(FAST_SEED)" || { echo "make bitstream-fast FAST_SEED=n [FAST_MHZ=72|67]: name a placement seed, then make qualify it"; exit 2; }
	SEED=$(FAST_SEED) FREQ=$$(( $(FAST_MHZ) + 1 )) bash hw/build.sh tllm_top tllm_fast -set PLL_MHZ $(FAST_PLL) -set RD_LAT 3 -set CAP_NEG 0 -set BAUD 12904800 -set TX_GAP $(FAST_GAP)

flash:
	. $(OSS) && openFPGALoader -b tangnano20k build/tllm54.fs

flash-fast:
	. $(OSS) && openFPGALoader -b tangnano20k build/tllm_fast.fs

# The 54 MHz chip with the microSD card reader (docs/microsd.md): places at
# 82.3% of the LUT positions with SEED=1. Not qualified yet: that needs a card.
bitstream-sd:
	SEED=1 FREQ=54 bash hw/build.sh tllm_top tllm54sd -set PLL_MHZ 54 -set RD_LAT 3 -set CAP_NEG 1 -set BAUD 12904800 -set TX_GAP 800 -set SD 1

flash-sd:
	. $(OSS) && openFPGALoader -b tangnano20k build/tllm54sd.fs

board-test:                       # every check compares the board with the bit-exact reference
	$(PY) scripts/run_resident.py $(STORIES) $(TOKENIZER) "Once upon a time" 40 --check --vpu-ref
	$(PY) scripts/board/stream_smoke.py 1
	$(PY) scripts/board/stream_smoke.py 3
	$(PY) scripts/board/spec_smoke.py none
	$(PY) scripts/board/spec_smoke.py half
	$(PY) scripts/board/spec_smoke.py oracle
	$(PY) scripts/board/spec_smoke.py oracle --kmax 12
	$(PY) scripts/board/ring_readback.py
	$(PY) scripts/board/hostkv_smoke.py all
	$(PY) scripts/board/unit_ops.py

# make qualify FS=build/x.fs: flash a bitstream, then the board suite and the soak
qualify:
	@test -n "$(FS)" || { echo "usage: make qualify FS=build/<bitstream>.fs"; exit 2; }
	. $(OSS) && openFPGALoader -b tangnano20k $(FS)
	$(MAKE) board-test board-soak

# qualify a new bitstream: 12 long-context runs (~1 s each on the board: no
# drafts, half-right drafts, a tree of drafts) catch rare faults from timing
# paths nextpnr does not report; a bitstream that fails any of them is not
# used (docs/bringup.md)
board-soak:
	$(PY) scripts/board/hostkv_smoke.py all --repeat 4
