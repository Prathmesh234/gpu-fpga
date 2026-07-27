OSS_CAD_SUITE ?= $(HOME)/Tools/oss-cad-suite
BIN := $(OSS_CAD_SUITE)/bin

IVERILOG := $(BIN)/iverilog
VVP := $(BIN)/vvp
YOSYS := $(BIN)/yosys
NEXTPNR := $(BIN)/nextpnr-himbaechel
GOWIN_PACK := $(BIN)/gowin_pack
OPENFPGALOADER := $(BIN)/openFPGALoader

.PHONY: sim bitstream flash load test-phase3 sim-uart sim-uart-echo \
	sim-q8-div sim-uart-q8-div sim-sram sim-dma sim-top \
	bitstream-uart flash-uart test-uart bitstream-q8-div \
	load-q8-div test-q8-div bitstream-top load-top flash-top

sim: sim-uart sim-uart-echo sim-q8-div sim-uart-q8-div \
	sim-sram sim-dma sim-top

bitstream: bitstream-top

flash: flash-top

load: load-top

sim-uart:
	@mkdir -p build
	$(IVERILOG) -g2012 -s tb_uart_loopback -o build/tb_uart_loopback \
		tb/tb_uart_loopback.v rtl/uart_tx.v rtl/uart_rx.v
	$(VVP) build/tb_uart_loopback

sim-uart-echo:
	@mkdir -p build
	$(IVERILOG) -g2012 -s tb_uart_echo -o build/tb_uart_echo \
		tb/tb_uart_echo.v rtl/uart_echo.v rtl/uart_tx.v rtl/uart_rx.v
	$(VVP) build/tb_uart_echo

sim-q8-div:
	@mkdir -p build
	$(IVERILOG) -g2012 -s tb_q8_divider -o build/tb_q8_divider \
		tb/tb_q8_divider.v rtl/q8_divider.v
	$(VVP) build/tb_q8_divider

sim-uart-q8-div:
	@mkdir -p build
	$(IVERILOG) -g2012 -s tb_uart_q8_div -o build/tb_uart_q8_div \
		tb/tb_uart_q8_div.v rtl/uart_q8_div.v rtl/q8_divider.v \
		rtl/uart_tx.v rtl/uart_rx.v
	$(VVP) build/tb_uart_q8_div

sim-sram:
	@mkdir -p build
	$(IVERILOG) -g2012 -s tb_sram -o build/tb_sram \
		tb/tb_sram.v rtl/sram.v
	$(VVP) build/tb_sram

sim-dma:
	@mkdir -p build
	$(IVERILOG) -g2012 -s tb_dma -o build/tb_dma \
		tb/tb_dma.v rtl/dma.v rtl/sram.v
	$(VVP) build/tb_dma

sim-top:
	@mkdir -p build
	$(IVERILOG) -g2012 -s tb_top -o build/tb_top \
		tb/tb_top.v rtl/top.v rtl/dma.v rtl/sram.v \
		rtl/uart_tx.v rtl/uart_rx.v
	$(VVP) build/tb_top

bitstream-uart:
	@mkdir -p build
	$(YOSYS) -q -p "read_verilog rtl/uart_rx.v rtl/uart_tx.v rtl/uart_echo.v; synth_gowin -top uart_echo -json build/uart_echo.json"
	$(NEXTPNR) --json build/uart_echo.json --write build/uart_echo_pnr.json \
		--device "GW2AR-LV18QN88C8/I7" \
		--vopt family=GW2A-18C \
		--vopt cst=constraints/uart_echo.cst \
		--freq 27
	$(GOWIN_PACK) -d GW2A-18C -o build/uart_echo.fs build/uart_echo_pnr.json

flash-uart: bitstream-uart
	$(OPENFPGALOADER) -b tangnano20k build/uart_echo.fs

test-uart:
	uv run python tools/uart_echo_test.py

bitstream-q8-div:
	@mkdir -p build
	$(YOSYS) -q -p "read_verilog rtl/uart_rx.v rtl/uart_tx.v rtl/q8_divider.v rtl/uart_q8_div.v; synth_gowin -top uart_q8_div -json build/uart_q8_div.json"
	$(NEXTPNR) --json build/uart_q8_div.json --write build/uart_q8_div_pnr.json \
		--device "GW2AR-LV18QN88C8/I7" \
		--vopt family=GW2A-18C \
		--vopt cst=constraints/uart_echo.cst \
		--freq 27
	$(GOWIN_PACK) -d GW2A-18C -o build/uart_q8_div.fs build/uart_q8_div_pnr.json

load-q8-div: bitstream-q8-div
	$(OPENFPGALOADER) -b tangnano20k build/uart_q8_div.fs

test-q8-div:
	uv run python tools/q8_div_test.py 5.5 2.0

bitstream-top:
	@mkdir -p build
	$(YOSYS) -q -p "read_verilog rtl/uart_rx.v rtl/uart_tx.v rtl/sram.v rtl/dma.v rtl/top.v; synth_gowin -top top -json build/top.json"
	$(NEXTPNR) --json build/top.json --write build/top_pnr.json \
		--device "GW2AR-LV18QN88C8/I7" \
		--vopt family=GW2A-18C \
		--vopt cst=constraints/tangnano20k.cst \
		--freq 27
	$(GOWIN_PACK) -d GW2A-18C -o build/top.fs build/top_pnr.json

load-top: bitstream-top
	$(OPENFPGALOADER) -b tangnano20k build/top.fs

flash-top: bitstream-top
	$(OPENFPGALOADER) -b tangnano20k -f build/top.fs

test-phase3:
	uv run python tools/send.py --test
