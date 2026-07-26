OSS_CAD_SUITE ?= $(HOME)/Tools/oss-cad-suite
BIN := $(OSS_CAD_SUITE)/bin

IVERILOG := $(BIN)/iverilog
VVP := $(BIN)/vvp
YOSYS := $(BIN)/yosys
NEXTPNR := $(BIN)/nextpnr-himbaechel
GOWIN_PACK := $(BIN)/gowin_pack
OPENFPGALOADER := $(BIN)/openFPGALoader

.PHONY: sim bitstream flash sim-uart sim-uart-echo bitstream-uart flash-uart test-uart

sim: sim-uart sim-uart-echo

bitstream: bitstream-uart

flash: flash-uart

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
