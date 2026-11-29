"""Direct libusb access to the BL616's FTDI-compatible UART (interface B).

The macOS AppleUSBFTDI driver sees bcdDevice 0x0500 (FT2232D) and refuses
baud rates above 3 Mbaud. Talking to the endpoint directly lets us send the
FT2232H-style divisor (120 MHz base) for 4/6/8/12 Mbaud. Same interface as
serialport.Port: write(), read_exact(), flush(), close().

IN packets carry a 2-byte modem-status header per max-packet (512 B at USB
high speed); it is stripped here.
"""
import os
import time

os.environ.setdefault("DYLD_LIBRARY_PATH", "/opt/homebrew/lib")
import usb.backend.libusb1
import usb.core
import usb.util

VID, PID = 0x0403, 0x6010
INTF = 1            # interface B = UART
PORT_IDX = 2        # FTDI wIndex port number for interface B
EP_IN, EP_OUT = 0x83, 0x04
H_CLK = 120_000_000


def _clkbits(baud, clk, clk_div):
    frac_code = [0, 3, 2, 4, 1, 5, 6, 7]
    if baud >= clk // clk_div:
        return 0, clk // clk_div
    if baud >= clk // (clk_div + clk_div // 2):
        return 1, clk // (clk_div + clk_div // 2)
    if baud >= clk // (2 * clk_div):
        return 2, clk // (2 * clk_div)
    divisor = clk * 16 // clk_div // baud
    best = divisor // 2 + 1 if divisor & 1 else divisor // 2
    best = min(best, 0x1FFFF)
    bb = clk * 16 // clk_div // best
    bb = bb // 2 + 1 if bb & 1 else bb // 2
    return (best >> 3) | (frac_code[best & 7] << 14), bb


# What the BL616 really puts on the wire, measured with hw/bringup/baudmeter_top.sv
# (scripts/bringup/baudmeter.py): line rate -> (wValue, wIndex) of SET_BAUDRATE. The
# bridge is firmware: the FTDI-invalid divisor 1 + 1/8 gives exactly 10 Mbaud,
# and "12M" is really 12.90M ("8M" 7.84M) - so the FPGA must be built for the
# measured rate, not the requested one.
LINE_RATES = {
    12_904_800: (0x0000, 0x0202),    # requested 12M
    10_001_200: (0xC001, 0x0202),    # divisor 1 + 1/8
    7_844_100:  (0x0001, 0x0202),    # requested 8M
    6_667_500:  (0x8001, 0x0302),    # divisor 1 + 6/8
    4_000_500:  (0x0003, 0x0202),    # requested 4M
}


# The link the TLLM chip is built for (hw/rtl/tllm_top.sv BAUD): 1.29 MB/s,
# lossless over 300 MB. TLLM_BAUD=8000000 talks to bitstreams built before.
LINK_BAUD = int(os.environ.get("TLLM_BAUD", 12_904_800))


def set_spec_mode(port, on):
    """'V on': speculative mode on/off. The mode lives in the chip until reset,
    so every runtime sets the one it needs - a chip left in speculative mode
    by an earlier run would otherwise wait for drafts the host never sends.
    Bitstreams older than speculative verification have no 'V' and send no
    reply; that is fine, they are never in speculative mode."""
    port.write(b"V" + bytes([1 if on else 0]))
    r = port.read_exact(1, 0.2)
    if r not in (b"v", b""):
        raise RuntimeError(f"unexpected reply to 'V': {r!r}")


def line_rate(baud):
    """The measured line rate nearest to `baud` (within 1%), else None."""
    for r in LINE_RATES:
        if abs(r - baud) <= baud // 100:
            return r
    return None


def encode_baud(baud, h_type=True):
    if h_type and baud * 10 > H_CLK // 0x3FFF:
        enc, actual = _clkbits(baud, H_CLK, 10)
        enc |= 0x20000
    else:
        enc, actual = _clkbits(baud, 48_000_000, 16)
    value = enc & 0xFFFF
    index = ((enc >> 16) << 8) | PORT_IDX
    return value, index, actual


class UsbPort:
    def __init__(self, baud, h_type=True, latency_ms=1):
        be = usb.backend.libusb1.get_backend(find_library=lambda x: "/opt/homebrew/lib/libusb-1.0.dylib")
        self.dev = usb.core.find(idVendor=VID, idProduct=PID, backend=be)
        if self.dev is None:
            raise RuntimeError("BL616 debugger not found")
        usb.util.claim_interface(self.dev, INTF)
        c = self.dev.ctrl_transfer
        c(0x40, 0, 0, PORT_IDX)                       # reset
        c(0x40, 4, 8, PORT_IDX)                       # 8N1
        c(0x40, 2, 0, PORT_IDX)                       # no flow control
        c(0x40, 9, latency_ms, PORT_IDX)              # latency timer
        r = line_rate(baud)
        if r is not None:                             # a measured bridge rate
            (v, i), actual = LINE_RATES[r], r
        else:
            v, i, actual = encode_baud(baud, h_type)
        c(0x40, 3, v, i)                              # baud
        self.baud = baud
        self.actual_baud = actual
        self.mps = 512
        self.rx = bytearray()           # bytes received but not yet returned
        self.flush()

    def flush(self):
        self.rx = bytearray()
        self.dev.ctrl_transfer(0x40, 0, 1, PORT_IDX)  # purge RX
        self.dev.ctrl_transfer(0x40, 0, 2, PORT_IDX)  # purge TX
        end = time.time() + 0.05
        while time.time() < end:
            try:
                self.dev.read(EP_IN, 16384, timeout=5)
            except usb.core.USBTimeoutError:
                pass

    def write(self, data):
        data = bytes(data)
        off = 0
        while off < len(data):
            off += self.dev.write(EP_OUT, data[off:], timeout=2000)

    def _read_some(self, timeout_ms):
        try:
            raw = bytes(self.dev.read(EP_IN, 16384, timeout=timeout_ms))
        except usb.core.USBTimeoutError:
            return b""
        out = bytearray()
        for k in range(0, len(raw), self.mps):
            out += raw[k + 2:k + self.mps]
        return bytes(out)

    def read_exact(self, n, timeout=2.0):
        """Up to n bytes (fewer on timeout); extra bytes stay buffered."""
        end = time.time() + timeout
        while len(self.rx) < n and time.time() < end:
            d = self._read_some(20)
            if d:
                self.rx += d
                end = time.time() + timeout
        out = bytes(self.rx[:n])
        del self.rx[:n]
        return out

    def read_available(self, timeout_ms=20):
        """Whatever is buffered or arrives within timeout_ms."""
        if not self.rx:
            self.rx += self._read_some(timeout_ms)
        out = bytes(self.rx)
        self.rx = bytearray()
        return out

    def close(self):
        usb.util.release_interface(self.dev, INTF)
        usb.util.dispose_resources(self.dev)
