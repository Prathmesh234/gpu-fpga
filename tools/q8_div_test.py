import argparse
import os
import struct
import termios
import time

from uart_echo_test import default_port, open_port, read_exact

SCALE = 256
MIN_RAW = -32768
MAX_RAW = 32767


def to_q8_8(value: float) -> int:
    raw = round(value * SCALE)
    if not MIN_RAW <= raw <= MAX_RAW:
        raise SystemExit(f"{value} is outside the Q8.8 range")
    return raw


def expected_quotient(dividend: int, divisor: int) -> int:
    magnitude = (abs(dividend) << 8) // abs(divisor)
    result = -magnitude if (dividend < 0) != (divisor < 0) else magnitude
    return max(MIN_RAW, min(MAX_RAW, result))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dividend", type=float)
    parser.add_argument("divisor", type=float)
    parser.add_argument("--port", default=None)
    args = parser.parse_args()

    dividend_raw = to_q8_8(args.dividend)
    divisor_raw = to_q8_8(args.divisor)
    if divisor_raw == 0:
        raise SystemExit("The Q8.8 divisor cannot be zero")

    port_name = args.port or default_port()
    fd = open_port(port_name)
    try:
        time.sleep(0.1)
        termios.tcflush(fd, termios.TCIOFLUSH)
        os.write(fd, struct.pack(">hh", dividend_raw, divisor_raw))
        reply = read_exact(fd, 2)
    finally:
        os.close(fd)

    quotient_raw = struct.unpack(">h", reply)[0]
    wanted_raw = expected_quotient(dividend_raw, divisor_raw)
    if quotient_raw != wanted_raw:
        raise SystemExit(
            f"FPGA returned raw 0x{quotient_raw & 0xFFFF:04x}; "
            f"expected 0x{wanted_raw & 0xFFFF:04x}"
        )

    print(
        f"PASS: FPGA calculated {dividend_raw / SCALE:g} / "
        f"{divisor_raw / SCALE:g} = {quotient_raw / SCALE:g} "
        f"(Q8.8 raw 0x{quotient_raw & 0xFFFF:04x})"
    )


if __name__ == "__main__":
    main()
