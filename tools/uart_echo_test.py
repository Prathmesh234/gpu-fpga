import argparse
import fcntl
import os
import select
import struct
import termios
import time

from serial.tools import list_ports

IOSS = 0x80045402
BAUD = 115200


def default_port() -> str:
    ports = sorted(
        port.device
        for port in list_ports.comports()
        if port.device.startswith("/dev/cu.usbserial-")
    )
    if not ports:
        raise SystemExit("No /dev/cu.usbserial-* device found")
    return ports[-1]


def open_port(port_name: str) -> int:
    fd = os.open(port_name, os.O_RDWR | os.O_NOCTTY)
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    fcntl.ioctl(fd, IOSS, struct.pack("I", BAUD))
    return fd


def read_exact(fd: int, size: int) -> bytes:
    result = bytearray()
    deadline = time.monotonic() + 5

    while len(result) < size and time.monotonic() < deadline:
        readable, _, _ = select.select([fd], [], [], 0.2)
        if readable:
            result.extend(os.read(fd, size - len(result)))

    if len(result) != size:
        raise SystemExit(f"Expected {size} reply bytes, received {len(result)}")
    return bytes(result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=None)
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()

    port_name = args.port or default_port()
    payload = bytes(index & 0xFF for index in range(args.count))
    expected = bytes((value + 1) & 0xFF for value in payload)

    fd = open_port(port_name)
    try:
        time.sleep(0.1)
        termios.tcflush(fd, termios.TCIOFLUSH)

        os.write(fd, bytes([41]))
        if read_exact(fd, 1) != bytes([42]):
            raise SystemExit("Single-byte check failed")

        for offset in range(0, len(payload), 64):
            os.write(fd, payload[offset:offset + 64])
            time.sleep(0.002)
        reply = read_exact(fd, len(payload))
    finally:
        os.close(fd)

    if reply != expected:
        mismatch = next(
            index
            for index, (actual, wanted) in enumerate(zip(reply, expected))
            if actual != wanted
        )
        raise SystemExit(
            f"Mismatch at byte {mismatch}: "
            f"received 0x{reply[mismatch]:02x}, expected 0x{expected[mismatch]:02x}"
        )

    print(f"PASS: {args.count}/{args.count} UART bytes echoed correctly on {port_name}")


if __name__ == "__main__":
    main()
