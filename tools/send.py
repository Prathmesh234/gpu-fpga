import argparse
import os
import struct
import termios
import time

from memmap import SRAM_WORDS
from uart_echo_test import default_port, open_port, read_exact

MAGIC = 0xA5
CMD_WRITE = 0x01
CMD_READ = 0x02
CMD_START = 0x03
CHUNK_SIZE = 64
CHUNK_DELAY = 0.002


def _validate_range(address: int, word_count: int) -> None:
    if address < 0 or word_count < 0 or address + word_count > SRAM_WORDS:
        raise ValueError(
            f"word range 0x{address:03x}+{word_count} exceeds "
            f"the {SRAM_WORDS}-word SRAM"
        )


def _frame(command: int, address: int, word_count: int) -> bytes:
    _validate_range(address, word_count)
    return struct.pack(">BBHH", MAGIC, command, address, word_count)


def _write_chunked(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view[:CHUNK_SIZE])
        if written <= 0:
            raise OSError("serial write made no progress")
        view = view[written:]
        if view:
            time.sleep(CHUNK_DELAY)


def load(fd: int, address: int, data: bytes) -> None:
    if len(data) % 2:
        raise ValueError("DMA payload length must be an even number of bytes")
    word_count = len(data) // 2
    _write_chunked(fd, _frame(CMD_WRITE, address, word_count) + data)


def dump(fd: int, address: int, word_count: int) -> bytes:
    _write_chunked(fd, _frame(CMD_READ, address, word_count))
    return read_exact(fd, word_count * 2)


def start(fd: int) -> None:
    _write_chunked(fd, _frame(CMD_START, 0, 0))


def round_trip_test(fd: int, address: int, iterations: int) -> None:
    byte_count = 4096
    word_count = byte_count // 2
    _validate_range(address, word_count)

    for iteration in range(1, iterations + 1):
        payload = os.urandom(byte_count)
        load(fd, address, payload)
        reply = dump(fd, address, word_count)

        if reply != payload:
            mismatch = next(
                index
                for index, (actual, expected) in enumerate(zip(reply, payload))
                if actual != expected
            )
            raise SystemExit(
                f"Round trip {iteration} failed at byte {mismatch}: "
                f"received 0x{reply[mismatch]:02x}, "
                f"expected 0x{payload[mismatch]:02x}"
            )

        print(f"PASS {iteration}/{iterations}: {byte_count}-byte round trip")

    print(f"PASS: Phase 3 completed {iterations}/{iterations} round trips")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--address", type=lambda value: int(value, 0), default=0x400)
    parser.add_argument("--port", default=None)
    args = parser.parse_args()

    if not args.test:
        parser.error("specify --test")
    if args.iterations < 1:
        parser.error("--iterations must be at least 1")

    port_name = args.port or default_port()
    fd = open_port(port_name)
    try:
        time.sleep(0.1)
        termios.tcflush(fd, termios.TCIOFLUSH)
        round_trip_test(fd, args.address, args.iterations)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
