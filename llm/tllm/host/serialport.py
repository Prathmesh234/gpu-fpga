"""Raw serial access to the Tang Nano 20K's BL616 UART on macOS (no pyserial).

macOS's FTDI path ignores termios baud for non-standard rates; the speed must
be set with the IOSSIOSPEED ioctl after tcsetattr.
"""
import fcntl
import glob
import os
import select
import struct
import termios
import time

IOSSIOSPEED = 0x80045402
IOSSDATALAT = 0x80045400  # receive latency (microseconds)


def default_port():
    ports = sorted(glob.glob("/dev/cu.usbserial-*"))
    if not ports:
        raise RuntimeError("no /dev/cu.usbserial-* port (board unplugged?)")
    return ports[-1]  # higher-numbered interface = UART (lower one is JTAG)


class Port:
    def __init__(self, baud, path=None, latency_us=1):
        self.path = path or default_port()
        self.fd = os.open(self.path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        attr = termios.tcgetattr(self.fd)
        attr[0] = 0
        attr[1] = 0
        attr[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attr[3] = 0
        attr[6][termios.VMIN] = 0
        attr[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attr)
        fcntl.ioctl(self.fd, IOSSIOSPEED, struct.pack("I", baud))
        try:
            fcntl.ioctl(self.fd, IOSSDATALAT, struct.pack("I", latency_us))
        except OSError:
            pass
        self.baud = baud
        self.flush()

    def flush(self):
        time.sleep(0.01)
        termios.tcflush(self.fd, termios.TCIOFLUSH)
        while True:
            r, _, _ = select.select([self.fd], [], [], 0.02)
            if not r:
                break
            try:
                if not os.read(self.fd, 65536):
                    break
            except BlockingIOError:
                break

    def write(self, data):
        mv = memoryview(bytes(data))
        while mv:
            _, w, _ = select.select([], [self.fd], [], 1.0)
            if not w:
                raise TimeoutError("serial write stalled")
            try:
                n = os.write(self.fd, mv)
            except BlockingIOError:
                continue
            mv = mv[n:]

    def read_exact(self, n, timeout=2.0):
        buf = bytearray()
        end = time.time() + timeout
        while len(buf) < n:
            left = end - time.time()
            if left <= 0:
                break
            r, _, _ = select.select([self.fd], [], [], left)
            if r:
                try:
                    d = os.read(self.fd, n - len(buf))
                except BlockingIOError:
                    continue
                if d:
                    buf += d
                    end = time.time() + timeout
        return bytes(buf)

    def close(self):
        os.close(self.fd)
