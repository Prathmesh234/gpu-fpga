#!/usr/bin/env python3
"""Write a model's card image to a microSD card - or to a file.

The image (tllm.host.sdcard.CardImage, docs/microsd.md) holds every constant
segment of a weight pass, block-aligned, behind a header block that names the
model and layout, so the board can check a card before using it. The card is
written raw from block 0: ITS CONTENTS ARE LOST. Use a dedicated card.

  # to a file (touches no disk; for checking the image):
  .venv/bin/python scripts/card/write_card.py 3B --image build/card_3B.img [options]
  # to a card, by its whole-disk identifier from `diskutil list` (needs sudo):
  sudo .venv/bin/python scripts/card/write_card.py 3B --disk disk4 [options]

options: the compile options of the runs that will use the card (they decide
the stream's layout, and the header records it): --kmax --seq --chunk
--ochunk --lmchunk --cls --cls-split --hostkv, as for scripts/run_streamed.py.

Before writing to a disk it refuses anything that does not look like a
memory card: the disk must be a whole, external, removable/ejectable disk on
an SD or USB bus, 1-256 GB, not the disk the Mac boots from - and you must
type its identifier again to confirm. After writing it reads the header and
sampled blocks back and compares them.
"""
import argparse
import os
import plistlib
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

GB = 1 << 30
BUSES = ("Secure Digital", "USB")


def disk_info(ident):
    """diskutil's record of a disk or volume, as a dict."""
    out = subprocess.run(["diskutil", "info", "-plist", ident], capture_output=True, check=True).stdout
    return plistlib.loads(out)


def check_target(info, boot_whole, image_bytes):
    """Why this disk must not be written ([] if it may). info: diskutil info
    of the disk; boot_whole: the whole disk the Mac boots from."""
    why = []
    ident = info.get("DeviceIdentifier", "?")
    if not re.fullmatch(r"disk\d+", ident) or not info.get("WholeDisk", False):
        why.append(f"{ident} is not a whole disk (name the disk, e.g. disk4, not a partition)")
    if ident == boot_whole or info.get("ParentWholeDisk") == boot_whole:
        why.append(f"{ident} is the disk this Mac boots from")
    if info.get("Internal", True):
        why.append(f"{ident} is an internal disk")
    if not (info.get("RemovableMedia", False) or info.get("Removable", False) or info.get("Ejectable", False)):
        why.append(f"{ident} is not removable or ejectable media")
    bus = info.get("BusProtocol", "")
    if bus not in BUSES:
        why.append(f"{ident} is on a '{bus}' bus, not an SD card slot or USB card reader")
    size = int(info.get("TotalSize", info.get("Size", 0)))
    if not GB <= size <= 256 * GB:
        why.append(f"{ident} holds {size / GB:.1f} GB: a microSD card for this is 1-256 GB")
    elif size < image_bytes:
        why.append(f"{ident} holds {size / GB:.1f} GB, less than the image ({image_bytes / GB:.2f} GB)")
    return why


def build_image(a):
    """The card image of the program the runs will use."""
    from tllm.compiler.bitnet import BitnetProgram
    from tllm.host.sdcard import CardImage
    from tllm.models import bitnet
    model = bitnet.Bitnet(a.model)
    prog = BitnetProgram(model, max_seq=a.seq, kmax=a.kmax, chunk=a.chunk, o_chunk=a.ochunk,
                         lm_chunk=a.lmchunk, cls_quant=a.cls, cls_split=a.cls_split, host_kv=a.hostkv)
    return CardImage(prog)


def write_and_verify(path, data, samples=64):
    """Write data from offset 0 in 1 MB pieces, then read back the header and
    sampled blocks."""
    step = 1 << 20
    with open(path, "r+b" if os.path.exists(path) and not os.path.isfile(path) else "wb", buffering=0) as f:
        for off in range(0, len(data), step):
            piece = data[off:off + step]
            if len(piece) % 512:
                piece += bytes(512 - len(piece) % 512)       # raw disks take whole blocks
            f.write(piece)
            if off // step % 64 == 0:
                print(f"\r  {off / 1e6:7.0f} of {len(data) / 1e6:.0f} MB", end="", flush=True)
        f.flush()
        os.fsync(f.fileno())
    print(f"\r  {len(data) / 1e6:7.0f} of {len(data) / 1e6:.0f} MB written")
    nblk = len(data) // 512
    blocks = sorted({0, nblk - 1} | {(i * 2654435761) % nblk for i in range(samples)})   # spread over the image
    with open(path, "rb", buffering=0) as f:
        for b in blocks:
            f.seek(b * 512)
            if f.read(512) != data[b * 512:(b + 1) * 512]:
                raise SystemExit(f"verify FAILED at block {b}: the card does not hold the image")
    print(f"  verified: the header and {len(blocks) - 1} sampled blocks read back equal")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", help="large | xl | 3B (tllm/models/fetch.py)")
    dst = ap.add_mutually_exclusive_group(required=True)
    dst.add_argument("--image", help="write the image to this file instead of a card")
    dst.add_argument("--disk", help="the card's whole-disk identifier from `diskutil list`, e.g. disk4")
    ap.add_argument("--kmax", type=int, default=12)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=576)
    ap.add_argument("--ochunk", type=int, default=800)
    ap.add_argument("--lmchunk", type=int, default=512)
    ap.add_argument("--cls", default="gptq-mse")
    ap.add_argument("--cls-split", type=int, default=4096)
    ap.add_argument("--hostkv", action="store_true")
    a = ap.parse_args()

    if a.disk:                                       # every refusal before the (slow) image build
        if not re.fullmatch(r"disk\d+", a.disk):
            raise SystemExit(f"--disk takes a whole-disk identifier like disk4 (see `diskutil list`), not {a.disk!r}")
        if sys.platform != "darwin":
            raise SystemExit("disk writing is implemented for macOS (diskutil) only")
        if os.geteuid() != 0:
            raise SystemExit("writing a raw disk needs root: run with sudo")
        info = disk_info(a.disk)
        boot = disk_info("/").get("ParentWholeDisk", "")
        why = check_target(info, boot, 0)
        if why:
            raise SystemExit("refusing to write " + a.disk + ":\n  " + "\n  ".join(why))

    img = build_image(a)
    data = img.bytes()
    print(f"card image: {len(data) / 1e6:.1f} MB, {img.blocks} blocks; layout {img.layout_hash.hex()[:16]}, "
          f"payload {img.payload_hash.hex()[:16]}")
    if a.image:
        write_and_verify(a.image, data)
        return

    info = disk_info(a.disk)                         # again: the disk may have changed meanwhile
    why = check_target(info, disk_info("/").get("ParentWholeDisk", ""), len(data))
    if why:
        raise SystemExit("refusing to write " + a.disk + ":\n  " + "\n  ".join(why))
    name = info.get("MediaName", "?")
    size = int(info.get("TotalSize", info.get("Size", 0)))
    print(f"\n  {a.disk}: '{name}', {size / GB:.1f} GB, {info.get('BusProtocol')}\n"
          f"  EVERYTHING ON IT WILL BE LOST.")
    if input(f"  type {a.disk} to write the card: ").strip() != a.disk:
        raise SystemExit("not confirmed; nothing written")
    subprocess.run(["diskutil", "unmountDisk", f"/dev/{a.disk}"], check=True)
    write_and_verify(f"/dev/r{a.disk}", data)
    subprocess.run(["diskutil", "eject", f"/dev/{a.disk}"], check=False)
    print("done: put the card in the board's slot (contacts facing the board)")


if __name__ == "__main__":
    main()
