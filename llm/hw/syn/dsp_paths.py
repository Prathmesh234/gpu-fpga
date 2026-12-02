"""Logic around every multiplier (DSP block) and LUT RAM of a synthesized netlist.

nextpnr-himbaechel does not time paths through Gowin's MULT9X9 / MULT18X18
cells, and the chip instantiates them without their internal registers, so a
multiplier with logic in front of or behind it can miss the clock on the
board while every timing report passes (docs/bringup.md). This tool walks
the yosys netlist from each multiplier back to the nearest flip-flop (its
operands) and forward to the next one (its product) and reports the deepest
path on each side, in LUT/MUX levels and ALU (carry) cells.

The LUT RAMs (RAM16SDP4) read asynchronously: read address -> data out is
combinational, and their timing reports never show it either. --ram lists,
per LUT RAM, the logic from a register to its read address and from its data
out to a register - the whole path the clock must cover.

  .venv/bin/python hw/syn/dsp_paths.py build/<name>.json [--check] [--ram]

--check exits non-zero if any multiplier has more than 1 LUT level or 4 ALU
cells on either side, or any LUT RAM's read path (address side plus data
side) more than 6 LUT levels or 8 ALU cells (`make dsp-check` synthesizes the
chip and runs this). The argmax RAM's read once had 6 LUT levels and 36
carry cells on it, which 72 MHz placements failed on.
"""
import collections
import functools
import json
import re
import sys

MAX_LUT, MAX_ALU = 1, 4
RAM_LUT, RAM_ALU = 6, 8           # a LUT RAM's read: address side + data side together
COMB = re.compile(r"^(LUT[1-4]|MUX2_LUT[5-8]|MUX2|ALU)$")


def analyse(path):
    d = json.load(open(path))
    top = next(m for m in d["modules"].values() if m.get("attributes", {}).get("top"))
    cells = top["cells"]
    drv, loads = {}, collections.defaultdict(list)
    for n, c in cells.items():
        dirs = c.get("port_directions", {})
        for p, bits in c["connections"].items():
            for b in bits:
                if isinstance(b, str):           # constant
                    continue
                if dirs.get(p) == "output":
                    drv[b] = n
                else:
                    loads[b].append(n)

    def comb(n):
        return bool(COMB.match(cells[n]["type"]))

    def deeper(a, b):
        return a if a[0] + 0.3 * a[1] >= b[0] + 0.3 * b[1] else b

    def step(n, depth):
        alu = cells[n]["type"] == "ALU"
        return (depth[0] + (0 if alu else 1), depth[1] + (1 if alu else 0))

    def bits_of(n, direction):
        c = cells[n]
        dirs = c.get("port_directions", {})
        return [b for p, bits in c["connections"].items() if dirs.get(p) == direction
                for b in bits if not isinstance(b, str)]

    @functools.lru_cache(maxsize=None)
    def back(b):
        """deepest (LUT levels, ALU cells) from a register to net bit b"""
        n = drv.get(b)
        if n is None or not comb(n):
            return (0, 0)
        best = (0, 0)
        for x in bits_of(n, "input"):
            best = deeper(best, back(x))
        return step(n, best)

    @functools.lru_cache(maxsize=None)
    def fwd(b):
        """deepest (LUT levels, ALU cells) from net bit b to a register"""
        best = (0, 0)
        for n in loads.get(b, []):
            if comb(n):
                for x in bits_of(n, "output"):
                    best = deeper(best, step(n, fwd(x)))
        return best

    sys.setrecursionlimit(100000)
    rows = []
    for n, c in cells.items():
        if "MULT" not in c["type"]:
            continue
        ins = [back(b) for p in ("A", "B") for b in c["connections"].get(p, []) if not isinstance(b, str)]
        outs = [fwd(b) for b in c["connections"].get("DOUT", []) if not isinstance(b, str)]
        bi = functools.reduce(deeper, ins, (0, 0))
        bo = functools.reduce(deeper, outs, (0, 0))
        src = re.sub(r"^.*?(hw/rtl/)", r"\1", c.get("attributes", {}).get("src", "?").split("|")[0])
        rows.append((bi, bo, c["type"], src))
    rows.sort(key=lambda r: -(r[0][0] + r[1][0] + 0.3 * (r[0][1] + r[1][1])))
    rams = []
    for n, c in cells.items():
        if "RAM16" not in c["type"]:
            continue
        ra = functools.reduce(deeper, [back(b) for b in c["connections"].get("RAD", []) if not isinstance(b, str)], (0, 0))
        do = functools.reduce(deeper, [fwd(b) for b in c["connections"].get("DO", []) if not isinstance(b, str)], (0, 0))
        name = re.sub(r"\$[^.]*$", "", n.split("$")[0] if not n.startswith("$") else n)
        rams.append((ra, do, n))
    rams.sort(key=lambda r: -(r[0][0] + r[1][0] + 0.3 * (r[0][1] + r[1][1])))
    return rows, rams


def main():
    rows, rams = analyse(sys.argv[1])
    ram_bad = [(ra, do, n) for ra, do, n in rams if ra[0] + do[0] > RAM_LUT or ra[1] + do[1] > RAM_ALU]
    if "--ram" in sys.argv:
        print(f"{'read address: LUT, ALU':>24} {'data out: LUT, ALU':>20}  LUT RAM")
        for ra, do, n in rams[:20]:
            print(f"{str(ra):>24} {str(do):>20}  {n[:110]}")
        print(f"{len(rams)} LUT RAM cells (the deepest 20 shown)")
    bad = 0
    print(f"{'type':10} {'operands: LUT, ALU':>20} {'product: LUT, ALU':>19}  source")
    for bi, bo, t, src in rows:
        over = max(bi[0], bo[0]) > MAX_LUT or max(bi[1], bo[1]) > MAX_ALU
        bad += over
        print(f"{t:10} {str(bi):>20} {str(bo):>19}  {src}{'   <-- too deep' if over else ''}")
    print(f"{len(rows)} multipliers, {bad} with more than {MAX_LUT} LUT level / {MAX_ALU} ALU cells on a side")
    for ra, do, n in ram_bad:
        print(f"LUT RAM {n}: read address {ra}, data out {do}   <-- too deep")
    print(f"{len(rams)} LUT RAM cells, {len(ram_bad)} with a read path over {RAM_LUT} LUT levels / {RAM_ALU} ALU cells")
    if "--check" in sys.argv and (bad or ram_bad):
        sys.exit(1)


if __name__ == "__main__":
    main()
