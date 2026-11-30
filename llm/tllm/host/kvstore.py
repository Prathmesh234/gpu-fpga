"""Host side of long-context mode (docs/long_context.md): the K and V of every
final position live in the Mac's RAM instead of the board's SDRAM.

After each run the host reads the run's final positions' K and V back from
their SDRAM slots (`KVStore.put`). Before each run it streams, for every
(layer, head), one block holding the past positions' K rows, transposed V and
V scales in the layout of the chip's working block (`KVStore.block`); the
chip copies it into the working block, then attends over it exactly as over
an on-board cache.

  KVStore   the store and the block encoder
  SimHost   the same protocol against the instruction-set simulator:
            Machine.run(prompt, ngen, host=SimHost(prog))
"""
import numpy as np


class KVStore:
    """Per position, layer and head: the K row and the V row, each as the chip
    writes it ([fp32 scale][hd int8 values, 4 per word])."""

    def __init__(self, prog):
        self.prog = prog
        shape = (prog.S, prog.nl, prog.nh, prog.k_row)
        self.k = np.zeros(shape, np.uint32)
        self.v = np.zeros(shape, np.uint32)
        self.n = 0                       # positions 0 .. n-1 are held

    def slot_addr(self, k):
        """SDRAM word address of batch slot k's KV store."""
        p = self.prog
        return p.slots + k * p.slot + p.SKV

    def put(self, pos, words):
        """One position's KV store as read from its slot: nl x nh x [K row][V row]."""
        p = self.prog
        w = np.asarray(words, np.uint32).reshape(p.nl, p.nh, 2, p.k_row)
        self.k[pos] = w[:, :, 0]
        self.v[pos] = w[:, :, 1]
        self.n = max(self.n, pos + 1)

    def block(self, L, H, pos):
        """(L, H)'s working block for a run whose batch starts at pos: positions
        below pos from the store; the batch's own positions are left zero (the
        chip writes them during the run)."""
        p = self.prog
        assert pos <= self.n, f"position {pos} needs K/V the host does not have (holds {self.n})"
        Rv, vt, vs, words = p.wb_layout(p.wb_n(pos))
        out = np.zeros(words, np.uint32)
        out[:pos * p.k_row] = self.k[:pos, L, H].reshape(-1)              # K rows
        v = self.v[:pos, L, H, 1:].copy().view(np.uint8).reshape(pos, p.hd)
        vt_bytes = np.zeros((p.hd, 4 * Rv), np.uint8)                      # V transposed:
        vt_bytes[:, :pos] = v.T                                            # row d, byte j = V_j[d]
        out[vt:vs] = vt_bytes.view(np.uint32).reshape(-1)
        out[vs:vs + pos] = self.v[:pos, L, H, 0]                           # V scales
        return out


class SimHost:
    """The host's long-context protocol against the simulator: the run's own
    program, the past K/V in its stream, and its final positions read back."""

    def __init__(self, prog):
        assert prog.host_kv, "compile with BitnetProgram(..., host_kv=True)"
        self.prog = prog
        self.kv = KVStore(prog)

    def program(self, pos):
        return self.prog.program_for(pos)

    def feed(self, pos, toks, plen):
        return self.prog.words(pos, toks, plen, kv=self.kv)

    def after_run(self, m, pos, new_pos):
        """Positions pos .. new_pos-1 are final (prompt tokens and accepted
        drafts): keep their K and V, as the host reads them with 'R'."""
        for q in range(pos, new_pos):
            a = self.kv.slot_addr(q - pos)
            self.kv.put(q, m.sdram[a:a + self.prog.kv_store_words])
