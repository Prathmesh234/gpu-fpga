#!/usr/bin/env python3
"""Run a BitNet b1.58 model streamed from the Mac's RAM (large 0.7B, xl 1.3B, 3B).

    .venv/bin/python scripts/run_streamed.py <large|xl|3B> "<prompt>" [ngen]
        [--kmax K] [--seq N] [--chunk C] [--ochunk O] [--lmchunk L]
        [--spec | --draft <large|xl> [--lookup]] [--cls absmax|mse|gptq-mse] [--cls-split N] [--hostkv]
        [--tree [--temp T]] [--card [--card-narrow]] [--compact-draft] [--dry]

  --kmax K       positions per weight pass (1-15): the prompt is prefilled K at
                 a time; with drafts, the current token + K-1 drafts
  --seq N        context length (the 3B's int8 KV cache fits 32 on the board;
                 with --hostkv up to ~1500)
  --chunk C      FFN rows per streamed chunk; --ochunk O: o_proj rows per chunk
  --lmchunk L    classifier rows per chunk (needed for kmax > 1 + drafts)
  --spec         speculative verification with prompt-lookup drafts
  --draft M      ... with drafts from host model M (implies --spec)
  --lookup       ... replaced by prompt lookup where the two agree (tllm.host.stream.with_lookup)
  --cls Q        classifier quantization (studies/classifier_quant.py)
  --cls-split N  int8 classifier rows for token ids < N, int4 for the rest
  --hostkv       long-context mode: the KV cache in the Mac's RAM, read back
                 during the next run and streamed with the weights (docs/long_context.md;
                 needs kmax > 1 and a bitstream with 'V 3' and 'Y')
  --tree         tree verification instead of a chain of drafts (docs/speculative.md;
                 needs --hostkv and --draft, and a chip with 'V 7'); --temp T sharpens
                 the draft model's probabilities when growing the tree (default 0.5);
                 trees are laid out so the output stays exactly plain decoding's
                 (tllm.host.tree.aligned_layout); with --lookup the prompt-lookup
                 continuation is the tree's main chain where the draft model agrees
  --card         the constant weights from the board's microSD card instead of
                 USB (docs/microsd.md; the card chip, make flash-sd, and a card
                 written by scripts/card/write_card.py with the same options);
                 --card-narrow: one data line (if DAT1/DAT2 fail)
  --compact-draft  the draft model's weights as int8 (1.0 s per drafted token
                 with BitNet-xl) instead of float32 (~0.3-0.5 s, ~3.6 GB more RAM;
                 the 3B's own weights are freed once the stream is encoded)
  --dry          compile and print the layout and per-pass bytes, no board

Best 3B configuration so far (docs/long_context.md, 86 s/token):
    scripts/run_streamed.py 3B "The capital of France is" 60 --kmax 12 --seq 256 \
        --chunk 576 --ochunk 800 --draft xl --lookup --cls gptq-mse --cls-split 4096 --hostkv
"""
import struct
import sys
import time


import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this repo's tllm, not an installed one

from tllm.compiler.bitnet import BitnetProgram  # noqa: E402
from tllm.compiler.common import image_to_array  # noqa: E402
from tllm.host.resident import Board as ResidentBoard  # noqa: E402
from tllm.host.stream import Board, DraftModel, StreamPlan, link_bps, lookup_drafts, run_hostkv, with_lookup  # noqa: E402
from tllm.models import bitnet  # noqa: E402


def main():
    a = sys.argv[1:]
    which = a[0] if a else "large"
    prompt = a[1] if len(a) > 1 else "The capital of France is"
    ngen = int(a[2]) if len(a) > 2 and not a[2].startswith("--") else 8
    seq = int(a[a.index("--seq") + 1]) if "--seq" in a else 64
    kmax = int(a[a.index("--kmax") + 1]) if "--kmax" in a else 1
    chunk = int(a[a.index("--chunk") + 1]) if "--chunk" in a else 512
    spec = "--spec" in a or "--draft" in a  # speculative verification
    draft_name = a[a.index("--draft") + 1] if "--draft" in a else None   # host draft model (else prompt lookup)
    lm_chunk = int(a[a.index("--lmchunk") + 1]) if "--lmchunk" in a else (512 if spec else None)
    ochunk = int(a[a.index("--ochunk") + 1]) if "--ochunk" in a else None
    cls_quant = a[a.index("--cls") + 1] if "--cls" in a else "absmax"     # classifier: absmax | mse | gptq-mse
    cls_split = int(a[a.index("--cls-split") + 1]) if "--cls-split" in a else 0   # int8 rows for ids < N
    hostkv = "--hostkv" in a
    card = "--card" in a
    tree = "--tree" in a                                  # tree verification (needs --hostkv and a draft model)
    assert not tree or (hostkv and draft_name), "--tree needs --hostkv and --draft"
    temp = float(a[a.index("--temp") + 1]) if "--temp" in a else 0.5
    if hostkv and lm_chunk is None:
        lm_chunk = 512                                    # every run may end the prompt or verify drafts
    model = bitnet.Bitnet(which)
    sp = bitnet.sp_tokenizer()
    ptoks = [bitnet.BOS] + sp.encode(prompt)
    prog = BitnetProgram(model, max_seq=seq, kmax=kmax, chunk=chunk, o_chunk=ochunk, lm_chunk=lm_chunk,
                         cls_quant=cls_quant, cls_split=cls_split, host_kv=hostkv, tree=tree)
    img = None
    if card:
        from tllm.host.sdcard import CardImage
        img = CardImage(prog)
    plan = StreamPlan(prog, card=img)
    # the stream is encoded: the 3B's weights (~3.6 GB) and the program's own
    # copy of the layers (~0.8 GB) are no longer needed - which leaves room for
    # the draft model's float32 weights (2-4x faster drafting, the same drafts)
    prog.model, prog.layers = None, None
    del model
    fast = "--compact-draft" not in a
    if tree:
        from tllm.host.tree import TreeDrafter
        drafter = TreeDrafter(draft_name, seq + kmax + 16, temp=temp, fast=fast)
    else:
        drafter = DraftModel(draft_name, seq + kmax, fast=fast) if draft_name else None
    # the drafting policy: the host model, prompt lookup, or the model with lookup where they agree
    propose = drafter.propose if (drafter and not tree) else lookup_drafts
    if drafter and not tree and "--lookup" in a:
        propose = with_lookup(propose)
    print(f"layout: ring {prog.ring_size} words @ {prog.ring_base}, kv @ {prog.kv_base}, slots {prog.slots} x{kmax}, "
          f"scratch {prog.scratch_top}, xbuf {prog.xbuf_top}; wire bytes/token: "
          f"{(plan.body_bytes + plan.tail_bytes) / 1e6:.1f} MB -> {(plan.body_bytes + plan.tail_bytes) / (link_bps / 10):.0f} s at {link_bps / 10e3:.0f} KB/s")
    if hostkv:
        blk = prog.wb_layout(prog.wb_n(seq - kmax))[3]
        print(f"host KV: {prog.kv_store_words * 4 / 1e3:.0f} KB read back per position (~{prog.kv_store_words * 4 / 67.5e3:.1f} s); "
              f"past K/V streamed per run at position {seq - kmax}: {prog.nl * prog.nh * blk * 4 / 1e6:.1f} MB")
    if "--dry" in a:
        return
    b = Board()
    if card:                                           # set the card up, refuse one with another image
        from tllm.host import sdcard
        sdcard.setup(b.p, wide="--card-narrow" not in a)
        sdcard.check_card(b.p, img, prog.ring_base, prog.ring_log2)
        print(f"card: {img.blocks * 512 / 1e6:.0f} MB image checked; {plan.body_bytes / 1e6:.1f} MB per pass left on USB")
    # resident image: constants, RoPE (KV is written by the chip)
    top = max(base + len(w) for base, w in prog.img.items())
    image = image_to_array(prog.img, top)
    rb = ResidentBoard.__new__(ResidentBoard)          # reuse its upload / load_program
    rb.p = b.p
    rb.upload(image)
    rb.load_program(prog.prog)
    b.p.write(b"Q" + struct.pack("<I", prog.ring_base)[:3] + bytes([prog.ring_log2]))
    assert b.p.read_exact(1, 1.0) == b"q"
    margin = 8192
    if spec or hostkv:
        b.p.write(b"V\x07" if tree else b"V\x03" if hostkv else b"V\x01")   # 3: also before prefill runs; 7: trees
        assert b.p.read_exact(1, 1.0) == b"v"
    b.start_reader()
    b.p.write(b"G" + struct.pack("<HH", len(ptoks), 0xFFFF if tree else ngen)    # tree mode: the host stops it
              + struct.pack(f"<{len(ptoks)}H", *ptoks))
    if hostkv:
        t0 = time.time()
        sys.stdout.write(sp.decode(ptoks[1:]))
        sys.stdout.flush()
        seen = list(ptoks)

        def on_run(r):
            seen.extend(r["tokens"])
            sys.stdout.write(sp.decode(seen[1:])[len(sp.decode(seen[1:len(seen) - len(r["tokens"])])):])
            sys.stdout.flush()
            print(f"\n[run {r['run']}: pos {r['pos']}..{r['pos'] + r['batch'] - 1}"
                  f"{' drafts ' + str(r['drafts']) if r['drafts'] else ''}: {len(r['tokens'])} tokens, "
                  f"{r['ring_words'] * 4 / 1e6:.1f} MB in {r['stream_s']:.0f}s; the last run's K/V read back "
                  f"during it in {r['readback_s']:.0f}s (the stream waited {r['kv_wait_s']:.1f}s); "
                  f"{time.time() - t0:.0f}s elapsed]", file=sys.stderr)
        out = run_hostkv(b, prog, plan, ptoks, ngen, propose=propose if spec else None, on_run=on_run,
                         margin=margin,
                         tree=(lambda s, k: drafter.grow(s, k, align=8, lookup=4 if "--lookup" in a else 0))
                         if tree else None)                  # align=8: the bit-exact layout
        print()
        print("text:", repr(sp.decode(ptoks[1:] + out)))
        print(f"{len(out)} tokens {out} in {time.time() - t0:.0f}s")
        return
    sent = 0
    t0 = time.time()
    seq_toks = list(ptoks)
    sys.stdout.write(sp.decode(ptoks[1:]))
    sys.stdout.flush()
    pos, plen = 0, len(ptoks)
    runs = 0
    emit_runs = 0          # runs sent that emit tokens (the one finishing the prompt, then every generation run)
    while len(seq_toks) - plen < ngen:
        drafts = []
        if pos < plen:                                         # same rules as the chip
            left = plen - pos
            if spec and left <= kmax:
                # the run that ends the prompt also carries drafts after the prompt
                k = min(kmax - left, max(0, seq - plen))
                drafts = propose(seq_toks, k)
                b.send(b"D" + bytes([len(drafts)]) + struct.pack(f"<{len(drafts)}H", *drafts))
                run_toks = seq_toks[pos:plen] + drafts
            else:
                run_toks = seq_toks[pos:pos + min(kmax, left)]
            batch = len(run_toks)
        else:
            # the previous run's tokens decide this run's position and drafts
            with b.lock:
                if spec:   # every token-emitting run ends with a 0xFFFE marker
                    while b.runs_done < emit_runs and not b.done:
                        b.lock.wait(0.5)
                else:      # one token per run
                    while len(b.tokens) < len(seq_toks) - plen + 1 and not b.done:
                        b.lock.wait(0.5)
                new = b.tokens[len(seq_toks) - plen:]
            if not new:
                break
            seq_toks += new
            sys.stdout.write(sp.decode(seq_toks[1:])[len(sp.decode(seq_toks[1:-len(new)])):])
            sys.stdout.flush()
            if len(seq_toks) - plen >= ngen:
                break
            pos = len(seq_toks) - 1                            # the newest token is this run's current token
            if spec:
                k = min(kmax - 1, max(0, seq - len(seq_toks)))
                drafts = propose(seq_toks, k)
                b.send(b"D" + bytes([len(drafts)]) + struct.pack(f"<{len(drafts)}H", *drafts))
            batch = 1 + len(drafts)
            run_toks = [seq_toks[pos]] + drafts
        if pos >= plen or pos + batch >= plen:
            emit_runs += 1
        for seg in plan.segments(pos, run_toks, plen):
            for n, cmd in seg.cmds:
                with b.lock:
                    while sent + n > b.credit + prog.ring_size - margin:
                        b.lock.wait(0.5)
                b.send(cmd)                                # a card segment waits for the chip
                sent += n
        runs += 1
        el = time.time() - t0
        print(f"\n[run {runs}: pos {pos}..{pos + batch - 1}{' drafts ' + str(drafts) if drafts else ''}: "
              f"{sent * 4 / 1e6:.1f} MB of ring words sent, {el:.0f}s elapsed]", file=sys.stderr)
        if pos < plen:
            pos += batch
    with b.lock:
        while not b.done:
            b.lock.wait(1.0)
    print()
    print("text:", repr(sp.decode(ptoks[1:] + b.tokens)))
    print(f"{len(b.tokens)} tokens {b.tokens} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
