#!/usr/bin/env python3
"""Run a BitNet b1.58 model streamed from the Mac's RAM (large 0.7B, xl 1.3B, 3B).

    .venv/bin/python scripts/run_streamed.py <large|xl|3B> "<prompt>" [ngen]
        [--kmax K] [--seq N] [--chunk C] [--ochunk O] [--lmchunk L]
        [--spec | --draft <large|xl> [--lookup]] [--cls absmax|mse|gptq-mse] [--cls-split N] [--hostkv] [--dry]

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
                 after each run and streamed with the weights (docs/long_context.md;
                 needs kmax > 1 and a bitstream with 'V 3')
  --dry          compile and print the layout and per-pass bytes, no board

Best 3B configuration so far (docs/results.md, 137 s/token):
    scripts/run_streamed.py 3B "The capital of France is" 20 --kmax 8 --seq 32 \
        --chunk 576 --ochunk 800 --draft xl --cls gptq-mse --cls-split 4096
Longer outputs: the same with --hostkv --seq 256 and more tokens.
"""
import struct
import sys
import threading
import time


from tllm.compiler.bitnet import BitnetProgram
from tllm.compiler.common import image_to_array
from tllm.host.resident import Board as ResidentBoard
from tllm.host.stream import Board, DraftModel, StreamPlan, link_bps, lookup_drafts, run_hostkv, with_lookup
from tllm.models import bitnet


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
    if hostkv and lm_chunk is None:
        lm_chunk = 512                                    # every run may end the prompt or verify drafts
    model = bitnet.Bitnet(which)
    sp = bitnet.sp_tokenizer()
    ptoks = [bitnet.BOS] + sp.encode(prompt)
    prog = BitnetProgram(model, max_seq=seq, kmax=kmax, chunk=chunk, o_chunk=ochunk, lm_chunk=lm_chunk,
                         cls_quant=cls_quant, cls_split=cls_split, host_kv=hostkv)
    drafter = DraftModel(draft_name, seq + kmax) if draft_name else None
    # the drafting policy: the host model, prompt lookup, or the model with lookup where they agree
    propose = drafter.propose if drafter else lookup_drafts
    if drafter and "--lookup" in a:
        propose = with_lookup(propose)
    plan = StreamPlan(prog)
    print(f"layout: ring {prog.ring_size} words @ {prog.ring_base}, kv @ {prog.kv_base}, slots {prog.slots} x{kmax}, "
          f"scratch {prog.scratch_top}, xbuf {prog.xbuf_top}; wire bytes/token: "
          f"{(plan.body_bytes + plan.tail_bytes) / 1e6:.1f} MB -> {(plan.body_bytes + plan.tail_bytes) / (link_bps / 10):.0f} s at {link_bps / 10e3:.0f} KB/s")
    if hostkv:
        blk = prog.wb_layout(prog.wb_n(seq - kmax))[3]
        print(f"host KV: {prog.kv_store_words * 4 / 1e3:.0f} KB read back per position (~{prog.kv_store_words * 4 / 54e3:.1f} s); "
              f"past K/V streamed per run at position {seq - kmax}: {prog.nl * prog.nh * blk * 4 / 1e6:.1f} MB")
    if "--dry" in a:
        return
    b = Board()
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
        b.p.write(b"V\x03" if hostkv else b"V\x01")   # 3: also wait before every prefill run
        assert b.p.read_exact(1, 1.0) == b"v"
    th = threading.Thread(target=b.reader, daemon=True)
    th.start()
    b.p.write(b"G" + struct.pack("<HH", len(ptoks), ngen) + struct.pack(f"<{len(ptoks)}H", *ptoks))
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
                  f"{r['ring_words'] * 4 / 1e6:.1f} MB in {r['stream_s']:.0f}s, "
                  f"{r['positions_read']} positions read back in {r['readback_s']:.0f}s; "
                  f"{time.time() - t0:.0f}s elapsed]", file=sys.stderr)
        out = run_hostkv(b, prog, plan, ptoks, ngen, propose=propose if spec else None, on_run=on_run,
                         margin=margin)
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
                b.p.write(b"D" + bytes([len(drafts)]) + struct.pack(f"<{len(drafts)}H", *drafts))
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
                b.p.write(b"D" + bytes([len(drafts)]) + struct.pack(f"<{len(drafts)}H", *drafts))
            batch = 1 + len(drafts)
            run_toks = [seq_toks[pos]] + drafts
        if pos >= plen or pos + batch >= plen:
            emit_runs += 1
        for seg in plan.segments(pos, run_toks, plen):
            for n, cmd in seg.cmds:
                with b.lock:
                    while sent + n > b.credit + prog.ring_size - margin:
                        b.lock.wait(0.5)
                b.p.write(cmd)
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
