"""Round M315 (27 Nov; the founder's plan for after the network's tests, item 2, «ابدأ جهّزها»): how many towers, on
the recipe that round M314 adopted. Three shapes, each trained exactly as M314's recipe arm and nothing else changed:
  t2  : 2 towers of 512 at the recipe's size (just under M304's late arm, 38.012M). The towers' streams side by side
        stay 1024 wide, as in every towers arm since M304; a tower of 512 has 8 heads of 64, and its attention takes
        four times a 256-tower's weights, so the MLP that fills the size is narrow (452).
  t8  : 8 towers of 128 at the same size: 2 heads a tower, the MLP 1076 (the links take more of the size: 7 others).
  t8w : 8 towers of 256, the recipe's own tower (MLP 916) twice over: a larger total (80.7M); a model grown by adding
        devices.
The recipe in every shape: links into layers 1, 3, 5, 7, 9 and 11, of 96 numbers a tower (what a tower sends is the
same in every shape; what it receives grows with the others); M313's mild rough world all through (a link message
lost at 5% of the positions, one token later at another 5%, one tower at random gone in 10% of the sequences); 20,000
steps of 32 x 512 bytes, warm 1000, cosine to 6e-5, dropout 0.1; seed s: torch.manual_seed(s) and M304's data order
42 + s (the same batches as M314's recipe-s<s>). The five conditions on test's first 512K are M311's, the LAST tower
misbehaving (tower N - 1: 1 in t2, 7 in t8 and t8w; it was tower 3 of 4 in M314).
A save point every 1000 steps (M314's: the weights, the optimizer, the data order and both random streams), so a run
stopped by the guard goes on as if it had never stopped.
    models\\venv-q35\\Scripts\\python.exe experiments\\M315-towers-count.py run <t2|t8|t8w> <seed> [steps]
    models\\venv-q35\\Scripts\\python.exe experiments\\M315-towers-count.py probe <t2|t8|t8w|t4> [micro]
    models\\venv-q35\\Scripts\\python.exe experiments\\M315-towers-count.py selftest
"probe" times 25 training steps of a shape on the card (the last 20 counted) and its card peak; t4 is M314's recipe,
to set the probe against M314's measured 0.727 s a step. It writes nothing.
"""
import importlib.util, json, math, os, shutil, sys, tempfile, time
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                 # the repository's root (here, the lab's own folder)
spec = importlib.util.spec_from_file_location("m314", os.path.join(HERE, "M314-recipe-long.py")); T = importlib.util.module_from_spec(spec)
_keep = sys.argv; sys.argv = ["M314", "none"]
try:
    spec.loader.exec_module(T)
finally:
    sys.argv = _keep
R, G = T.R, T.G
LIGHT, MSG, LA = T.LIGHT, 96, R.ODD
REF_SIZE = 38_011_904                                                    # M304's late arm (the selftest checks it)
RES = os.path.join(ROOT, "results", "M315")
# shape: towers, width, MLP (None: the widest under REF_SIZE), the step's parts (M304's 4). t8w's 32 rows go in 8 parts
# of 4 (the probe, 27 Nov 02:40: in 4 parts its card peak was 6.58 GB of the card's 8 and a step 1.66 s; in 8 parts
# 4.04 GB and 1.52 s). The same 32 rows and the same summed gradient; only the rounding of the sum differs.
SHAPES = {"t2": (2, 512, None, 4), "t8": (8, 128, None, 4), "t8w": (8, 256, 916, 8), "t4": (4, 256, 916, 4)}


def count(N, W, H, L=12, msg=MSG, la=LA):
    """the weights of Towers2 by arithmetic: blocks, links, embedding, head and the last norm"""
    return L * N * (4 * W * W + 2 * W + 2 * W * H) + len(la) * N * (W * msg + (N - 1) * msg * W) + 2 * 256 * N * W + N * W


def mlp_for(N, W):
    H = 1
    while count(N, W, H + 1) <= REF_SIZE:
        H += 1
    return H


def build(shape):
    N, W, H, _ = SHAPES[shape]
    R.BAD = N - 1                                                        # the conditions' tower: the last one
    return R.Towers2(N=N, W=W, H=H or mlp_for(N, W), MSG=MSG, LA=LA)


def small(N):
    """the selftest's small towers (M314's small model when N = 4), double precision"""
    return R.Towers2(N=N, W=64, H=128 if N == 4 else 64, L=3, MSG=16 if N == 4 else 8, LA=[1, 2]).double()   # a head is 64 wide


def train(shape, seed, steps, out, make=None, save_every=1000, stop_after=None):
    """M314's train() for any shape; make: a small model (the selftest's), with M314's small settings"""
    dev = "cuda"; os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "train.log"), "a", encoding="utf-8")
    def say(*x):
        t = " ".join(str(v) for v in x); print(t, flush=True); logf.write(time.strftime("%H:%M:%S ") + t + "\n"); logf.flush()
    tr, va, te = (t.to(dev) for t in T.data()); AR = torch.arange(R.CTX + 1, device=dev)
    batch, micro, every, vwin, endwin, cwin = (4, 2, 2, 8, 16, 16) if make else (R.BATCH, SHAPES[shape][3], 1000, 2000, None, 2000)
    torch.manual_seed(seed); m = (make() if make else build(shape)).to(dev); R.BAD = m.N - 1
    npar = sum(p.numel() for p in m.parameters()); rough = LIGHT
    nodecay = [p for n_, p in m.named_parameters() if n_ == "nf" or ".n1." in n_ or ".n2." in n_]
    decay = [p for n_, p in m.named_parameters() if not (n_ == "nf" or ".n1." in n_ or ".n2." in n_)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}], lr=R.LR, betas=(0.9, 0.95), fused=True)
    gen = torch.Generator().manual_seed(42 + seed); start = 1; log = []     # M304's data order for this seed
    WARM = min(1000, max(1, steps // 10)); CK = os.path.join(out, "savepoint.pt")
    if os.path.exists(CK):
        ck = T.restore(CK, m, opt, gen)
        assert ck["steps"] == steps, "the save point is of another schedule"
        log = ck["log"]; start = ck["step"] + 1
        say(f"RESUMED from the save point at step {ck['step']}")
    H = m.blocks[0].up.w.shape[1]
    say(f"== M315-{shape} seed {seed}: {m.N} towers of {m.W} ({m.W // R.G['HD']} heads each), MLP {H}; links into layers {m.LA}, "
        f"{m.shrink[0].w.shape[1]} numbers; rough world {rough} all through; {npar / 1e6:.3f}M; {steps} steps of {batch} x {R.CTX} "
        f"bytes in {micro} parts, dropout {G['DROP']}; the conditions' tower {R.BAD}")
    t0 = time.time(); done0 = start - 1; run = 0.0; nrun = 0; tt = 0.0
    torch.cuda.reset_peak_memory_stats()
    for step in range(start, steps + 1):
        lr = R.LR * min(1.0, step / WARM) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps))))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        ix = torch.randint(0, len(tr) - R.CTX - 1, (batch,), generator=gen).to(dev)
        ch = tr[ix[:, None] + AR].long(); ts = time.time()
        opt.zero_grad(set_to_none=True); tl = 0.0
        for part in ch.chunk(micro):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m(part[:, :-1], rough=rough).float().view(-1, 256), part[:, 1:].reshape(-1)) / micro
            loss.backward(); tl += loss.item()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        run += tl; nrun += 1; tt += time.time() - ts
        if step % every == 0 or step == steps:
            v = R.measure(m, va, "clean", vwin); log.append({"step": step, "train": round(run / nrun / math.log(2), 4), "valid_part": round(v, 4)})
            say(f"step {step}: train {run / nrun / math.log(2):.4f}, valid (first 0.5M) {v:.4f} bits a byte, lr {lr:.2e}, "
                f"{tt / (step - done0):.3f} s a step, card peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
            run = 0.0; nrun = 0
        if step % save_every == 0 and step < steps:
            T.keep(CK, m, opt, gen, log, step, steps)
            if stop_after is not None and step >= stop_after:
                say(f"STOPPED on purpose after the save point at step {step} (the selftest)"); logf.close(); return None
    v, t = R.measure(m, va, "clean", endwin), R.measure(m, te, "clean", endwin)
    conds = {c: round(R.measure(m, te, c, cwin), 4) for c in R.CONDS}; rel = {c: round(100 * (conds[c] / conds["clean"] - 1), 2) for c in R.CONDS}
    say(f"END {shape} seed {seed}: valid {v:.4f}, test {t:.4f} bits a byte; on test's first 512K (tower {R.BAD} misbehaving): "
        + ", ".join(f"{c} {conds[c]:.4f} ({rel[c]:+.2f}%)" for c in R.CONDS) + f"; {(time.time() - t0) / 60:.0f} min this start")
    res = {"arm": shape, "seed": seed, "steps": steps, "params": npar, "N": m.N, "W": m.W, "H": H, "micro": micro,
           "links_into": m.LA, "msg": m.shrink[0].w.shape[1], "rough": rough, "bad_tower": R.BAD, "valid_bpc": round(v, 4),
           "test_bpc": round(t, 4), "curve": log, "conds_bpb": conds, "conds_against_clean": rel}
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    torch.save(m.state_dict(), os.path.join(out, "final.pt"))
    if os.path.exists(CK):
        os.replace(CK, CK + ".spent")                                     # kept aside, not deleted
    logf.close(); return m


def probe(shape, micro=None):
    dev = "cuda"; tr, _, _ = T.data(); tr = tr.to(dev); AR = torch.arange(R.CTX + 1, device=dev)
    torch.manual_seed(0); m = build(shape).to(dev); micro = micro or SHAPES[shape][3]
    npar = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, betas=(0.9, 0.95), fused=True); gen = torch.Generator().manual_seed(42)
    torch.cuda.reset_peak_memory_stats(); times = []
    for step in range(25):
        ix = torch.randint(0, len(tr) - R.CTX - 1, (R.BATCH,), generator=gen).to(dev); ch = tr[ix[:, None] + AR].long()
        torch.cuda.synchronize(); ts = time.time(); opt.zero_grad(set_to_none=True)
        for part in ch.chunk(micro):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m(part[:, :-1], rough=LIGHT).float().view(-1, 256), part[:, 1:].reshape(-1)) / micro
            loss.backward(); loss.item()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); torch.cuda.synchronize(); times.append(time.time() - ts)
    print(f"PROBE {shape}: {npar / 1e6:.3f}M, {m.N} towers of {m.W}, MLP {m.blocks[0].up.w.shape[1]}, {micro} parts: "
          f"{sum(times[5:]) / 20:.3f} s a step, card peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)


def selftest():
    ok = True; dev = "cuda"
    def line(name, good, note=""):
        nonlocal ok; ok = ok and good; print(f"  {'ok  ' if good else 'FAIL'} {name} {note}", flush=True)
    # 1. the sizes: the arithmetic against the built models, M304's late arm, M314's recipe
    ref = sum(p.numel() for p in G["build"]("late").parameters())
    line("M304's late arm", ref == REF_SIZE, f"{ref:,}")
    rec = R.build("recipe"); nrec = sum(p.numel() for p in rec.parameters())
    line("t4 is M314's recipe (size and MLP)", mlp_for(4, 256) == 916 == rec.blocks[0].up.w.shape[1] and count(4, 256, 916) == nrec,
         f"{nrec:,}, MLP {rec.blocks[0].up.w.shape[1]}")
    del rec
    for s in ("t2", "t8", "t8w"):
        m = build(s); n = sum(p.numel() for p in m.parameters()); N, W = m.N, m.W; H = m.blocks[0].up.w.shape[1]
        good = n == count(N, W, H) and (s == "t8w" or (0.999 * REF_SIZE <= n <= REF_SIZE and count(N, W, H + 1) > REF_SIZE))
        line(f"size {s}", good, f"{n / 1e6:.3f}M, {N} towers of {W} ({W // G['HD']} heads), MLP {H}, "
             f"a tower sends {len(m.LA) * MSG} numbers a token and receives {len(m.LA) * MSG * (N - 1)}")
    # 2. per shape: no future (clean, every condition, the rough world); 3. the last tower's links reach the others one
    #    position later (two in late1); 4. the last tower gone changes nothing, and the conditions hit that tower only
    drop = G["DROP"]; G["DROP"] = 0.0; torch.manual_seed(2); j = 40
    for s in ("t2", "t8", "t8w"):
        m = build(s).to(dev).double().eval(); bad = R.BAD
        for tk in m.take:
            nn.init.normal_(tk.w, std=0.05)                                 # the links alive, as after training
        with torch.no_grad():
            fut = []
            for cond in [None] + R.CONDS[1:] + ["rough"]:
                xa = torch.randint(0, 256, (2, 64), device=dev); xb = xa.clone(); xb[:, j] = (xb[:, j] + 1) % 256
                kw = lambda: dict(rough=LIGHT if cond == "rough" else None, cond=None if cond == "rough" else cond,
                                  gen=torch.Generator(device=dev).manual_seed(1))
                la, lb = m(xa, **kw()), m(xb, **kw())
                fut.append((la[:, :j] - lb[:, :j]).abs().max().item() == 0.0 and (la[:, j:] - lb[:, j:]).abs().max().item() > 0)
            line(f"{s}: no future in clean, the four conditions and the rough world", all(fut))
            for cond, want in ((None, j + 1), ("late1", j + 2)):
                xa = torch.randint(0, 256, (1, 64), device=dev); vec = torch.randn(m.W, device=dev, dtype=torch.double)
                _, s0 = m(xa, cond=cond, streams=True); _, s1 = m(xa, cond=cond, tweak=(bad, j, vec), streams=True)
                ch = (s1 - s0)[[t for t in range(m.N) if t != bad]].abs().amax((0, 1, 3))
                first = int((ch > 0).nonzero()[0]) if (ch > 0).any() else -1
                line(f"{s} {cond or 'clean'}: tower {bad}'s links reach the others first at", first == want, f"{first} (wanted {want})")
            xa = torch.randint(0, 256, (1, 64), device=dev); vec = torch.randn(m.W, device=dev, dtype=torch.double) * 5
            g0 = m(xa, cond="gone"); g1 = m(xa, cond="gone", tweak=(bad, j, vec)); g2 = m(xa, cond="gone", tweak=(0, j, vec))
            line(f"{s}: tower {bad} gone changes nothing, tower 0 still counts", (g0 - g1).abs().max().item() == 0.0 and (g0 - g2).abs().max().item() > 0)
            # late1 holds back the last tower only: tower 0's change still reaches the others at j + 1
            _, s0 = m(xa, cond="late1", streams=True); _, s1 = m(xa, cond="late1", tweak=(0, j, vec), streams=True)
            ch = (s1 - s0)[1:].abs().amax((0, 1, 3)); first = int((ch > 0).nonzero()[0]) if (ch > 0).any() else -1
            line(f"{s} late1: tower 0's links still reach the others at {j + 1}", first == j + 1, f"{first}")
        del m; torch.cuda.empty_cache()
    G["DROP"] = drop
    # 5. this train() is M314's: on M314's small model the same weights as M314's own train(); 6. a save point on a small
    #    eight-tower model: stopped at 4, started again, the same weights and log as a whole run
    base = tempfile.mkdtemp(prefix="m315-selftest-")
    try:
        R.BAD = 3; a = T.train(3, 6, os.path.join(base, "m314"), small=True, save_every=2)
        b = train("t4", 3, 6, os.path.join(base, "m315"), make=lambda: small(4), save_every=2)
        diff = max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))
        ra = json.load(open(os.path.join(base, "m314", "result.json"))); rb = json.load(open(os.path.join(base, "m315", "result.json")))
        line("this train() on M314's small model = M314's train()", diff == 0.0 and ra["curve"] == rb["curve"] and ra["conds_bpb"] == rb["conds_bpb"],
             f"(weights differ by {diff:.1e})")
        a = train("t8", 3, 6, os.path.join(base, "whole"), make=lambda: small(8), save_every=2)
        stopped = train("t8", 3, 6, os.path.join(base, "stopped"), make=lambda: small(8), save_every=2, stop_after=4)
        b = train("t8", 3, 6, os.path.join(base, "stopped"), make=lambda: small(8), save_every=2)
        diff = max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))
        la = json.load(open(os.path.join(base, "whole", "result.json"))); lb = json.load(open(os.path.join(base, "stopped", "result.json")))
        resumed = "RESUMED from the save point at step 4" in open(os.path.join(base, "stopped", "train.log"), encoding="utf-8").read()
        line("eight small towers: stopped at 4, started again, the same weights, log and conditions",
             stopped is None and resumed and diff < 1e-9 and la["curve"] == lb["curve"] and la["conds_bpb"] == lb["conds_bpb"]
             and la["bad_tower"] == 7, f"(weights differ by {diff:.1e}, the conditions' tower {la['bad_tower']})")
    finally:
        shutil.rmtree(base, ignore_errors=True)
    print("M315 selftest:", "every line ok" if ok else "FAILED", flush=True); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    elif sys.argv[1] == "probe":
        probe(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        assert sys.argv[1] == "run" and sys.argv[2] in ("t2", "t8", "t8w")
        shape, seed = sys.argv[2], int(sys.argv[3]); steps = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
        train(shape, seed, steps, os.path.join(RES, f"{shape}-s{seed}"))
