"""Round M317 (29 Nov; the founder's plan for after the network's tests, item 3, «ابدأه»): whole edges. The first and
the last layer are whole (one normal layer over the full stream, as on the user's own device), and the towers are in
the middle (layers 1-10, four towers of 256, on the network's devices). Everything else is M314's recipe, at the same
size (just under M304's late arm, 38.012M):
  - the stream 1024 wide (4 x 256), 12 layers, heads of 64 (the whole layers 16 heads, a tower 4);
  - the whole layers' MLP is as wide as the four towers' together (He = 4 H), the same ratio to the width in every
    layer; the size then sets H = 450 (the recipe's 916): the whole layers take about 42% of the weights;
  - links into layers 1, 3, 5, 7 and 9, of 96 numbers a tower: the recipe's six without the one into layer 11, which
    is whole now;
  - M313's mild rough world all through (a link lost at 5% of the positions, one token later at another 5%, one tower
    at random gone in 10% of the sequences); a gone tower's part of the stream reaches the last layer as zeros;
  - 20,000 steps of 32 x 512 bytes, warm 1000, cosine to 6e-5, dropout 0.1; seed s: torch.manual_seed(s) and M304's
    data order 42 + s (the same batches as M314's recipe-s<s>); the five conditions on test's first 512K with tower 3
    (the last) misbehaving, in the middle, as M314.
What crosses the line in the network: the user's device sends the stream after its first layer (1024 numbers a
token, 256 to each tower) and gets the four towers' streams back before its last layer; the towers' links travel
among them one token late as before. So a token takes one more one-way trip than the towers alone.
A save point every 1000 steps (M314's: the weights, the optimizer, the data order and both random streams).
    models\\venv-q35\\Scripts\\python.exe experiments\\M317-edges.py run <seed> [steps]
    models\\venv-q35\\Scripts\\python.exe experiments\\M317-edges.py probe [micro]
    models\\venv-q35\\Scripts\\python.exe experiments\\M317-edges.py selftest
"""
import importlib.util, json, math, os, shutil, sys, tempfile, time
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                 # the repository's root (here, the lab's own folder)
spec = importlib.util.spec_from_file_location("m315", os.path.join(HERE, "M315-towers-count.py")); M3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M3)
T, R, G = M3.T, M3.R, M3.G
LIGHT, MSG, REF_SIZE = M3.LIGHT, 96, M3.REF_SIZE
LA = [1, 3, 5, 7, 9]
RES = os.path.join(ROOT, "results", "M317")
MICRO = 4


class EdgeTowers(nn.Module):
    """the first and last layers whole over the N * W stream; N towers of W in the layers between, linked one token late"""
    def __init__(s, N=4, W=256, H=450, He=None, L=12, MSG=MSG, LA=LA):
        super().__init__()
        s.N, s.W, s.L, s.LA = N, W, L, list(LA); s.at = {l: k for k, l in enumerate(s.LA)}; He = He or N * H
        assert all(1 <= l <= L - 2 for l in s.LA), "links go into the middle layers only"
        s.emb = nn.Embedding(256, N * W); nn.init.normal_(s.emb.weight, std=0.02)
        s.first = G["GBlock"](1, N * W, He, L)
        s.blocks = nn.ModuleList(G["GBlock"](N, W, H, L) for _ in range(L - 2))       # the middle: whole layers 1 .. L - 2
        s.last = G["GBlock"](1, N * W, He, L)
        s.shrink = nn.ModuleList(G["GLinear"](N, W, MSG) for _ in s.LA)
        s.take = nn.ModuleList(G["GLinear"](N, (N - 1) * MSG, W, 0.0) for _ in s.LA)
        s.register_buffer("others", torch.tensor([[j for j in range(N) if j != i] for i in range(N)]), persistent=False)
        s.nf = nn.Parameter(torch.ones(N * W)); s.head = nn.Linear(N * W, 256, bias=False); nn.init.normal_(s.head.weight, std=0.02)

    def forward(s, x, rough=None, cond=None, gen=None, tweak=None, tweak0=None, streams=False):
        """rough, cond and gen as M311's Towers2 (the conditions hit tower R.BAD). tweak: (tower, position, vector) added
        to that tower's part of the stream as the first layer hands it over. tweak0: (tower, position, vector) added to
        that tower's part of the embedding, before the first layer. streams: also return the towers' streams as they
        reach the last layer [N, B, T, W]."""
        B, T_ = x.shape; N, W = s.N, s.W; dev = x.device; cs = G["rope_table"](T_, dev)
        e = s.emb(x)
        if tweak0 is not None:
            e = e.clone(); e[:, tweak0[1], tweak0[0] * W:(tweak0[0] + 1) * W] += tweak0[2]
        e = F.dropout(e, G["DROP"], s.training)
        z = s.first(e.unsqueeze(0), cs)[0].view(B, T_, N, W).permute(2, 0, 1, 3)       # the hand-over: [N, B, T, W]
        if tweak is not None:
            z = z.clone(); z[tweak[0], :, tweak[1]] += tweak[2]
        rnd = (lambda *sh: torch.rand(*sh, device=dev, generator=gen)) if gen is not None else (lambda *sh: torch.rand(*sh, device=dev))
        present = torch.ones(N, B, device=dev)
        late = keep = None
        if rough:
            g = rnd(B) < rough["p_gone"]; who = (rnd(B) * N).long().clamp_max(N - 1)
            present[who[g], torch.arange(B, device=dev)[g]] = 0.0
            late = rnd(N, B, T_, 1) < rough["p_late"]; keep = (rnd(N, B, T_, 1) >= rough["p_drop"]).float()
        elif cond == "gone":
            present[R.BAD] = 0.0
        elif cond == "late1":
            late = torch.zeros(N, B, T_, 1, dtype=torch.bool, device=dev); late[R.BAD] = True
        elif cond == "lose10":
            keep = torch.ones(N, B, T_, 1, device=dev); keep[R.BAD] = (rnd(B, T_, 1) >= 0.1).float()
        elif cond == "lose10all":
            keep = (rnd(N, B, T_, 1) >= 0.1).float()
        for i, blk in enumerate(s.blocks):
            l = i + 1                                                                 # the whole model's layer
            if l in s.at:
                k = s.at[l]; m = s.shrink[k](z)
                m1 = F.pad(m, (0, 0, 1, 0))[:, :, :T_]
                if late is not None:
                    m1 = torch.where(late, F.pad(m, (0, 0, 2, 0))[:, :, :T_], m1)
                if keep is not None:
                    m1 = m1 * keep.to(m1.dtype)
                m1 = m1 * present[:, :, None, None].to(m1.dtype)
                z = z + s.take[k](m1[s.others].permute(0, 2, 3, 1, 4).reshape(N, B, T_, -1))
            z = blk(z, cs)
        f = (z * present[:, :, None, None].to(z.dtype)).permute(1, 2, 0, 3).reshape(B, T_, N * W)   # a gone tower sends nothing back
        f = s.last(f.unsqueeze(0), cs)[0]
        f = f * (G["rms"](f) * s.nf.to(f.dtype))
        lg = s.head(f)
        return (lg, z) if streams else lg


def count(N, W, H, He=None, L=12, msg=MSG, la=LA):
    """EdgeTowers' weights by arithmetic: two whole blocks, the middle's blocks, links, embedding, head, the last norm"""
    He = He or N * H; D = N * W
    return (2 * (4 * D * D + 2 * D + 2 * D * He) + (L - 2) * N * (4 * W * W + 2 * W + 2 * W * H)
            + len(la) * N * (W * msg + (N - 1) * msg * W) + 2 * 256 * D + D)


def mlp_for(N=4, W=256):
    H = 1
    while count(N, W, H + 1) <= REF_SIZE:
        H += 1
    return H


def build():
    R.BAD = 3
    return EdgeTowers(N=4, W=256, H=mlp_for())


def small():
    """the selftest's small model: 4 towers of 64 (a head each), whole layers of 256 (4 heads), 4 layers, double"""
    return EdgeTowers(N=4, W=64, H=64, L=4, MSG=8, LA=[1, 2]).double()


def train(seed, steps, out, make=None, save_every=1000, stop_after=None):
    """M315's train() (M314's), the model EdgeTowers; make: a small model (the selftest's), with M314's small settings"""
    dev = "cuda"; os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "train.log"), "a", encoding="utf-8")
    def say(*x):
        t = " ".join(str(v) for v in x); print(t, flush=True); logf.write(time.strftime("%H:%M:%S ") + t + "\n"); logf.flush()
    tr, va, te = (t.to(dev) for t in T.data()); AR = torch.arange(R.CTX + 1, device=dev)
    batch, micro, every, vwin, endwin, cwin = (4, 2, 2, 8, 16, 16) if make else (R.BATCH, MICRO, 1000, 2000, None, 2000)
    torch.manual_seed(seed); m = (make() if make else build()).to(dev); R.BAD = m.N - 1
    npar = sum(p.numel() for p in m.parameters()); rough = LIGHT
    nodecay = [p for n_, p in m.named_parameters() if n_ == "nf" or ".n1." in n_ or ".n2." in n_]
    decay = [p for n_, p in m.named_parameters() if not (n_ == "nf" or ".n1." in n_ or ".n2." in n_)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}], lr=R.LR, betas=(0.9, 0.95), fused=True)
    gen = torch.Generator().manual_seed(42 + seed); start = 1; log = []
    WARM = min(1000, max(1, steps // 10)); CK = os.path.join(out, "savepoint.pt")
    if os.path.exists(CK):
        ck = T.restore(CK, m, opt, gen)
        assert ck["steps"] == steps, "the save point is of another schedule"
        log = ck["log"]; start = ck["step"] + 1
        say(f"RESUMED from the save point at step {ck['step']}")
    H = m.blocks[0].up.w.shape[1]; He = m.first.up.w.shape[1] if hasattr(m, "first") else None   # None: a towers model (the selftest's)
    edges = (f"the first and last layers whole ({m.N * m.W} wide, {m.N * m.W // G['HD']} heads, MLP {He}), {len(m.blocks)} middle layers of "
             if He else f"{len(m.blocks)} layers of ")
    say(f"== M317-edges seed {seed}: {edges}{m.N} towers of {m.W} ({m.W // G['HD']} heads each), MLP {H}; links into layers {m.LA}, "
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
    say(f"END edges seed {seed}: valid {v:.4f}, test {t:.4f} bits a byte; on test's first 512K (tower {R.BAD} misbehaving): "
        + ", ".join(f"{c} {conds[c]:.4f} ({rel[c]:+.2f}%)" for c in R.CONDS) + f"; {(time.time() - t0) / 60:.0f} min this start")
    res = {"arm": "edges", "seed": seed, "steps": steps, "params": npar, "N": m.N, "W": m.W, "H": H, "He": He, "micro": micro,
           "links_into": m.LA, "msg": m.shrink[0].w.shape[1], "rough": rough, "bad_tower": R.BAD, "valid_bpc": round(v, 4),
           "test_bpc": round(t, 4), "curve": log, "conds_bpb": conds, "conds_against_clean": rel}
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    torch.save(m.state_dict(), os.path.join(out, "final.pt"))
    if os.path.exists(CK):
        os.replace(CK, CK + ".spent")                                     # kept aside, not deleted
    logf.close(); return m


def probe(micro=None):
    dev = "cuda"; tr, _, _ = T.data(); tr = tr.to(dev); AR = torch.arange(R.CTX + 1, device=dev)
    torch.manual_seed(0); m = build().to(dev); micro = micro or MICRO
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
    print(f"PROBE edges: {npar / 1e6:.3f}M, MLP {m.blocks[0].up.w.shape[1]} (whole {m.first.up.w.shape[1]}), {micro} parts: "
          f"{sum(times[5:]) / 20:.3f} s a step, card peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)


def selftest():
    ok = True; dev = "cuda"
    def line(name, good, note=""):
        nonlocal ok; ok = ok and good; print(f"  {'ok  ' if good else 'FAIL'} {name} {note}", flush=True)
    # 1. the size: the arithmetic against the built model, just under M304's late arm
    m = build(); n = sum(p.numel() for p in m.parameters()); H = m.blocks[0].up.w.shape[1]
    good = n == count(4, 256, H) and 0.999 * REF_SIZE <= n <= REF_SIZE and count(4, 256, H + 1) > REF_SIZE
    whole = sum(p.numel() for p in list(m.first.parameters()) + list(m.last.parameters()))
    line("size", good, f"{n:,} ({n / REF_SIZE * 100:.2f}% of M304's late arm {REF_SIZE:,}), MLP {H}, whole MLP {m.first.up.w.shape[1]}, "
         f"the whole layers {whole / n * 100:.1f}% of the weights; a tower sends {len(m.LA) * MSG} numbers a token")
    line("the recipe for comparison (M315's count): MLP 916", M3.mlp_for(4, 256) == 916, f"{M3.count(4, 256, 916):,}")
    del m
    # 2. no future; 3. tower 3's part of the hand-over reaches the other towers one position later (two in late1);
    # 4. tower 3 gone changes nothing; 5. late1 holds back tower 3 only; 6. the first and last layers are whole
    drop = G["DROP"]; G["DROP"] = 0.0; torch.manual_seed(2); j = 40
    for name, mk in (("full", lambda: build().to(dev).double().eval()), ("small", lambda: small().to(dev).eval())):
        m = mk(); bad = 3; R.BAD = bad; W = m.W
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
            line(f"{name}: no future in clean, the four conditions and the rough world", all(fut))
            for cond, want in ((None, j + 1), ("late1", j + 2)):
                xa = torch.randint(0, 256, (1, 64), device=dev); vec = torch.randn(W, device=dev, dtype=torch.double)
                _, s0 = m(xa, cond=cond, streams=True); _, s1 = m(xa, cond=cond, tweak=(bad, j, vec), streams=True)
                ch = (s1 - s0)[[t for t in range(m.N) if t != bad]].abs().amax((0, 1, 3))
                first = int((ch > 0).nonzero()[0]) if (ch > 0).any() else -1
                line(f"{name} {cond or 'clean'}: tower {bad}'s part reaches the other towers first at", first == want, f"{first} (wanted {want})")
            xa = torch.randint(0, 256, (1, 64), device=dev); vec = torch.randn(W, device=dev, dtype=torch.double) * 5
            g0 = m(xa, cond="gone"); g1 = m(xa, cond="gone", tweak=(bad, j, vec)); g2 = m(xa, cond="gone", tweak=(0, j, vec))
            line(f"{name}: tower {bad} gone changes nothing, tower 0 still counts", (g0 - g1).abs().max().item() == 0.0 and (g0 - g2).abs().max().item() > 0)
            _, s0 = m(xa, cond="late1", streams=True); _, s1 = m(xa, cond="late1", tweak=(0, j, vec), streams=True)
            ch = (s1 - s0)[1:].abs().amax((0, 1, 3)); first = int((ch > 0).nonzero()[0]) if (ch > 0).any() else -1
            line(f"{name} late1: tower 0's part still reaches the others at {j + 1}", first == j + 1, f"{first}")
            # whole first layer: tower 0's part of the embedding reaches tower 3's hand-over at the SAME position
            _, s0 = m(xa, streams=True); _, s1 = m(xa, tweak0=(0, j, vec), streams=True)
            d3 = (s1 - s0)[bad].abs().amax((0, 2))
            line(f"{name}: the first layer is whole (tower 0's input reaches tower {bad} at {j}, not before)",
                 d3[j].item() > 0 and (d3[:j] == 0).all().item())
            # whole last layer: tower 0's part reaches every number of the last layer's output at the same position
            f = torch.randn(1, 1, 64, m.N * W, device=dev, dtype=torch.double); f2 = f.clone(); f2[0, 0, j, :W] += vec
            cs = G["rope_table"](64, dev); o = (m.last(f2, cs) - m.last(f, cs))[0, 0]
            line(f"{name}: the last layer is whole (tower 0's part moves tower {bad}'s numbers at {j}, not before)",
                 o[j, bad * W:].abs().max().item() > 0 and o[:j].abs().max().item() == 0.0)
        del m; torch.cuda.empty_cache()
    G["DROP"] = drop
    # 7. this train() is M315's (M314's): on M314's small model, M315's train() and this one's loop give the same weights;
    # 8. a save point on the small edges model: stopped at 4, started again, the same weights, log and conditions
    base = tempfile.mkdtemp(prefix="m317-selftest-")
    try:
        R.BAD = 3; a = M3.train("t4", 3, 6, os.path.join(base, "m315"), make=lambda: M3.small(4), save_every=2)
        b = train(3, 6, os.path.join(base, "m317"), make=lambda: M3.small(4), save_every=2)
        diff = max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))
        ra = json.load(open(os.path.join(base, "m315", "result.json"))); rb = json.load(open(os.path.join(base, "m317", "result.json")))
        line("this train() on M314's small model = M315's train()", diff == 0.0 and ra["curve"] == rb["curve"] and ra["conds_bpb"] == rb["conds_bpb"],
             f"(weights differ by {diff:.1e})")
        a = train(3, 6, os.path.join(base, "whole"), make=small, save_every=2)
        stopped = train(3, 6, os.path.join(base, "stopped"), make=small, save_every=2, stop_after=4)
        b = train(3, 6, os.path.join(base, "stopped"), make=small, save_every=2)
        diff = max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))
        la = json.load(open(os.path.join(base, "whole", "result.json"))); lb = json.load(open(os.path.join(base, "stopped", "result.json")))
        resumed = "RESUMED from the save point at step 4" in open(os.path.join(base, "stopped", "train.log"), encoding="utf-8").read()
        line("small edges: stopped at 4, started again, the same weights, log and conditions",
             stopped is None and resumed and diff < 1e-9 and la["curve"] == lb["curve"] and la["conds_bpb"] == lb["conds_bpb"]
             and la["bad_tower"] == 3, f"(weights differ by {diff:.1e}, the conditions' tower {la['bad_tower']})")
    finally:
        shutil.rmtree(base, ignore_errors=True)
    print("M317 selftest:", "every line ok" if ok else "FAILED", flush=True); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    elif sys.argv[1] == "probe":
        probe(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        assert sys.argv[1] == "run"
        seed = int(sys.argv[2]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
        train(seed, steps, os.path.join(RES, f"edges-s{seed}"))
