"""Round M314 (26 Nov; the founder's plan for after the network's tests, item 1, «تمام، ضيفهم للخطة بعد الشبكة»): the
recipe of rounds M311 and M313 at full length, two seeds. One arm, "recipe": M304's late towers (4 x 256, 12 layers,
enwik8 bytes, links one token late) with
  - links into layers 1, 3, 5, 7, 9 and 11 only, of 96 numbers (M313's every2w96: a message of 576 numbers a tower,
    82% of the full one's 704), the MLP widened to 916 so that the size stays just under M304's late arm (38.012M);
  - trained all through in M313's mild rough world (chaoslight): each tower's link message lost (zeros) at 5% of the
    positions and one token later than designed at another 5%, and in 10% of the sequences one tower (at random) gone
    for the whole sequence (no links from it, the output made from the other three).
Everything else is M304's late arm's: 20,000 steps of 32 x 512 bytes, warm 1000, cosine to 6e-5, dropout 0.1, the
same weights' seed and data order for a seed (seed s: torch.manual_seed(s), the data order 42 + s), the valid curve
every 1000 steps on valid's first 512K bytes, valid and test whole (5M each) at the end. Then round M311's five
conditions on test's first 512K bytes, tower 3 misbehaving: clean, lose10, late1, gone, lose10all.
It is compared with M304's late-s0 and M307's late-s1 (the same seeds and data orders). "conds" measures both of them
again: the whole test (it must give their result.json's 1.2164 and 1.2224 again) and the five conditions (late-s0's
must give M311's m304late again; late-s1's were never measured).
A save point every 2000 steps holds the weights, the optimizer, the data order AND the random streams of the card and
of the CPU (the dropout's and the rough world's draws), so a second start goes on as if it had never stopped. The
selftest runs this very train() on a small model: once whole, once stopped after a save point and started again;
both must reach the same weights and the same log.
    models\\venv-q35\\Scripts\\python.exe experiments\\M314-recipe-long.py recipe <seed> [steps]
    models\\venv-q35\\Scripts\\python.exe experiments\\M314-recipe-long.py conds
    models\\venv-q35\\Scripts\\python.exe experiments\\M314-recipe-long.py selftest
"""
import importlib.util, json, math, os, shutil, sys, tempfile, time
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                 # the repository's root (here, the lab's own folder)
spec = importlib.util.spec_from_file_location("m311", os.path.join(HERE, "M311-recipe.py")); R = importlib.util.module_from_spec(spec)
_keep = sys.argv; sys.argv = ["M311", "none"]
try:
    spec.loader.exec_module(R)
finally:
    sys.argv = _keep
G = R.G
LIGHT = dict(p_drop=0.05, p_late=0.05, p_gone=0.1)                      # M313's chaoslight
R.ARMS["recipe"] = dict(LA=R.ODD, MSG=96, rough=LIGHT)                 # M313's every2w96 links
RES = os.path.join(ROOT, "results", "M314")
REF = os.path.join(ROOT, "results", "M304")


def data():
    raw = torch.frombuffer(bytearray(open(os.path.join(ROOT, "downloads", "text", "enwik8", "enwik8"), "rb").read()), dtype=torch.uint8)
    assert len(raw) == 100_000_000
    return raw[:90_000_000], raw[90_000_000:95_000_000], raw[95_000_000:]


def keep(path, m, opt, gen, log, step, steps):
    """a save point, written whole or not at all: the weights, the optimizer, the data order, both random streams, the log"""
    torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(), "log": log, "step": step, "steps": steps}, path + ".tmp")
    os.replace(path + ".tmp", path)


def restore(path, m, opt, gen):
    """a save point back (the generators' states live on the CPU: torch.load moves every tensor to the card)"""
    ck = torch.load(path, map_location="cuda", weights_only=False)
    m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); gen.set_state(ck["gen"].cpu())
    torch.set_rng_state(ck["cpu_rng"].cpu()); torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
    return ck


def small_model():
    """the selftest's: the same class and links, small, in double precision"""
    return R.Towers2(N=4, W=64, H=128, L=3, MSG=16, LA=[1, 2]).double()


def train(seed, steps, out, small=False, save_every=2000, stop_after=None):
    dev = "cuda"; os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "train.log"), "a", encoding="utf-8")
    def say(*x):
        t = " ".join(str(v) for v in x); print(t, flush=True); logf.write(time.strftime("%H:%M:%S ") + t + "\n"); logf.flush()
    tr, va, te = (t.to(dev) for t in data()); AR = torch.arange(R.CTX + 1, device=dev)
    batch, micro, every, vwin, endwin, cwin = (4, 2, 2, 8, 16, 16) if small else (R.BATCH, R.MICRO, 1000, 2000, None, 2000)
    torch.manual_seed(seed); m = (small_model() if small else R.build("recipe")).to(dev)
    npar = sum(p.numel() for p in m.parameters()); rough = LIGHT
    nodecay = [p for n_, p in m.named_parameters() if n_ == "nf" or ".n1." in n_ or ".n2." in n_]
    decay = [p for n_, p in m.named_parameters() if not (n_ == "nf" or ".n1." in n_ or ".n2." in n_)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}], lr=R.LR, betas=(0.9, 0.95), fused=True)
    gen = torch.Generator().manual_seed(42 + seed); start = 1; log = []     # M304's data order for this seed
    WARM = min(1000, max(1, steps // 10)); CK = os.path.join(out, "savepoint.pt")
    if os.path.exists(CK):
        ck = restore(CK, m, opt, gen)
        assert ck["steps"] == steps, "the save point is of another schedule"
        log = ck["log"]; start = ck["step"] + 1
        say(f"RESUMED from the save point at step {ck['step']}")
    say(f"== M314-recipe seed {seed}: links into layers {m.LA}, {m.shrink[0].w.shape[1]} numbers, rough world {rough} all "
        f"through; {npar / 1e6:.3f}M, MLP {m.blocks[0].up.w.shape[1]}; {steps} steps of {batch} x {R.CTX} bytes, dropout {G['DROP']}")
    t0 = time.time(); done0 = start - 1; run = 0.0; nrun = 0; tt = 0.0
    torch.cuda.reset_peak_memory_stats()
    for step in range(start, steps + 1):
        lr = R.LR * min(1.0, step / WARM) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps))))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        ix = torch.randint(0, len(tr) - R.CTX - 1, (batch,), generator=gen).to(dev)
        ch = tr[ix[:, None] + AR].long(); ts = time.time()
        opt.zero_grad(set_to_none=True); tl = 0.0
        for part in ch.chunk(micro):                                        # M304's quarters, their gradients added
            with torch.autocast("cuda", dtype=torch.bfloat16):              # (a double model stays double under it)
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
            keep(CK, m, opt, gen, log, step, steps)
            if stop_after is not None and step >= stop_after:
                say(f"STOPPED on purpose after the save point at step {step} (the selftest)"); logf.close(); return None
    v, t = R.measure(m, va, "clean", endwin), R.measure(m, te, "clean", endwin)
    conds = {c: round(R.measure(m, te, c, cwin), 4) for c in R.CONDS}; rel = {c: round(100 * (conds[c] / conds["clean"] - 1), 2) for c in R.CONDS}
    say(f"END recipe seed {seed}: valid {v:.4f}, test {t:.4f} bits a byte; on test's first 512K: "
        + ", ".join(f"{c} {conds[c]:.4f} ({rel[c]:+.2f}%)" for c in R.CONDS) + f"; {(time.time() - t0) / 60:.0f} min this start")
    res = {"arm": "recipe", "seed": seed, "steps": steps, "params": npar, "H": m.blocks[0].up.w.shape[1], "links_into": m.LA,
           "msg": m.shrink[0].w.shape[1], "rough": rough, "valid_bpc": round(v, 4), "test_bpc": round(t, 4), "curve": log,
           "conds_bpb": conds, "conds_against_clean": rel}
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    torch.save(m.state_dict(), os.path.join(out, "final.pt"))
    if os.path.exists(CK):
        os.replace(CK, CK + ".spent")                                     # kept aside, not deleted
    logf.close(); return m


def conds():
    """M304's late-s0 and M307's late-s1 measured again: the whole test and the five conditions"""
    dev = "cuda"; _, _, te = data(); te = te.to(dev)
    for s in (0, 1):
        out = os.path.join(RES, f"late-s{s}-conds")
        if os.path.exists(os.path.join(out, "result.json")):
            print(f"late-s{s}: already measured", flush=True); continue
        os.makedirs(out, exist_ok=True)
        m = R.Towers2(H=895); m.load_state_dict(torch.load(os.path.join(REF, f"late-s{s}", "final.pt"), map_location="cpu", weights_only=False)); m = m.to(dev)
        full = round(R.measure(m, te, "clean", None), 4)
        was = json.load(open(os.path.join(REF, f"late-s{s}", "result.json"), encoding="utf-8"))["test_bpc"]
        res = {c: round(R.measure(m, te, c), 4) for c in R.CONDS}; rel = {c: round(100 * (res[c] / res["clean"] - 1), 2) for c in R.CONDS}
        print(f"END late-s{s}: whole test {full:.4f} (its result.json {was:.4f}); on the first 512K: "
              + ", ".join(f"{c} {res[c]:.4f} ({rel[c]:+.2f}%)" for c in R.CONDS), flush=True)
        json.dump({"arm": "late", "seed": s, "test_bpc_again": full, "test_bpc_was": was, "bpb": res, "against_clean": rel},
                  open(os.path.join(out, "result.json"), "w"), indent=1)


def selftest():
    ok = True; dev = "cuda"
    def line(name, good, note=""):
        nonlocal ok; ok = ok and good; print(f"  {'ok  ' if good else 'FAIL'} {name} {note}", flush=True)
    # 1. the size, the MLP and the message
    ref = sum(p.numel() for p in G["build"]("late").parameters()); m = R.build("recipe"); n = sum(p.numel() for p in m.parameters())
    line("size", 0.999 * ref <= n <= ref and m.blocks[0].up.w.shape[1] == 916,
         f"{n / 1e6:.3f}M (late {ref / 1e6:.3f}M), MLP {m.blocks[0].up.w.shape[1]}, message {len(m.LA) * m.shrink[0].w.shape[1]} numbers a tower")
    # 2. no future in any condition and in the rough world; 3. tower 3's links reach the others one position later
    #    (two in late1); 4. a gone tower changes nothing
    drop = G["DROP"]; G["DROP"] = 0.0; torch.manual_seed(2); j = 40
    m = R.build("recipe").to(dev).double().eval()
    for tk in m.take:
        nn.init.normal_(tk.w, std=0.05)                                     # the links alive, as after training
    with torch.no_grad():
        for cond in [None] + R.CONDS[1:] + ["rough"]:
            xa = torch.randint(0, 256, (2, 64), device=dev); xb = xa.clone(); xb[:, j] = (xb[:, j] + 1) % 256
            kw = lambda: dict(rough=LIGHT if cond == "rough" else None, cond=None if cond == "rough" else cond,
                              gen=torch.Generator(device=dev).manual_seed(1))
            la, lb = m(xa, **kw()), m(xb, **kw())
            line(f"{cond or 'clean'}: no future", (la[:, :j] - lb[:, :j]).abs().max().item() == 0.0 and (la[:, j:] - lb[:, j:]).abs().max().item() > 0)
        for cond, want in ((None, j + 1), ("late1", j + 2)):
            xa = torch.randint(0, 256, (1, 64), device=dev); vec = torch.randn(m.W, device=dev, dtype=torch.double)
            _, s0 = m(xa, cond=cond, streams=True); _, s1 = m(xa, cond=cond, tweak=(R.BAD, j, vec), streams=True)
            ch = (s1 - s0)[[t for t in range(m.N) if t != R.BAD]].abs().amax((0, 1, 3))
            first = int((ch > 0).nonzero()[0]) if (ch > 0).any() else -1
            line(f"{cond or 'clean'}: tower 3's links reach the others first at", first == want, f"{first} (wanted {want})")
        xa = torch.randint(0, 256, (1, 64), device=dev); vec = torch.randn(m.W, device=dev, dtype=torch.double) * 5
        g0 = m(xa, cond="gone"); g1 = m(xa, cond="gone", tweak=(R.BAD, j, vec))
        line("a gone tower changes nothing", (g0 - g1).abs().max().item() == 0.0)
    G["DROP"] = drop
    # 5. this train(), small: whole, and stopped after the save point at step 4 then started again; dropout and the
    #    rough world on, so both random streams must come back
    base = tempfile.mkdtemp(prefix="m314-selftest-")
    try:
        a = train(3, 6, os.path.join(base, "whole"), small=True, save_every=2)
        stopped = train(3, 6, os.path.join(base, "stopped"), small=True, save_every=2, stop_after=4)
        b = train(3, 6, os.path.join(base, "stopped"), small=True, save_every=2)
        diff = max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))
        la = json.load(open(os.path.join(base, "whole", "result.json"))); lb = json.load(open(os.path.join(base, "stopped", "result.json")))
        same_log = [c["step"] for c in la["curve"]] == [c["step"] for c in lb["curve"]] and all(
            abs(x["train"] - y["train"]) < 1e-6 and abs(x["valid_part"] - y["valid_part"]) < 1e-6 for x, y in zip(la["curve"], lb["curve"]))
        resumed = "RESUMED from the save point at step 4" in open(os.path.join(base, "stopped", "train.log"), encoding="utf-8").read()
        line("a save point: stopped at 4, started again, the same weights and log as a whole run",
             stopped is None and resumed and diff < 1e-9 and same_log and la["conds_bpb"] == lb["conds_bpb"], f"(weights differ by {diff:.1e})")
        # and without the random streams the two would part (the check can tell)
        c = train(3, 6, os.path.join(base, "nostreams"), small=True, save_every=2, stop_after=4)
        ck = torch.load(os.path.join(base, "nostreams", "savepoint.pt"), weights_only=False)
        torch.cuda.manual_seed(999); ck["cuda_rng"] = torch.cuda.get_rng_state()           # another state than the saved one
        torch.save(ck, os.path.join(base, "nostreams", "savepoint.pt"))
        d = train(3, 6, os.path.join(base, "nostreams"), small=True, save_every=2)
        diff2 = max((p - q).abs().max().item() for p, q in zip(a.parameters(), d.parameters()))
        line("the card's random stream matters: a save point without it parts from the whole run", c is None and diff2 > 1e-6, f"(weights differ by {diff2:.1e})")
    finally:
        shutil.rmtree(base, ignore_errors=True)
    print("M314 selftest:", "every line ok" if ok else "FAILED", flush=True); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    elif sys.argv[1] == "conds":
        conds()
    else:
        assert sys.argv[1] == "recipe"
        seed = int(sys.argv[2]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
        train(seed, steps, os.path.join(RES, f"recipe-s{seed}"))
