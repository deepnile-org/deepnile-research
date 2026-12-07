"""Round M313 (25 Nov, the founder: win back the 1% that M311's chaos and every2 arms cost; «تمام»): three more short
arms, built on round M311's script (experiments\\M311-recipe.py, imported, unchanged), the same size, steps, data,
seed and measure:
  chaoslate  : the rough world of M311's chaos arm only in the last 20% of the steps (an ordinary training first,
               then practice for trouble)
  chaoslight : a milder rough world all through: links lost at 5% and late at 5% of positions, a tower gone in 10%
               of the sequences (the network's spares take the big failures, M312)
  every2w96  : links into layers 1, 3, 5, 7, 9, 11 only, as M311's every2, but of 96 numbers (a message 82% of the
               full one's, against every2's 55%)
    models\\venv-q35\\Scripts\\python.exe experiments\\M313-recipe2.py <arm> [steps]
    models\\venv-q35\\Scripts\\python.exe experiments\\M313-recipe2.py selftest
"""
import importlib.util, json, math, os, sys, time
import torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                 # the repository's root (here, the lab's own folder)
spec = importlib.util.spec_from_file_location("m311", os.path.join(HERE, "M311-recipe.py")); R = importlib.util.module_from_spec(spec)
_keep = sys.argv; sys.argv = ["M311", "none"]
try:
    spec.loader.exec_module(R)
finally:
    sys.argv = _keep
LIGHT = dict(p_drop=0.05, p_late=0.05, p_gone=0.1)
NEW = {"chaoslate": dict(LA=R.ALL, MSG=64, rough=R.ROUGH, rough_from=0.8),
       "chaoslight": dict(LA=R.ALL, MSG=64, rough=LIGHT, rough_from=0.0),
       "every2w96": dict(LA=R.ODD, MSG=96, rough=None, rough_from=0.0)}
R.ARMS.update(NEW)


def train(arm, steps):
    dev = "cuda"; out = os.path.join(ROOT, "results", "M313", arm); os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "train.log"), "a", encoding="utf-8")
    def say(*x):
        t = " ".join(str(v) for v in x); print(t, flush=True); log.write(time.strftime("%H:%M:%S ") + t + "\n"); log.flush()
    tr, test = R.data(); tr, test = tr.to(dev), test.to(dev); AR = torch.arange(R.CTX + 1, device=dev)
    torch.manual_seed(0); m = R.build(arm).to(dev); npar = sum(p.numel() for p in m.parameters()); a = NEW[arm]
    nodecay = [p for n_, p in m.named_parameters() if n_ == "nf" or ".n1." in n_ or ".n2." in n_]
    decay = [p for n_, p in m.named_parameters() if not (n_ == "nf" or ".n1." in n_ or ".n2." in n_)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}], lr=R.LR, betas=(0.9, 0.95), fused=True)
    gen = torch.Generator().manual_seed(42); WARM = max(1, steps // 10); t0 = time.time(); run = 0.0; nrun = 0
    start_rough = int(a["rough_from"] * steps)
    say(f"== M313-{arm}: links into layers {a['LA']}, {a['MSG']} numbers, rough world {a['rough']} from step {start_rough + 1}; {npar / 1e6:.3f}M; {steps} steps")
    for step in range(1, steps + 1):
        lr = R.LR * min(1.0, step / WARM) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps))))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        rough = a["rough"] if step > start_rough else None
        ix = torch.randint(0, len(tr) - R.CTX - 1, (R.BATCH,), generator=gen).to(dev); ch = tr[ix[:, None] + AR].long()
        opt.zero_grad(set_to_none=True); tl = 0.0
        for part in ch.chunk(R.MICRO):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m(part[:, :-1], rough=rough).float().view(-1, 256), part[:, 1:].reshape(-1)) / R.MICRO
            loss.backward(); tl += loss.item()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); run += tl; nrun += 1
        if step % 500 == 0 or step == steps:
            say(f"step {step}: train {run / nrun / math.log(2):.4f} bits a byte, lr {lr:.2e}, rough {'on' if rough else 'off'}, {(time.time() - t0) / step:.3f} s a step"); run = 0.0; nrun = 0
    res = {c: round(R.measure(m, test, c), 4) for c in R.CONDS}; rel = {c: round(100 * (res[c] / res["clean"] - 1), 2) for c in R.CONDS}
    say(f"END {arm}: " + ", ".join(f"{c} {res[c]:.4f} ({rel[c]:+.2f}%)" for c in R.CONDS) + f"; {(time.time() - t0) / 60:.0f} min")
    json.dump(dict(arm=arm, steps=steps, params=npar, H=m.blocks[0].up.w.shape[1], bpb=res, against_clean=rel), open(os.path.join(out, "result.json"), "w"), indent=1)
    torch.save(m.state_dict(), os.path.join(out, "final.pt"))


def selftest():
    ok = True; ref = sum(p.numel() for p in R.G["build"]("late").parameters())
    def line(name, good, note=""):
        nonlocal ok; ok = ok and good; print(f"  {'ok  ' if good else 'FAIL'} {name} {note}", flush=True)
    for a in NEW:
        m = R.build(a); n = sum(p.numel() for p in m.parameters())
        line(f"size {a}", 0.999 * ref <= n <= ref, f"{n / 1e6:.3f}M (late {ref / 1e6:.3f}M), MLP {m.blocks[0].up.w.shape[1]}, message {len(R.ARMS[a]['LA']) * R.ARMS[a]['MSG']} numbers a tower")
    # the 96-number links: no future, and tower 3 reaches the others one position later
    R.G["DROP"] = 0.0; dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(2); j = 40
    m = R.build("every2w96").to(dev).double().eval()
    for tk in m.take:
        torch.nn.init.normal_(tk.w, std=0.05)
    with torch.no_grad():
        xa = torch.randint(0, 256, (2, 64), device=dev); xb = xa.clone(); xb[:, j] = (xb[:, j] + 1) % 256
        line("every2w96: no future", (m(xa)[:, :j] - m(xb)[:, :j]).abs().max().item() == 0.0)
        vec = torch.randn(m.W, device=dev, dtype=torch.double); x1 = torch.randint(0, 256, (1, 64), device=dev)
        _, s0 = m(x1, streams=True); _, s1 = m(x1, tweak=(R.BAD, j, vec), streams=True)
        ch = (s1 - s0)[[t for t in range(m.N) if t != R.BAD]].abs().amax((0, 1, 3)); first = int((ch > 0).nonzero()[0])
        line("every2w96: tower 3's links reach the others first at", first == j + 1, f"{first} (wanted {j + 1})")
    print("M313 selftest:", "every line ok" if ok else "FAILED", flush=True); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    else:
        train(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
