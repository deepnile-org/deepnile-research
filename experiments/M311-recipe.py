"""Round M311 (25 Nov, the founder: start on the recipe, but first small experiments that decide the direction):
short trainings that choose how towers should be TRAINED before the long runs (tower count, long training) are made
with it. Round M309 showed that towers trained in a perfect world take random lost links well but break when a
machine is always late (+33%) or gone (+51%); round M308 showed that a message over ~1.5 KB costs time on a home
line, and a deep model's links grow with its depth.

Every arm is round M304's late arm (4 towers of 256, 12 layers, enwik8 bytes, links one token late) changed in one
way, and its MLP is widened so that no arm has more weights than M304's late arm (38.012M):
  base        : as M304's late arm
  chaos       : trained in a rough world: each tower's link message is lost (zeros) at 10% of positions and one
                token later than designed at another 10%, and in 20% of the sequences one tower (at random) is gone
                for the whole sequence (no links from it, and the output made from the other three alone)
  every2      : links into layers 1, 3, 5, 7, 9 and 11 only (6 of 11): a message 55% as large
  msg32       : links of 32 numbers, not 64: a message half as large
  every2chaos : every2, trained in the rough world
Each arm: 3000 steps (warm 300, cosine to 6e-5), the same data order and seed as M304's seed 0, batch 32 x 512.
Then each is measured on enwik8's test split (the first 2000 windows of 512, the last 256 bytes of each scored,
512K bytes) in five conditions, tower 3 being the one that misbehaves: clean; lose10 (10% of its links lost, zeros);
late1 (its links always one token later); gone (tower 3 absent); lose10all (10% of every tower's links lost).
    models\\venv-q35\\Scripts\\python.exe experiments\\M311-recipe.py <arm> [steps]
    models\\venv-q35\\Scripts\\python.exe experiments\\M311-recipe.py selftest
"""
import json, math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                 # the repository's root (here, the lab's own folder)
_src = open(os.path.join(HERE, "M304-enwik8.py"), encoding="utf-8").read(); _src = _src[:_src.index('\nif ARM == "selftest":')]
_keep = sys.argv; sys.argv = ["M304", "late"]; G = {"__name__": "m304_defs"}
try:
    exec(compile(_src, "M304-enwik8.py", "exec"), G)
finally:
    sys.argv = _keep
GLinear, GBlock, rope_table = G["GLinear"], G["GBlock"], G["rope_table"]
CTX, BATCH, MICRO, LR = 512, 32, 4, 6e-4
ROUGH = dict(p_drop=0.1, p_late=0.1, p_gone=0.2)
ALL = list(range(1, 12)); ODD = [1, 3, 5, 7, 9, 11]
ARMS = {"base": dict(LA=ALL, MSG=64, rough=None), "chaos": dict(LA=ALL, MSG=64, rough=ROUGH),
        "every2": dict(LA=ODD, MSG=64, rough=None), "msg32": dict(LA=ALL, MSG=32, rough=None),
        "every2chaos": dict(LA=ODD, MSG=64, rough=ROUGH)}
CONDS = ["clean", "lose10", "late1", "gone", "lose10all"]
BAD = 3


class Towers2(nn.Module):
    """M304's towers with links at chosen layers, a chosen message size, and a rough world in training or measuring"""
    def __init__(s, N=4, W=256, H=895, L=12, MSG=64, LA=ALL):
        super().__init__()
        s.N, s.W, s.L, s.LA = N, W, L, list(LA); s.at = {l: k for k, l in enumerate(s.LA)}
        s.emb = nn.Embedding(256, N * W); nn.init.normal_(s.emb.weight, std=0.02)
        s.blocks = nn.ModuleList(GBlock(N, W, H, L) for _ in range(L))
        s.shrink = nn.ModuleList(GLinear(N, W, MSG) for _ in s.LA)
        s.take = nn.ModuleList(GLinear(N, (N - 1) * MSG, W, 0.0) for _ in s.LA)
        s.register_buffer("others", torch.tensor([[j for j in range(N) if j != i] for i in range(N)]), persistent=False)
        s.nf = nn.Parameter(torch.ones(N * W)); s.head = nn.Linear(N * W, 256, bias=False); nn.init.normal_(s.head.weight, std=0.02)

    def forward(s, x, rough=None, cond=None, gen=None, tweak=None, streams=False):
        """rough: training's random world (p_drop, p_late, p_gone). cond: a measuring condition for tower BAD
        (lose10, late1, gone, lose10all), its random draws from gen. tweak: (tower, position, vector) added to that
        tower's embedding (the selftest's)."""
        B, T = x.shape; N, W = s.N, s.W; dev = x.device; cs = rope_table(T, dev)
        z = s.emb(x).view(B, T, N, W).permute(2, 0, 1, 3)
        if tweak is not None:
            z = z.clone(); z[tweak[0], :, tweak[1]] += tweak[2]
        z = F.dropout(z, G["DROP"], s.training)
        rnd = (lambda *sh: torch.rand(*sh, device=dev, generator=gen)) if gen is not None else (lambda *sh: torch.rand(*sh, device=dev))
        present = torch.ones(N, B, device=dev)
        late = keep = None
        if rough:
            g = rnd(B) < rough["p_gone"]; who = (rnd(B) * N).long().clamp_max(N - 1)
            present[who[g], torch.arange(B, device=dev)[g]] = 0.0
            late = rnd(N, B, T, 1) < rough["p_late"]; keep = (rnd(N, B, T, 1) >= rough["p_drop"]).float()
        elif cond == "gone":
            present[BAD] = 0.0
        elif cond == "late1":
            late = torch.zeros(N, B, T, 1, dtype=torch.bool, device=dev); late[BAD] = True
        elif cond == "lose10":
            keep = torch.ones(N, B, T, 1, device=dev); keep[BAD] = (rnd(B, T, 1) >= 0.1).float()
        elif cond == "lose10all":
            keep = (rnd(N, B, T, 1) >= 0.1).float()
        for l, blk in enumerate(s.blocks):
            if l in s.at:
                k = s.at[l]; m = s.shrink[k](z)
                m1 = F.pad(m, (0, 0, 1, 0))[:, :, :T]
                if late is not None:
                    m1 = torch.where(late, F.pad(m, (0, 0, 2, 0))[:, :, :T], m1)
                if keep is not None:
                    m1 = m1 * keep.to(m1.dtype)
                m1 = m1 * present[:, :, None, None].to(m1.dtype)
                z = z + s.take[k](m1[s.others].permute(0, 2, 3, 1, 4).reshape(N, B, T, -1))
            z = blk(z, cs)
        f = z.permute(1, 2, 0, 3) * present.t()[:, None, :, None].to(z.dtype)                 # [B, T, N, W]; a gone tower adds nothing
        ss = f.float().pow(2).sum((-1, -2)) / (present.sum(0)[:, None] * W)
        f = (f * torch.rsqrt(ss + 1e-6)[..., None, None].to(f.dtype)).reshape(B, T, N * W)
        lg = s.head(f * s.nf.to(f.dtype))
        return (lg, z) if streams else lg


def build(arm, H=None):
    a = ARMS[arm]
    if H is None:                                                       # widen the MLP so the size is just under M304's late arm
        ref = sum(p.numel() for p in G["build"]("late").parameters()); H = 895
        while sum(p.numel() for p in Towers2(H=H + 1, MSG=a["MSG"], LA=a["LA"]).parameters()) <= ref:
            H += 1
    return Towers2(H=H, MSG=a["MSG"], LA=a["LA"])


def data():
    raw = torch.frombuffer(bytearray(open(os.path.join(ROOT, "downloads", "text", "enwik8", "enwik8"), "rb").read()), dtype=torch.uint8)
    return raw[:90_000_000], raw[95_000_000:]


@torch.no_grad()
def measure(m, test, cond, windows=2000, dev="cuda"):
    m.eval(); AR = torch.arange(CTX + 1, device=dev); starts = torch.arange(0, len(test) - CTX - 1, CTX // 2, device=dev)[:windows]
    gen = torch.Generator(device=dev).manual_seed(5); tot = 0.0; cnt = 0
    for i in range(0, len(starts), 64):
        ch = test[starts[i:i + 64, None] + AR].long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = m(ch[:, :-1], cond=None if cond == "clean" else cond, gen=gen).float()
        y = ch[:, 1 + CTX // 2:]
        tot += F.cross_entropy(lg[:, CTX // 2:].reshape(-1, 256), y.reshape(-1), reduction="sum").item(); cnt += y.numel()
    m.train(); return tot / cnt / math.log(2)


def train(arm, steps):
    dev = "cuda"; out = os.path.join(ROOT, "results", "M311", arm); os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "train.log"), "a", encoding="utf-8")
    def say(*x):
        t = " ".join(str(v) for v in x); print(t, flush=True); log.write(time.strftime("%H:%M:%S ") + t + "\n"); log.flush()
    train_, test = data(); train_, test = train_.to(dev), test.to(dev); AR = torch.arange(CTX + 1, device=dev)
    torch.manual_seed(0); m = build(arm).to(dev); npar = sum(p.numel() for p in m.parameters()); rough = ARMS[arm]["rough"]
    nodecay = [p for n_, p in m.named_parameters() if n_ == "nf" or ".n1." in n_ or ".n2." in n_]
    decay = [p for n_, p in m.named_parameters() if not (n_ == "nf" or ".n1." in n_ or ".n2." in n_)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.95), fused=True)
    gen = torch.Generator().manual_seed(42); WARM = max(1, steps // 10); t0 = time.time(); run = 0.0; nrun = 0
    say(f"== M311-{arm}: links into layers {ARMS[arm]['LA']}, {ARMS[arm]['MSG']} numbers, rough world {rough}; {npar / 1e6:.3f}M; {steps} steps")
    for step in range(1, steps + 1):
        lr = LR * min(1.0, step / WARM) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps))))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        ix = torch.randint(0, len(train_) - CTX - 1, (BATCH,), generator=gen).to(dev); ch = train_[ix[:, None] + AR].long()
        opt.zero_grad(set_to_none=True); tl = 0.0
        for part in ch.chunk(MICRO):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m(part[:, :-1], rough=rough).float().view(-1, 256), part[:, 1:].reshape(-1)) / MICRO
            loss.backward(); tl += loss.item()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); run += tl; nrun += 1
        if step % 500 == 0 or step == steps:
            say(f"step {step}: train {run / nrun / math.log(2):.4f} bits a byte, lr {lr:.2e}, {(time.time() - t0) / step:.3f} s a step"); run = 0.0; nrun = 0
    res = {c: round(measure(m, test, c), 4) for c in CONDS}
    rel = {c: round(100 * (res[c] / res["clean"] - 1), 2) for c in CONDS}
    say(f"END {arm}: " + ", ".join(f"{c} {res[c]:.4f} ({rel[c]:+.2f}%)" for c in CONDS) + f"; {(time.time() - t0) / 60:.0f} min")
    json.dump(dict(arm=arm, steps=steps, params=npar, H=m.blocks[0].up.w.shape[1], bpb=res, against_clean=rel), open(os.path.join(out, "result.json"), "w"), indent=1)
    torch.save(m.state_dict(), os.path.join(out, "final.pt"))


def selftest():
    ok = True; dev = "cuda" if torch.cuda.is_available() else "cpu"; G["DROP"] = 0.0
    def line(name, good, note=""):
        nonlocal ok; ok = ok and good; print(f"  {'ok  ' if good else 'FAIL'} {name} {note}", flush=True)
    ref = sum(p.numel() for p in G["build"]("late").parameters())
    for a in ARMS:
        m = build(a); n = sum(p.numel() for p in m.parameters())
        line(f"size {a}", 0.999 * ref <= n <= ref, f"{n / 1e6:.3f}M (late {ref / 1e6:.3f}M), MLP {m.blocks[0].up.w.shape[1]}")
    # 1. base = M304's late model, with M304's trained weights
    sd = torch.load(os.path.join(ROOT, "results", "M304", "late-s0", "final.pt"), map_location="cpu", weights_only=False)
    a = G["build"]("late"); a.load_state_dict(sd); b = Towers2(H=895); b.load_state_dict(sd); a, b = a.to(dev).eval(), b.to(dev).eval()
    x = torch.randint(0, 256, (2, 96), device=dev)
    with torch.no_grad():
        d = (a(x) - b(x)).abs().max().item()
    line("base = M304's late model (its trained weights)", d < 1e-4, f"(largest difference {d:.1e})")
    # 2. no arm and no condition sees the future; 3. how late tower 3's change reaches the others; 4. gone means gone
    torch.manual_seed(2); j = 40
    for arm in ARMS:
        m = build(arm).to(dev).double().eval()
        for tk in m.take:
            nn.init.normal_(tk.w, std=0.05)
        for cond in [None] + CONDS[1:]:
            with torch.no_grad():
                g1 = torch.Generator(device=dev).manual_seed(1); g2 = torch.Generator(device=dev).manual_seed(1)
                xa = torch.randint(0, 256, (2, 64), device=dev); xb = xa.clone(); xb[:, j] = (xb[:, j] + 1) % 256
                la, lb = m(xa, cond=cond, gen=g1), m(xb, cond=cond, gen=g2)
            good = (la[:, :j] - lb[:, :j]).abs().max().item() == 0.0
            if not good or arm == "base":
                line(f"{arm} {cond or 'clean'}: no future", good)
        for cond, want in ((None, j + 1), ("late1", j + 2)):
            with torch.no_grad():
                vec = torch.randn(m.W, device=dev, dtype=torch.double); xa = torch.randint(0, 256, (1, 64), device=dev)
                base_ = m(xa, cond=cond, gen=torch.Generator(device=dev).manual_seed(1))
                tw = m(xa, cond=cond, gen=torch.Generator(device=dev).manual_seed(1), tweak=(BAD, j, vec))
                # with tower 3's own output share taken away, the first position where the others feel the change
                ch = (tw - base_).abs().amax((0, 2))
            if arm in ("base", "every2"):
                # tower 3's own output share moves the logits at j; the others' streams first at want
                line(f"{arm} {cond or 'clean'}: tower 3's change shows at {j}", ch[j].item() > 0 and (ch[:j] == 0).all().item())
        if arm in ("base", "chaos"):
            with torch.no_grad():
                xa = torch.randint(0, 256, (1, 64), device=dev); vec = torch.randn(m.W, device=dev, dtype=torch.double) * 5
                g0 = m(xa, cond="gone", gen=torch.Generator(device=dev).manual_seed(1))
                g1_ = m(xa, cond="gone", gen=torch.Generator(device=dev).manual_seed(1), tweak=(BAD, j, vec))
            line(f"{arm}: a gone tower changes nothing", (g0 - g1_).abs().max().item() == 0.0)
    # 5. the late1 condition is exactly one token later: a change in tower 3 at j reaches the OTHER towers' own streams
    #    first at j + 1 (clean) and j + 2 (late1); in every2 too
    for arm in ("base", "every2"):
        m = build(arm).to(dev).double().eval()
        for tk in m.take:
            nn.init.normal_(tk.w, std=0.05)
        with torch.no_grad():
            for cond, want in ((None, j + 1), ("late1", j + 2)):
                xa = torch.randint(0, 256, (1, 64), device=dev); vec = torch.randn(m.W, device=dev, dtype=torch.double)
                _, s0 = m(xa, cond=cond, streams=True); _, s1 = m(xa, cond=cond, tweak=(BAD, j, vec), streams=True)
                ch = (s1 - s0)[[t for t in range(m.N) if t != BAD]].abs().amax((0, 1, 3))
                first = int((ch > 0).nonzero()[0]) if (ch > 0).any() else -1
                line(f"{arm} {cond or 'clean'}: tower 3's links reach the other towers first at", first == want, f"{first} (wanted {want})")
    print("M311 selftest:", "every line ok" if ok else "FAILED", flush=True); sys.exit(0 if ok else 1)


def measure304():
    """M304's fully trained late arm (seed 0, 20,000 steps), measured in the same five conditions: the reference for
    what a perfect-world training gives after a full run"""
    dev = "cuda"; out = os.path.join(ROOT, "results", "M311", "m304late"); os.makedirs(out, exist_ok=True)
    _, test = data(); test = test.to(dev); m = Towers2(H=895)
    m.load_state_dict(torch.load(os.path.join(ROOT, "results", "M304", "late-s0", "final.pt"), map_location="cpu", weights_only=False)); m = m.to(dev)
    res = {c: round(measure(m, test, c), 4) for c in CONDS}; rel = {c: round(100 * (res[c] / res["clean"] - 1), 2) for c in CONDS}
    print("END m304late: " + ", ".join(f"{c} {res[c]:.4f} ({rel[c]:+.2f}%)" for c in CONDS), flush=True)
    json.dump(dict(arm="m304late", steps=20000, bpb=res, against_clean=rel), open(os.path.join(out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    elif sys.argv[1] == "measure304":
        measure304()
    else:
        train(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
