"""Round M304 (23 Nov, the founder: "أيوه، ابدأ"): towers with links one token late against a normal model and against
the ways already published, on a benchmark everybody knows: enwik8 (100M bytes of Wikipedia, read as bytes; the usual
split: the first 90M to learn from, the next 5M to watch, the last 5M to report).

Every arm has the same depth (12 layers), the same size (no arm has more weights than dense), the same data order,
optimizer, steps and dropout. Heads are 64 wide everywhere.
  dense   : one normal model, width 512, MLP 2048.
  late    : OURS. 4 towers of width 256. After every layer each tower shrinks its stream to 64 numbers; the other
            towers add them (through a learned map that starts at zero) before their next layer, ONE TOKEN LATE. The
            MLP is 895 wide, not 1024: that pays for the links and for the wider embedding and head (4 x 256 = 1024
            against 512), so the size is just under dense's.
  sync    : the same towers and links, but CURRENT (the same token). Not usable over a home line (an exchange at
            every layer); it is the ceiling that tells what the delay costs.
  pt2     : Apple's Parallel Track way (arXiv 2602.07306, Algorithm 1) as I read it: 4 tracks of width 256 from one
            shared embedding; after every D = 2 layers the tracks' streams are all-reduced (the mean here) and every
            track goes on from the same stream. An exchange inside the token every 2 layers. MLP 1028.
  nolinks : 4 towers of width 256 that never talk, MLP 1012. The floor.
The MLP widths are set so that every towers arm is within 0.06% under dense's size (the self-test checks it).
The word comes from the towers' final streams side by side (pt2: from the all-reduced stream).

Towers are computed side by side in one pass (weights stacked [N, out, in]; the towers' heads are the heads of one
attention call's batch). "selftest" checks that this equals N separate models, that no arm sees the future, that a
late link is exactly DELAY tokens late, and the rotary positions' hand-written way back.
A step's 32 rows go through in four quarters of 8 and their gradients are added (the card's memory: the towers'
streams side by side are 1024 wide, twice dense's; in two halves the towers spill out of the card and slow down). It
is the arithmetic of one batch of 32, the same in every arm. Measured on this card (RTX 4060): dense ~0.40 s a step,
the towers ~0.75 s (their streams, heads and MLPs side by side are about twice dense's to move, at the same weights).

    models\\venv-q35\\Scripts\\python.exe experiments\\M304-enwik8.py dense|late|sync|pt2|nolinks [steps] [seed]
    models\\venv-q35\\Scripts\\python.exe experiments\\M304-enwik8.py selftest
Other shapes by environment: M304_N, M304_W, M304_H (MLP width), M304_L, M304_MSG, M304_DELAY, M304_D, M304_OUT.
A save point every 2000 steps; a second start goes on from it (the dropout's own random stream starts again there).
"""
import json, math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

ARM = sys.argv[1]; STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 30000; SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
SHAPES = {"dense": (1, 512, 2048, None), "late": (4, 256, 895, "late"), "sync": (4, 256, 895, "sync"),
          "pt2": (4, 256, 1028, "pt"), "nolinks": (4, 256, 1012, None)}
E = os.environ.get
CTX, BATCH, MICRO, LR, HD, DROP = 512, 32, int(E("M304_MICRO", "4")), 6e-4, 64, 0.1
dev = "cuda"


def rope_table(T, device):
    inv = 1.0 / (10000 ** (torch.arange(0, HD, 2, device=device).float() / HD))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    return f.cos(), f.sin()


def _rot(x, c, s):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)


class Rope(torch.autograd.Function):
    """rotary positions. A rotation: the way back is the rotation the other way, so nothing is kept for it (memory)"""
    @staticmethod
    def forward(ctx, x, c, s):
        ctx.save_for_backward(c, s); return _rot(x, c, s)
    @staticmethod
    def backward(ctx, g):
        c, s = ctx.saved_tensors; return _rot(g, c, -s), None, None


def rope(x, cs):
    return Rope.apply(x, cs[0].to(x.dtype), cs[1].to(x.dtype))


def rms(x):
    """1 / the root mean square over the last dim; the squares are summed in float32 when x is 16-bit"""
    dt = torch.float32 if x.dtype in (torch.bfloat16, torch.float16) else x.dtype
    return torch.rsqrt(x.pow(2).mean(-1, keepdim=True, dtype=dt) + 1e-6).to(x.dtype)


class GLinear(nn.Module):
    """N linear maps side by side, no bias: [N, B, T, i] -> [N, B, T, o]"""
    def __init__(s, n, i, o, std=0.02):
        super().__init__(); s.w = nn.Parameter(torch.randn(n, o, i) * std)
    def forward(s, x):
        n, b, t, i = x.shape
        return torch.bmm(x.reshape(n, b * t, i), s.w.transpose(1, 2)).view(n, b, t, -1)


class GNorm(nn.Module):
    """RMS norm, a weight vector a tower"""
    def __init__(s, n, d):
        super().__init__(); s.w = nn.Parameter(torch.ones(n, 1, 1, d))
    def forward(s, x):
        return x * (rms(x) * s.w.to(x.dtype))


class GBlock(nn.Module):
    """one layer of N towers side by side; a tower's heads read that tower's stream only"""
    def __init__(s, n, d, hid, L):
        super().__init__()
        s.h = d // HD; out = 0.02 / math.sqrt(2 * L)
        s.n1 = GNorm(n, d); s.qkv = GLinear(n, d, 3 * d); s.o = GLinear(n, d, d, out)
        s.n2 = GNorm(n, d); s.up = GLinear(n, d, hid); s.dn = GLinear(n, hid, d, out)
    def forward(s, x, cs):
        N, B, T, d = x.shape
        qkv = s.qkv(s.n1(x)).view(N * B, T, 3, s.h, HD)                             # the towers ride in the batch dim
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))                  # [N * B, heads, T, HD]
        a = F.scaled_dot_product_attention(rope(q, cs), rope(k, cs), v, is_causal=True)
        a = a.transpose(1, 2).reshape(N, B, T, d)
        x = x + F.dropout(s.o(a), DROP, s.training)
        return x + F.dropout(s.dn(F.gelu(s.up(s.n2(x)))), DROP, s.training)


class Model(nn.Module):
    def __init__(s, N, W, H, L, link, MSG=64, DELAY=1, D=2):
        super().__init__()
        s.N, s.W, s.L, s.link, s.DELAY, s.D = N, W, L, link, DELAY, D
        wide = W if link == "pt" else N * W                       # pt: one shared embedding, the all-reduced stream out
        s.emb = nn.Embedding(256, wide); nn.init.normal_(s.emb.weight, std=0.02)
        s.blocks = nn.ModuleList(GBlock(N, W, H, L) for _ in range(L))
        if link in ("late", "sync"):
            s.shrink = nn.ModuleList(GLinear(N, W, MSG) for _ in range(L - 1))
            s.take = nn.ModuleList(GLinear(N, (N - 1) * MSG, W, 0.0) for _ in range(L - 1))   # starts as no links
            s.register_buffer("others", torch.tensor([[j for j in range(N) if j != i] for i in range(N)]), persistent=False)
        s.nf = nn.Parameter(torch.ones(wide)); s.head = nn.Linear(wide, 256, bias=False); nn.init.normal_(s.head.weight, std=0.02)

    def forward(s, x, tweak=None, streams=False):
        """x: bytes [B, T] -> logits [B, T, 256]. tweak (the self-test's): (tower, position, a vector) added to that
        tower's embedding at that position. streams: also return the towers' final streams [N, B, T, W]."""
        B, T = x.shape; N, W = s.N, s.W; cs = rope_table(T, x.device)
        z = s.emb(x).unsqueeze(0).expand(N, B, T, W) if s.link == "pt" else s.emb(x).view(B, T, N, W).permute(2, 0, 1, 3)
        if tweak is not None:
            z = z.clone(); z[tweak[0], :, tweak[1]] += tweak[2]
        z = F.dropout(z, DROP, s.training)
        for l, blk in enumerate(s.blocks):
            if l > 0 and s.link in ("late", "sync"):
                m = s.shrink[l - 1](z)                                               # what each tower sends: [N, B, T, MSG]
                if s.link == "late":
                    m = F.pad(m, (0, 0, s.DELAY, 0))[:, :, :T]                       # it arrives DELAY tokens late
                z = z + s.take[l - 1](m[s.others].permute(0, 2, 3, 1, 4).reshape(N, B, T, -1))
            z = blk(z, cs)
            if s.link == "pt" and (l + 1) % s.D == 0:                                # the all-reduce: every track goes on from the same stream
                z = z.mean(0, keepdim=True).expand(N, B, T, W)
        f = z.mean(0) if s.link == "pt" else z.permute(1, 2, 0, 3).reshape(B, T, N * W)
        f = f * (rms(f) * s.nf.to(f.dtype))
        lg = s.head(f)
        return (lg, z) if streams else lg


def build(arm, L=None):
    N, W, H, link = SHAPES[arm]
    N, W, H = int(E("M304_N", N)), int(E("M304_W", W)), int(E("M304_H", H))
    return Model(N, W, H, L or int(E("M304_L", "12")), link, int(E("M304_MSG", "64")), int(E("M304_DELAY", "1")), int(E("M304_D", "2")))


def keep(path, m, opt, gen, log, step, steps):
    """a save point: the weights, the optimizer, the data order's state and the log; written whole or not at all"""
    torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "log": log, "step": step, "steps": steps}, path + ".tmp")
    os.replace(path + ".tmp", path)


def restore(path, m, opt, gen, where):
    """a save point back into the model, the optimizer and the data order's generator (its state lives on the CPU:
    torch.load moves every tensor to the card, and set_state refuses one from there)"""
    ck = torch.load(path, map_location=where, weights_only=False)
    m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); gen.set_state(ck["gen"].cpu())
    return ck


def selftest():
    global DROP
    DROP = 0.0; d = "cuda" if torch.cuda.is_available() else "cpu"; ok = True
    def line(name, good, note=""):
        nonlocal ok; ok = ok and good; print(f"  {'ok  ' if good else 'FAIL'} {name} {note}", flush=True)
    # 1. the sizes: no arm has more weights than dense
    sizes = {a: sum(p.numel() for p in build(a).parameters()) for a in SHAPES}
    line("sizes", all(0.999 * sizes["dense"] <= sizes[a] <= sizes["dense"] for a in SHAPES), " ".join(f"{a} {v / 1e6:.3f}M" for a, v in sizes.items()))
    # 2. towers side by side equal N separate one-tower blocks with the same weights
    torch.manual_seed(1); g = GBlock(4, 256, 896, 12).to(d).double(); x = torch.randn(4, 2, 40, 256, device=d, dtype=torch.double); cs = tuple(t.double() for t in rope_table(40, d))
    y = g(x, cs); worst = 0.0
    for t in range(4):
        one = GBlock(1, 256, 896, 12).to(d).double()
        with torch.no_grad():
            for (_, p1), (_, pg) in zip(one.named_parameters(), g.named_parameters()):
                p1.copy_(pg[t:t + 1])
        worst = max(worst, (one(x[t:t + 1], cs) - y[t:t + 1]).abs().max().item())
    line("side by side = separate", worst < 1e-9, f"(largest difference {worst:.1e})")
    xr = torch.randn(2, 3, 6, HD, device=d, dtype=torch.double, requires_grad=True); cr = tuple(t.double() for t in rope_table(6, d))
    line("rotary positions: the way back", torch.autograd.gradcheck(lambda t: rope(t, cr), (xr,)))
    # 3. no arm sees the future; 4. a late link is exactly DELAY tokens late, a current one is not late
    xb = torch.randint(0, 256, (2, 48), device=d); j = 20
    for arm, delay in (("dense", 1), ("late", 1), ("late", 2), ("sync", 1), ("pt2", 1), ("nolinks", 1)):
        torch.manual_seed(2); m = build(arm, L=4); m.DELAY = delay; m = m.to(d).double().eval()
        if m.link in ("late", "sync"):
            for tk in m.take:
                nn.init.normal_(tk.w, std=0.05)                                      # the links alive, as after teaching
        with torch.no_grad():
            a = m(xb); x2 = xb.clone(); x2[:, j] = (x2[:, j] + 1) % 256; b = m(x2)
            line(f"{arm} (delay {delay}): no future", (a[:, :j] - b[:, :j]).abs().max().item() == 0.0 and (a[:, j:] - b[:, j:]).abs().max().item() > 0)
            if m.N > 1 and m.link != "pt":
                _, s0 = m(xb, streams=True); _, s1 = m(xb, tweak=(0, j, torch.randn(m.W, device=d, dtype=torch.double)), streams=True)
                ch = (s1 - s0).abs().amax((1, 3))                                    # [tower, position]: what a change in tower 0 at j moved
                first = [int((ch[t] > 0).nonzero()[0]) if (ch[t] > 0).any() else -1 for t in range(m.N)]
                want = {"late": j + delay, "sync": j, None: -1}[m.link]
                line(f"{arm} (delay {delay}): tower 0's change at {j} reaches the others at", first[0] == j and all(f == want for f in first[1:]), f"{first[1:]} (wanted {want})")
    # 5. a save point: stopped and started again, the teaching draws the same texts and reaches the same weights
    import tempfile
    def few(m, opt, gen, n):
        seen = []
        for _ in range(n):
            ix = torch.randint(0, 1000, (4,), generator=gen); seen.append(ix.tolist())
            xb = ((ix[:, None] + torch.arange(17)) % 256).to(d)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(m(xb[:, :-1]).view(-1, 256), xb[:, 1:].reshape(-1)).backward(); opt.step()
        return seen
    def fresh():
        torch.manual_seed(3); m = build("late", L=2).to(d).double()
        return m, torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95), fused=(d == "cuda")), torch.Generator().manual_seed(42)
    m, opt, gen = fresh(); few(m, opt, gen, 3)
    p = os.path.join(tempfile.gettempdir(), f"m304-selftest-{os.getpid()}.pt"); keep(p, m, opt, gen, [], 3, 5)
    want = few(m, opt, gen, 2)
    m2, opt2, gen2 = fresh(); ck = restore(p, m2, opt2, gen2, d); os.remove(p); got = few(m2, opt2, gen2, 2)
    diff = max((a - b).abs().max().item() for a, b in zip(m.parameters(), m2.parameters()))
    line("a save point: the same texts and the same weights after it", ck["step"] == 3 and got == want and diff < 1e-9, f"(weights differ by {diff:.1e})")
    print("M304 selftest:", "every line ok" if ok else "FAILED", flush=True); sys.exit(0 if ok else 1)


if ARM == "selftest":
    selftest()
assert ARM in SHAPES
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository's root (here, the lab's own folder)
OUT = os.path.join(ROOT, "results", E("M304_OUT", os.path.join("M304", f"{ARM}-s{SEED}"))); os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "train.log"), "a", encoding="utf-8")
def say(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.write(time.strftime("%H:%M:%S ") + s + "\n"); LOG.flush()

raw = torch.frombuffer(bytearray(open(os.path.join(ROOT, "downloads", "text", "enwik8", "enwik8"), "rb").read()), dtype=torch.uint8)
assert len(raw) == 100_000_000
train, valid, test = raw[:90_000_000].to(dev), raw[90_000_000:95_000_000].to(dev), raw[95_000_000:].to(dev)
AR = torch.arange(CTX + 1, device=dev)

torch.manual_seed(SEED); m = build(ARM).to(dev)
npar = sum(p.numel() for p in m.parameters())
nodecay = [p for n_, p in m.named_parameters() if n_ == "nf" or ".n1." in n_ or ".n2." in n_]
decay = [p for n_, p in m.named_parameters() if not (n_ == "nf" or ".n1." in n_ or ".n2." in n_)]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.95), fused=True)
gen = torch.Generator().manual_seed(42 + SEED); start = 1; log = []               # the same data order for every arm of a seed (seed 0: 42, as in round M304)
WARM = min(1000, max(1, STEPS // 10)); EVERY = int(E("M304_EVERY", "1000")); SAVE = 2000
CK = os.path.join(OUT, "savepoint.pt")
if os.path.exists(CK):
    ck = restore(CK, m, opt, gen, dev)
    assert ck["steps"] == STEPS, "the save point is of another schedule"
    log = ck["log"]; start = ck["step"] + 1
    say(f"RESUMED from the save point at step {ck['step']}")
say(f"== M304-{ARM}: {m.N} x width {m.W}, {m.L} layers, {npar / 1e6:.3f}M"
    + (f", links {m.shrink[0].w.shape[1]} numbers {'CURRENT' if m.link == 'sync' else f'{m.DELAY} token(s) late'}" if m.link in ("late", "sync") else "")
    + (f", all-reduce every {m.D} layers" if m.link == "pt" else "") + f"; seed {SEED}; {STEPS} steps of {BATCH} x {CTX} bytes ({STEPS * BATCH * CTX / 90e6:.1f} passes), dropout {DROP}")


@torch.no_grad()
def bpc(data, windows=None):
    """bits a byte; windows of 512 every 256 bytes, the last 256 of each scored (256 bytes or more of context)"""
    m.eval(); starts = torch.arange(0, len(data) - CTX - 1, CTX // 2, device=dev); tot = 0.0; cnt = 0
    if windows:
        starts = starts[:windows]
    for i in range(0, len(starts), 64):
        ch = data[starts[i:i + 64, None] + AR].long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = m(ch[:, :-1]).float()
        y = ch[:, 1 + CTX // 2:]
        tot += F.cross_entropy(lg[:, CTX // 2:].reshape(-1, 256), y.reshape(-1), reduction="sum").item(); cnt += y.numel()
    m.train(); return tot / cnt / math.log(2)


t0 = time.time(); done0 = start - 1; run = 0.0; nrun = 0; tt = 0.0
torch.cuda.reset_peak_memory_stats()
for step in range(start, STEPS + 1):
    lr = LR * min(1.0, step / WARM) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / STEPS))))
    for g_ in opt.param_groups:
        g_["lr"] = lr
    ix = torch.randint(0, len(train) - CTX - 1, (BATCH,), generator=gen).to(dev)
    ch = train[ix[:, None] + AR].long(); ts = time.time()
    opt.zero_grad(set_to_none=True); tl = 0.0
    for part in ch.chunk(MICRO):                                                  # four quarters of 8, their gradients added
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m(part[:, :-1]).float().view(-1, 256), part[:, 1:].reshape(-1)) / MICRO
        loss.backward(); tl += loss.item()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    run += tl; nrun += 1; tt += time.time() - ts
    if step % EVERY == 0 or step == STEPS:
        v = bpc(valid, 2000); log.append({"step": step, "train": round(run / nrun / math.log(2), 4), "valid_part": round(v, 4)})
        say(f"step {step}: train {run / nrun / math.log(2):.4f}, valid (first 0.5M) {v:.4f} bits a byte, lr {lr:.2e}, "
            f"{tt / (step - done0):.3f} s a step, card peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB (held {torch.cuda.max_memory_reserved() / 2**30:.2f})")
        run = 0.0; nrun = 0
    if step % SAVE == 0 and step < STEPS:
        keep(CK, m, opt, gen, log, step, STEPS)
if E("M304_SMOKE"):                                                               # a timing check: no report, nothing kept
    sys.exit(0)
v, t = bpc(valid), bpc(test)
say(f"END {ARM} seed {SEED}: valid {v:.4f}, test {t:.4f} bits a byte; {npar / 1e6:.3f}M; {(time.time() - t0) / 60:.0f} min this start")
json.dump({"arm": ARM, "seed": SEED, "steps": STEPS, "params": npar, "valid_bpc": round(v, 4), "test_bpc": round(t, 4), "curve": log,
           "shape": {"N": m.N, "W": m.W, "L": m.L, "link": m.link, "delay": m.DELAY, "D": m.D}}, open(os.path.join(OUT, "result.json"), "w"), indent=1)
torch.save(m.state_dict(), os.path.join(OUT, "final.pt"))
if os.path.exists(CK):
    os.replace(CK, CK + ".spent")                                                 # kept aside, not deleted
