"""Round M259 (21 Nov): the smallest towers training. Does a towers model (its towers talking once a token, one token
late) learn about as well as a normal model of the same size? Four byte-level models on this PC's card, the same data
order, optimizer and steps; bits a byte on held-out files at the end.
  (A) normal    : width 512, 8 layers (25.2M)
  (B) towers    : 4 towers of width 256, 8 layers each (25.2M + links); each tower's layer-4 output, shrunk to 64
                  numbers, goes one token late into the other towers' layers 5-8; the word = the sum of the 4 heads
  (C) one tower : width 256, 8 layers (6.3M)
  (D) no links  : 4 towers, no links, the sum of the heads (an ensemble trained together, 25.2M)
Text: the open-source text already on this PC (src\\llama.cpp's .cpp/.h/.c/.py/.md, Python 3.11's library .py), read as
bytes; 5% of the files held out whole. Nothing downloaded.
    models\\venv-q35\\Scripts\\python.exe experiments\\M259-towers-train.py [steps] [models]
"""
import math, os, random, sys, time, json
import torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository's root (here, the lab's own folder)

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
WHICH = sys.argv[2] if len(sys.argv) > 2 else "ABCD"
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0   # round M261: the models' random start (the data order stays)
OUT = os.path.join(ROOT, "results", "M259"); os.makedirs(OUT, exist_ok=True)
CTX, BATCH, LR, WARM = 512, 32, 1e-3, 200
dev = "cuda"
torch.manual_seed(0); random.seed(0)

# ---- the text
roots = [(os.path.join(ROOT, "src", "llama.cpp"), (".cpp", ".h", ".c", ".py", ".md")),
         (os.path.dirname(os.__file__), (".py",))]
files = []
for root, exts in roots:
    for dp, dn, fn in os.walk(root):
        if "site-packages" in dp or os.sep + ".git" in dp:
            continue
        for f in fn:
            if f.endswith(exts):
                files.append(os.path.join(dp, f))
files.sort(); random.Random(1).shuffle(files)
n_val = max(1, len(files) // 20)
def load(fs):
    bs = bytearray()
    for f in fs:
        try:
            with open(f, "rb") as h:
                bs += h.read() + b"\n\n"
        except OSError:
            pass
    return torch.frombuffer(bytes(bs), dtype=torch.uint8).long()
val = load(files[:n_val]); train = load(files[n_val:])
print(f"text: {len(files)} files; train {len(train) / 1e6:.1f} MB, held out {len(val) / 1e6:.1f} MB ({n_val} files)", flush=True)

def batch(data, gen):
    ix = torch.randint(0, len(data) - CTX - 1, (BATCH,), generator=gen)
    x = torch.stack([data[i:i + CTX] for i in ix]); y = torch.stack([data[i + 1:i + CTX + 1] for i in ix])
    return x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)

# ---- blocks
class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h = h; s.n1 = nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
        s.n2 = nn.LayerNorm(d); s.up = nn.Linear(d, 4 * d, bias=False); s.down = nn.Linear(4 * d, d, bias=False)
    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + s.o(a)
        return x + s.down(F.gelu(s.up(s.n2(x))))

class Tower(nn.Module):
    def __init__(s, d, h, L):
        super().__init__()
        s.emb = nn.Embedding(256, d); s.pos = nn.Embedding(CTX, d)
        s.blocks = nn.ModuleList(Block(d, h) for _ in range(L)); s.nf = nn.LayerNorm(d); s.head = nn.Linear(d, 256, bias=False)

class Normal(nn.Module):           # (A) and (C)
    def __init__(s, d, h, L):
        super().__init__(); s.t = Tower(d, h, L)
    def forward(s, x):
        t = s.t; z = t.emb(x) + t.pos(torch.arange(x.shape[1], device=x.device))
        for b in t.blocks:
            z = b(z)
        return t.head(t.nf(z))

class Towers(nn.Module):           # (B) with links, (D) without
    def __init__(s, n, d, h, L, links, src=4, dc=64):
        super().__init__()
        s.n, s.L, s.src, s.links = n, L, src, links
        s.towers = nn.ModuleList(Tower(d, h, L) for _ in range(n))
        if links:
            s.shrink = nn.ModuleList(nn.Linear(d, dc, bias=False) for _ in range(n))                 # what a tower sends
            s.take = nn.ModuleList(nn.ModuleList(nn.Linear((n - 1) * dc, d, bias=False) for _ in range(L - src)) for _ in range(n))
            for tk in s.take:
                for m in tk:
                    nn.init.zeros_(m.weight)                                                        # start as no links
    def forward(s, x):
        T = x.shape[1]; pos = torch.arange(T, device=x.device)
        zs = [t.emb(x) + t.pos(pos) for t in s.towers]
        for l in range(s.src):                                                                     # layers 1-4: each tower alone
            zs = [t.blocks[l](z) for t, z in zip(s.towers, zs)]
        if s.links:
            cs = [sh(z) for sh, z in zip(s.shrink, zs)]                                            # layer 4's output, shrunk
            cs = [F.pad(c, (0, 0, 1, 0))[:, :T] for c in cs]                                       # one token late
        for l in range(s.src, s.L):                                                                # layers 5-8: the others' word of the token before
            nz = []
            for i, (t, z) in enumerate(zip(s.towers, zs)):
                if s.links:
                    other = torch.cat([cs[j] for j in range(s.n) if j != i], dim=-1)
                    z = z + s.take[i][l - s.src](other)
                nz.append(t.blocks[l](z))
            zs = nz
        return sum(t.head(t.nf(z)) for t, z in zip(s.towers, zs))


class TowersLinks(nn.Module):      # round M260: links of any shape; (src, dsts, dc): layer src's output, shrunk to dc
    def __init__(s, n, d, h, L, links):   # numbers, one token late, into the input of each layer in dsts (all > src)
        super().__init__()
        s.n, s.L, s.links = n, L, links
        assert all(dst > src for src, dsts, _ in links for dst in dsts)   # never from a layer to one at or below it
        s.towers = nn.ModuleList(Tower(d, h, L) for _ in range(n))
        s.shrink = nn.ModuleDict(); s.take = nn.ModuleDict()
        for k, (src, dsts, dc) in enumerate(links):
            s.shrink[str(k)] = nn.ModuleList(nn.Linear(d, dc, bias=False) for _ in range(n))
            for dst in dsts:
                ml = nn.ModuleList(nn.Linear((n - 1) * dc, d, bias=False) for _ in range(n))
                for m in ml:
                    nn.init.zeros_(m.weight)
                s.take[f"{k}_{dst}"] = ml
    def forward(s, x):
        T = x.shape[1]; pos = torch.arange(T, device=x.device)
        zs = [t.emb(x) + t.pos(pos) for t in s.towers]; msgs = {}
        for m in range(1, s.L + 1):
            for k, (src, dsts, dc) in enumerate(s.links):
                if m in dsts:
                    zs = [z + s.take[f"{k}_{m}"][i](torch.cat([msgs[k][j] for j in range(s.n) if j != i], dim=-1)) for i, z in enumerate(zs)]
            zs = [t.blocks[m - 1](z) for t, z in zip(s.towers, zs)]
            for k, (src, dsts, dc) in enumerate(s.links):
                if src == m:
                    msgs[k] = [F.pad(sh(z), (0, 0, 1, 0))[:, :T] for sh, z in zip(s.shrink[str(k)], zs)]   # one token late
        return sum(t.head(t.nf(z)) for t, z in zip(s.towers, zs))

def make(k):
    return {"A": lambda: Normal(512, 8, 8), "a": lambda: Normal(544, 8, 8), "B": lambda: Towers(4, 256, 4, 8, True), "C": lambda: Normal(256, 4, 8), "D": lambda: Towers(4, 256, 4, 8, False),
            "E": lambda: TowersLinks(4, 256, 4, 8, [(4, (5, 6, 7, 8), 256)]),
            "F": lambda: TowersLinks(4, 256, 4, 8, [(l, (l + 1,), 64) for l in range(1, 8)]),
            "G": lambda: TowersLinks(4, 256, 4, 8, [(l, tuple(range(l + 1, 9)), 32) for l in range(1, 8)]),
            # round M263: a bigger pair (about 57M): a normal model of width 768, and F's shape with towers of 384 (96 numbers)
            "H": lambda: Normal(768, 12, 8),
            "J": lambda: TowersLinks(4, 384, 6, 8, [(l, (l + 1,), 96) for l in range(1, 8)])}[k]()

@torch.no_grad()
def evaluate(m, n=40):
    m.eval(); gen = torch.Generator().manual_seed(123); tot = 0.0
    for _ in range(n):
        x, y = batch(val, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tot += F.cross_entropy(m(x).float().view(-1, 256), y.view(-1)).item()
    m.train(); return tot / n / math.log(2)          # bits a byte

results = {}
for k in WHICH:
    torch.manual_seed(SEED); m = make(k).to(dev)
    npar = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    gen = torch.Generator().manual_seed(42)                                                        # the same data order for every model
    t0 = time.time(); log = []
    for step in range(1, STEPS + 1):
        lr = LR * min(1.0, step / WARM) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / STEPS))))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = batch(train, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m(x).float().view(-1, 256), y.view(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 500 == 0 or step == STEPS:
            v = evaluate(m); log.append((step, round(v, 4)))
            print(f"  {k} step {step}: train {loss.item() / math.log(2):.3f}, held out {v:.4f} bits a byte ({time.time() - t0:.0f} s)", flush=True)
    results[k] = {"params_M": round(npar / 1e6, 2), "held_out_bpb": log[-1][1], "curve": log, "train_s": round(time.time() - t0)}
    print(f"== {k}: {npar / 1e6:.2f}M, held out {log[-1][1]:.4f} bits a byte, {time.time() - t0:.0f} s", flush=True)
    if os.environ.get("M259_SAVE"):   # round M265: keep the weights for the demo across processes
        torch.save(m.state_dict(), os.path.join(OUT, f"{k}-s{SEED}-{STEPS}.pt"))
    del m, opt; torch.cuda.empty_cache()
    json.dump(results, open(os.path.join(OUT, "results-" + WHICH + "-s" + str(SEED) + ("" if STEPS == 3000 else "-" + str(STEPS)) + ".json"), "w"), indent=1)
print(json.dumps({k: (v["params_M"], v["held_out_bpb"]) for k, v in results.items()}))
