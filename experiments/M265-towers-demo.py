"""Round M265 (21 Nov): the towers' mechanics for real, 4 processes on this PC (one tower each), talking over an emulated
line. The trained F model of round M260 (every layer into the next, 64 numbers, one token late). Each process computes
its own tower for the token, sends ONE message (its head's 256 numbers + its 7 layers' 64 numbers) to the other three,
waits for theirs (held until the emulated arrival: one-way delay + random jitter), sums the four heads in tower order
and picks the byte itself. Checks: (1) the four processes write the same text, byte for byte, as the model run whole
in one process; (2) a token's time = own compute + one trip + the wait for the slowest.
    models\\venv-q35\\Scripts\\python.exe experiments\\M265-towers-demo.py [one_way_ms] [jitter_mean_ms] [new_bytes]
"""
import json, math, os, sys, time, random
import multiprocessing as mp
import torch, torch.nn as nn, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository's root (here, the lab's own folder)

CTX = 512; N = 4; D = 256; H = 4; L = 8; DC = 64
LINKS = [(l, (l + 1,), DC) for l in range(1, 8)]
WEIGHTS = os.path.join(ROOT, "results", "M259", "F-s0-3000.pt")
PROMPT = b"def merge_sorted(a, b):\n    "
if os.environ.get("M265_FORCE"):   # 18:25: a real text fed whole, every position's pick compared (the greedy run wrote only spaces)
    PROMPT = open(os.environ["M265_FORCE"], "rb").read()[:400]

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h = h; s.n1 = nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
        s.n2 = nn.LayerNorm(d); s.up = nn.Linear(d, 4 * d, bias=False); s.down = nn.Linear(4 * d, d, bias=False)
    def forward(s, x):
        B, T, Dd = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, Dd // s.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, Dd)
        x = x + s.o(a)
        return x + s.down(F.gelu(s.up(s.n2(x))))
    def step(s, x, cache):            # one token, its keys and values kept
        B, T, Dd = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, Dd // s.h).permute(2, 0, 3, 1, 4)
        if cache:
            k = torch.cat([cache[0], k], dim=2); v = torch.cat([cache[1], v], dim=2)
        cache[:] = [k, v]
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, Dd)
        x = x + s.o(a)
        return x + s.down(F.gelu(s.up(s.n2(x))))

class Tower(nn.Module):
    def __init__(s, d, h, Ln):
        super().__init__()
        s.emb = nn.Embedding(256, d); s.pos = nn.Embedding(CTX, d)
        s.blocks = nn.ModuleList(Block(d, h) for _ in range(Ln)); s.nf = nn.LayerNorm(d); s.head = nn.Linear(d, 256, bias=False)

class TowersLinks(nn.Module):
    def __init__(s, n, d, h, Ln, links):
        super().__init__()
        s.n, s.L, s.links = n, Ln, links
        s.towers = nn.ModuleList(Tower(d, h, Ln) for _ in range(n))
        s.shrink = nn.ModuleDict(); s.take = nn.ModuleDict()
        for k, (src, dsts, dc) in enumerate(links):
            s.shrink[str(k)] = nn.ModuleList(nn.Linear(d, dc, bias=False) for _ in range(n))
            for dst in dsts:
                s.take[f"{k}_{dst}"] = nn.ModuleList(nn.Linear((n - 1) * dc, d, bias=False) for _ in range(n))
    def forward(s, x):                # the whole sequence at once (the training's own forward): the reference
        T = x.shape[1]; pos = torch.arange(T)
        zs = [t.emb(x) + t.pos(pos) for t in s.towers]; msgs = {}
        for m in range(1, s.L + 1):
            for k, (src, dsts, dc) in enumerate(s.links):
                if m in dsts:
                    zs = [z + s.take[f"{k}_{m}"][i](torch.cat([msgs[k][j] for j in range(s.n) if j != i], dim=-1)) for i, z in enumerate(zs)]
            zs = [t.blocks[m - 1](z) for t, z in zip(s.towers, zs)]
            for k, (src, dsts, dc) in enumerate(s.links):
                if src == m:
                    msgs[k] = [F.pad(sh(z), (0, 0, 1, 0))[:, :T] for sh, z in zip(s.shrink[str(k)], zs)]
        return sum(t.head(t.nf(z)) for t, z in zip(s.towers, zs))

def load():
    m = TowersLinks(N, D, H, L, LINKS)
    m.load_state_dict(torch.load(WEIGHTS, map_location="cpu")); m.eval()
    return m

def tower_proc(i, inboxes, out_q, one_way, jit, new_bytes, seed):
    torch.set_num_threads(2); rnd = random.Random(seed + i)
    m = load(); tw = m.towers[i]
    caches = [[] for _ in range(L)]
    prev = {k: [torch.zeros(1, 1, DC) for _ in range(N)] for k in range(len(LINKS))}   # the others' outs of the token before
    seq = list(PROMPT); held = {}; times = []; compute = []; picks = []
    p = 0
    with torch.no_grad():
        while p < len(PROMPT) + new_bytes - 1 and p < CTX:
            t0 = time.perf_counter()
            b = seq[p]
            z = tw.emb(torch.tensor([[b]])) + tw.pos(torch.tensor([[p]]))
            outs = {}
            for mm in range(1, L + 1):
                for k, (src, dsts, dc) in enumerate(LINKS):
                    if mm in dsts:
                        z = z + m.take[f"{k}_{mm}"][i](torch.cat([prev[k][j] for j in range(N) if j != i], dim=-1))
                z = tw.blocks[mm - 1].step(z, caches[mm - 1])
                for k, (src, dsts, dc) in enumerate(LINKS):
                    if src == mm:
                        outs[k] = m.shrink[str(k)][i](z)
            lg = tw.head(tw.nf(z))[0, 0]
            t1 = time.perf_counter(); compute.append(t1 - t0)
            msg = (p, i, t1, rnd.expovariate(1.0 / jit) / 1000.0 if jit > 0 else 0.0, lg.numpy(), {k: v.numpy() for k, v in outs.items()})
            for j in range(N):
                if j != i:
                    inboxes[j].put(msg)
            got = {i: msg}
            while len(got) < N:
                if p in held and held[p]:
                    mm_ = held[p].pop(); got[mm_[1]] = mm_; continue
                r = inboxes[i].get()
                if r[0] == p:
                    got[r[1]] = r
                else:
                    held.setdefault(r[0], []).append(r)
            arrive = max(r[2] + one_way / 1000.0 + r[3] for j, r in got.items() if j != i)
            while time.perf_counter() < arrive:
                pass
            total = torch.zeros(256)
            for j in range(N):                                  # the same sum, in the same order, on every device
                total += torch.from_numpy(got[j][4])
            for k in range(len(LINKS)):
                prev[k] = [torch.from_numpy(got[j][5][k]) for j in range(N)]
            nxt = int(total.argmax()); picks.append(nxt)
            if p + 1 >= len(seq):
                seq.append(nxt)
            times.append(time.perf_counter() - t0)
            p += 1
    out_q.put((i, bytes(seq), times, compute, picks))

def main():
    one_way = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    jit = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    new_bytes = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    torch.set_num_threads(4)
    m = load()
    seq = list(PROMPT)
    with torch.no_grad():                                  # the reference: the whole model in one process, greedy
        for _ in range(new_bytes):
            lg = m(torch.tensor([seq[-CTX:]]))[0, -1]
            seq.append(int(lg.argmax()))
    ref = bytes(seq)
    inboxes = [mp.Queue() for _ in range(N)]; out_q = mp.Queue()
    ps = [mp.Process(target=tower_proc, args=(i, inboxes, out_q, one_way, jit, new_bytes, 7)) for i in range(N)]
    for p_ in ps:
        p_.start()
    res = sorted(out_q.get() for _ in range(N))
    for p_ in ps:
        p_.join()
    same = all(r[1] == ref for r in res)
    with torch.no_grad():
        ref_picks = m(torch.tensor([list(PROMPT)]))[0].argmax(-1).tolist()
    n_cmp = len(PROMPT) - 1
    picks_same = all(r[4][:n_cmp] == ref_picks[:n_cmp] for r in res)
    hit = sum(1 for a, b in zip(ref_picks[:n_cmp], list(PROMPT)[1:]) if a == b) / n_cmp
    print(f"  every position's pick, {n_cmp} positions of the prompt: the four processes = the whole model's: {picks_same}; the model's own hit on the text {100 * hit:.1f}%; distinct picks {len(set(ref_picks[:n_cmp]))}")
    skip = len(PROMPT) if new_bytes > 20 else 1   # forced text: every position after the first counts
    gen = [t for r in res for t in r[2][skip:]]
    comp = [t for r in res for t in r[3][skip:]]
    med = sorted(gen)[len(gen) // 2] * 1000; cmed = sorted(comp)[len(comp) // 2] * 1000
    model_ms = cmed + one_way + jit * (1 + 1 / 2 + 1 / 3)
    print(f"one-way {one_way} ms, jitter mean {jit} ms: the four processes' text = the whole model's: {same}")
    print(f"  a token: median {med:.2f} ms ({1000 / med:.0f} bytes a second); own compute median {cmed:.2f} ms; the simulator's formula (compute + one way + the slowest of 3 jitters) {model_ms:.2f} ms")
    print("  text:", repr(res[0][1][len(PROMPT):len(PROMPT) + 120].decode("utf-8", "replace")))
    os.makedirs(os.path.join(ROOT, "results", "M265"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "M265", "runs.jsonl"), "a") as f:
        f.write(json.dumps({"one_way": one_way, "jitter": jit, "same_text": same, "token_ms_median": round(med, 3), "compute_ms_median": round(cmed, 3), "formula_ms": round(model_ms, 3)}) + "\n")

if __name__ == "__main__":
    main()
