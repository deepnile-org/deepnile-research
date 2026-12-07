"""Round M278 (22 Nov): an affinity layout for the tensor-parallel towers (after arXiv 2609.13846, "Affinity-Aware
Sharding for Delayed Tensor Parallelism"), in our one-token-late shape.

In a towers layer, tower t's MLP neurons read its own attention heads' output at once and the other towers' heads' one
token late. So a neuron that leans hard on a head should sit on the same tower as that head. For every towers layer
(8-19) of Qwen3.5-0.8B, the original model's own answers (results\\M277\\own-*.jsonl) measure the affinity:
    A[h, j] = mean over tokens of (a_j(x - o_h + late(o_h)) - a_j(x))^2 * |W_down[:, j]|^2
where:
  - x is the residual stream after the attention block;
  - o_h is head h's share of that block's output;
  - a_j is neuron j's activation (the input of down_proj);
  - so A[h, j] is the damage, weighted by the neuron's output norm, done when head h's output reaches neuron j one
    token late.
The layout then maximises the affinity kept on one tower (the sum of A[h, j] over each tower's own heads and own
neurons). Coordinate ascent alternates two steps:
  - an equal split of the 3584 neurons (896 a tower), each neuron to the tower whose heads it leans on, under equal
    counts: the dual prices and a repair;
  - an equal split of the heads: an exact assignment, 16 linear-attention heads at 4 a tower. In the full-attention
    layers each tower keeps two query heads of one key/value group, so its KV head stays its own: all 9 pairings.
There are several random starts; the best is kept, and the contiguous layout is always one of the starts.
Out: results\\M278\\layout.json, each towers layer's head lists and neuron lists, and the share of affinity kept on one
tower: the contiguous layout, the best layout, and a random one (0.25 on average).
    models\\venv-q35\\Scripts\\python.exe experiments\\M278-affinity.py
"""
import itertools, json, os, random, time
import numpy as np
import torch, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment as lsa
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository's root (here, the lab's own folder)

P = os.path.join(ROOT, "models", "Qwen3.5-0.8B-hf"); OUT = os.path.join(ROOT, "results", "M278")
os.makedirs(OUT, exist_ok=True)
LATE = list(range(8, 20)); N = 4; SEQ = 256; PER_KIND = 8; STARTS = 6; dev = "cuda"
tok = AutoTokenizer.from_pretrained(P)
m = AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
cfg = m.config; I = cfg.intermediate_size; D = cfg.hidden_size

# calibration: the original's own answers, PER_KIND windows of SEQ tokens a kind, from the end of each pool (training
# draws from the whole pool; the overlap does not matter here, nothing is taught from this)
xs = []
for kind in ("english", "arabic", "code"):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", "M277", f"own-{kind}.jsonl"), encoding="utf-8")]
    ids = [t for e in tok([r["answer"] for r in rows[-200:]]).input_ids for t in e + [tok.eos_token_id]]
    for k in range(PER_KIND):
        xs.append(ids[k * SEQ:(k + 1) * SEQ])
x = torch.tensor(xs, device=dev)

CAP = {}
def pre(name):
    def f(mod, args):
        CAP[name] = args[0].detach()
    return f
hooks = []
for li in LATE:
    layer = m.model.layers[li]
    proj = layer.linear_attn.out_proj if layer.block_type == "linear_attention" else layer.self_attn.o_proj
    hooks.append(proj.register_forward_pre_hook(pre(f"inner{li}")))
    hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(pre(f"mid{li}")))
with torch.no_grad():
    m(input_ids=x)
for h_ in hooks:
    h_.remove()

def late(t):
    return F.pad(t, (0, 0, 1, 0))[:, :-1]

def units_of(layer):
    if layer.block_type == "linear_attention":
        blk = layer.linear_attn; nv, dv = blk.num_v_heads, blk.head_v_dim
        return blk.out_proj.weight, [list(range(h * dv, (h + 1) * dv)) for h in range(nv)]
    blk = layer.self_attn; nh, hd = cfg.num_attention_heads, blk.head_dim
    return blk.o_proj.weight, [list(range(h * hd, (h + 1) * hd)) for h in range(nh)]

def balanced(S, cap):
    """an equal split of the columns of S (K x n) among its K rows maximising the summed score: dual prices, then a
    repair of what is left over"""
    K, n = S.shape; p = np.zeros(K); scale = float(np.abs(S).mean()) + 1e-12; step = scale
    for it in range(3000):
        g = np.argmax(S - p[:, None], axis=0); cnt = np.bincount(g, minlength=K)
        if (cnt == cap).all():
            return g
        p += step * (cnt - cap) / cap; step *= 0.995
    g = np.argmax(S - p[:, None], axis=0)
    while True:                                   # move the cheapest items out of full groups into short ones
        cnt = np.bincount(g, minlength=K)
        over = [t for t in range(K) if cnt[t] > cap]; under = [t for t in range(K) if cnt[t] < cap]
        if not over:
            return g
        best = None
        for t in over:
            idx = np.where(g == t)[0]
            for u in under:
                loss = S[t, idx] - S[u, idx]; k = int(np.argmin(loss))
                if best is None or loss[k] < best[0]:
                    best = (loss[k], idx[k], u)
        g[best[1]] = best[2]

def head_split(Q, full_attn):
    """an equal split of the heads (Q: heads x towers, each head's score on each tower) maximising the summed score"""
    nh = Q.shape[0]; per = nh // N
    if not full_attn:
        r, c = lsa(-np.repeat(Q, per, axis=1))          # columns: per slots a tower
        g = np.zeros(nh, dtype=int); g[r] = c // per
        return g
    best = None
    groups = [list(range(k * 4, (k + 1) * 4)) for k in range(nh // 4)]    # the query heads of each KV head
    pairings = lambda q: [[(q[0], q[a]), tuple(v for v in q[1:] if v != q[a])] for a in (1, 2, 3)]
    for combo in itertools.product(*[pairings(g_) for g_ in groups]):
        pairs = [p_ for pp in combo for p_ in pp]                          # N pairs, each within one KV group
        PQ = np.array([[Q[a, t] + Q[b, t] for t in range(N)] for a, b in pairs])
        r, c = lsa(-PQ); val = PQ[r, c].sum()
        if best is None or val > best[0]:
            g = np.zeros(nh, dtype=int)
            for (a, b), t in zip([pairs[i] for i in r], c):
                g[a] = t; g[b] = t
            best = (val, g)
    return best[1]

def kept(A, gh, gn):
    return sum(A[np.ix_(gh == t, gn == t)].sum() for t in range(N)) / A.sum()

out = {"layers": {}, "note": "head lists are unit indices (linear: v heads of 128; full: query heads of 256); neurons 0..3583"}
t0 = time.time()
for li in LATE:
    layer = m.model.layers[li]; full = layer.block_type != "linear_attention"
    Wo, units = units_of(layer); inner = CAP[f"inner{li}"]; mid = CAP[f"mid{li}"]
    wn2 = layer.mlp.down_proj.weight.float().pow(2).sum(0)                  # |W_down[:, j]|^2
    with torch.no_grad():
        def act(z):
            zn = layer.post_attention_layernorm(z)
            return layer.mlp.act_fn(layer.mlp.gate_proj(zn)) * layer.mlp.up_proj(zn)
        a0 = act(mid).float(); A = []
        for cols in units:
            c = torch.tensor(cols, device=dev)
            o = F.linear(inner[..., c], Wo[:, c])
            A.append(((act(mid - o + late(o)).float() - a0).pow(2).mean((0, 1)) * wn2).cpu().numpy())
    A = np.array(A, dtype=np.float64); nh = len(units); np.save(os.path.join(OUT, f"affinity-{li}.npy"), A)
    gh0 = np.repeat(np.arange(N), nh // N); gn0 = np.repeat(np.arange(N), I // N)
    base = kept(A, gh0, gn0)
    rr = random.Random(li); grand = np.array(rr.sample(list(gh0), nh)); nrand = np.array(rr.sample(list(gn0), I))
    best = None
    for s in range(STARTS):
        if s == 0:
            gh = gh0.copy()
        elif full:
            gh = head_split(np.random.default_rng(s).random((nh, N)), True)
        else:
            gh = np.array(random.Random(1000 * li + s).sample(list(gh0), nh))
        prev = -1.0
        for it in range(12):
            S = np.stack([A[gh == t].sum(0) for t in range(N)])          # each neuron's score on each tower
            gn = balanced(S, I // N)
            Q = np.stack([A[:, gn == t].sum(1) for t in range(N)], 1)     # each head's score on each tower
            gh = head_split(Q, full)
            v = kept(A, gh, gn)
            if v <= prev + 1e-9:
                break
            prev = v
        if best is None or v > best[0]:
            best = (v, gh.copy(), gn.copy())
    v, gh, gn = best
    assert all((gh == t).sum() == nh // N for t in range(N)) and all((gn == t).sum() == I // N for t in range(N))
    out["layers"][str(li)] = {"type": "full_attention" if full else "linear_attention",
                              "heads": [np.where(gh == t)[0].tolist() for t in range(N)],
                              "neurons": [np.where(gn == t)[0].tolist() for t in range(N)],
                              "kept_contiguous": base, "kept_random": kept(A, grand, nrand), "kept_best": v}
    print(f"layer {li:2d} ({'full' if full else 'linear'}): affinity kept on one tower: contiguous {base:.3f}, random {out['layers'][str(li)]['kept_random']:.3f}, best {v:.3f} ({time.time() - t0:.0f} s)", flush=True)
json.dump(out, open(os.path.join(OUT, "layout.json"), "w"))
print("written", os.path.join(OUT, "layout.json"))
