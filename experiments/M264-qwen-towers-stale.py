"""Round M264 (21 Nov): Qwen 0.8B as 4 towers, step 1: the damage of "one token late" alone, no training.
Every tower keeps ALL its rows of the original weights; it reads its own parts current and the other towers' parts one
token late. Parts: the residual stream in 4 blocks of 256; full attention's 8 query heads 2 a tower (its 2 KV heads made
4, each copied); linear attention's 16 heads 4 a tower; the MLP's 3584 in blocks of 896. The embedding, the final norm
and the head read everything current (the word's exchange). First staleness OFF (must equal the original), then ON.
    models\\venv-q35\\Scripts\\python.exe experiments\\M264-qwen-towers-stale.py
"""
import glob, io, json, math, os, sys
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository's root (here, the lab's own folder)

P = os.path.join(ROOT, "models", "Qwen3.5-0.8B-hf"); OUT = os.path.join(ROOT, "results", "M264"); os.makedirs(OUT, exist_ok=True)
N = 4; dev = "cuda"
DT = torch.float32 if (len(sys.argv) > 1 and sys.argv[1] == "fp32") else torch.bfloat16   # 15:35: the check in full precision (bf16's rounding moved 1.1% of top words)
STATE = {"stale": False}

def shift(x):                       # the value one token earlier (zeros at the first position)
    return F.pad(x, (0, 0, 1, 0))[:, :-1] if STATE["stale"] else x

class StaleLinear(nn.Module):
    def __init__(s, lin, in_owner, out_owner):
        super().__init__()
        s.weight = lin.weight; s.bias = lin.bias
        s.register_buffer("in_owner", torch.as_tensor(in_owner, device=lin.weight.device), persistent=False)
        s.rows = [torch.nonzero(torch.as_tensor(out_owner) == t).flatten().to(lin.weight.device) for t in range(N)]
    def forward(s, x):
        xs = shift(x)
        y = x.new_empty(*x.shape[:-1], s.weight.shape[0])
        for t in range(N):
            xm = torch.where(s.in_owner == t, x, xs)
            y[..., s.rows[t]] = F.linear(xm, s.weight[s.rows[t]], None if s.bias is None else s.bias[s.rows[t]])
        return y

class StaleRMSNorm(nn.Module):      # Qwen3.5's: x * rsqrt(mean(x^2) + eps) * (1 + w), the mean over every tower's part
    def __init__(s, norm, owner):
        super().__init__()
        s.weight = norm.weight; s.eps = norm.eps
        s.register_buffer("owner", torch.as_tensor(owner, device=norm.weight.device), persistent=False)
    def forward(s, x):
        xf = x.float(); sq = xf * xf; sqs = shift(sq)
        out = torch.empty_like(xf)
        for t in range(N):
            own = s.owner == t
            ms = (torch.where(own, sq, sqs)).mean(-1, keepdim=True)
            out[..., own] = (xf[..., own] * torch.rsqrt(ms + s.eps)) * (1.0 + s.weight.float()[own])
        return out.type_as(x)

def convert(m):
    cfg = m.config
    D = cfg.hidden_size; I = cfg.intermediate_size
    res = [d // (D // N) for d in range(D)]
    mlp_h = [r // (I // N) for r in range(I)]
    for li, layer in enumerate(m.model.layers):
        layer.input_layernorm = StaleRMSNorm(layer.input_layernorm, res)
        layer.post_attention_layernorm = StaleRMSNorm(layer.post_attention_layernorm, res)
        mlp = layer.mlp
        mlp.gate_proj = StaleLinear(mlp.gate_proj, res, mlp_h); mlp.up_proj = StaleLinear(mlp.up_proj, res, mlp_h)
        mlp.down_proj = StaleLinear(mlp.down_proj, mlp_h, res)
        if layer.block_type == "linear_attention":
            la = layer.linear_attn
            nk, nv, dk, dv = la.num_k_heads, la.num_v_heads, la.head_k_dim, la.head_v_dim
            assert nk % N == 0 and nv % N == 0
            qk = [(c // dk) // (nk // N) for c in range(nk * dk)]
            vv = [(c // dv) // (nv // N) for c in range(nv * dv)]
            la.in_proj_qkv = StaleLinear(la.in_proj_qkv, res, qk + qk + vv)
            la.in_proj_z = StaleLinear(la.in_proj_z, res, vv)
            hv = [h // (nv // N) for h in range(nv)]
            la.in_proj_b = StaleLinear(la.in_proj_b, res, hv); la.in_proj_a = StaleLinear(la.in_proj_a, res, hv)
            la.out_proj = StaleLinear(la.out_proj, vv, res)
        else:
            at = layer.self_attn
            hd = at.head_dim; nh = cfg.num_attention_heads; nkv = cfg.num_key_value_heads
            assert nh % N == 0 and N % nkv == 0
            rep = N // nkv                                     # KV heads made N, each copied: the same numbers
            for name in ("k_proj", "v_proj"):
                lin = getattr(at, name)
                w = lin.weight.data.view(nkv, hd, -1).repeat_interleave(rep, dim=0).reshape(N * hd, -1)
                new = nn.Linear(w.shape[1], w.shape[0], bias=False, device=w.device, dtype=w.dtype); new.weight.data.copy_(w)
                setattr(at, name, new)
            at.num_key_value_groups = nh // N
            qrows = [(r // (2 * hd)) // (nh // N) for r in range(nh * hd * 2)]   # per head [q | gate], 2 heads a tower
            at.q_proj = StaleLinear(at.q_proj, res, qrows)
            kvrows = [r // hd for r in range(N * hd)]
            at.k_proj = StaleLinear(at.k_proj, res, kvrows); at.v_proj = StaleLinear(at.v_proj, res, kvrows)
            at.o_proj = StaleLinear(at.o_proj, [(d // hd) // (nh // N) for d in range(nh * hd)], res)
    return m

tok = AutoTokenizer.from_pretrained(P)
texts = []
for f in sorted(glob.glob(os.path.join(ROOT, "results", "r239", "ans-*.txt"))):
    kind = os.path.basename(f).split("-")[2].split(".")[0]
    ids = tok(io.open(f, encoding="utf-8").read(), return_tensors="pt").input_ids[:, :512]
    texts.append((kind, ids))
print("texts:", len(texts), {k: sum(1 for x in texts if x[0] == k) for k in ("english", "code", "arabic")}, flush=True)

@torch.no_grad()
def measure(m):
    res = {}; tops = []
    for kind, ids in texts:
        x = ids.to(dev)
        lg = m(input_ids=x).logits.float()
        loss = F.cross_entropy(lg[0, :-1], x[0, 1:], reduction="sum").item()
        r = res.setdefault(kind, [0.0, 0]); r[0] += loss; r[1] += x.shape[1] - 1
        tops.append(lg[0].argmax(-1).cpu())
    return {k: v[0] / v[1] / math.log(2) for k, v in res.items()}, tops

m = AutoModelForCausalLM.from_pretrained(P, dtype=DT, attn_implementation="sdpa").to(dev).eval()
ref, ref_tops = measure(m)
print("original, bits a token:", {k: round(v, 4) for k, v in ref.items()}, flush=True)
convert(m)
STATE["stale"] = False
off, off_tops = measure(m)
agree_off = torch.cat([(a == b).float() for a, b in zip(ref_tops, off_tops)]).mean().item()
print("towers, staleness OFF:", {k: round(v, 4) for k, v in off.items()}, f"same top word {100 * agree_off:.2f}%", flush=True)
ok = agree_off >= 0.999 and all(abs(off[k] - ref[k]) / ref[k] < 0.005 for k in ref)
print("the patch check:", "PASS" if ok else "FAIL", flush=True)
if not ok:
    sys.exit(1)
STATE["stale"] = True
on, on_tops = measure(m)
agree_on = {}
for kind in ("english", "code", "arabic"):
    idx = [i for i, (k, _) in enumerate(texts) if k == kind]
    agree_on[kind] = torch.cat([(ref_tops[i] == on_tops[i]).float() for i in idx]).mean().item()
print("towers, one token late:", {k: round(v, 4) for k, v in on.items()}, flush=True)
for k in ("english", "code", "arabic"):
    print(f"  {k}: {ref[k]:.3f} -> {on[k]:.3f} bits a token ({100 * (on[k] / ref[k] - 1):+.1f}%), the original's top word kept {100 * agree_on[k]:.1f}%", flush=True)
json.dump({"original": ref, "off": off, "off_agree": agree_off, "stale": on, "stale_agree": agree_on}, open(os.path.join(OUT, "result-" + str(DT).split(".")[-1] + ".json"), "w"), indent=1)
