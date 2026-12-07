"""Round M266 (21 Nov): can a tower predict the other towers' CURRENT parts of Qwen 0.8B's residual stream from what it
holds: (a) their previous values, (b) its own current part, (c) both? Linear maps by least squares on half of round
239's answers, R^2 on the other half. Tower 0 = dims 0-255; the others = 256-1023. Points: every layer's input (before
its first norm), the residual after attention (before the second norm), and the MLP's input (after the second norm).
    models\\venv-q35\\Scripts\\python.exe experiments\\M266-predictability.py
"""
import glob, io, json, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

P = os.path.join(ROOT, "models", "Qwen3.5-0.8B-hf"); OUT = os.path.join(ROOT, "results", "M266"); os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained(P)
m = AutoModelForCausalLM.from_pretrained(P, dtype=torch.float32, attn_implementation="sdpa").to("cuda").eval()
files = sorted(glob.glob(os.path.join(ROOT, "results", "r239", "ans-*.txt")))
caps = {}
def hook(name, take_output):
    def f(mod, inp, out):
        caps.setdefault(name, []).append((out if take_output else inp[0])[0].detach().float().cpu())
    return f
hs = []
for li, layer in enumerate(m.model.layers):
    hs.append(layer.input_layernorm.register_forward_hook(hook(f"L{li:02d} in", False)))
    hs.append(layer.post_attention_layernorm.register_forward_hook(hook(f"L{li:02d} mid", False)))
    hs.append(layer.post_attention_layernorm.register_forward_hook(hook(f"L{li:02d} mlp-in", True)))
split = []
with torch.no_grad():
    for k, f in enumerate(files):
        ids = tok(io.open(f, encoding="utf-8").read(), return_tensors="pt").input_ids[:, :512].cuda()
        m(input_ids=ids); split.append(k % 2)       # even: fit, odd: test (every kind in both)
for h in hs:
    h.remove()

def r2(Xf, Yf, Xt, Yt, lam=1e-4):
    Xf = torch.cat([Xf, torch.ones(len(Xf), 1)], 1); Xt = torch.cat([Xt, torch.ones(len(Xt), 1)], 1)
    A = Xf.T @ Xf; A += lam * A.diagonal().mean() * torch.eye(A.shape[0])
    W = torch.linalg.solve(A.double(), (Xf.T @ Yf).double()).float()
    E = Yt - Xt @ W
    return 1.0 - (E ** 2).sum().item() / ((Yt - Yt.mean(0)) ** 2).sum().item()

import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository's root (here, the lab's own folder)
LAM = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-4   # 18:45: stronger ridge, to tell overfitting from no signal
rows = []
for name in sorted(caps):
    seqs = caps[name]
    def pairs(which):
        own, oth, prev = [], [], []
        for s, sp in zip(seqs, split):
            if sp != which:
                continue
            own.append(s[1:, :256]); oth.append(s[1:, 256:]); prev.append(s[:-1, 256:])
        return torch.cat(own), torch.cat(oth), torch.cat(prev)
    of, yf, pf = pairs(0); ot, yt, pt = pairs(1)
    a = r2(pf, yf, pt, yt, LAM); b = r2(of, yf, ot, yt, LAM); c = r2(torch.cat([of, pf], 1), yf, torch.cat([ot, pt], 1), yt, LAM)
    rows.append((name, a, b, c))
    print(f"{name:12s} R^2 of the others' current part: from their previous {a:.3f}, from own current {b:.3f}, both {c:.3f}", flush=True)
for kind in ("in", "mid", "mlp-in"):
    sel = [r for r in rows if r[0].endswith(" " + kind)]
    print(f"mean over the 24 layers, {kind:6s}: previous {sum(r[1] for r in sel) / len(sel):.3f}, own {sum(r[2] for r in sel) / len(sel):.3f}, both {sum(r[3] for r in sel) / len(sel):.3f}; worst both {min(r[3] for r in sel):.3f}")
json.dump(rows, open(os.path.join(OUT, f"r2-lam{LAM:g}.json"), "w"), indent=1)
