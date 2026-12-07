"""Round M272 (21 Nov): M268b's teaching in M270's tensor-parallel shape. Towers in layers LATE (8-19): each tower runs
its block on its own view of the whole residual stream and adds its heads' / MLP share's output to every dimension; the
other towers' shares reach it (1 - a) current + a one token late. Layers outside LATE run whole on the true total. One
copy of the base (frozen, bf16) serves the teacher (no adapters, no towers: the original) and the student (LoRA r128 on
every linear layer of the blocks, a change to each layer's two norms). Loss: KL to the teacher + 0.1 CE.
    models\\venv-q35\\Scripts\\python.exe experiments\\M272-tp-heal.py [max_steps] [ramp]
"""
import glob, io, json, math, os, random, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository's root (here, the lab's own folder)

P = os.path.join(ROOT, "models", "Qwen3.5-0.8B-hf"); OUT = os.path.join(ROOT, "results", os.environ.get("M272_OUT", "M272")); os.makedirs(OUT, exist_ok=True)   # 22 Nov: M273 writes its own folder
MAX_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2050
RAMP = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
_lo, _hi = (int(v) for v in os.environ.get("M272_LATE", "8-19").split("-"))   # 22 Nov: the towers layers, first-last
LATE = set(range(_lo, _hi + 1)); N = int(os.environ.get("M272_N", "4")); R = int(os.environ.get("M272_R", "128")); SEQ = 256; BATCH = 2; LR = float(os.environ.get("M272_LR", "1e-4")); WARM = 100; EVAL = 250; dev = "cuda"
DECAY = os.environ.get("M272_DECAY") == "1"   # M273: a cosine fall to 1e-5 after the warm-up
MODE = {"student": False}
LOG = open(os.path.join(OUT, "train.log"), "a", encoding="utf-8")
def say(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.write(time.strftime("%H:%M:%S ") + s + "\n"); LOG.flush()

class LoRALinear(nn.Module):
    def __init__(s, lin):
        super().__init__()
        s.weight = lin.weight; s.weight.requires_grad_(False)
        fi, fo = lin.weight.shape[1], lin.weight.shape[0]
        s.A = nn.Parameter(torch.randn(R, fi, device=lin.weight.device) / math.sqrt(fi))
        s.B = nn.Parameter(torch.zeros(fo, R, device=lin.weight.device))
    def forward(s, x):
        y = F.linear(x, s.weight)
        if MODE["student"]:
            y = y + F.linear(F.linear(x, s.A.to(x.dtype)), s.B.to(x.dtype))
        return y
    def share(s, x, c):                  # tower's share: its columns of the input, of the weight and of A
        y = F.linear(x[..., c], s.weight[:, c])
        if MODE["student"]:
            y = y + F.linear(F.linear(x[..., c], s.A[:, c].to(x.dtype)), s.B.to(x.dtype))
        return y

class DeltaLinear(nn.Module):
    """22 Nov, round M281: full fine-tuning of one linear layer. The original weight stays frozen (the teacher's) and
    the student adds a full-size change D, zero at the start. DTYPE_FULL is D's precision (fp32 unless
    M272_FULL_DTYPE=bf16)."""
    def __init__(s, lin):
        super().__init__()
        s.weight = lin.weight; s.weight.requires_grad_(False)
        s.D = nn.Parameter(torch.zeros(lin.weight.shape, device=lin.weight.device, dtype=DTYPE_FULL))
    def forward(s, x):
        y = F.linear(x, s.weight)
        if MODE["student"]:
            y = y + F.linear(x, s.D.to(x.dtype))
        return y
    def share(s, x, c):
        y = F.linear(x[..., c], s.weight[:, c])
        if MODE["student"]:
            y = y + F.linear(x[..., c], s.D[:, c].to(x.dtype))
        return y

FULL = os.environ.get("M272_FULL") == "1"
DTYPE_FULL = torch.bfloat16 if os.environ.get("M272_FULL_DTYPE") == "bf16" else torch.float32
LR_FULL = float(os.environ.get("M272_LR_FULL", "2e-5"))

class NormDelta(nn.Module):
    def __init__(s, norm):
        super().__init__()
        s.weight = norm.weight; s.weight.requires_grad_(False); s.eps = norm.eps
        s.dw = nn.Parameter(torch.zeros_like(norm.weight, dtype=torch.float32))
    def forward(s, x):
        xf = x.float(); w = 1.0 + s.weight.float() + (s.dw if MODE["student"] else 0.0)
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + s.eps) * w).type_as(x)

tok = AutoTokenizer.from_pretrained(P)
m = AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
for p in m.parameters():
    p.requires_grad_(False)
cfg = m.config; I = cfg.intermediate_size
CAP = {}
def cap(name):
    def f(mod, inp, out):
        CAP[name] = inp[0]
    return f
info = []
# 22 Nov, round M278: M272_SEED fixes the adapters' random start (the same in both arms of a comparison); M272_LAYOUT
# = a layout file (experiments\M278-affinity.py) gives each towers layer's heads and neurons to the towers in place of
# the contiguous split
torch.manual_seed(int(os.environ.get("M272_SEED", "0")))
LAYOUT = json.load(open(os.environ["M272_LAYOUT"]))["layers"] if os.environ.get("M272_LAYOUT") else None
for li, layer in enumerate(m.model.layers):
    layer.input_layernorm = NormDelta(layer.input_layernorm); layer.post_attention_layernorm = NormDelta(layer.post_attention_layernorm)
    blk = layer.linear_attn if layer.block_type == "linear_attention" else layer.self_attn
    Wrap = DeltaLinear if (FULL and li in LATE) else LoRALinear
    for name, mod in list(blk.named_children()):
        if isinstance(mod, nn.Linear):
            setattr(blk, name, Wrap(mod))
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(layer.mlp, name, Wrap(getattr(layer.mlp, name)))
    if layer.block_type == "linear_attention":
        proj = blk.out_proj; nv, dv = blk.num_v_heads, blk.head_v_dim
        cols = [torch.arange(t * (nv // N) * dv, (t + 1) * (nv // N) * dv, device=dev) for t in range(N)]
    else:
        proj = blk.o_proj; nh, hd = cfg.num_attention_heads, blk.head_dim
        cols = [torch.arange(t * (nh // N) * hd, (t + 1) * (nh // N) * hd, device=dev) for t in range(N)]
    proj.register_forward_hook(cap("blk")); layer.mlp.down_proj.register_forward_hook(cap("mlp"))
    mcols = [torch.arange(t * (I // N), (t + 1) * (I // N), device=dev) for t in range(N)]
    if LAYOUT is not None and li in LATE:
        lay = LAYOUT[str(li)]; w = dv if layer.block_type == "linear_attention" else hd
        assert lay["type"] == layer.block_type and sorted(h for hs in lay["heads"] for h in hs) == list(range(len(lay["heads"]) * len(lay["heads"][0])))
        cols = [torch.tensor([h * w + k for h in sorted(hs) for k in range(w)], device=dev) for hs in lay["heads"]]
        mcols = [torch.tensor(sorted(ns), device=dev) for ns in lay["neurons"]]
        assert sorted(torch.cat(mcols).tolist()) == list(range(I))
    info.append((blk, proj, cols, mcols))
# 23 Nov, round M294: compressed messages. Every share another device receives, and every share in the word's sum,
# passes through a rank-r summary: the sender sends y @ Pt (r numbers), the receiver rebuilds (y @ Pt) @ Qt. Pt and Qt
# start from the shares' main directions (uncentred PCA, M272_MSG_DIRS, written by M272_MSG_COLLECT); M272_MSG_RANK
# picks r; M272_MSG_TRAIN=1 teaches them with the rest.
MSG = {"on": False, "collect": False, "cov": {}, "fixed": None}
MSG_DIRS = os.environ.get("M272_MSG_DIRS"); MSG_RANK = int(os.environ.get("M272_MSG_RANK", "0"))
m.msgP = nn.ParameterDict(); m.msgQ = nn.ParameterDict()
if MSG_DIRS and MSG_RANK > 0:
    _U = torch.load(MSG_DIRS)
    for k_, U_ in _U.items():
        U_ = U_[:, :MSG_RANK].float().to(dev)
        m.msgP[k_] = nn.Parameter(U_.clone(), requires_grad=os.environ.get("M272_MSG_TRAIN") == "1")
        m.msgQ[k_] = nn.Parameter(U_.T.clone(), requires_grad=os.environ.get("M272_MSG_TRAIN") == "1")
    MSG["on"] = True
train_params = [p for p in m.parameters() if p.requires_grad]

def late(x):
    return F.pad(x, (0, 0, 1, 0))[:, :-1]

def run_block(li, layer, h, pos, pe):
    if layer.block_type == "linear_attention":
        return layer.linear_attn(hidden_states=h, cache_params=None, attention_mask=None)
    return layer.self_attn(hidden_states=h, attention_mask=None, position_ids=pos, past_key_values=None, position_embeddings=pe)[0]

SPLIT = os.environ.get("M272_SPLIT", "both")   # 22 Nov, round M289: "mlp" keeps the attention whole on every tower

def squeeze(li, part, t, y):
    """what a share becomes after the wire (round M294); the identity when messages are not compressed"""
    k_ = f"{li}_{part}_{t}"
    if MSG["collect"]:
        z = y.detach().float().reshape(-1, y.shape[-1]); MSG["cov"][k_] = MSG["cov"].get(k_, 0) + z.T @ z
    if MSG["fixed"] is not None:
        U_ = MSG["fixed"][k_]; return ((y.float() @ U_) @ U_.T).to(y.dtype)
    if not MSG["on"]:
        return y
    return ((y.float() @ m.msgP[k_]) @ m.msgQ[k_]).to(y.dtype)

def split_part(li, layer, views, part, pos, pe, a):
    blk, proj, cols, mcols = info[li]
    if part == "blk" and SPLIT == "mlp":
        # every tower runs the whole attention block on its own view and keeps all of it (nothing of it is late); the
        # word's sum takes the towers' mean (at a = 0 the views are one, so this is the original)
        outs = [run_block(li, layer, layer.input_layernorm(views[t]), pos, pe) for t in range(N)]
        return [views[t] + outs[t] for t in range(N)], sum(squeeze(li, "att", t, outs[t]) for t in range(N)) / N
    shares = []
    for t in range(N):
        if part == "blk":
            run_block(li, layer, layer.input_layernorm(views[t]), pos, pe); shares.append(proj.share(CAP["blk"], cols[t]))
        else:
            layer.mlp(layer.post_attention_layernorm(views[t])); shares.append(layer.mlp.down_proj.share(CAP["mlp"], mcols[t]))
    if not STAGE["on"]:
        sent = [squeeze(li, part, s, shares[s]) for s in range(N)]          # what the others receive (the share itself if uncompressed)
        others = [(1.0 - a) * s_ + a * late(s_) for s_ in sent]
        new_views = [views[t] + shares[t] + sum(others[s] for s in range(N) if s != t) for t in range(N)]
        return new_views, sum(sent)
    # staged (round M288): towers that were one tower in the M272_STAGE_FROM-tower split ramp with a; the others,
    # already apart in the earlier stage, stay fully one token late
    lates = [late(s_) for s_ in shares]; old = [t * STAGE["from"] // N for t in range(N)]
    new_views = []
    for t in range(N):
        v_ = views[t] + shares[t]
        for s in range(N):
            if s != t:
                a_ = a if old[s] == old[t] else 1.0
                v_ = v_ + (1.0 - a_) * shares[s] + a_ * lates[s]
        new_views.append(v_)
    return new_views, sum(shares)

STAGE = {"from": int(os.environ.get("M272_STAGE_FROM", "0"))}; STAGE["on"] = STAGE["from"] > 0
assert not STAGE["on"] or (N % STAGE["from"] == 0 and STAGE["from"] < N)

def student(x, a, ckpt):
    T = x.shape[1]; emb = m.model.embed_tokens(x); pos = torch.arange(T, device=dev).unsqueeze(0); pe = m.model.rotary_emb(emb, pos)
    total = emb; views = None
    for li, layer in enumerate(m.model.layers):
        if li in LATE:
            if views is None:
                views = [total] * N
            def f(total_, *vs, li=li, layer=layer):
                vs = list(vs); vs, s1 = split_part(li, layer, vs, "blk", pos, pe, a); total_ = total_ + s1
                vs, s2 = split_part(li, layer, vs, "mlp", pos, pe, a); return (total_ + s2, *vs)
            outs = checkpoint(f, total, *views, use_reentrant=False) if ckpt else f(total, *views)
            total, views = outs[0], list(outs[1:])
        else:
            views = None                                       # the exchange: a whole layer reads the true total
            def g(total_, li=li, layer=layer):
                total_ = total_ + run_block(li, layer, layer.input_layernorm(total_), pos, pe)
                return total_ + layer.mlp(layer.post_attention_layernorm(total_))
            total = checkpoint(g, total, use_reentrant=False) if ckpt else g(total)
    return m.lm_head(m.model.norm(total)).float()

files = []
for root, exts in ((os.path.join(ROOT, "src", "llama.cpp"), (".cpp", ".h", ".py", ".md")), (os.path.dirname(os.__file__), (".py",))):
    for dp, dn, fn in os.walk(root):
        if "site-packages" in dp or os.sep + ".git" in dp:
            continue
        files += [os.path.join(dp, f) for f in fn if f.endswith(exts)]
random.Random(1).shuffle(files)
buf, size = [], 0
for f in files:
    try:
        t = open(f, encoding="utf-8", errors="ignore").read()
    except OSError:
        continue
    buf.append(t); size += len(t)
    if size > 20_000_000:
        break
ids = torch.tensor(tok("\n\n".join(buf)).input_ids, dtype=torch.long)
# 22 Nov, round M276: M272_TEXT=mix teaches on three pools of the same size in tokens, one row in three from each:
# the code above, Arabic Wikipedia, English Wikipedia (downloads\text, the founder's yes, 22 Nov). Articles are taken in
# a fixed random order until the pool holds as many tokens as the code. Without M272_TEXT the teaching text is the code
# alone, drawn exactly as before.
TEXT = os.environ.get("M272_TEXT", "code")
pools = [ids]
if TEXT == "mix":
    import pyarrow.parquet as pq
    for name in ("wikipedia-ar", "wikipedia-en"):
        fp = glob.glob(os.path.join(ROOT, "downloads", "text", name, "*.parquet"))[0]
        arts = pq.read_table(fp, columns=["text"]).column("text").to_pylist()
        order = list(range(len(arts))); random.Random(2).shuffle(order)
        got, n = [], 0
        for j in range(0, len(order), 500):
            chunk = [arts[k] for k in order[j:j + 500]]
            for e in tok(chunk).input_ids:
                got.append(torch.tensor(e + [tok.eos_token_id], dtype=torch.long)); n += len(e) + 1
            if n >= len(ids):
                break
        pools.append(torch.cat(got)[:len(ids)])
        say(f"pool {name}: {len(pools[-1]) / 1e6:.1f}M tokens from {len(got)} of {len(arts)} articles in {os.path.basename(fp)}")
        del arts, got
elif TEXT == "own":
    # round M277: the original's own answers (experiments\M277-own-text.py), one pool a kind, the code text left out
    pools = []
    for kind in ("english", "arabic", "code"):
        rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", "M277", f"own-{kind}.jsonl"), encoding="utf-8")]
        enc = tok([r_["answer"] for r_ in rows]).input_ids
        pools.append(torch.tensor([t_ for e in enc for t_ in e + [tok.eos_token_id]], dtype=torch.long))
        say(f"pool own-{kind}: {len(pools[-1]) / 1e6:.2f}M tokens from {len(rows)} answers")
elif TEXT != "code":
    print("M272_TEXT must be code, mix or own"); sys.exit(1)
evals =[(os.path.basename(f).split("-")[2].split(".")[0], tok(io.open(f, encoding="utf-8").read(), return_tensors="pt").input_ids[:, :512])
         for f in sorted(glob.glob(os.path.join(ROOT, "results", "r239", "ans-*.txt")))]
say(f"== {os.path.basename(OUT)} ({N} tensor-parallel towers in layers {_lo}-{_hi}; r={R}, lr={LR}, decay={DECAY}, text={TEXT}, layout={'affinity' if LAYOUT else 'contiguous'}, seed={os.environ.get('M272_SEED', '0')}, full={FULL}, split={SPLIT}): trainable {sum(p.numel() for p in train_params) / 1e6:.1f}M; text {sum(len(p_) for p_ in pools) / 1e6:.1f}M tokens; {MAX_STEPS} steps, ramp {RAMP}")

REF_TOP = {}; SAME = {}     # 22 Nov: the teacher's top word at every position, and how often the towers pick the same one

@torch.no_grad()
def measure(stud, a=1.0):
    res = {}; same = {}
    for i, (kind, x) in enumerate(evals):
        x = x.to(dev)
        if stud:
            MODE["student"] = True; lg = student(x, a, False)
        else:
            MODE["student"] = False; lg = m(input_ids=x).logits.float()
        r = res.setdefault(kind, [0.0, 0]); r[0] += F.cross_entropy(lg[0, :-1], x[0, 1:], reduction="sum").item(); r[1] += x.shape[1] - 1
        top = lg[0].argmax(-1)
        if not stud:
            REF_TOP[i] = top
        elif i in REF_TOP:
            s_ = same.setdefault(kind, [0, 0]); s_[0] += (top == REF_TOP[i]).sum().item(); s_[1] += top.numel()
    SAME.clear(); SAME.update({k: round(100 * v[0] / v[1], 2) for k, v in same.items()})
    return {k: round(v[0] / v[1] / math.log(2), 4) for k, v in res.items()}

m.eval()
ref = measure(False); say("the teacher (the original), bits a token:", ref)
xb = ids[:SEQ].view(1, -1).to(dev); STAGE["on"] = False; _msg_on = MSG["on"]; MSG["on"] = False
with torch.no_grad():
    MODE["student"] = False; lt = m(input_ids=xb).logits.float(); MODE["student"] = True; ls = student(xb, 0.0, False)
STAGE["on"] = STAGE["from"] > 0; MSG["on"] = _msg_on   # (the a = 0 check above ran unstaged and uncompressed: at a = 0 every tower sees every share)
kl0 = F.kl_div(F.log_softmax(ls, -1), F.log_softmax(lt, -1), log_target=True, reduction="none").sum(-1).mean().item()
say(f"check: a=0, adapters zero: KL from the teacher {kl0:.5f} ({'PASS' if kl0 < 1e-2 else 'FAIL'})")
if kl0 >= 1e-2:
    sys.exit(1)
# 22 Nov, round M286: M272_SCREEN = "lo-hi;lo-hi;..." measures the untaught towers (adapters zero, a = 1) for each set of
# towers layers in turn, with the compute a device does (whole layers + towers layers / N, of all layers), and stops
if os.environ.get("M272_SCREEN"):
    L_ = len(m.model.layers)
    for spec in os.environ["M272_SCREEN"].split(";"):
        lo_, hi_ = (int(v) for v in spec.split("-")); LATE.clear(); LATE.update(range(lo_, hi_ + 1))
        st = measure(True); share_ = (L_ - len(LATE) + len(LATE) / N) / L_
        say(f"screen {N} towers ({SPLIT}) in {lo_}-{hi_}: a device computes {100 * share_:.0f}% (if all is split); untaught at a=1:", st, "same top word %:", dict(SAME))
    sys.exit(0)
# 22 Nov (the founder: "go on from where it stopped, if the power is cut"): a save point every SAVE_EVERY steps
# (the trainable weights in full precision, the optimizer, the step, the data order, the history), written to a temporary
# file and then renamed over the last one, so a cut in the middle of a save leaves the previous save point whole.
SAVE_EVERY = int(os.environ.get("M272_SAVE_EVERY", "200")); CKPT = os.path.join(OUT, "savepoint.pt")
_full = [p_ for n_, p_ in m.named_parameters() if p_.requires_grad and n_.endswith(".D")]
_rest = [p_ for n_, p_ in m.named_parameters() if p_.requires_grad and not n_.endswith(".D")]
opt = torch.optim.AdamW([{"params": _rest, "lr": LR, "base": LR}] + ([{"params": _full, "lr": LR_FULL, "base": LR_FULL}] if _full else []), weight_decay=0.0)
gen = torch.Generator().manual_seed(42); start = 1
names = [n for n, p_ in m.named_parameters() if p_.requires_grad]
if os.path.exists(CKPT) and os.environ.get("M272_RESUME", "1") != "0":
    ck = torch.load(CKPT, map_location=dev, weights_only=False)
    pd = dict(m.named_parameters())
    with torch.no_grad():
        for n in names:
            pd[n].copy_(ck["params"][n])
    opt.load_state_dict(ck["opt"]); gen.set_state(ck["gen"].cpu()); hist = ck["hist"]; start = ck["step"] + 1
    say(f"RESUMED from the save point at step {ck['step']} (saved {ck['saved_at']})")
else:
    # 22 Nov (the founder: "build on M272, do not start again"): M272_INIT = a finished run's adapters file, the start point
    INIT = os.environ.get("M272_INIT")
    if INIT:
        w0 = torch.load(INIT, map_location=dev); pd = dict(m.named_parameters())
        miss = [n for n in names if n not in w0 and not n.startswith(("msgP.", "msgQ."))]   # message maps may start from their directions
        if miss:
            say(f"M272_INIT: {len(miss)} trainable weights missing from {INIT} (first {miss[0]})"); sys.exit(1)
        with torch.no_grad():
            for n in names:
                if n in w0:
                    pd[n].copy_(w0[n].float())
        say(f"started from {INIT} ({len(names)} weights)")
    if STAGE["on"]:
        st0 = measure(True, 0.0); say(f"staged, a=0 (must equal the {STAGE['from']}-tower stage's end):", st0, "same top word %:", dict(SAME))
    st = measure(True); say("step 0, the deployable towers (a=1):", st, "same top word %:", dict(SAME)); hist = [{"step": 0, "bits": st, "same_top": dict(SAME)}]
if os.environ.get("M272_MSG_COLLECT"):
    # round M294: the shares' second moments at a = 1 on the teaching text, then their main directions (uncentred PCA)
    MSG["collect"] = True; m.eval(); g_ = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for b_ in range(int(os.environ.get("M272_MSG_BATCHES", "48"))):
            pool = pools[b_ % len(pools)]; i_ = torch.randint(0, len(pool) - SEQ - 1, (1,), generator=g_).item()
            MODE["student"] = True; student(pool[i_:i_ + SEQ].view(1, -1).to(dev), 1.0, False)
    MSG["collect"] = False; U = {}; kept = {r_: [] for r_ in (32, 64, 128, 256, 512)}
    for k_, C in MSG["cov"].items():
        ev, vec = torch.linalg.eigh(C.double()); order = torch.argsort(ev, descending=True); ev = ev.clamp(min=0)
        U[k_] = vec[:, order[:512]].float().cpu().half()
        for r_ in kept:
            kept[r_].append(float(ev[order[:r_]].sum() / ev.sum()))
    torch.save(U, os.environ["M272_MSG_COLLECT"])
    say(f"message directions for {len(U)} shares written to {os.environ['M272_MSG_COLLECT']}; the share of the shares' energy kept, mean (min):",
        {r_: f"{np.mean(v_):.4f} ({np.min(v_):.4f})" for r_, v_ in kept.items()})
    sys.exit(0)
if os.environ.get("M272_MSG_SCREEN"):
    U = torch.load(MSG_DIRS); m.eval()
    for r_ in [int(v_) for v_ in os.environ["M272_MSG_SCREEN"].split(";")]:
        MSG["fixed"] = {k_: v_[:, :r_].float().to(dev) for k_, v_ in U.items()}
        st_ = measure(True); say(f"screen: messages of {r_} numbers a share, deployable (a=1):", st_, "same top word %:", dict(SAME))
    MSG["fixed"] = None; sys.exit(0)
def save_point(step):
    tmp = CKPT + ".tmp"
    pd = dict(m.named_parameters())
    torch.save({"params": {n: pd[n].detach().float().cpu() for n in names}, "opt": opt.state_dict(), "gen": gen.get_state(),
                "hist": hist, "step": step, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}, tmp)
    os.replace(tmp, CKPT)
t0 = time.time(); done0 = start - 1
m.train()
for step in range(start, MAX_STEPS + 1):
    lr_ = LR * min(1.0, step / WARM) if not DECAY or step <= WARM else 1e-5 + (LR - 1e-5) * 0.5 * (1 + math.cos(math.pi * (step - WARM) / max(1, MAX_STEPS - WARM)))
    for g_ in opt.param_groups:
        g_["lr"] = g_.get("base", LR) * lr_ / LR          # every group follows the same shape, from its own peak
    a = min(1.0, step / RAMP)
    if TEXT == "code":
        ix = torch.randint(0, len(ids) - SEQ - 1, (BATCH,), generator=gen)
        xb = torch.stack([ids[i:i + SEQ] for i in ix]).to(dev)
    else:
        rows = []
        for b in range(BATCH):
            pool = pools[(step * BATCH + b) % len(pools)]
            i = torch.randint(0, len(pool) - SEQ - 1, (1,), generator=gen).item(); rows.append(pool[i:i + SEQ])
        xb = torch.stack(rows).to(dev)
    with torch.no_grad():
        MODE["student"] = False; tl = m(input_ids=xb).logits.float()
    MODE["student"] = True; sl = student(xb, a, True)
    kl = F.kl_div(F.log_softmax(sl, -1), F.log_softmax(tl, -1), log_target=True, reduction="none").sum(-1).mean()
    ce = F.cross_entropy(sl[:, :-1].reshape(-1, sl.shape[-1]), xb[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True); (kl + 0.1 * ce).backward(); torch.nn.utils.clip_grad_norm_(train_params, 1.0); opt.step()
    del tl, sl
    if step % 50 == 0:
        say(f"step {step}: a {a:.3f}, KL {kl.item():.4f}, CE {ce.item() / math.log(2):.3f} bits, {(time.time() - t0) / max(1, step - done0):.2f} s a step, card peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    if step % EVAL == 0 or step == MAX_STEPS:
        m.eval(); st = measure(True); m.train(); hist.append({"step": step, "bits": st, "same_top": dict(SAME)})
        say(f"step {step}, the deployable towers (a=1):", st, "same top word %:", dict(SAME))
        json.dump({"teacher": ref, "hist": hist}, open(os.path.join(OUT, "hist.json"), "w"), indent=1)
    if step % SAVE_EVERY == 0 and step < MAX_STEPS:
        save_point(step)
torch.save({k: v.detach().to(torch.bfloat16) for k, v in m.state_dict().items() if k.endswith((".A", ".B", ".dw", ".D")) or k.startswith(("msgP.", "msgQ."))}, os.path.join(OUT, f"adapters-step{MAX_STEPS}.pt"))
say(f"END ({(time.time() - t0) / 60:.0f} min)")
