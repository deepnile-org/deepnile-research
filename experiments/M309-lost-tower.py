"""Round M309 (25 Nov, the founder: "اعمل 1 و6"): what a late or lost machine does to a trained towers model, at
decoding time, with no new training. The model is round M304's late arm (4 towers of 256, links of 64 one token late,
enwik8, 38M). The engine is round M308's numpy one (experiments\\M308-enwik8-two-machines.py), on this PC's CPU only.

Each condition decodes the same windows of enwik8's test split byte by byte and scores the bits a byte of the last 256
bytes of each 512-byte window (as round M304 measured), so every condition sees the same bytes and the differences
are paired. One tower (tower 3, the Mac's second) is the one that misbehaves, unless the condition says all.
  base       : every message on time
  late1      : tower 3's links always one token later than designed (two tokens late)
  lose10     : 10% of tower 3's link messages lost at random; the others use zeros in their place
  hold10     : the same 10% lost, the others keep using the last message they got from it
  lose10all  : 10% of every tower's link messages lost (zeros), independently
  hold30     : 30% of tower 3's messages lost, the last one kept
  gone       : tower 3 is gone: no links from it, and the output is made from the other three towers alone (their
               shares added, their own norm over the 768 numbers they hold)
    models\\venv-q35\\Scripts\\python.exe experiments\\M309-lost-tower.py [windows] [seed-of-the-model]
"""
import importlib.util, json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                 # the repository's root (here, the lab's own folder)
spec = importlib.util.spec_from_file_location("m308", os.path.join(HERE, "M308-enwik8-two-machines.py"))
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
F4 = np.float32
CONDS = ["base", "late1", "lose10", "hold10", "lose10all", "hold30", "gone"]
BAD = 3


def windows(k):
    with open(os.path.join(ROOT, "downloads", "text", "enwik8", "enwik8"), "rb") as f:
        f.seek(95_000_000); raw = f.read(k * 512 + 1)
    return [raw[i * 512:(i + 1) * 512 + 1] for i in range(k)]


def score(sd, cfg, win, cond, rng):
    """bits a byte over the last 256 bytes of one 513-byte window under a condition; also the share picked right"""
    N, W, L, M = cfg["N"], cfg["W"], cfg["L"], cfg["MSG"]; mine = list(range(N))
    tw = E.Towers(E.make_part(sd, cfg, mine), cfg, mine)
    LA = tw.LA; at = {l: k for k, l in enumerate(LA)}; K = len(LA)
    used = np.zeros((N, K, M), F4); last_sent = np.zeros((N, K, M), F4)          # what the others use; what each sent before
    live = [t for t in range(N) if not (cond == "gone" and t == BAD)]
    bits = 0.0; hit = 0; cnt = 0
    for p in range(512):
        z = tw.emb[win[p]].reshape(N, W).astype(F4).copy(); outs = np.zeros((N, K, M), F4)
        for l in range(L):
            if l in at:
                m = E.mv(tw.shrink[l], z); outs[:, at[l]] = m; allm = used[:, at[l]]
                z = (z + E.mv(tw.take[l], np.stack([allm[o].reshape(-1) for o in tw.oth]))).astype(F4)
            z = tw.lay.run(l, z, p)
        sh = np.zeros(256, F4); sq = F4(0.0)
        for t in live:
            sh = (sh + tw.head[:, t * W:(t + 1) * W] @ (z[t] * tw.nf[t * W:(t + 1) * W])).astype(F4); sq = F4(sq + (z[t] * z[t]).sum(dtype=F4))
        lg = (sh * (F4(1.0) / np.sqrt(sq / F4(len(live) * W) + F4(1e-6)))).astype(np.float64)
        if p >= 256:                                                     # positions 256-511 predict bytes 257-512: the last 256
            y = win[p + 1]; ls = lg - lg.max(); lp = ls[y] - math.log(np.exp(ls).sum())
            bits += -lp / math.log(2); hit += int(lg.argmax() == y); cnt += 1
        # the messages the others will use at the next position
        new = outs.copy()
        if cond == "late1":
            new[BAD] = last_sent[BAD]
        elif cond in ("lose10", "hold10", "hold30"):
            if rng.random() < (0.3 if cond == "hold30" else 0.1):
                new[BAD] = 0.0 if cond == "lose10" else used[BAD]
        elif cond == "lose10all":
            for t in range(N):
                if rng.random() < 0.1:
                    new[t] = 0.0
        elif cond == "gone":
            new[BAD] = 0.0
        last_sent = outs; used = new
    return bits, hit, cnt


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 16; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    sd = dict(np.load(os.path.join(ROOT, "results", "M308", f"late-s{seed}.npz"), allow_pickle=False)) if seed == 0 or os.path.exists(os.path.join(ROOT, "results", "M308", f"late-s{seed}.npz")) else None
    if sd is None:
        import torch
        st = torch.load(os.path.join(ROOT, "results", "M304", f"late-s{seed}", "final.pt"), map_location="cpu", weights_only=False)
        sd = {kk: v.float().numpy() for kk, v in st.items()}
    cfg = E.ARMS["late"]; ws = windows(k); out = {}; t0 = time.time()
    for cond in CONDS:
        rng = np.random.default_rng(7); b = h = c = 0
        for w in ws:
            bb, hh, cc = score(sd, cfg, w, cond, rng); b += bb; h += hh; c += cc
        out[cond] = dict(bpb=round(b / c, 4), hit=round(100 * h / c, 2), bytes=c)
        d = 100 * (out[cond]["bpb"] / out["base"]["bpb"] - 1)
        print(f"{cond:10s} {out[cond]['bpb']:.4f} bits a byte ({d:+.2f}% against base), picked right {out[cond]['hit']}%, {c} bytes, {time.time() - t0:.0f} s", flush=True)
    res = dict(round="M309", model=f"late-s{seed}", windows=k, bad_tower=BAD, at=time.strftime("%d %b %H:%M"), results=out)
    os.makedirs(os.path.join(ROOT, "results", "M309"), exist_ok=True)
    open(os.path.join(ROOT, "results", "M309", "runs.jsonl"), "a").write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
