"""Round M312 (25 Nov, the founder: the network will have spares; a machine that drops can be waited for or taken over;
"اعملها"): a spare machine takes over a dropped tower in the middle of decoding. CPU only (numpy, round M308's
engine), M304's late arm (seed 0), the same 16 windows of enwik8's test split as round M309.

Tower 3 drops at position D = 300 of each 512-byte window. Then:
  base         : nothing drops (the reference)
  exact        : decoding pauses; a spare REBUILDS tower 3's state for positions 0..D-1 from the window's bytes and the
                 other towers' messages, which every machine keeps for its session; then all four go on
  gapK_exact   : for K = 1, 8, 32 tokens the other three go on alone (no links from tower 3, the output from three),
                 then the spare rebuilds tower 3 from the logs (the gap's positions included) and all four go on
  fresh        : the spare takes over at once but with no logs: tower 3 has no memory of positions before D
  gone         : no spare: the other three go on alone to the end of the window
The rebuild runs all of a tower's past positions at once (they need no waiting: the others' messages are logged), and
its time is measured. Scored: the last 256 bytes of each window (as M304 measured), and the part after the drop.
    models\\venv-q35\\Scripts\\python.exe experiments\\M312-takeover.py [windows]
"""
import importlib.util, json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                 # the repository's root (here, the lab's own folder)
spec = importlib.util.spec_from_file_location("m308", os.path.join(HERE, "M308-enwik8-two-machines.py"))
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
F4 = np.float32; BAD = 3; DROP_AT = 300; HD = 64
CONDS = ["base", "exact", "gap1_exact", "gap8_exact", "gap32_exact", "fresh", "gone"]


def rot_many(x, pos):
    """x [P, h, 64] at positions pos [P]"""
    x1, x2 = x[..., 0::2], x[..., 1::2]; c, s = E.COS[pos][:, None, :], E.SIN[pos][:, None, :]
    return np.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).reshape(x.shape).astype(F4)


class Run:
    """all four towers in one process, with a log of the messages every tower received, a tower that can be absent,
    and a per-tower start of memory (fresh)"""
    def __init__(s, sd, cfg):
        s.cfg = cfg; N, W, L = cfg["N"], cfg["W"], cfg["L"]; s.tw = E.Towers(E.make_part(sd, cfg, range(N)), cfg, list(range(N)))
        s.LA = s.tw.LA; s.at = {l: k for k, l in enumerate(s.LA)}; s.K = len(s.LA)
        s.h = W // HD; s.start = np.zeros(N, int)

    def layer(s, j, z, p):
        B = s.tw.lay.b[j]; n, W, h = z.shape[0], s.cfg["W"], s.h; lay = s.tw.lay
        qkv = E.mv(B["qkv"], E.rms(z, B["n1"]))
        q = E.rot(qkv[:, :W].reshape(n, h, HD), p); lay.K[j, p] = E.rot(qkv[:, W:2 * W].reshape(n, h, HD), p); lay.V[j, p] = qkv[:, 2 * W:].reshape(n, h, HD)
        sc = np.einsum("tnhd,nhd->nht", lay.K[j, :p + 1], q) * F4(0.125)
        for t in range(n):
            if s.start[t] > 0:
                sc[t, :, :s.start[t]] = -np.inf
        w = np.exp(sc - sc.max(2, keepdims=True)); w = w / w.sum(2, keepdims=True)
        z = z + E.mv(B["o"], np.einsum("nht,tnhd->nhd", w, lay.V[j, :p + 1]).reshape(n, W).astype(F4))
        return (z + E.mv(B["dn"], E.gelu(E.mv(B["up"], E.rms(z, B["n2"]))))).astype(F4)

    def rebuild(s, t, text, logs, upto):
        """tower t's keys and values for positions 0..upto-1, all at once, from the bytes and the logged messages it
        received (logs[p]: what every tower used at position p)"""
        cfg = s.cfg; W, L = cfg["W"], cfg["L"]; P = np.arange(upto); h = s.h; tw = s.tw; lay = tw.lay
        z = tw.emb[np.array(list(text[:upto]))].reshape(upto, cfg["N"], W)[:, t].astype(F4).copy()
        mask = np.triu(np.full((upto, upto), -np.inf, F4), 1)
        for l in range(L):
            if l in s.at:
                k = s.at[l]; others = tw.oth[t]
                m = np.stack([np.concatenate([logs[p][o, k] for o in others]) for p in range(upto)])     # [P, (N-1) * MSG]
                z = (z + m @ tw.take[l][t].T).astype(F4)
            B = lay.b[l]; x = E.rms(z, B["n1"][t][None]); qkv = (x @ B["qkv"][t].T).astype(F4)
            q = rot_many(qkv[:, :W].reshape(upto, h, HD), P); kk = rot_many(qkv[:, W:2 * W].reshape(upto, h, HD), P); v = qkv[:, 2 * W:].reshape(upto, h, HD)
            sc = np.einsum("phd,thd->hpt", q, kk) * F4(0.125) + mask
            w = np.exp(sc - sc.max(2, keepdims=True)); w = w / w.sum(2, keepdims=True)
            a = np.einsum("hpt,thd->phd", w, v).reshape(upto, W).astype(F4)
            z = (z + a @ B["o"][t].T).astype(F4); z = (z + E.gelu(E.rms(z, B["n2"][t][None]) @ B["up"][t].T) @ B["dn"][t].T).astype(F4)
            lay.K[l, :upto, t] = kk; lay.V[l, :upto, t] = v

    def window(s, text, cond):
        cfg = s.cfg; N, W, L, M = cfg["N"], cfg["W"], cfg["L"], cfg["MSG"]; tw = s.tw
        tw.lay.K[:] = 0; tw.lay.V[:] = 0; s.start[:] = 0
        used = np.zeros((N, s.K, M), F4); logs = []; bits_all = bits_after = 0.0; n_all = n_after = 0; hits = 0
        gap = int(cond.split("_")[0][3:]) if cond.startswith("gap") else 0; rebuild_ms = None; picks = []
        for p in range(512):
            absent = (cond == "gone" and p >= DROP_AT) or (gap and DROP_AT <= p < DROP_AT + gap)
            if cond == "exact" and p == DROP_AT or (gap and p == DROP_AT + gap):
                t0 = time.perf_counter(); s.rebuild(BAD, text, logs, p); rebuild_ms = 1000 * (time.perf_counter() - t0)
            if cond == "fresh" and p == DROP_AT:
                s.start[BAD] = DROP_AT
            logs.append(used.copy())
            z = tw.emb[text[p]].reshape(N, W).astype(F4).copy(); outs = np.zeros((N, s.K, M), F4)
            for l in range(L):
                if l in s.at:
                    m = E.mv(tw.shrink[l], z); outs[:, s.at[l]] = m; allm = used[:, s.at[l]]
                    z = (z + E.mv(tw.take[l], np.stack([allm[o].reshape(-1) for o in tw.oth]))).astype(F4)
                z = s.layer(l, z, p)
            live = [t for t in range(N) if not (absent and t == BAD)]
            sh = np.zeros(256, F4); sq = F4(0.0)
            for t in live:
                sh = (sh + tw.head[:, t * W:(t + 1) * W] @ (z[t] * tw.nf[t * W:(t + 1) * W])).astype(F4); sq = F4(sq + (z[t] * z[t]).sum(dtype=F4))
            lg = (sh * (F4(1.0) / np.sqrt(sq / F4(len(live) * W) + F4(1e-6)))).astype(np.float64)
            picks.append(int(lg.argmax()))
            if p >= 256:
                y = text[p + 1]; ls = lg - lg.max(); b = -(ls[y] - math.log(np.exp(ls).sum())) / math.log(2)
                bits_all += b; n_all += 1; hits += int(lg.argmax() == y)
                if p >= DROP_AT:
                    bits_after += b; n_after += 1
            if absent:
                outs[BAD] = 0.0
            used = outs
        return dict(bits_all=bits_all, n_all=n_all, bits_after=bits_after, n_after=n_after, hits=hits, rebuild_ms=rebuild_ms, picks=picks)


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    sd = dict(np.load(os.path.join(ROOT, "results", "M308", "late-s0.npz"), allow_pickle=False)); cfg = E.ARMS["late"]
    import importlib.util as iu
    sp = iu.spec_from_file_location("m309", os.path.join(HERE, "M309-lost-tower.py")); M9 = iu.module_from_spec(sp); sp.loader.exec_module(M9)
    ws = M9.windows(k); run = Run(sd, cfg); out = {}; base_picks = []; t0 = time.time()
    for cond in CONDS:
        ba = bf = na = nf = h = 0; rms_ = []; same = 0
        for wi, w in enumerate(ws):
            r = run.window(w, cond); ba += r["bits_all"]; na += r["n_all"]; bf += r["bits_after"]; nf += r["n_after"]; h += r["hits"]
            if r["rebuild_ms"] is not None:
                rms_.append(r["rebuild_ms"])
            if cond == "base":
                base_picks.append(r["picks"])
            else:
                same += sum(a == b for a, b in zip(r["picks"][256:], base_picks[wi][256:]))
        out[cond] = dict(bpb_scored=round(ba / na, 4), bpb_after_drop=round(bf / nf, 4), hit=round(100 * h / na, 2), same_picks_as_base=None if cond == "base" else same,
                         of=na, rebuild_ms_median=round(sorted(rms_)[len(rms_) // 2], 1) if rms_ else None)
        b0 = out["base"]
        print(f"{cond:12s} scored {out[cond]['bpb_scored']:.4f} ({100 * (out[cond]['bpb_scored'] / b0['bpb_scored'] - 1):+.2f}%), after the drop {out[cond]['bpb_after_drop']:.4f} "
              f"({100 * (out[cond]['bpb_after_drop'] / b0['bpb_after_drop'] - 1):+.2f}%), same picks as base {out[cond]['same_picks_as_base']}/{na}, "
              f"rebuild {out[cond]['rebuild_ms_median']} ms; {time.time() - t0:.0f} s", flush=True)
    # the rebuild's time for a whole 511-position past, measured alone
    w = ws[0]; run.window(w, "base"); logs = [np.zeros((4, run.K, 64), F4)] * 512; tt = []
    for _ in range(3):
        t1 = time.perf_counter(); run.rebuild(BAD, w, logs, 511); tt.append(1000 * (time.perf_counter() - t1))
    out["rebuild_511_ms"] = round(sorted(tt)[1], 1); print(f"rebuild of 511 past positions: {out['rebuild_511_ms']} ms", flush=True)
    os.makedirs(os.path.join(ROOT, "results", "M312"), exist_ok=True)
    open(os.path.join(ROOT, "results", "M312", "runs.jsonl"), "a").write(json.dumps(dict(round="M312", windows=k, drop_at=DROP_AT, bad=BAD, at=time.strftime("%d %b %H:%M"), results=out)) + "\n")


def check():
    """the rebuild is exact: after a normal run, rebuild tower 3 from the logs and compare its keys and values"""
    sd = dict(np.load(os.path.join(ROOT, "results", "M308", "late-s0.npz"), allow_pickle=False)); cfg = E.ARMS["late"]
    import importlib.util as iu
    sp = iu.spec_from_file_location("m309", os.path.join(HERE, "M309-lost-tower.py")); M9 = iu.module_from_spec(sp); sp.loader.exec_module(M9)
    w = M9.windows(1)[0]; run = Run(sd, cfg)
    # a normal run, keeping the logs
    cfgN = cfg; N, W, L, M = cfg["N"], cfg["W"], cfg["L"], cfg["MSG"]; tw = run.tw; used = np.zeros((N, run.K, M), F4); logs = []
    tw.lay.K[:] = 0; tw.lay.V[:] = 0
    for p in range(DROP_AT):
        logs.append(used.copy()); z = tw.emb[w[p]].reshape(N, W).astype(F4).copy(); outs = np.zeros((N, run.K, M), F4)
        for l in range(L):
            if l in run.at:
                m = E.mv(tw.shrink[l], z); outs[:, run.at[l]] = m; allm = used[:, run.at[l]]
                z = (z + E.mv(tw.take[l], np.stack([allm[o].reshape(-1) for o in tw.oth]))).astype(F4)
            z = run.layer(l, z, p)
        used = outs
    K0 = tw.lay.K[:, :DROP_AT, BAD].copy(); V0 = tw.lay.V[:, :DROP_AT, BAD].copy()
    tw.lay.K[:, :, BAD] = 0; tw.lay.V[:, :, BAD] = 0; run.rebuild(BAD, w, logs, DROP_AT)
    dk = np.abs(tw.lay.K[:, :DROP_AT, BAD] - K0).max(); dv = np.abs(tw.lay.V[:, :DROP_AT, BAD] - V0).max()
    scale = np.abs(K0).max()
    print(f"rebuild against the normal run: keys differ by at most {dk:.2e} (largest key {scale:.2f}), values by {dv:.2e}")
    sys.exit(0 if dk < 1e-3 * scale and dv < 1e-3 * np.abs(V0).max() else 1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check()
    else:
        main()
