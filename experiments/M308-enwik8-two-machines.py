"""Round M308 (25 Nov, the founder: run the enwik8 models on this PC and the Mac before he travels): round M304's
trained models (enwik8, 38M, 12 layers) on TWO REAL MACHINES, every way of splitting them that M304 compared.

  late    : OURS. 4 towers, links of 64 numbers one token late. Towers 0-1 on this PC, 2-3 on the Mac. One exchange a
            token: each machine sends its towers' share of the output (256 numbers and one sum of squares) and this
            token's links (2 towers x 11 layers x 64), which the others use at the next token.
  nolinks : the same with no links: one exchange a token (the output's shares only).
  sync    : the same towers with CURRENT links: an exchange after every layer (11) and the output's: 12 a token.
  pt2     : Apple's Parallel Track way as M304 trained it: the four tracks' streams are averaged after every second
            layer, an exchange each time: 6 a token (the last one also gives every machine the output).
  chain   : the dense model (512 wide, 12 layers) split by layers, 6 on this PC and 6 on the Mac, its REAL weights:
            the PC sends the token's 512 numbers, the Mac finishes and sends the byte back.
Every machine picks the same byte: the output's shares are added in machine order, elementwise, and every number
that crosses the wire is used rounded by its sender too. pt2's output is the only one each machine computes alone
(after its last average): it is summed in a fixed order, column by column, so that both machines get the same bits.

Plain numpy on both machines, one byte at a time with key/value caches, on the CPU. The text: the first 512 bytes of
enwik8's test split (the last 5M), which no model saw in training.

  PC:   python M308-enwik8-two-machines.py prep          (once: M304's final.pt files as numpy, results\\M308\\)
        python M308-enwik8-two-machines.py selftest      (numpy = torch; two processes here = one; every wire)
        python M308-enwik8-two-machines.py bootstrap     (prints the command the founder pastes on the Mac)
        python M308-enwik8-two-machines.py push  [host:port]
        python M308-enwik8-two-machines.py run   [host:port] [label]
  Mac:  caffeinate -is python3 m308.py serve             (127.0.0.1:50055, reached from the PC through our link)
The Mac's side takes only numbers (weights as .npz read with allow_pickle=False, configs as JSON); it runs no code it
is sent. It keeps each model part it was sent in ~/lab/m308-cache/, by SHA-256, so later runs need no new transfer.
"""
import hashlib, io, json, os, socket, struct, sys, time
import numpy as np

CTX = 512; HD = 64; PORT = 50055; MAGIC = b"DN08"; VERSION = "m308-1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                 # the repository's root (here, the lab's own folder)
F4 = np.float32
ARMS = {"dense": dict(N=1, W=512, H=2048, link=None), "late": dict(N=4, W=256, H=895, link="late"),
        "sync": dict(N=4, W=256, H=895, link="sync"), "pt2": dict(N=4, W=256, H=1028, link="pt"),
        "nolinks": dict(N=4, W=256, H=1012, link=None)}
for _a in ARMS.values():
    _a.update(L=12, MSG=64, D=2)
GROUPS = [[0, 1], [2, 3]]                                              # towers by machine: this PC, then the Mac


# ---------- frames: a kind (1 byte), a length (4 bytes), the payload
def send(sock, kind, payload=b""):
    sock.sendall(kind + struct.pack("<I", len(payload)) + payload)


def recvn(sock, n):
    b = bytearray()
    while len(b) < n:
        c = sock.recv(min(1 << 20, n - len(b)))
        if not c:
            raise ConnectionError("the other side closed the connection")
        b += c
    return bytes(b)


def recv(sock):
    h = recvn(sock, 5)
    return h[:1], recvn(sock, struct.unpack("<I", h[1:])[0])


# ---------- the model in numpy (round M304's: pre-norm, RMS norms, rotary positions, an exact GELU, heads of 64)
def rms(x, w):
    return (x * (F4(1.0) / np.sqrt((x * x).mean(-1, keepdims=True) + F4(1e-6))) * w).astype(F4)


def gelu(x):
    y = x.astype(np.float64) * 0.7071067811865476; a = np.abs(y); t = 1.0 / (1.0 + 0.3275911 * a)
    e = 1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return (0.5 * x * (1.0 + np.sign(y) * e)).astype(F4)


def mv(Wn, x):
    """n matrices times n vectors: [n, o, i] and [n, i] -> [n, o]"""
    return np.matmul(Wn, x[:, :, None])[:, :, 0]


_inv = (F4(1.0) / (F4(10000.0) ** (np.arange(0, HD, 2, dtype=F4) / F4(HD)))).astype(F4)
_ang = np.outer(np.arange(CTX, dtype=F4), _inv).astype(F4)
COS, SIN = np.cos(_ang).astype(F4), np.sin(_ang).astype(F4)


def rot(x, p):
    x1, x2 = x[..., 0::2], x[..., 1::2]; c, s = COS[p], SIN[p]
    return np.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).reshape(x.shape).astype(F4)


class Layers:
    """some layers of n side-by-side towers (a dense model is n = 1); keys and values kept for every position"""
    def __init__(s, sd, ls, n, W):
        s.n, s.W, s.h = n, W, W // HD; s.ls = list(ls)
        s.b = [dict(n1=sd[f"blocks.{l}.n1.w"].reshape(n, W), qkv=sd[f"blocks.{l}.qkv.w"], o=sd[f"blocks.{l}.o.w"],
                    n2=sd[f"blocks.{l}.n2.w"].reshape(n, W), up=sd[f"blocks.{l}.up.w"], dn=sd[f"blocks.{l}.dn.w"]) for l in s.ls]
        s.K = np.zeros((len(s.ls), CTX, n, s.h, HD), F4); s.V = np.zeros((len(s.ls), CTX, n, s.h, HD), F4)

    def run(s, j, z, p):
        """the j-th of my layers on z [n, W] at position p"""
        B = s.b[j]; n, W, h = s.n, s.W, s.h
        qkv = mv(B["qkv"], rms(z, B["n1"]))
        q = rot(qkv[:, :W].reshape(n, h, HD), p); s.K[j, p] = rot(qkv[:, W:2 * W].reshape(n, h, HD), p); s.V[j, p] = qkv[:, 2 * W:].reshape(n, h, HD)
        sc = np.einsum("tnhd,nhd->nht", s.K[j, :p + 1], q) * F4(0.125)
        w = np.exp(sc - sc.max(2, keepdims=True)); w = w / w.sum(2, keepdims=True)
        z = z + mv(B["o"], np.einsum("nht,tnhd->nhd", w, s.V[j, :p + 1]).reshape(n, W).astype(F4))
        return (z + mv(B["dn"], gelu(mv(B["up"], rms(z, B["n2"]))))).astype(F4)


def ordered_head(head, x):
    """head [256, W] times x [W], summed column by column in a fixed order: the same bits on every machine"""
    acc = np.zeros(head.shape[0], F4)
    for j in range(head.shape[1]):
        acc = (acc + head[:, j] * x[j]).astype(F4)
    return acc


# ---------- what crosses the wire. The sender keeps and uses the rounded numbers too.
WIRES = ("f32", "f16", "q8", "q4")


def q_enc(a, bits):
    lev = F4(127.0 if bits == 8 else 7.0); shape = a.shape; a = a.reshape(-1, shape[-1])    # a scale for each row of the last axis
    sc = np.abs(a).max(-1).astype(F4); sc[sc == 0] = F4(1.0)
    q = np.rint(a / sc[..., None] * lev).astype(np.int8); r = (q.astype(F4) * (sc[..., None] / lev)).astype(F4).reshape(shape)
    if bits == 4:
        u = (q.reshape(-1, 2) + 8).astype(np.uint8); qb = ((u[:, 0] << 4) | u[:, 1]).astype(np.uint8).tobytes()
    else:
        qb = q.tobytes()
    return sc.tobytes() + qb, r


def q_dec(buf, off, shape, bits):
    lev = F4(127.0 if bits == 8 else 7.0); rows = int(np.prod(shape[:-1])); k = shape[-1]
    sc = np.frombuffer(buf, F4, rows, off).reshape(tuple(shape[:-1]) + (1,))[..., 0]; off += rows * 4; cnt = rows * k
    if bits == 4:
        u = np.frombuffer(buf, np.uint8, cnt // 2, off); off += cnt // 2
        q = (np.stack([(u >> 4), (u & 15)], 1).astype(np.int16) - 8).astype(np.int8).reshape(shape)
    else:
        q = np.frombuffer(buf, np.int8, cnt, off).reshape(shape); off += cnt
    return (q.astype(F4) * (sc[..., None] / lev)).astype(F4), off


def enc(kind, a, wire):
    """kind: link (the 64 numbers), out (a machine's share of the output), sq (its sum of squares), state (pt2's sums,
    the chain's 512) -> (bytes, the numbers as everyone uses them)"""
    a = np.ascontiguousarray(a, F4)
    if kind == "sq" or wire == "f32":
        return a.tobytes(), a
    if kind == "link" and wire in ("q8", "q4"):
        return q_enc(a, 8 if wire == "q8" else 4)
    if kind == "out" and wire == "q4":
        return q_enc(a, 8)
    h = a.astype(np.float16); return h.tobytes(), h.astype(F4)


def dec(kind, buf, off, shape, wire):
    cnt = int(np.prod(shape))
    if kind == "sq" or wire == "f32":
        return np.frombuffer(buf, F4, cnt, off).reshape(shape).copy(), off + cnt * 4
    if kind == "link" and wire in ("q8", "q4"):
        return q_dec(buf, off, shape, 8 if wire == "q8" else 4)
    if kind == "out" and wire == "q4":
        return q_dec(buf, off, shape, 8)
    return np.frombuffer(buf, np.float16, cnt, off).reshape(shape).astype(F4), off + cnt * 2


# ---------- one machine's towers of a split-by-width arm
class Towers:
    def __init__(s, part, cfg, mine):
        s.cfg = cfg; s.mine = list(mine); n = len(mine); W = cfg["W"]; L = cfg["L"]
        s.emb = part["emb.weight"]; s.lay = Layers(part, range(L), n, W)
        s.nf = part["nf"]; s.head = part["head.weight"]
        if cfg["link"] in ("late", "sync"):
            s.LA = list(cfg.get("links_at") or range(1, L))               # the layers whose input takes the others' links
            s.shrink = {l: part[f"shrink.{l - 1}.w"] for l in s.LA}; s.take = {l: part[f"take.{l - 1}.w"] for l in s.LA}
        s.oth = [[j for j in range(cfg["N"]) if j != i] for i in s.mine]


def make_part(sd, cfg, mine):
    """the weights one machine needs for towers `mine` of a split-by-width arm"""
    W = cfg["W"]; pt = cfg["link"] == "pt"; cols = lambda v: np.concatenate([v[..., i * W:(i + 1) * W] for i in mine], -1)
    out = {}
    for k, v in sd.items():
        if k.split(".")[0] in ("blocks", "shrink", "take"):
            out[k] = np.ascontiguousarray(v[list(mine)])
        elif k in ("emb.weight", "nf", "head.weight"):
            out[k] = v if pt else np.ascontiguousarray(cols(v))
    return out


def make_half(sd, cfg, first):
    L = cfg["L"]; cut = cfg.get("cut", L // 2); ls = range(0, cut) if first else range(cut, L)
    out = {k: v for k, v in sd.items() if k.startswith("blocks.") and int(k.split(".")[1]) in ls}
    out.update({"emb.weight": sd["emb.weight"]} if first else {"nf": sd["nf"], "head.weight": sd["head.weight"]})
    return out


def run_towers(xch, part, cfg, mine, text, wire, me, groups):
    """my side of a split-by-width arm over every position of text. xch(stage, payload) -> the other machine's payload
    (None when this process holds every tower). me: my machine number; groups: the towers of each machine."""
    tw = Towers(part, cfg, mine); N, W, L, M, link = cfg["N"], cfg["W"], cfg["L"], cfg["MSG"], cfg["link"]; n = len(mine)
    LA = tw.LA if link in ("late", "sync") else []; at = {l: k for k, l in enumerate(LA)}; K = len(LA)
    alone = xch is None; prev = np.zeros((N, K, M), F4); picks = []; comp = []; wait = []; tok = []; sent = 0
    pos = {t: k for k, t in enumerate(mine)}

    def exchange(stage, parts):
        """parts: [(kind, array)], encoded in order; -> (mine as used, theirs) as lists of arrays"""
        nonlocal sent, wt
        bs = []; used = []
        for kind, a in parts:
            b, r = enc(kind, a, wire); bs.append(b); used.append(r)
        if alone:
            return used, None
        msg = b"".join(bs); t = time.perf_counter(); pl = xch(stage, msg); wt += time.perf_counter() - t; sent += 9 + len(msg)
        theirs = []; off = 0
        for (kind, a) in parts:
            shape = a.shape if kind not in ("link",) else (len(groups[1 - me]),) + a.shape[1:]
            if kind == "state" or kind == "out" or kind == "sq":
                shape = a.shape
            r, off = dec(kind, pl, off, shape, wire); theirs.append(r)
        return used, theirs

    for p, byte in enumerate(text[:CTX]):
        t0 = time.perf_counter(); wt = 0.0; sent = 0
        z = (np.broadcast_to(tw.emb[byte], (n, W)) if link == "pt" else tw.emb[byte].reshape(n, W)).astype(F4).copy()
        outs = np.zeros((n, K, M), F4)
        for l in range(L):
            if l in at:
                m = mv(tw.shrink[l], z)
                if link == "late":
                    outs[:, at[l]] = m; allm = prev[:, at[l]]
                else:
                    used, theirs = exchange(("L", l), [("link", m)])
                    allm = np.zeros((N, M), F4); allm[mine] = used[0]
                    if not alone:
                        allm[groups[1 - me]] = theirs[0]
                z = (z + mv(tw.take[l], np.stack([allm[o].reshape(-1) for o in tw.oth]))).astype(F4)
            z = tw.lay.run(l, z, p)
            if link == "pt" and ((l + 1) % cfg["D"] == 0 or l == L - 1):
                sums = []
                for g in (groups if alone else [mine]):
                    acc = z[pos[g[0]]].copy()
                    for t in g[1:]:
                        acc = (acc + z[pos[t]]).astype(F4)
                    sums.append(acc)
                used, theirs = exchange(("A", l), [("state", s_) for s_ in sums] if alone else [("state", sums[0])])
                ms_ = used if alone else ([used[0], theirs[0]] if me == 0 else [theirs[0], used[0]])
                tot = ms_[0]
                for s_ in ms_[1:]:
                    tot = (tot + s_).astype(F4)
                z = np.broadcast_to((tot / F4(N)).astype(F4), (n, W)).copy()
        if link == "pt":                                                # every machine holds the same stream now
            f = z[0]; lg = ordered_head(tw.head, (f * (F4(1.0) / np.sqrt((f * f).mean() + F4(1e-6))) * tw.nf).astype(F4))
        else:
            shares = []; sqs = []
            for g in (groups if alone else [mine]):
                sh = np.zeros(256, F4); sq = F4(0.0)
                for t in g:
                    k = pos[t]; sh = (sh + tw.head[:, k * W:(k + 1) * W] @ (z[k] * tw.nf[k * W:(k + 1) * W])).astype(F4)
                    sq = F4(sq + (z[k] * z[k]).sum(dtype=F4))
                shares.append(sh); sqs.append(np.array([sq], F4))
            parts = []
            for gi in range(len(shares)):
                parts += [("out", shares[gi]), ("sq", sqs[gi])]
            if link == "late":
                parts.append(("link", outs))
            used, theirs = exchange(("E", 0), parts)
            if alone:
                outs_u = used[-1] if link == "late" else None
                sh_all = [used[0], used[2]] if len(shares) == 2 else [used[0]]; sq_all = [used[1], used[3]] if len(shares) == 2 else [used[1]]
            else:
                outs_u = used[2] if link == "late" else None
                mine_s, mine_q = used[0], used[1]; th_s, th_q = theirs[0], theirs[1]
                sh_all = [mine_s, th_s] if me == 0 else [th_s, mine_s]; sq_all = [mine_q, th_q] if me == 0 else [th_q, mine_q]
            tot = sh_all[0]; ss = sq_all[0][0]
            for a_, q_ in zip(sh_all[1:], sq_all[1:]):
                tot = (tot + a_).astype(F4); ss = F4(ss + q_[0])
            lg = (tot * (F4(1.0) / np.sqrt(ss / F4(N * W) + F4(1e-6)))).astype(F4)
            if link == "late":
                nxt = np.zeros((N, K, M), F4); nxt[mine] = outs_u
                if not alone:
                    nxt[groups[1 - me]] = theirs[2]
                prev = nxt
        picks.append(int(lg.argmax())); t1 = time.perf_counter()
        tok.append(t1 - t0); wait.append(wt); comp.append(t1 - t0 - wt)
    return dict(picks=picks, comp=comp, wait=wait, tok=tok, bytes_a_token=sent)


# ---------- the chain: the dense model split by layers
def chain_first(sock, half, cfg, text, wire):
    lay = Layers(half, range(0, cfg.get("cut", cfg["L"] // 2)), 1, cfg["W"]); emb = half["emb.weight"]; comp = []; tok = []; picks = []; sent = 0
    for p, byte in enumerate(text[:CTX]):
        t0 = time.perf_counter(); z = emb[byte][None].astype(F4)
        for j in range(len(lay.ls)):
            z = lay.run(j, z, p)
        b, _ = enc("state", z[0], wire); t1 = time.perf_counter()
        send(sock, b"H", struct.pack("<I", p) + b); kind, pl = recv(sock); sent = 9 + 4 + len(b)
        if kind != b"B" or struct.unpack("<I", pl[:4])[0] != p:
            raise RuntimeError(f"the chain is out of step at position {p}")
        picks.append(pl[4]); comp.append(t1 - t0); tok.append(time.perf_counter() - t0)
    return dict(picks=picks, comp=comp, tok=tok, bytes_a_token=sent)


def chain_second(sock, half, cfg, count, wire):
    L = cfg["L"]; lay = Layers(half, range(cfg.get("cut", L // 2), L), 1, cfg["W"]); comp = []
    for _ in range(count):
        kind, pl = recv(sock); t0 = time.perf_counter(); p = struct.unpack("<I", pl[:4])[0]
        z, _ = dec("state", pl, 4, (cfg["W"],), wire); z = z[None]
        for j in range(len(lay.ls)):
            z = lay.run(j, z, p)
        b = int((half["head.weight"] @ rms(z, half["nf"][None])[0]).argmax()); comp.append(time.perf_counter() - t0)
        send(sock, b"B", pl[:4] + bytes([b]))
    return dict(comp=comp)


def dense_alone(sd, cfg, text):
    lay = Layers(sd, range(cfg["L"]), 1, cfg["W"]); picks = []; tok = []
    for p, byte in enumerate(text[:CTX]):
        t0 = time.perf_counter(); z = sd["emb.weight"][byte][None].astype(F4)
        for j in range(cfg["L"]):
            z = lay.run(j, z, p)
        picks.append(int((sd["head.weight"] @ rms(z, sd["nf"][None])[0]).argmax())); tok.append(time.perf_counter() - t0)
    return dict(picks=picks, tok=tok, comp=tok)


def ms(v, skip=8):
    v = sorted(1000 * x for x in v[skip:]) or [0.0]
    return dict(median=round(v[len(v) // 2], 3), p90=round(v[int(len(v) * 0.9)], 3), max=round(v[-1], 3))


def npz_bytes(d):
    bio = io.BytesIO(); np.savez(bio, **d); return bio.getvalue()


# ---------- the Mac's side: numbers in, numbers out; it runs no code it is sent
def serve(port):
    home = os.path.dirname(os.path.abspath(sys.argv[0])) if len(sys.argv) > 0 else HERE
    cache = os.path.join(home, "m308-cache"); os.makedirs(cache, exist_ok=True)
    logf = open(os.path.join(home, "m308.log"), "a")
    def say(*x):
        s_ = time.strftime("%d %b %H:%M:%S ") + " ".join(str(v) for v in x); print(s_, flush=True); logf.write(s_ + "\n"); logf.flush()
    have = lambda: sorted(f[:-4] for f in os.listdir(cache) if f.endswith(".npz"))
    loaded = {}
    def part(sha):
        if sha not in loaded:
            loaded.clear(); loaded[sha] = dict(np.load(os.path.join(cache, sha + ".npz"), allow_pickle=False))
        return loaded[sha]
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", port)); srv.listen(1)
    say(f"== M308, the Mac's side ({VERSION}): python {sys.version.split()[0]}, numpy {np.__version__}; listening on 127.0.0.1:{port}; "
        f"{len(have())} model parts kept. Leave this window open; Ctrl+C ends it.")
    while True:
        c, _ = srv.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); c.settimeout(600)
        try:
            send(c, b"M", MAGIC + json.dumps(dict(version=VERSION, python=sys.version.split()[0], numpy=np.__version__,
                                                  machine=os.uname().machine if hasattr(os, "uname") else "", have=have())).encode())
            while True:
                kind, pl = recv(c)
                if kind == b"P":
                    send(c, b"P", pl)
                elif kind == b"W":
                    sha = hashlib.sha256(pl).hexdigest(); used = sum(os.path.getsize(os.path.join(cache, f)) for f in os.listdir(cache))
                    if used + len(pl) > 3_000_000_000:
                        send(c, b"X", b"the cache is full (3 GB): nothing kept"); continue
                    np.load(io.BytesIO(pl), allow_pickle=False)                          # numbers only, or it is refused here
                    open(os.path.join(cache, sha + ".npz"), "wb").write(pl); say(f"model part kept: {len(pl) / 1e6:.1f} MB, {sha[:12]}")
                    send(c, b"R", sha.encode())
                elif kind == b"C":
                    cf = json.loads(pl.decode()); text = bytes.fromhex(cf["text"]); cfg = cf.get("cfg") or ARMS[cf["arm"]]; send(c, b"R")
                    def xch(stage, msg, c=c):
                        send(c, b"T", msg); k2, p2 = recv(c)
                        if k2 != b"T":
                            raise RuntimeError("out of step")
                        return p2
                    if cf["mode"] == "towers":
                        r = run_towers(xch, part(cf["part"]), cfg, cf["mine"], text, cf["wire"], 1, cf["groups"])
                    else:
                        r = chain_second(c, part(cf["part"]), cfg, len(text[:CTX]), cf["wire"])
                    say(f"{cf['arm']} {cf['mode']} {cf['wire']}: {len(r['comp'])} tokens, my compute {ms(r['comp'])['median']} ms a token")
                    send(c, b"S", json.dumps(r).encode())
                elif kind == b"E":
                    break
                elif kind == b"Q":
                    say("asked to stop"); return
        except Exception as e:
            say("the session ended:", repr(e))
        finally:
            c.close()


# ---------- this PC's side
RES = os.path.join(ROOT, "results", "M308")


def connect(hp, tries=20):
    host, port = hp.rsplit(":", 1); last = None
    for _ in range(tries):
        try:
            c = socket.create_connection((host, int(port)), timeout=5); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); c.settimeout(10)
            kind, pl = recv(c)
            if kind == b"M" and pl[:4] == MAGIC:
                c.settimeout(600); return c, json.loads(pl[4:].decode())
            c.close(); last = f"another program answers ({pl[:4]!r})"
        except Exception as e:
            last = e
        time.sleep(1.5)
    raise SystemExit(f"the M308 side does not answer at {hp} ({last}): is it running on the Mac?")


def link_info():
    """our link's word on the Mac (this PC's node, 127.0.0.1:41799): a local network or the internet, its round trip.
    The address itself is never kept."""
    import re
    try:
        c = socket.create_connection(("127.0.0.1", 41799), timeout=3); c.sendall(b"status\n"); c.settimeout(4); b = b""
        while True:
            d = c.recv(65536)
            if not d:
                break
            b += d
        c.close(); st = b.decode(errors="replace")
        a = re.search(r"SESSION lab (\d+)\.(\d+)\.", st); r = re.search(r"srtt_ms=([\d.]+)", st)
        local = bool(a) and (a.group(1) in ("10", "127") or (a.group(1), a.group(2)) == ("192", "168") or (a.group(1) == "172" and 16 <= int(a.group(2)) <= 31))
        return dict(where="a local network" if local else "over the internet" if a else "unknown", link_round_trip_ms=float(r.group(1)) if r else None)
    except Exception as e:
        return dict(where="unknown", error=repr(e))


def load(arm):
    return dict(np.load(os.path.join(RES, f"{arm}-s0.npz"), allow_pickle=False))


def text512():
    with open(os.path.join(ROOT, "downloads", "text", "enwik8", "enwik8"), "rb") as f:
        f.seek(95_000_000); return f.read(CTX)


PLAN = ([("late", "towers", "f32"), ("late", "towers", "f16"), ("late", "towers", "q8"), ("late", "towers", "q4"),
         ("nolinks", "towers", "q8"), ("pt2", "towers", "f16"), ("sync", "towers", "q8"), ("dense", "chain", "f32"), ("dense", "chain", "f16")]) * 3


def client(hp, label, plan=PLAN, out=None):
    plan = [tuple(x) + (None,) * (4 - len(x)) for x in plan]; shape = lambda a, ov: dict(ARMS[a], **(ov or {}))
    text = text512(); n = len(text); arms = sorted({x[0] for x in plan}); sds = {a: load(a) for a in arms}
    hits = lambda pk: round(100 * sum(a == b for a, b in zip(pk[:-1], list(text)[1:])) / (n - 1), 1)
    ref = {}; alone = {}
    for a, _, _, ov in plan:                                            # every arm and shape whole, in one process here: the reference
        key = a + json.dumps(ov or {}, sort_keys=True)
        if key in ref:
            continue
        cfg = shape(a, ov)
        r = dense_alone(sds[a], cfg, text) if cfg["N"] == 1 else run_towers(None, make_part(sds[a], cfg, range(cfg["N"])), cfg, list(range(cfg["N"])), text, "f32", 0, GROUPS)
        ref[key] = r["picks"]; alone[key] = dict(token_ms=ms(r["tok"]), hit_on_text=hits(r["picks"]))
        print(f"alone here: {key:8s} {alone[key]['token_ms']['median']:.2f} ms a token, hit {alone[key]['hit_on_text']}%", flush=True)
    c, info = connect(hp); parts = {}; have = set(info["have"])
    for a, _, _, ov in plan:                                            # the Mac's part of each arm and shape, sent once
        key = a + json.dumps(ov or {}, sort_keys=True)
        if key in parts:
            continue
        cfg = shape(a, ov); d = make_half(sds[a], cfg, False) if cfg["N"] == 1 else make_part(sds[a], cfg, GROUPS[1])
        blob = npz_bytes(d); sha = hashlib.sha256(blob).hexdigest(); parts[key] = sha
        if sha not in have:
            t0 = time.time(); send(c, b"W", blob); kind, pl = recv(c)
            if kind != b"R" or pl.decode() != sha:
                raise SystemExit(f"the other side did not keep {a}'s part: {pl[:80]!r}")
            have.add(sha); print(f"the other side took {key}'s part: {len(blob) / 1e6:.1f} MB in {time.time() - t0:.1f} s", flush=True)
    rtt = []
    for _ in range(40):
        t0 = time.perf_counter(); send(c, b"P", b"12345678"); recv(c); rtt.append(time.perf_counter() - t0)
    rt = ms(rtt, 5); li = link_info() if hp.startswith("127.0.0.2") else dict(where="this PC")
    print(f"the other side: {info['version']}, python {info['python']}, numpy {info['numpy']} {info['machine']}; round trip {rt['median']} ms (p90 {rt['p90']}); the link says {li}", flush=True)
    res = dict(label=label, at=time.strftime("%d %b %H:%M:%S"), other={k: v for k, v in info.items() if k != "have"}, link=li, positions=n,
               round_trip_ms=rt, alone_here=alone, runs=[]); raw = []; r3 = lambda v: [round(1000 * x, 3) for x in v]
    waits = lambda cfg: 1 if cfg["link"] in ("late", None) else (len(cfg.get("links_at") or range(1, cfg["L"])) + 1 if cfg["link"] == "sync" else -(-cfg["L"] // cfg["D"]))
    for a, mode, wire, ov in plan:
        cfg = shape(a, ov); key = a + json.dumps(ov or {}, sort_keys=True)
        send(c, b"C", json.dumps(dict(arm=a, cfg=cfg, mode=mode, wire=wire, text=text.hex(), part=parts[key], mine=GROUPS[1], groups=GROUPS)).encode())
        kind, _ = recv(c); assert kind == b"R"
        if mode == "towers":
            def xch(stage, msg):
                send(c, b"T", msg); k2, p2 = recv(c)
                if k2 != b"T":
                    raise RuntimeError("out of step")
                return p2
            r = run_towers(xch, make_part(sds[a], cfg, GROUPS[0]), cfg, GROUPS[0], text, wire, 0, GROUPS)
        else:
            r = chain_first(c, make_half(sds[a], cfg, True), cfg, text, wire)
        kind, pl = recv(c); assert kind == b"S"; o = json.loads(pl.decode())
        row = dict(arm=a, shape=ov, mode=mode, wire=wire, token_ms=ms(r["tok"]), compute_here_ms=ms(r["comp"]), compute_there_ms=ms(o["comp"]),
                   bytes_a_token_each_way=r["bytes_a_token"], same_as_whole_model=sum(x == y for x, y in zip(r["picks"], ref[key])), of=len(ref[key]), hit_on_text=hits(r["picks"]))
        if mode == "towers":
            row.update(both_machines_same_pick=r["picks"] == o["picks"], wait_here_ms=ms(r["wait"]), network_waits=waits(cfg),
                       law_ms=round(max(row["compute_here_ms"]["median"], row["compute_there_ms"]["median"]) + waits(cfg) * rt["median"] / 2, 3))
        else:
            row.update(network_waits=2, law_ms=round(row["compute_here_ms"]["median"] + row["compute_there_ms"]["median"] + rt["median"], 3))
        res["runs"].append(row); raw.append(dict(label=label, arm=a, wire=wire, token_ms=r3(r["tok"]), compute_here_ms=r3(r["comp"]), compute_there_ms=r3(o["comp"])))
        print(f"  {a + ('*' if ov else ''):8s} {mode:6s} {wire:4s} {row['bytes_a_token_each_way']:5d} B: {row['token_ms']['median']:7.2f} ms a token (law {row['law_ms']:.2f}); "
              f"= whole {row['same_as_whole_model']}/{row['of']}; hit {row['hit_on_text']}%" + (f"; same on both {'yes' if row['both_machines_same_pick'] else 'NO'}" if mode == "towers" else ""), flush=True)
    send(c, b"E"); c.close()
    if out is None:
        os.makedirs(RES, exist_ok=True); open(os.path.join(RES, "raw.jsonl"), "a").write("".join(json.dumps(x) + "\n" for x in raw))
    out = out or os.path.join(RES, "runs.jsonl"); open(out, "a").write(json.dumps(res) + "\n")
    return res


def prep():
    import torch
    os.makedirs(RES, exist_ok=True)
    for a in ARMS:
        sd = torch.load(os.path.join(ROOT, "results", "M304", f"{a}-s0", "final.pt"), map_location="cpu", weights_only=False)
        np.savez(os.path.join(RES, f"{a}-s0.npz"), **{k: v.float().numpy() for k, v in sd.items()})
        print(a, len(sd), "tensors", f"{sum(v.numel() for v in sd.values()) / 1e6:.2f}M numbers")


def torch_logits(arm, text):
    """round M304's own model (its script's definitions, run on the CPU) on text: logits [T, 256]"""
    import torch
    src = open(os.path.join(HERE, "M304-enwik8.py"), encoding="utf-8").read(); src = src[:src.index('\nif ARM == "selftest":')]
    keep = sys.argv; sys.argv = ["M304", arm]; g = {"__name__": "m304_defs"}
    try:
        exec(compile(src, "M304-enwik8.py", "exec"), g)
    finally:
        sys.argv = keep
    m = g["build"](arm); m.load_state_dict(torch.load(os.path.join(ROOT, "results", "M304", f"{arm}-s0", "final.pt"), map_location="cpu", weights_only=False)); m.eval()
    with torch.no_grad():
        return m(torch.tensor([list(text)]))[0].float().numpy()


def selftest():
    import subprocess
    ok = True
    def line(name, good, note=""):
        nonlocal ok; ok = ok and good; print(f"  {'ok  ' if good else 'FAIL'} {name} {note}", flush=True)
    g = np.random.default_rng(3)
    # 0. every wire: what the receiver decodes is bit for bit what the sender uses
    for w in WIRES:
        for kind, shape in (("link", (2, 11, 64)), ("out", (256,)), ("sq", (1,)), ("state", (256,))):
            a = (g.standard_normal(shape) * 3).astype(F4); b, r = enc(kind, a, w); r2, off = dec(kind, b, 0, shape, w)
            good = r.tobytes() == r2.tobytes() and off == len(b)
            if not good or kind == "link":
                line(f"wire {w} {kind}: decoded = what the sender uses", good, f"({len(b)} bytes; largest error {np.abs(r - a).max():.4f})")
    # 1. numpy, one byte at a time = torch, the whole text at once, for every arm
    text = text512(); short = text[:96]
    for a in ARMS:
        cfg = ARMS[a]; sd = load(a); tl = torch_logits(a, short)
        if cfg["N"] == 1:
            pk = dense_alone(sd, cfg, short)["picks"]
        else:
            pk = run_towers(None, make_part(sd, cfg, range(cfg["N"])), cfg, list(range(cfg["N"])), short, "f32", 0, GROUPS)["picks"]
        same = sum(x == y for x, y in zip(pk, tl.argmax(-1).tolist()))
        line(f"{a}: numpy byte by byte = torch whole", same >= len(short) - 1, f"({same} of {len(short)} picks)")
    # 2. two processes here over a socket: both sides pick the same; f32 = the whole model; the chain = dense
    port = 50158; sp = subprocess.Popen([sys.executable, os.path.abspath(__file__), "serve", str(port)], stdout=subprocess.DEVNULL, cwd=os.environ.get("TEMP", HERE))
    try:
        tmp = os.path.join(os.environ.get("TEMP", HERE), "m308-selftest.jsonl")
        plan = [("late", "towers", w) for w in WIRES] + [("nolinks", "towers", "f32"), ("pt2", "towers", "f32"), ("pt2", "towers", "f16"),
                                                       ("sync", "towers", "f32"), ("sync", "towers", "q8"), ("dense", "chain", "f32"),
                                                       ("late", "towers", "f32", {"links_at": [2, 4, 6, 8, 10]}), ("dense", "chain", "f32", {"cut": 4})]
        r = client(f"127.0.0.1:{port}", "selftest", plan=plan, out=tmp); os.remove(tmp)
        for x in r["runs"]:
            if x["mode"] == "towers":
                line(f"two processes, {x['arm']} {x['wire']}: both sides pick the same", x["both_machines_same_pick"])
            if x["wire"] == "f32":
                line(f"two processes, {x['arm']}{' ' + json.dumps(x['shape']) if x['shape'] else ''} f32: = the whole model", x["same_as_whole_model"] == x["of"], f"({x['same_as_whole_model']} of {x['of']})")
        c, _ = connect(f"127.0.0.1:{port}"); send(c, b"Q"); c.close()
    finally:
        try:
            sp.wait(10)
        except Exception:
            sp.kill()
    print("M308 selftest:", "every line ok" if ok else "FAILED"); sys.exit(0 if ok else 1)


BOOT = '''python3 - <<'EOF'
import socket, hashlib, os, sys
import numpy
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", 50055)); s.listen(1)
print("numpy ok. waiting for the PC to send the program (Ctrl+C to give up) ...")
c, _ = s.accept(); b = b""
while len(b) < 4 or len(b) < 4 + int.from_bytes(b[:4], "little"):
    d = c.recv(65536)
    if not d: break
    b += d
b = b[4:]; ok = hashlib.sha256(b).hexdigest() == "SHA"
c.sendall(b"ok" if ok else b"bad"); c.close(); s.close()
if not ok: sys.exit("the program did not arrive whole: nothing was written")
p = os.path.expanduser("~/lab/m308.py"); open(p, "wb").write(b)
os.execv("/usr/bin/caffeinate", ["caffeinate", "-is", sys.executable, p, "serve"])
EOF'''


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "serve":
        serve(int(sys.argv[2]) if len(sys.argv) > 2 else PORT)
    elif cmd == "prep":
        prep()
    elif cmd == "selftest":
        selftest()
    elif cmd == "bootstrap":
        me = open(os.path.abspath(__file__), "rb").read(); b = BOOT.replace("SHA", hashlib.sha256(me).hexdigest())
        assert "_" * 2 not in b, "a double underscore would be lost when pasted"
        print(b)
    elif cmd == "push":
        hp = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.2:50055"; me = open(os.path.abspath(__file__), "rb").read()
        c = socket.create_connection((hp.rsplit(":", 1)[0], int(hp.rsplit(":", 1)[1])), timeout=10); c.sendall(struct.pack("<I", len(me)) + me)
        c.settimeout(30); print("the Mac's bootstrap said:", c.recv(64).decode(errors="replace")); c.close()
    elif cmd == "run":
        client(sys.argv[2] if len(sys.argv) > 2 else "127.0.0.2:50055", sys.argv[3] if len(sys.argv) > 3 else "run")
    else:
        print(__doc__)
