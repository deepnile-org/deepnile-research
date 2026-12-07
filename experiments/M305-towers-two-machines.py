"""Round M305 (24 Nov, the founder: test my PC and the Mac with the towers now, a real result early): a towers model on
TWO REAL MACHINES. The model is round M260's F (results\\M259\\F-s0-3000.pt: 4 towers of width 256, 8 layers, bytes;
every layer's 64 numbers go into the others' next layer ONE TOKEN LATE; the byte is the largest of the four heads'
sum). This PC holds towers 0 and 1, the Mac towers 2 and 3.

A token, on each machine: compute my two towers from the byte and from the others' numbers of the token BEFORE; send
ONE message (my towers' heads, 2 x 256, and their links, 2 x 7 x 64 numbers); take the other machine's message; add
the four heads in tower order; pick the byte. Nobody waits inside a token for anything but that one message.

Three ways are timed over the same connection, same text:
  towers : as above (float32 on the wire: 5.6 KB a machine a token; "half": float16, 2.8 KB, each sender also using
           its own rounded numbers so that every machine adds the same ones);
  chain  : a normal model of the same size (width 512, 8 layers, 25.7M) split by layers, 4 on this PC and 4 on the
           Mac: the PC sends the token's 512 numbers, the Mac finishes and sends the byte back. Its weights are
           random: the chain's TIME does not depend on what the weights are; its text is not looked at;
  alone  : all four towers in one process on one machine (also the reference for every position's pick).
Plain numpy on both machines (no torch on the Mac). The exact GELU's erf is Abramowitz-Stegun 7.1.26 (1.5e-7). A
machine's towers are computed side by side (stacked weights), a layer a call, as the chain's layers are: the two ways
then do the same arithmetic a machine (2 towers x 8 layers of 256 = 4 layers of 512) and differ in Python's overhead
only by the number of calls (8 against 4).

  PC:   python M305-towers-two-machines.py prep                 (once: the weights as numpy, needs torch)
        python M305-towers-two-machines.py selftest             (numpy = torch; two processes on this PC = one)
        python M305-towers-two-machines.py push  [host:port]    (sends this file to the Mac's waiting bootstrap)
        python M305-towers-two-machines.py run   [host:port] [label]
  Mac:  python3 m305.py serve                                    (listens on 127.0.0.1:50055, reached through the link)
"""
import hashlib, io, json, os, socket, struct, sys, time
import numpy as np

CTX = 512; N = 4; D = 256; H = 4; HD = 64; L = 8; DC = 64; PORT = 50055; MAGIC = b"DNT1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                 # the repository's root (here, the lab's own folder)
TEXT = (b"def merge_sorted(a, b):\n    \"\"\"Merge two sorted lists into one sorted list.\"\"\"\n    out = []\n    i = j = 0\n"
        b"    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n"
        b"        else:\n            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n"
        b"    return out\n\n\nclass Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, item):\n"
        b"        self.items.append(item)\n\n    def pop(self):\n        if not self.items:\n            raise IndexError(\"pop from an empty stack\")\n"
        b"        return self.items.pop()\n\n    def __len__(self):\n        return len(self.items)\n")[:CTX]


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


# ---------- the model in numpy, one token at a time
def ln(x, w, b):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
    return ((x - m) / np.sqrt(v + 1e-5) * w + b).astype(np.float32)


def gelu(x):
    y = x.astype(np.float64) * 0.7071067811865476; a = np.abs(y); t = 1.0 / (1.0 + 0.3275911 * a)
    e = 1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return (0.5 * x * (1.0 + np.sign(y) * e)).astype(np.float32)


def mv(Wn, x):
    """n matrices times n vectors: [n, o, i] and [n, i] -> [n, o]"""
    return np.matmul(Wn, x[:, :, None])[:, :, 0]


def block(B, z, K, V, p, d, h):
    """one layer of n towers side by side for the token at position p; z [n, d]; K, V: this layer's keys and values so
    far [CTX, n, h, 64]. A normal model is n = 1."""
    n = z.shape[0]; qkv = mv(B["qkv"], ln(z, *B["n1"]))
    q = qkv[:, :d].reshape(n, h, HD); K[p] = qkv[:, d:2 * d].reshape(n, h, HD); V[p] = qkv[:, 2 * d:].reshape(n, h, HD)
    sc = np.einsum("tnhd,nhd->nht", K[:p + 1], q) * 0.125
    w = np.exp(sc - sc.max(2, keepdims=True)); w = w / w.sum(2, keepdims=True)
    z = z + mv(B["o"], np.einsum("nht,tnhd->nhd", w, V[:p + 1]).reshape(n, d))
    return z + mv(B["down"], gelu(mv(B["up"], ln(z, *B["n2"]))))


class Towers:
    """the towers one machine holds (their numbers in `mine`), computed side by side"""
    def __init__(s, W, mine):
        st = lambda f: np.stack([W[f.format(i=i)] for i in mine]); n = len(mine); s.mine = list(mine)
        s.emb = st("towers.{i}.emb.weight"); s.pos = st("towers.{i}.pos.weight")
        s.b = [dict(n1=(st(f"towers.{{i}}.blocks.{m}.n1.weight"), st(f"towers.{{i}}.blocks.{m}.n1.bias")), qkv=st(f"towers.{{i}}.blocks.{m}.qkv.weight"),
                    o=st(f"towers.{{i}}.blocks.{m}.o.weight"), n2=(st(f"towers.{{i}}.blocks.{m}.n2.weight"), st(f"towers.{{i}}.blocks.{m}.n2.bias")),
                    up=st(f"towers.{{i}}.blocks.{m}.up.weight"), down=st(f"towers.{{i}}.blocks.{m}.down.weight")) for m in range(L)]
        s.nf = (st("towers.{i}.nf.weight"), st("towers.{i}.nf.bias")); s.head = st("towers.{i}.head.weight")
        s.shrink = [st(f"shrink.{k}.{{i}}.weight") for k in range(L - 1)]; s.take = [st(f"take.{k}_{k + 2}.{{i}}.weight") for k in range(L - 1)]
        s.K = np.zeros((L, CTX, n, H, HD), np.float32); s.V = np.zeros((L, CTX, n, H, HD), np.float32)
        s.oth = [[j for j in range(N) if j != i] for i in mine]                 # for each of my towers, the other three in tower order

    def step(s, byte, p, prev):
        """prev [N, 7, 64]: every tower's 64 numbers after each layer of the token before -> my heads [n, 256], my links [n, 7, 64]"""
        z = s.emb[:, byte] + s.pos[:, p]; outs = np.zeros((len(s.mine), L - 1, DC), np.float32)
        for m in range(L):
            if m >= 1:
                z = z + mv(s.take[m - 1], np.stack([prev[o, m - 1].reshape(-1) for o in s.oth]))
            z = block(s.b[m], z, s.K[m], s.V[m], p, D, H)
            if m < L - 1:
                outs[:, m] = mv(s.shrink[m], z)
        return mv(s.head, ln(z, *s.nf)), outs


# ---------- what goes on the wire. Every machine uses, for its own towers too, exactly the numbers that were sent.
#   f32, f16 : every tower's head (256) and links (7 x 64) as floats: 2.8 KB / 1.4 KB a tower
#   q8       : the links in 8 bits (a scale for each 64); the machine's towers' heads ADDED into one row, float16
#   q8h      : the same, the added head in 8 bits too
#   q4h      : the links in 4 bits, the added head in 8 bits
WIRES = ("f32", "f16", "q8", "q8h", "q4h")
F4 = np.float32


def pack(mh, mo, wire):
    """my towers' heads [n, 256] and links [n, 7, 64] -> (the bytes, the head rows and the links as every machine will use them)"""
    if wire in ("f32", "f16"):
        dt = np.float32 if wire == "f32" else np.float16; h = mh.astype(dt); o = mo.astype(dt)
        return h.tobytes() + o.tobytes(), h.astype(F4), o.astype(F4)
    hs = mh[0].copy()
    for r in mh[1:]:
        hs = hs + r                                                   # one head row a machine: its towers' heads in tower order
    lev = 7.0 if wire == "q4h" else 127.0
    sc = np.abs(mo).max(-1).astype(F4); sc[sc == 0] = 1.0
    q = np.rint(mo / sc[..., None] * lev).astype(np.int8); o = q.astype(F4) * (sc[..., None] / F4(lev))
    if wire == "q4h":
        u = (q.reshape(-1, 2) + 8).astype(np.uint8); qb = ((u[:, 0] << 4) | u[:, 1]).astype(np.uint8).tobytes()
    else:
        qb = q.tobytes()
    if wire == "q8":
        h16 = hs.astype(np.float16); hb = h16.tobytes(); h = h16.astype(F4)
    else:
        hsc = F4(np.abs(hs).max() or 1.0); hq = np.rint(hs / hsc * 127.0).astype(np.int8); hb = hsc.tobytes() + hq.tobytes(); h = hq.astype(F4) * (hsc / F4(127.0))
    return hb + sc.tobytes() + qb, h[None], o


def unpack(pl, n, wire):
    """the other machine's bytes (n towers) -> its head rows and links, the same numbers it used itself"""
    if wire in ("f32", "f16"):
        a = np.frombuffer(pl, np.float32 if wire == "f32" else np.float16)
        return a[:n * 256].reshape(n, 256).astype(F4), a[n * 256:].reshape(n, L - 1, DC).astype(F4)
    if wire == "q8":
        h = np.frombuffer(pl, np.float16, 256).astype(F4); off = 512
    else:
        hsc = np.frombuffer(pl, F4, 1)[0]; h = np.frombuffer(pl, np.int8, 256, 4).astype(F4) * (hsc / F4(127.0)); off = 260
    sc = np.frombuffer(pl, F4, n * (L - 1), off).reshape(n, L - 1); off += n * (L - 1) * 4; lev = 7.0 if wire == "q4h" else 127.0
    if wire == "q4h":
        u = np.frombuffer(pl, np.uint8, n * (L - 1) * DC // 2, off); q = np.stack([(u >> 4), (u & 15)], 1).astype(np.int8).reshape(n, L - 1, DC) - 8
    else:
        q = np.frombuffer(pl, np.int8, n * (L - 1) * DC, off).reshape(n, L - 1, DC)
    return h[None], q.astype(F4) * (sc[..., None] / F4(lev))


def run_towers(sock, W, mine, text, new, wire="f32"):
    """my side of the towers run: every position of text, then `new` bytes written greedily"""
    tw = Towers(W, mine); theirs = [j for j in range(N) if j not in mine]
    prev = np.zeros((N, L - 1, DC), np.float32); seq = list(text); picks = []; comp = []; wait = []; tok = []; p = 0; nbytes = 0
    while p < min(CTX, len(text) + new) and (p < len(seq)):
        t0 = time.perf_counter()
        mh, mo = tw.step(seq[p], p, prev); msg, hme, ome = pack(mh, mo, wire)
        outs = np.zeros((N, L - 1, DC), np.float32); outs[tw.mine] = ome; rows = [(mine[0], hme)]
        t1 = time.perf_counter()
        if sock is None:                                              # alone: every tower is mine
            t2 = t1
        else:
            send(sock, b"T", struct.pack("<I", p) + msg); nbytes = 9 + len(msg)
            kind, pl = recv(sock); t2 = time.perf_counter()
            if kind != b"T" or struct.unpack("<I", pl[:4])[0] != p:
                raise RuntimeError(f"out of step at position {p}")
            hot, oot = unpack(pl[4:], len(theirs), wire); outs[theirs] = oot; rows.append((theirs[0], hot))
        total = np.zeros(256, np.float32)
        for _, hr in sorted(rows, key=lambda r: r[0]):                # the same sum, in the same order, on every machine
            for row in hr:
                total += row
        nxt = int(total.argmax()); picks.append(nxt); prev = outs
        if p + 1 >= len(seq) and len(seq) < len(text) + new:
            seq.append(nxt)
        comp.append(t1 - t0); wait.append(t2 - t1); tok.append(time.perf_counter() - t0); p += 1
    return dict(picks=picks, comp=comp, wait=wait, tok=tok, bytes_a_token=nbytes, text=bytes(seq).hex())


# ---------- the chain: a normal model of the same size, half its layers a machine (random weights: the time only)
class Half:
    def __init__(s, first):
        d = 512; g = np.random.default_rng(5 if first else 6); r = lambda *sh: (g.standard_normal((1,) + sh) * 0.02).astype(np.float32)
        one = lambda: (np.ones((1, d), np.float32), np.zeros((1, d), np.float32))
        s.first = first; s.b = [dict(n1=one(), qkv=r(3 * d, d), o=r(d, d), n2=one(), up=r(4 * d, d), down=r(d, 4 * d)) for _ in range(L // 2)]
        s.K = np.zeros((L // 2, CTX, 1, 8, HD), np.float32); s.V = np.zeros((L // 2, CTX, 1, 8, HD), np.float32)
        if first:
            s.emb = r(256, d); s.pos = r(CTX, d)
        else:
            s.nf = one(); s.head = r(256, d)

    def step(s, x, p):
        z = s.emb[:, x] + s.pos[:, p] if s.first else x[None]
        for m in range(L // 2):
            z = block(s.b[m], z, s.K[m], s.V[m], p, 512, 8)
        return z[0] if s.first else int(mv(s.head, ln(z, *s.nf))[0].argmax())


def run_chain_first(sock, text):
    hf = Half(True); comp = []; tok = []; other = None
    for p in range(len(text)):
        t0 = time.perf_counter(); z = hf.step(text[p], p); t1 = time.perf_counter()
        if sock is None:                                              # alone: the second half here too
            other = other or Half(False); other.step(z, p)
        else:
            send(sock, b"H", struct.pack("<I", p) + z.astype(np.float32).tobytes())
            kind, pl = recv(sock)
            if kind != b"B" or struct.unpack("<I", pl[:4])[0] != p:
                raise RuntimeError(f"the chain is out of step at position {p}")
        comp.append(t1 - t0); tok.append(time.perf_counter() - t0)
    return dict(comp=comp, tok=tok, bytes_a_token=9 + 4 + 512 * 4)


def run_chain_second(sock, n):
    hf = Half(False); comp = []
    for p in range(n):
        kind, pl = recv(sock); t0 = time.perf_counter()
        b = hf.step(np.frombuffer(pl, np.float32, offset=4).copy(), struct.unpack("<I", pl[:4])[0]); comp.append(time.perf_counter() - t0)
        send(sock, b"B", pl[:4] + bytes([b]))
    return dict(comp=comp)


def ms(v, skip=8):
    v = sorted(1000 * x for x in v[skip:]) or [0.0]
    return dict(median=round(v[len(v) // 2], 3), p90=round(v[int(len(v) * 0.9)], 3), max=round(v[-1], 3))


# ---------- the Mac's side
def serve(port):
    logf = open(os.path.join(HERE, "m305.log"), "a")
    def say(*x):
        s = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    cache = os.path.join(HERE, "m305-weights.npz"); W = {}; sha = ""
    if os.path.exists(cache):
        raw = open(cache, "rb").read(); sha = hashlib.sha256(raw).hexdigest(); W = dict(np.load(io.BytesIO(raw), allow_pickle=False))
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", port)); srv.listen(1)
    say(f"== M305, the Mac's side: python {sys.version.split()[0]}, numpy {np.__version__}; listening on 127.0.0.1:{port}; weights kept: {sha[:12] or 'none'}. Ctrl+C ends it.")
    while True:
        c, _ = srv.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); c.settimeout(120)
        try:
            send(c, b"M", MAGIC + json.dumps(dict(python=sys.version.split()[0], numpy=np.__version__, machine=os.uname().machine if hasattr(os, "uname") else "", weights=sha)).encode())
            while True:
                kind, pl = recv(c)
                if kind == b"P":
                    send(c, b"P", pl)
                elif kind == b"W":
                    sha = hashlib.sha256(pl).hexdigest(); W = dict(np.load(io.BytesIO(pl), allow_pickle=False))
                    open(cache, "wb").write(pl); say(f"weights taken: {len(pl) / 1e6:.1f} MB, sha256 {sha[:12]}"); send(c, b"R", sha.encode())
                elif kind == b"C":
                    cf = json.loads(pl.decode()); text = bytes.fromhex(cf["text"]); send(c, b"R")
                    if cf["mode"] == "towers":
                        r = run_towers(c, W, cf["mine"], text, cf["new"], cf["wire"]); r.pop("text")
                    else:
                        r = run_chain_second(c, len(text))
                    say(f"{cf['mode']} {cf.get('wire', '')}: {len(r['comp'])} tokens, my compute {ms(r['comp'])['median']} ms a token")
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
def connect(hp, tries=20):
    host, port = hp.rsplit(":", 1); last = None
    for _ in range(tries):
        try:
            c = socket.create_connection((host, int(port)), timeout=5); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); c.settimeout(10)
            kind, pl = recv(c)
            if kind == b"M" and pl[:4] == MAGIC:
                c.settimeout(120); return c, json.loads(pl[4:].decode())
            c.close()
        except Exception as e:
            last = e
        time.sleep(1.5)
    raise SystemExit(f"nothing answers at {hp} ({last!r}): is the Mac's side running?")


def link_info():
    """our own link's word on the Mac (this PC's node, 127.0.0.1:41799): on a local network or over the internet, and
    its round trip. The address itself is never kept."""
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


def load_w():
    return dict(np.load(os.path.join(ROOT, "results", "M305", "F.npz"), allow_pickle=False))


def mac_part(W, theirs):
    keep = {k: v for k, v in W.items() if any(k.startswith(f"towers.{i}.") for i in theirs) or (k.split(".")[0] in ("shrink", "take") and int(k.split(".")[2]) in theirs)}
    bio = io.BytesIO(); np.savez(bio, **keep); return bio.getvalue()


STANDARD = [("towers", "f32"), ("chain", "")] * 3 + [("towers", "f16")]
SIZES = ([("towers", w) for w in WIRES] + [("chain", "")]) * 3            # round M306: the message's size on a real line


def client(hp, label, mine=(0, 1), plan=STANDARD, out=None):
    W = load_w(); theirs = [j for j in range(N) if j not in mine]; text = TEXT; n = len(text)
    ref = run_towers(None, W, list(range(N)), text, 0, "f32")                       # the whole model in one process, here
    refh = run_towers(None, W, list(range(N)), text, 0, "f16")
    c, info = connect(hp); blob = mac_part(W, theirs); sha = hashlib.sha256(blob).hexdigest()
    if info["weights"] != sha:
        t0 = time.time(); send(c, b"W", blob); kind, pl = recv(c); assert kind == b"R" and pl.decode() == sha
        print(f"the other side took its towers' weights: {len(blob) / 1e6:.1f} MB in {time.time() - t0:.1f} s", flush=True)
    rtt = []
    for _ in range(40):
        t0 = time.perf_counter(); send(c, b"P", b"12345678"); recv(c); rtt.append(time.perf_counter() - t0)
    rt = ms(rtt, 5); print(f"the other side: python {info['python']}, numpy {info['numpy']} {info['machine']}; round trip {rt['median']} ms (p90 {rt['p90']})", flush=True)
    li = link_info() if hp.startswith("127.0.0.2") else dict(where="this PC")
    print(f"the link says: the other machine is on {li.get('where')}, the link's own round trip {li.get('link_round_trip_ms')} ms", flush=True)
    raw = []; r3 = lambda v: [round(1000 * x, 3) for x in v]
    res = dict(label=label, at=time.strftime("%d %b %H:%M:%S"), other=info, link=li, positions=n, round_trip_ms=rt,
               alone_here=dict(compute_ms=ms(ref["tok"]), bytes_a_second=round(1000 / ms(ref["tok"])["median"], 1)), runs=[])
    hits = lambda pk: round(100 * sum(a == b for a, b in zip(pk[:-1], list(text)[1:])) / (n - 1), 1)   # the picks against the text itself
    def go(mode, wire):
        send(c, b"C", json.dumps(dict(mode=mode, text=text.hex(), new=0, wire=wire, mine=theirs)).encode()); kind, _ = recv(c); assert kind == b"R"
        r = run_towers(c, W, list(mine), text, 0, wire) if mode == "towers" else run_chain_first(c, text)
        kind, pl = recv(c); assert kind == b"S"; o = json.loads(pl.decode())
        row = dict(mode=(mode + " " + wire).strip(), token_ms=ms(r["tok"]), bytes_a_second=round(1000 / ms(r["tok"])["median"], 1),
                   compute_here_ms=ms(r["comp"]), compute_there_ms=ms(o["comp"]), bytes_a_token_each_way=r["bytes_a_token"])
        if mode == "towers":
            want = (refh if wire == "f16" else ref)["picks"]          # float16 against its own whole-model run; the rest against the float32 model
            row.update(wait_here_ms=ms(r["wait"]), both_machines_same_pick=r["picks"] == o["picks"], same_as_whole_model=sum(a == b for a, b in zip(r["picks"], want)), of=len(want),
                       hit_on_text=hits(r["picks"]), law_ms=round(max(row["compute_here_ms"]["median"], row["compute_there_ms"]["median"]) + rt["median"] / 2, 3))
        else:
            row.update(law_ms=round(row["compute_here_ms"]["median"] + row["compute_there_ms"]["median"] + rt["median"], 3))
        raw.append(dict(label=label, mode=row["mode"], token_ms=r3(r["tok"]), compute_here_ms=r3(r["comp"]), compute_there_ms=r3(o["comp"]), wait_here_ms=r3(r.get("wait", []))))
        res["runs"].append(row); print(json.dumps(row), flush=True)
    for mode, wire in plan:
        go(mode, wire)
    send(c, b"E"); c.close()
    res["model_hit_on_text"] = hits(ref["picks"])
    if out is None:                                                   # every token's times, both machines' (the Mac's own log stays on the Mac)
        open(os.path.join(ROOT, "results", "M305", "raw.jsonl"), "a").write("".join(json.dumps(x) + "\n" for x in raw))
    out = out or os.path.join(ROOT, "results", "M305", "runs.jsonl"); open(out, "a").write(json.dumps(res) + "\n")
    print(f"== {label}: round trip {rt['median']} ms; alone here {res['alone_here']['compute_ms']['median']} ms ({res['alone_here']['bytes_a_second']:.0f} bytes a second); the model's own hit on the text {res['model_hit_on_text']}%", flush=True)
    for md in dict.fromkeys(r["mode"] for r in res["runs"]):          # each way's repeats side by side
        rs = [r for r in res["runs"] if r["mode"] == md]
        print(f"   {md:11s} {rs[0]['bytes_a_token_each_way']:5d} bytes: a token " + " / ".join(f"{r['token_ms']['median']:.2f}" for r in rs) + " ms; its formula " + " / ".join(f"{r['law_ms']:.2f}" for r in rs)
              + ("; same on both " + "/".join("yes" if r["both_machines_same_pick"] else "NO" for r in rs) + "; = the whole model " + "/".join(str(r["same_as_whole_model"]) for r in rs) + f" of {rs[0]['of']}; hit " + "/".join(str(r["hit_on_text"]) for r in rs) if md != "chain" else ""), flush=True)
    return res


def prep():
    import torch
    sd = torch.load(os.path.join(ROOT, "results", "M259", "F-s0-3000.pt"), map_location="cpu")
    out = os.path.join(ROOT, "results", "M305"); os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "F.npz"), **{k: v.float().numpy() for k, v in sd.items()})
    print(f"{len(sd)} tensors, {sum(v.numel() for v in sd.values()) / 1e6:.2f}M numbers -> {out}\\F.npz")


def selftest():
    import subprocess, importlib.util
    ok = True
    def line(name, good, note=""):
        nonlocal ok; ok = ok and good; print(f"  {'ok  ' if good else 'FAIL'} {name} {note}", flush=True)
    W = load_w(); ref = run_towers(None, W, list(range(N)), TEXT, 0, "f32")
    # 0. every wire format: what the receiver unpacks is bit for bit what the sender uses itself
    g = np.random.default_rng(3); mh = g.standard_normal((2, 256)).astype(F4) * 4; mo = g.standard_normal((2, L - 1, DC)).astype(F4)
    for w in WIRES:
        b, h, o = pack(mh, mo, w); h2, o2 = unpack(b, 2, w)
        line(f"wire {w}: unpacked = what the sender uses", h.tobytes() == h2.tobytes() and o.tobytes() == o2.tobytes(), f"({len(b)} bytes for two towers; largest link error {np.abs(o - mo).max():.4f})")
    # 1. numpy, one token at a time = torch, the whole text at once (round M265's model class)
    import torch
    spec = importlib.util.spec_from_file_location("m265", os.path.join(HERE, "M265-towers-demo.py")); m265 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m265)
    with torch.no_grad():
        tp = m265.load()(torch.tensor([list(TEXT)]))[0].argmax(-1).tolist()
    line("numpy token by token = torch whole", tp == ref["picks"], f"({sum(a == b for a, b in zip(tp, ref['picks']))} of {len(tp)} picks)")
    # 2. two processes on this PC over a socket: the same picks as one process, on both sides; float16 against its own reference; the chain runs
    sp = subprocess.Popen([sys.executable, os.path.abspath(__file__), "serve", "50155"], stdout=subprocess.DEVNULL, cwd=os.environ.get("TEMP", HERE))
    try:
        tmp = os.path.join(os.environ.get("TEMP", HERE), "m305-selftest.jsonl")
        r = client("127.0.0.1:50155", "selftest", plan=[("towers", w) for w in WIRES] + [("chain", "")], out=tmp); os.remove(tmp)
        by = {x["mode"]: x for x in r["runs"]}; t = by["towers f32"]; h = by["towers f16"]
        line("two processes: both sides pick the same, every wire format", all(by["towers " + w]["both_machines_same_pick"] for w in WIRES))
        line("two processes = the whole model", t["same_as_whole_model"] == t["of"], f"({t['same_as_whole_model']} of {t['of']})")
        line("float16 on the wire = its own whole-model reference", h["same_as_whole_model"] == h["of"], f"({h['same_as_whole_model']} of {h['of']})")
        line("the chain ran", "chain" in by)
        c, _ = connect("127.0.0.1:50155"); send(c, b"Q"); c.close()
    finally:
        try:
            sp.wait(5)
        except Exception:
            sp.kill()
    print("M305 selftest:", "every line ok" if ok else "FAILED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "serve":
        serve(int(sys.argv[2]) if len(sys.argv) > 2 else PORT)
    elif cmd == "prep":
        prep()
    elif cmd == "selftest":
        selftest()
    elif cmd == "push":                                               # this file to the Mac's waiting bootstrap, which checks its SHA-256
        hp = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.2:50055"; me = open(os.path.abspath(__file__), "rb").read()
        c = socket.create_connection((hp.rsplit(":", 1)[0], int(hp.rsplit(":", 1)[1])), timeout=10); c.sendall(struct.pack("<I", len(me)) + me)
        c.settimeout(20); print("the Mac's bootstrap said:", c.recv(64).decode(errors="replace")); c.close()
    elif cmd in ("run", "sizes"):
        client(sys.argv[2] if len(sys.argv) > 2 else "127.0.0.2:50055", sys.argv[3] if len(sys.argv) > 3 else cmd, plan=STANDARD if cmd == "run" else SIZES)
    else:
        print(__doc__)
