#!/usr/bin/env python3
"""The paper's trained models, from their Zenodo record to the paths the experiments read them from.

    python weights.py                  download every model, check it, restore it
    python weights.py M304-late-s0     only the models named (their names are in weights.json)
    python weights.py --from FOLDER    use .safetensors files already downloaded into FOLDER

Each file is checked against its SHA-256 in weights.json before it is used, then written as the state dict the
experiments saved (for example results/M304/late-s0/final.pt). Downloads go to weights/ and are kept there.
Needs torch and safetensors.
"""
import hashlib
import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, dst):
    part = dst + ".part"
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        for block in iter(lambda: r.read(1 << 20), b""):
            f.write(block)
            done += len(block)
            if total:
                print(f"\r  {done / 1e6:.0f} of {total / 1e6:.0f} MB", end="", flush=True)
    print()
    os.replace(part, dst)


def main(argv):
    spec = json.load(open(os.path.join(ROOT, "weights.json"), encoding="utf-8"))
    src = None
    if "--from" in argv:
        i = argv.index("--from")
        if i + 1 >= len(argv):
            print(__doc__)
            return 2
        src = argv[i + 1]
        del argv[i:i + 2]
    names = {r["name"]: r for r in spec["files"]}
    unknown = [a for a in argv if a not in names]
    if unknown:
        print("not in weights.json: " + ", ".join(unknown))
        return 2
    rows = [names[a] for a in argv] if argv else spec["files"]

    import torch
    from safetensors.torch import load_file

    cache = src or os.path.join(ROOT, "weights")
    os.makedirs(cache, exist_ok=True)
    for r in rows:
        path = os.path.join(cache, r["file"])
        if not (os.path.exists(path) and sha256(path) == r["sha256"]):
            if src:
                print(f"{r['file']}: missing from {src}, or not the published file")
                return 1
            print(f"{r['file']}: downloading")
            fetch(spec["files_url"] + r["file"] + "?download=1", path)
            if sha256(path) != r["sha256"]:
                print(f"{r['file']}: the download does not match its SHA-256; it was kept as it is, nothing restored")
                return 1
        dst = os.path.join(ROOT, *r["restores_to"].split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        torch.save(load_file(path), dst)
        print(f"{r['name']}: checked, restored to {r['restores_to']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
