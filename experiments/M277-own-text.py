"""Round M277 (22 Nov): the teaching text written by the original itself. Qwen3.5-0.8B (bf16, thinking off, Qwen's
non-thinking sampling: temperature 0.7, top_p 0.8, top_k 20) answers chat prompts of three kinds, up to 512 new tokens
an answer, until each kind holds TARGET tokens of answers:
  english: three question shapes about English Wikipedia titles;
  arabic: three question shapes about Arabic Wikipedia titles;
  code: a task in one of eight languages, made from the first line of a docstring in Python's own library.
Prompts that touch the 24 evaluation prompts' subjects (results\\r239\\texts.json) are left out, so the measure never
sees its own text. Each batch is appended to results\\M277\\own-KIND.jsonl at once; a second start goes on from what is
there (a stop or a power cut loses one batch at most).
    models\\venv-q35\\Scripts\\python.exe experiments\\M277-own-text.py [target_tokens_a_kind]
"""
import ast, json, os, random, sys, time
import torch
import pyarrow.parquet as pq
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository's root (here, the lab's own folder)

P = os.path.join(ROOT, "models", "Qwen3.5-0.8B-hf"); OUT = os.path.join(ROOT, "results", "M277")
TEXT = os.path.join(ROOT, "downloads", "text")
os.makedirs(OUT, exist_ok=True)
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 400_000
BATCH = 48; NEW = 512
# the evaluation prompts' subjects, kept out of the teaching prompts
AVOID = ["bicycle", "gear", "cat", "coffee", "weather", "climate", "lighthouse", "bottle", "credit", "neural",
         "work from home", "working from home", "fetch", "retry", "frequent word", "bank", "sql", "customer", "rename",
         "jpg", "debounce", "throttle", "sudoku", "backup", "tar.gz", "بنك", "البنوك", "القراءة", "طبيب", "الطاقة",
         "الإنترنت", "التلوث", "إجازة", "وقتي", "الدراسة"]

def clean(p):
    low = p.lower()
    return not any(a in low for a in AVOID)

def titles(name, n, seed):
    fp = [f for f in os.listdir(os.path.join(TEXT, name)) if f.endswith(".parquet")][0]
    t = pq.read_table(os.path.join(TEXT, name, fp), columns=["title"]).column("title").to_pylist()
    random.Random(seed).shuffle(t)
    return t[:n]

def prompts_for(kind):
    r = random.Random({"english": 11, "arabic": 12, "code": 13}[kind])
    if kind == "english":
        shapes = ["Explain {} in detail.", "Write a short article about {}.", "What are the most important things to know about {}?"]
        return [r.choice(shapes).format(t) for t in titles("wikipedia-en", 20000, 21)]
    if kind == "arabic":
        shapes = ["اشرح بالتفصيل: {}.", "اكتب مقالة قصيرة عن {}.", "ما أهم ما يجب معرفته عن {}؟"]
        return [r.choice(shapes).format(t) for t in titles("wikipedia-ar", 20000, 22)]
    langs = ["Python", "JavaScript", "C", "C++", "Go", "Java", "Rust", "TypeScript"]
    lib = os.path.dirname(os.__file__)
    docs = []
    for dp, dn, fn in os.walk(lib):
        if "site-packages" in dp or "test" in dp.lower():
            continue
        for f in fn:
            if not f.endswith(".py"):
                continue
            try:
                tree = ast.parse(open(os.path.join(dp, f), encoding="utf-8", errors="ignore").read())
            except (SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                    d = ast.get_docstring(node)
                    if d:
                        line = d.strip().splitlines()[0].strip().rstrip(".")
                        if 20 <= len(line) <= 120:
                            docs.append(line)
    docs = sorted(set(docs)); r.shuffle(docs)
    shapes = ["Write a {} function for this task, with a short explanation: {}.", "Implement this in {}: {}. Add a usage example.",
              "In {}, write code that does the following: {}."]
    return [r.choice(shapes).format(r.choice(langs), d) for d in docs]

tok = AutoTokenizer.from_pretrained(P); tok.padding_side = "left"
m = AutoModelForCausalLM.from_pretrained(P, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
for kind in ("english", "arabic", "code"):
    fp = os.path.join(OUT, f"own-{kind}.jsonl")
    done = [json.loads(l) for l in open(fp, encoding="utf-8")] if os.path.exists(fp) else []
    have = sum(d["tokens"] for d in done)
    ps = [p for p in prompts_for(kind) if clean(p)][len(done):]
    print(f"{kind}: {len(done)} answers, {have} tokens already; {len(ps)} prompts left", flush=True)
    t0 = time.time(); i = 0; have0 = have
    while have < TARGET and i < len(ps):
        chunk = ps[i:i + BATCH]; i += BATCH
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = m.generate(**enc, max_new_tokens=NEW, do_sample=True, temperature=0.7, top_p=0.8, top_k=20, pad_token_id=tok.pad_token_id)
        with open(fp, "a", encoding="utf-8") as f:
            for p, row in zip(chunk, out[:, enc.input_ids.shape[1]:]):
                ids = [x for x in row.tolist() if x != tok.pad_token_id]
                a = tok.decode(ids, skip_special_tokens=True).strip()
                if len(ids) >= 32 and a:
                    f.write(json.dumps({"prompt": p, "answer": a, "tokens": len(ids)}, ensure_ascii=False) + "\n"); have += len(ids)
        print(f"  {kind}: {have} tokens ({(have - have0) / max(1e-9, time.time() - t0):.0f} a second)", flush=True)
print("done", flush=True)
