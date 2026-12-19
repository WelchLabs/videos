"""Walks the proof from fermat_last_theorem down (depth first, in the order each proof cites its theorems), saving each
proof file with the machine-generated boilerplate removed. usage: fetch.py <raw dir> <out dir>"""
import json, re, subprocess, sys
from pathlib import Path
RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
BASE = "https://raw.githubusercontent.com/anthropics/fermats-last-theorem/main/"
BUDGET, MAX_FILES, MAX_DEPTH = 1500, 22, 6

def get(path, tail=None):
    f = RAW / (path.replace("/", "__") + (".tail" if tail else ""))
    if not f.exists():
        cmd = ["curl", "-sf", "-m", "60", "-o", str(f), BASE + path] + (["-r", f"-{tail}"] if tail else [])
        if subprocess.run(cmd).returncode: return None
    return f.read_text(errors="replace")

def name_of(key):
    """The declared name, from the end of the statement file."""
    t = get(f"Theorems/Thm_{key}.lean", 3000) or ""
    m = re.findall(r"^(?:theorem|lemma) (\S+)", t, re.M)
    return m[-1] if m else None

def clean(text, name):
    out = []
    for l in text.split("\n"):
        if l.startswith("attribute [") or "p2m_" in l or l.startswith(("import P2M.", "namespace P2MW.", "end P2MW.")): continue
        l = re.sub(r"^((?:private )?(?:theorem|lemma)) solution\b", lambda m: f"{m[1]} {name}", l.rstrip())
        if l == "" and out and out[-1] == "": continue
        out.append(l)
    return "\n".join(out).strip("\n") + "\n"

index, total, seen = [], 0, set()
def walk(key, depth):
    global total
    if key in seen or len(index) >= MAX_FILES or (total >= BUDGET and depth > 4): return
    seen.add(key)
    raw = get(f"P2M/Sol/S_{key}.lean")
    if raw is None: return
    name = name_of(key) or key
    text = clean(raw, name)
    n = text.count("\n")
    (OUT / f"S_{key}.lean").write_text(text)
    index.append(dict(key=key, name=name, path=f"P2M/Sol/S_{key}.lean", lines=n, depth=depth, raw_bytes=len(raw.encode())))
    total += n
    print(depth, n, name, file=sys.stderr)
    if depth < MAX_DEPTH:
        for child in re.findall(r"^import Theorems\.Thm_(\S+)", raw, re.M):
            walk(child, depth + 1)
old = json.loads((OUT / "index.json").read_text()) if (OUT / "index.json").exists() else []
seen |= {d["key"] for d in old}
for root in sys.argv[3:] or ["fermat_last_theorem"]:
    seen.discard(root); total = 0; n0 = len(index); MAX_FILES = n0 + 5; BUDGET = 500; MAX_DEPTH = 5
    walk(root, 4)
index[:0] = [d for d in old if d["key"] not in {i["key"] for i in index}]
# names the statement file didn't give: the dotted name the other files cite it by
texts = " ".join(p.read_text() for p in OUT.glob("*.lean"))
ids = set(re.findall(r"[A-Za-z_][\w.']*", texts))
for d in index:
    if d["name"] == d["key"]:
        hits = [i for i in ids if i.replace(".", "_") == d["key"] and "." in i]
        if hits:
            d["name"] = max(hits, key=len)
            f = OUT / f"S_{d['key']}.lean"; f.write_text(re.sub(r"^((?:private )?(?:theorem|lemma)) " + re.escape(d["key"]) + r"\b", lambda m: m[1] + " " + d["name"], f.read_text(), flags=re.M))
(OUT / "index.json").write_text(json.dumps(index, indent=1))
print(total, len(index))
