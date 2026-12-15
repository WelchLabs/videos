"""Date every item of mathlib's docs/overview.yaml and docs/100.yaml by the first appearance of its declaration.

    python3 -I match.py <scratch dir>     (needs out/decl_first.csv, out/decl_first_in_file.csv, out/commits.csv)
"""
import csv
import re
import sys
from collections import defaultdict

S = sys.argv[1]
first = {r["name"]: r for r in csv.DictReader(open(S + "/out/decl_first.csv"))}
commits = {r["sha"]: r for r in csv.DictReader(open(S + "/out/commits.csv"))}
by_name = defaultdict(list)                      # name -> [(date, file)]
for r in csv.DictReader(open(S + "/out/decl_first_in_file.csv")):
    by_name[r["name"]].append((r["date"], r["file"]))
file_added = {}
for c in commits.values():
    for f in filter(None, c["files_added"].split("; ")):
        file_added.setdefault(re.sub(r"^src/", "", f), c)


def lookup(decl):
    """-> (matched name, record) for the longest dotted suffix of decl that was ever declared."""
    decl = decl.strip()
    if decl.endswith(".html"):
        c = file_added.get(decl[:-5] + ".lean")
        return (decl, dict(date=c["date"], sha=c["sha"], author=c["author"], coauthors=c["coauthors"],
                           file=decl[:-5] + ".lean", subject=c["subject"])) if c else (decl, None)
    parts = decl.split(".")
    for i in range(len(parts)):
        name = ".".join(parts[i:])
        if name in first:
            return name, first[name]
    return decl, None


def people(r):
    return r["author"] + (" + " + r["coauthors"] if r["coauthors"] else "")


rows = []
area = section = None
pending = None
for line in open(S + "/overview.yaml"):
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    ind = len(line) - len(line.lstrip())
    txt = line.strip()
    if ind == 0:
        area = txt.rstrip(":")
    elif ind == 2:
        section = txt.rstrip(":")
    else:
        if pending:
            title, decl = pending, txt.strip("'\" ")
            pending = None
        else:
            m = re.match(r"""^["']?(.*?)["']?\s*:\s*(?:['"](.*?)['"])?\s*$""", txt)
            title, decl = m.group(1), m.group(2)
            if decl is None:
                pending = title
                continue
        name, r = lookup(decl)
        rows.append(dict(area=area, section=section, title=title, decl=decl, matched=name if r else "",
                         exact=int(bool(r) and name == decl.strip()),
                         date=r["date"] if r else "", author=r["author"] if r else "",
                         coauthors=r["coauthors"] if r else "", file=r["file"] if r else "",
                         sha=r["sha"] if r else "", subject=r["subject"] if r else ""))
with open(S + "/out/overview_dated.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "overview items;", sum(1 for r in rows if not r["date"]), "undated")
for r in rows:
    print(f'{r["date"] or "   ????   "} {"=" if r["exact"] else "~"} {r["area"][:10]:10} | {r["title"][:45]:45} | '
          f'{r["matched"][:30]:30} | {r["author"][:20]}')
