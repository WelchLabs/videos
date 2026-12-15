"""One pass over mathlib's history: per-commit info and the first appearance of every declaration name.

    python3 -I scan.py <repo> <outdir>
"""
import csv
import re
import subprocess
import sys

repo, out = sys.argv[1], sys.argv[2]
DECL = re.compile(
    r"^\+\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|meta|mutual|local|@\[[^\]]*\])\s+)*"
    r"(theorem|lemma|def|definition|structure|class|inductive|instance|abbreviation|constant|axiom|notation)\s+"
    r"([^\s:({\[⦃|]+)")
COAUTH = re.compile(r"co-authored-by:\s*([^<\n]+)", re.I)

p = subprocess.Popen(
    ["git", "-C", repo, "log", "--reverse", "-p", "-M", "--date=short",
     "--format=%x01%H%x02%ad%x02%an%x02%s%x02%b%x03", "--", "*.lean"],
    stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")

commits = []          # sha, date, author, coauthors, subject, files_added, files_touched, plus, minus
first = {}            # (name) -> dict   (first appearance of a bare name anywhere)
first_in_file = {}    # (name, file) -> date
cur = None
cur_file = None
header = None
in_header = False
buf = []


def close():
    if cur:
        commits.append(cur)


for line in p.stdout:
    if line.startswith("\x01"):
        close()
        in_header = True
        buf = [line[1:]]
        if "\x03" in line:
            in_header = False
        else:
            continue
    elif in_header:
        buf.append(line)
        if "\x03" not in line:
            continue
        in_header = False
    else:
        buf = None
    if buf is not None:
        sha, d, an, subj, body = "".join(buf).split("\x03")[0].split("\x02", 4)
        co = sorted({c.strip() for c in COAUTH.findall(body)})
        cur = dict(sha=sha, date=d, author=an, coauthors="; ".join(co), subject=subj,
                   mentions_buzzard=int("buzzard" in (an + body + subj).lower() or "kbuzzard" in body.lower()),
                   files_added=[], files_touched=0, plus=0, minus=0)
        cur_file = None
        continue
    if cur is None:
        continue
    if line.startswith("diff --git "):
        cur_file = line.rstrip("\n").split(" b/", 1)[-1]
        cur["files_touched"] += 1
        new_file = False
    elif line.startswith("new file mode"):
        cur["files_added"].append(cur_file)
    elif line.startswith("+++") or line.startswith("---"):
        pass
    elif line.startswith("+"):
        cur["plus"] += 1
        m = DECL.match(line)
        if m:
            kind, name = m.group(1), m.group(2)
            if name not in first:
                first[name] = dict(name=name, kind=kind, date=cur["date"], sha=cur["sha"][:10], author=cur["author"],
                                   coauthors=cur["coauthors"], file=cur_file, subject=cur["subject"])
            first_in_file.setdefault((name, cur_file), cur["date"])
    elif line.startswith("-"):
        cur["minus"] += 1
close()

with open(out + "/commits.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sha", "date", "author", "coauthors", "mentions_buzzard", "plus", "minus", "files_touched",
                "files_added", "subject"])
    for c in commits:
        w.writerow([c["sha"][:10], c["date"], c["author"], c["coauthors"], c["mentions_buzzard"], c["plus"],
                    c["minus"], c["files_touched"], "; ".join(c["files_added"]), c["subject"]])
with open(out + "/decl_first.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["name", "kind", "date", "sha", "author", "coauthors", "file", "subject"])
    w.writeheader()
    for r in first.values():
        w.writerow(r)
with open(out + "/decl_first_in_file.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["name", "file", "date"])
    for (n, fl), d in first_in_file.items():
        w.writerow([n, fl, d])
print(len(commits), "commits;", len(first), "declaration names")
