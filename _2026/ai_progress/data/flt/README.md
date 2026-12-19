# Excerpts from anthropics/fermats-last-theorem

Proof files (`P2M/Sol/S_*.lean`) from https://github.com/anthropics/fermats-last-theorem, Copyright 2026 Anthropic, PBC,
Apache License 2.0 (see LICENSE and NOTICE, copied from that repository). Downloaded 2026-12-18 with `fetch.py`, for the
scrolling code in `p85.py`.

**These files are modified** and will not compile:
- every `attribute [...]` line is removed (about 120 machine-generated lines per file, thousands of characters each),
- so are the pipeline lines (`p2m_...`, `import P2M.Util`, `namespace P2MW...`), and repeated blank lines,
- each file's `theorem solution` is renamed to the theorem it proves (the name its statement file gives it).

`index.json` lists them in the order fetched: name, path in the repository, lines kept, and depth below
`fermat_last_theorem`.

`comparator/` holds `verification/comparator/Challenge.lean`, `Solution.lean` and `config.json` from the same repository,
unmodified: the trusted statement, the solution that cites the proof, and comparator's settings.

`flt_top.json` is the proof terms of the top three theorems (`FLT_for_comparator`, `fermat_last_theorem`,
`FLT.fermatLastTheorem`), written by `FltTop.lean` on 2026-12-18 with Lean 4.37.0-rc2 and its Mathlib (the repository pins
Lean 4.33.1, so its own terms may differ in detail). `FltTop.lean` copies those three theorems and replaces everything
below them with one axiom, `FreyPackage.fermatLastTheoremFor_of_five_le`.
