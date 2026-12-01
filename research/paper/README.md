# Preprint draft

`main.tex` + `refs.bib`. Build: `latexmk -pdf main.tex` (or upload both files to Overleaf).

**Before posting anywhere:**
1. Decide on IP. File a provisional patent first if you want one: in India, publishing before filing can destroy novelty.
   Candidate claims: entropy-coded weight streams decoded in fixed ROM read order; via-programmed ROM so a new model needs
   only a few new masks; the lane design. Ask a patent attorney.
2. Decide what code to release, and under which license. Apache-2.0 includes a patent grant to users.
3. ~~Check every bibliography entry against the real paper.~~ Done 2026-12-01 (arXiv pages, Google Patents, CNX).
4. ~~Fill every `\todo{}`.~~ Done. Set `\codeurl` at the top of `main.tex` to the public repository URL.
5. Get an arXiv endorser for cs.AR (or cs.LG) if this is your first submission.

All claims follow the wording rules in `research/review/REVIEW.md`. In particular, there is no "beats Taalas" claim:
our design point is 150 tok/s, theirs is 17,000.
