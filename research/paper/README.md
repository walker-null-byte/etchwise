# Preprint draft

`main.tex` + `refs.bib`. Build: `tectonic -X compile main.tex` (or `latexmk -pdf main.tex`). arXiv upload: `bash make_arxiv.sh`.

**Before posting anywhere:**
1. ~~Decide on IP.~~ Decided 2026-12-02: publish without a patent filing (publication makes the ideas prior art).
   Candidate claims: entropy-coded weight streams decoded in fixed ROM read order; via-programmed ROM so a new model needs
   only a few new masks; the lane design. Ask a patent attorney.
2. ~~License.~~ Whole repository under PolyForm Noncommercial 1.0.0 (`LICENSE`); commercial use by separate license.
   The paper itself: arXiv's non-exclusive distribution license (keeps all other rights with the author).
3. ~~Check every bibliography entry against the real paper.~~ Done 2026-12-01 (arXiv pages, Google Patents, CNX).
4. ~~Fill every `\todo{}`.~~ Done. Set `\codeurl` at the top of `main.tex` to the public repository URL.
5. Get an arXiv endorser for cs.AR (or cs.LG) if this is your first submission.

All claims follow the wording rules in `research/review/REVIEW.md`. In particular, there is no "beats Taalas" claim:
our design point is 150 tok/s, theirs is 17,000.
