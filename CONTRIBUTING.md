# Contributing

## Flow: issue -> branch -> PR
1. Open (or pick) an issue. Technique and ablation issues state the design, the tests to write first, the arms, the
   metric and the verdict rule.
2. Branch from `main`: `feat/<n>-<slug>`, `fix/...`, `ci/...`. One topic per branch.
3. Open a PR with Summary / Math / Tests / Results / Risks / Checklist and `Part of #N` (`Closes #N` only in the PR
   that carries the results). Keep commits conventional: `feat(moe): ...`, `test: ...`, `ci: ...`, `docs: ...`.
4. Required checks must be green. Squash-merge.

Setup: `pip install -e ".[dev]"` (CPU torch: `--extra-index-url https://download.pytorch.org/whl/cpu`), then `make hooks`.
`make test` takes seconds, `make e2e` about a minute, `make check` runs what CI runs offline.

## Test first
Write the failing test, watch it fail, then implement. Pick the layer: `tests/unit` (pure math, float64 where exactness is
claimed, hypothesis for shape sweeps), `tests/integration` (tiny CPU model), `tests/e2e` (stub data to site data),
`tests/regression` (golden numbers; regenerate only with `make golden` and review the diff). Use the `f64` fixture
instead of setting the default dtype yourself.

## Never remove
Published results are immutable. Do not edit or delete anything already under `results/full`, `logs/full`, `figures/`,
`papers/` or `notebooks/`; add new files. `results/MANIFEST.sha256` lists their hashes and CI fails if a listed file
changes (new files are allowed; run `make manifest` to list them). README headings, README images and the companion
page's finding sections may not disappear either (`tools/check_no_removal.py`).

New arms live in their own module `moelab/arms/<name>.py` exposing `runs()` and `waves()`. Run names must be unique:
a reused name silently returns the old result. Never use `--force`.

## Numbers
Every number quoted in the README is registered in `docs/claims.yaml` with the results file and key behind it
(`python tools/check_numbers.py`). A loss difference counts only if |dval| > 0.09 and both seeds agree in sign; a
mechanism metric counts if it changes at least 2x on both seeds. Otherwise report "inconclusive".

## GPU spend
Estimate first: `make ablation NAME=<run>` (refuses a used name, in the repo or, if Modal is logged in, on the Modal volume, or an
estimate above the cap). Only the owner runs the Modal workflow.

## Keep the repo public-safe
No secrets, no local absolute paths, no private model or project details, and no AI-attribution
in commits or PRs (the `commit-msg` hook and the `guards` workflow reject it: an AI named as author or helper, the tools'
signature lines, or an AI in a `Co-authored-by` trailer; a human co-author and a plain mention of a tool pass).
Third-party GitHub actions are pinned to commit SHAs and updated by Dependabot pull requests.
