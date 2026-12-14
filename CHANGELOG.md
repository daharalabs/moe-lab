# Changelog

All notable changes. Published results under `results/full`, `logs/full` and `figures/` are never edited; new work adds new files.

## Unreleased

- Public-model registry (#75), code and CPU tests only (no run on the real weights yet): Qwen1.5-MoE-A2.7B (`qwen2_moe`) and DeepSeek-V2-Lite (`deepseek_v2`) in `moelab/hf_moe.py`, the study stages in `moelab/public_study.py`, `tools/modal_public.py` takes `MOELAB_PUBLIC_TAG` / `MOELAB_BATCH` / `MOELAB_TIMEOUT`; new `hidden_layers` key in the study header.
- ReMoE and Soft MoE (#15), code and tests only (no runs yet): `router='relu'` (ReLU gates, load-balancing refined L1 regulariser, adaptive coefficient in `GPT.update_bias`, fields `relu_lambda0`, `relu_alpha`, `relu_lb`; new log keys `sparsity`, `active_mean`, `relu_lambda` only for ReLU runs; rejected by EP, serving study and monitoring), arms `rt-relu`/`rt-relu-s1`, `moelab/softmoe.py` (reference Soft MoE with a causality-leak test and a prefix-restricted diagnostic variant, no training arm). Tests: `tests/unit/test_soft_moe.py`, `tests/unit/test_relu_routing.py`.
- Monitoring metrics (issue #23, code): `moelab/metrics.py` (pure formulas), `moelab/monitoring.py` (device-side collector, eval-time probes), config flags `monitor`, `monitor_ranks`, `monitor_nodes`, `nonfinite_guard` (all off by default: training is bit-identical and the log schema unchanged; new keys only when on), arms `mon-ref` and `mon-forced-even` (not run), `analysis.ep_sim` now calls `metrics.greedy_placement` (same result). Tests: `tests/unit/test_monitoring_metrics.py`, `tests/unit/test_monitoring.py`.
- Expert-choice routing (#11), code and tests only (no runs yet): `router='expert_choice'`, `ec_capacity`, arms `ec-cf1`/`ec-cf2` (two seeds each), `moelab/ec_study.py` (train/eval mismatch, leak fraction, leaky-vs-causal loss gap), `zero_tok` in the training log (new key; old results unaffected).
- Mixture-of-Depths (#14, not run yet): `moelab/mod.py` and `ModelCfg.mod_capacity` / `mod_every` / `mod_eval`. Top-k capacity routing in training; a causal predictor or score threshold at evaluation, with the non-causal top-k kept as a reference so the train/eval mismatch is measured (`evals['mod']`, `evaluate_mod`). Arms `mod-c125`, `mod-moe-c125` (two seeds each) and baselines `mod-ref-dense-s1`, `mod-fm-dense`, `mod-fm-moe` (waves `mod`, `mod-refs`); `GPT.counts()['flops_per_token']` charges a MoD block for the fraction of tokens it processes. With `mod_capacity=0` (default) every existing number is unchanged. No result files yet.
- Docs: currency dollar signs escaped and inline math made unambiguous so GitHub renders them (checked with its markdown renderer; local lint in `tests/unit/test_markdown_math.py`); items not run yet are labelled "Not run yet" with their open issue (and "help wanted" where applicable) instead of "queued".
- Corrections after review: remaining 'eight conversions' wording (figure caption, learn page, architecture listing) now says seven; glossary growth-run count; local browser logs untracked.
- Test pyramid (unit, integration, e2e, regression) with a tiny `ci` profile that trains on stub token files.
- CI: lint, tests on Python 3.10-3.12, e2e job, site checks, notebook checks, guards (secrets, audit, attribution,
  results immutability, no removal), owner-only manual Modal workflow behind a cost guard.
- `results/MANIFEST.sha256`, `docs/claims.yaml` (README numbers tied to results), `tools/cost_guard.py`.
- Packaging (`pyproject.toml`, extras `dev`, `modal`, `hf`), Makefile, license, citation, contributing and security notes.
- `vocab` is now a training config key (default 50304, so every existing number is unchanged).
- `tools/export_site.py` accepts `--out FILE` and reads `MOELAB_RESULTS` / `MOELAB_LOGS`.

- Part II adds Sinkhorn routing (#12), deletion tuning on an MoE (#13) and a note on why many results are inconclusive (`tools/seed_noise.py`, `docs/phase2.json` `noise`).
- `docs/GLOSSARY.md`: a glossary of every term, metric and benchmark (112 entries, each with the formula as implemented, a worked example, how to read it and where it is used), a Glossary chapter on the companion page (`docs/glossary.js` built by `tools/make_glossary.py`, `docs/glossary-page.js`), and `tests/unit/test_glossary.py`.

- Seed wave results (pre-registered, `docs/PREREGISTRATION_seedwave.md`): 18 of 36 planned runs (seeds 2 to 4 of `bal-bias`, `bal-bias-seq`, `rt-hash`, `rt-group-g8-m4`, `df-1`, `df-3`), `results/seedwave/`, `figures/seedwave_forest.png`; the other 18 (`shared-rs1`, `shared-rs2.5`, `df-alt`, `gran-256x32`, `gran-128x64`, `rt-sinkhorn`) were not run (budget guard). README Part II "Seed wave" section, page section, `docs/phase2.json` `seedwave` block and four scoreboard rows, cost line (runs named `-s2` to `-s4` are kept out of the earlier cost and seed-noise blocks), note about Modal prices by workspace plan.
- Correction: "eight conversions" is "seven conversions" (the seam table and `moelab/experiments.py` have seven) in README, `docs/index.html`, `docs/GLOSSARY.md`, `docs/DESIGN.md` and the masthead art; the notebooks (immutable) do not say it.
- Correction: "nine growths" is "eight growths plus a no-growth control" (`stageA-cont`) in README and `docs/index.html`; `notebooks/04_growing.ipynb` has "grown nine ways" in a plot title and is left as it is.
- Correction: the run count is 122 files in `results/full` (104 in the main study plus the 18 seed-wave runs), not 102; the 7 H200 runs are unchanged; the "5 runs on an H200" limitation line now says 7.
- Correction: the no-scale conversion was not back under the dense loss within 100 steps. Seam evaluations: 4.538 (step 100), 4.482 (200), 4.420 (400) against 4.4555: it crosses between steps 200 and 400 (README, `docs/findings.js`).
- Correction: the expert-parallel shapes are small = 12 layers, 384 wide, 8 x 1,024 = 8,192 tokens per GPU; large = 8 layers, 1,024 wide, 4 x 1,024 = 4,096 tokens per GPU (README, `docs/app.js` panel titles). The files under `results/ep` keep their wording.
- Clarification: "246 of 768 dead" is the mean of the last ten logged values (last log 258, last twenty 236); "105 to 42" are last-twenty means (last logs 176 and 62).
- Correction: "2.01 distinct families per token in every k = 8 run" excludes `grow-noise` (2.18).
- Correction: expert-level MaxVio "0.37" is 0.32 on the 131k held-out tokens (mean over 12 layers of max/mean - 1, `ana_ep_up-partition.json`); the 0.37 was the mean of the last ten training-log values of the same run (the last-twenty mean, the repo's convention, is 0.50).
- Correction: "24 tests" for the whole suite is 357 collected (355 in CI's default job); 24 is `tests/test_moe.py` only.
- Correction: `logs/full` does not hold both logs for every run: 93 of the 104 main-study runs have a `.jsonl` (11 shootout runs have none) and 89 have a `.log`; the 18 seed-wave runs have a `.jsonl` and no `.log`.
- `docs/GLOSSARY.md`: the Welch interval and the seed wave are now implemented (`tools/seedwave_report.py`) and link to the pre-registration; `docs/glossary.js` regenerated.

## 0.1.0
- One Becomes Many: seven dense-to-MoE conversions, balancing study, growth study, expert analysis, expert-parallel placement.
