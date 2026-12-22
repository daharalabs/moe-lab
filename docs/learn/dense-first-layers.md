# Dense-first layers and layer placement

*Study [#19](https://github.com/daharalabs/moe-lab/issues/19). Part of the [technique guide](README.md).*

## The idea in one paragraph

Models like DeepSeek-V3 (first 3 layers dense) and Kimi (first 1) keep the earliest layers dense and make the rest MoE. The reasons offered are fewer all-to-alls and easier early balance, but the evidence is thin. This study tests it by choosing which layers are MoE.

## How it works

`ModelCfg.moe_layers` is a tuple of layer indices that use MoE (empty means all); that field exists in `moelab/model.py`, so the arms are config-only. Planned arms: `df-0` (all MoE), `df-1` (layer 0 dense), `df-3` (layers 0 to 2 dense), `df-alt` (alternate). Active parameters should be equal across arms (a test), so a dense layer's FFN width must compensate; the exact sizing is a design decision in the arms PR.

Example: a 12-layer model with `moe_layers=(1,…,11)` has 11 MoE layers and 1 dense layer.

## Why it might help and when it fails

Handbook 3.5: Ling's 60-layer models saw 1 to 3 dense-first layers barely change efficiency; the balance argument is weakly evidenced (DeepSeekMoE saw the first layer balance converge slower; Motif 3 still saw the first MoE layers balance worst). Counter-evidence: an image MoE diverged without 3 leading dense layers. The handbook's advice: do not count on dense layers to fix early balance.

## What moe-lab tests

4 arms × 2 seeds, about USD 3.2. Fields `moe_layers`. Metrics: val, per-layer MaxVio. Study [#19](https://github.com/daharalabs/moe-lab/issues/19).

## How to read the result

Win: a dense-first arm beats all-MoE by more than 0.09 on both seeds, or has per-layer MaxVio lower by at least 2x in the first MoE layer. Loss/inconclusive: the usual differences (digest: 'barely changed') would be under the pass rule.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Results in [PR #46](https://github.com/daharalabs/moe-lab/pull/46)** (open, not merged). Inconclusive: lower val on both seeds but below the 0.09 threshold on at least one. Seed wave (pre-registered, 5 seeds): first layer dense is -0.088 [-0.125, -0.051] against bal-bias-seq, an effect (lower loss); first 3 dense is +0.009 [-0.087, +0.106], inconclusive; `df-alt` not run. Details are in the PR's results comment.

## Read further

- DeepSeek-V3 [2412.19437](https://arxiv.org/abs/2412.19437) (first 3 layers dense); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.5; digest [`03_experts_layout_training.md`](../../references/hf-moe-blogpost-digest/03_experts_layout_training.md). Papers: [`papers/deepseek/INDEX.md`](../../papers/deepseek/INDEX.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
