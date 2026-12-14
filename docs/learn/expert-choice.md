# Expert-choice routing

*Study [#11](https://github.com/sourav-dhar/moe-lab/issues/11). Part of the [technique guide](README.md). Needs [what an MoE layer is](00-what-is-an-moe-layer.md) and [load balancing](02-load-balancing.md).*

*Status: results are in (see the end of "What we measured here"). The pass rule that decides the verdicts is stricter than the page's "Win" sentence ("within noise or better than the matching control"); the pass rule decides, and the pre-registration text below is kept as it was written.*

## Intuition

In normal (token-choice) routing every order picks its cooks, and a popular cook can get buried while others stand idle. Expert choice flips the question: **every cook looks at the whole pile of orders and takes the best few for him.** Each cook takes exactly the same number of orders, so nobody is idle and nobody is overloaded, with no balancing loss at all.

The catch is what you give up. Some orders may be taken by no cook (they only go along the residual stream), some by three. And in a language model the "pile of orders" is a batch that contains *later words of the same sentence*: a cook choosing among them peeks at the future.

## Mechanism

1. **Score.** The router gives every (token, expert) pair a score, as usual.
2. **Each expert picks.** Expert $`e`$ takes the $`c`$ tokens with the highest score in its column, where $`c=\lceil Nk/E\cdot\text{cf}\rceil`$ for $`N`$ tokens in the micro-batch and $`k`$ the *average* number of experts per token. Ties go to the lower token index (a stable sort) so the rule is deterministic.
3. **Gate.** The gate weight of a picked pair is its raw router score times `route_scale`, with no renormalisation.
4. **Combine.** A token's output is the sum over the experts that picked it. A token with zero experts keeps only the residual (and the shared expert, if any).

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/expert-choice-matrix-dark.svg"><img src="figures/expert-choice-matrix-light.svg" alt="Six tokens and three experts. Token choice lets each row keep two experts and the loads come out 4, 6, 2; expert choice lets each column keep four tokens and every expert gets 4, while the number of experts per token varies from 1 to 3." width="100%"></picture>

**Causality.** The training path looks at the whole micro-batch, so it is non-causal. Evaluation uses token-choice top-$`k`$ of the same scores with the same raw gate weights, so the loss we report is causal; it is not what the router was trained on, and `moelab/ec_study.py` measures the gap.

### When it helps, when it fails

Perfect balance, no dead experts, variable compute per token. Failure modes: tokens with zero experts, information leaking across the batch in training (so the train and evaluation routing differ), and a train-evaluation mismatch that the causal fallback must absorb. Expert Threshold Routing (cited in the issue) is the proposed causal fix; the handbook quotes 2.844 against about 2.89 for threshold over token choice in one 575M study (quoted, not reproduced here).

## Math

Scores $`S\in\mathbb{R}^{N\times E}`$, capacity factor $`\text{cf}`$ (`ec_capacity`):

$$c=\min\!\Big(N,\ \max\big(1,\lceil Nk\,\text{cf}/E\rceil\big)\Big),\qquad \mathcal{T}_e=\operatorname{top}_c\{S_{te}\}_{t=1}^{N},\qquad y_t=\sum_{e:\,t\in\mathcal{T}_e}\gamma\,S_{te}\,E_e(x_t)$$

Every expert receives exactly $`|\mathcal{T}_e|=c`$ tokens, so the load is perfectly even by construction and $`\text{MaxVio}=0`$. The total number of (token, expert) pairs is $`Ec\approx Nk\,\text{cf}`$, so a token gets $`k\,\text{cf}`$ experts on average, but a given token can get anywhere from 0 to $`E`$. The selection is not differentiable; the router learns through the weight $`S_{te}`$.

## Worked example

Six tokens, three experts, $`k=2`$, so $`c=\lceil6\cdot2/3\rceil=4`$ (verified by the test with the repo's `expert_choice_select`). Scores per token over the experts: $`[.9,.06,.04],[.8,.12,.08],[.7,.2,.1],[.6,.3,.1],[.2,.5,.3],[.1,.2,.7]`$.

- **Expert choice.** Expert 0 takes tokens 0, 1, 2, 3; expert 1 takes tokens 4, 3, 2, 5; expert 2 takes tokens 5, 4, 2, 3. No pick here depends on a tie-break: the equal scores (0.2 for expert 1's last two places, 0.1 for expert 2's) all lie inside the top 4. (When scores do tie, `torch.topk` does not promise an order, which is why the repo fixes a stable-sort rule.) Every expert has exactly 4 tokens. Experts per token: $`[1,1,3,3,2,2]`$: tokens 0 and 1 get one expert each, tokens 2 and 3 get three.
- **Token choice, same scores, top-2 per row.** The loads are $`[4,6,2]`$ whichever way ties are broken: expert 1 gets 6 tokens and expert 2 only 2. Every token gets exactly 2 experts.

## What we measured here

**What you can take away today:** the mechanism, its exact load balance and the tie rule are tested on small examples. On eight 30M-token runs (two seeds each) the selection effect on loss is *inconclusive* at both capacity factors (lower than the matched raw-gate control on both seeds, but every difference is under 0.09), the raw-gate convention alone *loses* against renormalised gates, and the balance is perfect on the training path by construction; the train-evaluation mismatch and the balance of the deployed router were **not measured** (no checkpoint evaluation was run).

**Run: eight training runs, results at the end of this section ([issue #11](https://github.com/sourav-dhar/moe-lab/issues/11) stays open for the measurements that were not run).** The code and tests are in the repository. The rest of this section up to *How to read the result* is the pre-registration that was written before any run; it is kept as it was.

Arms `ec-cf1` and `ec-cf2` (capacity factor 1 and 2) with seeds 0 and 1 (`-s1`), 30M tokens: fields `router='expert_choice'` and `ec_capacity` (capacity factor 2 doubles the expert compute per token), softmax scores, no balance loss.

**Not the same recipe as the baselines.** Expert choice uses the raw softmax score of each pair as the gate (`norm_topk` is ignored; the arms store `norm_topk=False`). The softmax baselines `bal-aux-1e-3(-s1)` renormalise the kept scores to sum to 1 per token, so over 64 experts their FFN output is several times larger than a raw-gate model's. The comparison is therefore not only "expert choice against token choice". Two control waves (`ec-ctl`) separate the effects: `ec-ctl-k8` (token choice top-8, softmax and aux 1e-3, raw gates, two seeds) for `ec-cf1`, and `ec-ctl-k16` (the same at top-16, with expert-activation recompute and a chunked LM head, two seeds) as the compute-matched control for `ec-cf2`. The gate-convention effect alone is `ec-ctl-k8` against `bal-aux-1e-3`.

The train-evaluation mismatch is measured by `moelab/ec_study.py`: `leak_fraction` (how many early tokens change experts when only later tokens change: 0 on the evaluation path), `route_mismatch` (overlap of the two selections, tokens with zero experts, the evaluation path's own MaxVio and dead experts, output difference) and `loss_gap` (causal loss next to the leaky one). The training log gains `zero_tok`, the share of tokens with no expert. The headline is the causal evaluation (what `val` already is), the leaky evaluation only a footnote. The serving-study router `serve_route` renormalises gates and refuses expert-choice models. Not supported: expert-parallel layers (`EPMoE` refuses the router), balance losses, capacity drop and group limits (balance is by construction); the selection scope is the whole micro-batch.

**How to read the result.** Win: causal val within noise or better than the matching raw-gate control (`ec-ctl-k8` for cf1, `ec-ctl-k16` for cf2) and tokens with zero experts reported. Loss: causal val worse by more than 0.09 on both seeds. Inconclusive: the leaky evaluation looks good but the causal one does not separate. The pass rule applies as everywhere: a loss counts only if $`|\Delta\text{val}|>0.09`$ on both seeds; a mechanism metric must change 2x on both seeds; anything else is *inconclusive*.

**Result.** The README section [Expert-choice routing (#11)](../../README.md#expert-choice-routing-11) has every number; in short, under the pass rule above:

- **Selection effect, capacity factor 1 (`ec-cf1` against `ec-ctl-k8`): inconclusive.** Δval -0.032 / -0.076: lower on both seeds, both under 0.09. The *Win* sentence above ("within noise or better than the matching control") is looser than the pass rule that ends this paragraph; the pass rule is the stricter one and decides, so the word is *inconclusive*, not *win*.
- **Selection effect, capacity factor 2 (`ec-cf2` against the compute-matched `ec-ctl-k16`): inconclusive.** Δval -0.067 / -0.018, both under 0.09.
- **Gate convention alone (`ec-ctl-k8` against `bal-aux-1e-3`): loses.** Δval +0.230 / +0.093; the second seed clears 0.09 by 0.003. Raw gates cost loss against renormalised gates in this recipe, which is why the unmatched comparisons against `bal-bias` (+0.231 / +0.147 and +0.118 / +0.175) cannot be credited to the router.
- **Mechanism: met by construction.** MaxVio on the training path is 0.000 for every expert-choice run, against 0.852 / 0.860 for `ec-ctl-k8` and 0.763 / 0.540 for `ec-ctl-k16`; no run has dead experts at the last log (the token-choice controls had up to 174 early in training, none at the end); tokens with no expert are 0.013% / 0.085% of tokens for `ec-cf1` and about zero for `ec-cf2` (`zero_tok`, training path). The balance of the router that serves (token-choice evaluation) was not measured.
- **Not run:** `route_mismatch`, `loss_gap` and `leak_fraction` (they need the checkpoints and a GPU evaluation). Descriptively, validation minus final training loss is 0.071 / 0.081 for `ec-cf1` and 0.138 / 0.135 for `ec-cf2` against about 0.055 for the controls, which is what a train-evaluation mismatch would produce, but it is not a measurement of one.
- Speed, memory and cost are facts about these runs (different Modal workspaces, no same-host A/B): `ec-cf1` 184,083 / 182,679 tokens/s against 127,334 / 120,893 for `ec-ctl-k8`; the eight runs cost \$2.73 as logged (Modal billing is the source of truth). One recipe, two seeds, a seed noise of 0.029 per run.

## Common mistakes

1. **Reporting the leaky number.** The training-path selection uses later tokens; only the token-choice evaluation is causal.
2. **Comparing against a renormalised baseline and crediting the router.** Raw gates change the layer's output scale; use the `ec-ctl` controls.
3. **Forgetting that some tokens get no expert.** They are carried by the residual alone; `zero_tok` says how many.
4. **Expecting a fixed top-$`k`$ per token.** $`k`$ is an *average*; individual tokens get 0 to $`E`$.
5. **Relying on `torch.topk` ties.** Equal scores have no guaranteed order; the repo uses a stable sort.

## Where it is in the code

[`moelab/moe.py`](../../moelab/moe.py): `ec_capacity`, `expert_choice_select` (a stable sort per column), `MoE.ec_assign` (token, expert, weight triples, exactly $`c`$ per expert) and `MoE._ec_active` (training path versus causal evaluation); `MoECfg` fields `router='expert_choice'`, `ec_capacity`. [`moelab/ec_study.py`](../../moelab/ec_study.py): the mismatch measurements. [`moelab/arms/expert_choice.py`](../../moelab/arms/expert_choice.py): the arms. Examples: [`tools/learn_examples.py`](../../tools/learn_examples.py) (`expert_choice`), checked by `tests/unit/test_learn_examples.py`.

**Glossary links:** [Expert-choice routing](../GLOSSARY.md#expert-choice-routing) · [Load balancing](../GLOSSARY.md#load-balancing) · [Raw vs renormalised gates](../GLOSSARY.md#raw-vs-renormalised-gates) · [Expert load](../GLOSSARY.md#expert-load) · [MaxVio](../GLOSSARY.md#maxvio) · [Top-k](../GLOSSARY.md#top-k)

## Read further

- Expert Choice [2202.09368](https://arxiv.org/abs/2202.09368) sections 3.1 and 7; Expert Threshold Routing [2603.11535](https://arxiv.org/abs/2603.11535); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.2; digest [`02_router_routing_balancing.md`](../../references/hf-moe-blogpost-digest/02_router_routing_balancing.md). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
