# Expert-choice routing

*Study [#11](https://github.com/sourav-dhar/moe-lab/issues/11). Part of the [technique guide](README.md).*

## The idea in one paragraph

Normal (token-choice) routing lets each token pick its experts, and load can end up uneven. Expert-choice flips it: each expert looks at all tokens in the batch and takes its best few. Every expert gets exactly the same number of tokens, so no balancing loss is needed. The catch is that some tokens may be picked by no expert, some by many, and in a language model an expert choosing among tokens of the same sequence peeks at the future.

## How it works

With $N$ tokens, $E$ experts and an average of $`k`$ experts per token, each expert takes $c=Nk/E$ tokens.

Worked example (verified), 6 tokens, 3 experts, $k=2$, so $c=4$. Scores per token over experts: [.9,.05,.05], [.8,.1,.1], [.7,.2,.1], [.6,.3,.1], [.2,.5,.3], [.1,.2,.7]. Ties go to the lower token index (this decides expert 2: tokens 1, 2 and 3 all score 0.1 for the last two places, so it takes 1 and 2); `torch.topk` does not guarantee an order for equal scores, so the study must fix a rule like this explicitly. Expert 0 takes tokens 0 to 3, expert 1 takes tokens 4, 3, 2, 5, expert 2 takes 5, 4, 1, 2. Experts per token: $[1,2,3,2,2,2]$: token 0 gets one expert, token 2 gets three. All three experts have exactly 4 tokens.

Causality: the training path looks at the whole micro-batch (non-causal); the evaluation path is token-choice top-$`k`$ of the same scores with the same raw gate weights, so the loss we report is causal. In code (`moelab/moe.py`) the training path is `expert_choice_select` (a stable sort, so ties go to the lower token index) and `MoE.ec_assign`; a token with no expert gets only the residual (and the shared expert, if any). Gate weights are the raw router scores times `route_scale`, with no renormalisation, on both paths.

## Why it might help and when it fails

Perfect balance and no dead experts; variable compute per token. Failure modes: tokens with zero experts, information leaking across the batch in training (so the train/eval routing differ), and a train-eval mismatch that the causal fallback must absorb. Expert Threshold Routing (cited in the issue) is the proposed causal fix; the handbook quotes 2.844 against about 2.89 for threshold over token choice in one 575M study.

## What moe-lab tests

Arms `ec-cf1`, `ec-cf2` (capacity factor 1 and 2) with seeds 0 and 1 (`-s1`), 30M tokens. Fields `router='expert_choice'`, `ec_capacity` (c = ceil(N·top_k/E·ec_capacity) tokens per expert, N = tokens of the micro-batch; capacity factor 2 doubles the expert compute per token). Softmax scores, no balance loss.

**Not the same recipe as the baselines.** Expert choice uses the raw softmax score of each (token, expert) pair as the gate (`norm_topk` is ignored; the arms store `norm_topk=False`). The softmax baselines `bal-aux-1e-3(-s1)` renormalise the kept scores to sum to 1 per token, so over 64 experts their FFN output is several times larger than a raw-gate model's. So the comparison is not only "expert choice vs token choice". Two control waves (`ec-ctl`) separate the effects: `ec-ctl-k8` (token choice top-8, softmax + aux 1e-3, raw gates, two seeds) for `ec-cf1`, and `ec-ctl-k16` (the same at top-16, with expert-activation recompute and a chunked LM head as the granularity arms use for k of 16 or more, two seeds) as the compute-matched control for `ec-cf2`. The gate-convention effect alone is `ec-ctl-k8` against `bal-aux-1e-3`.

The train/eval mismatch is measured by `moelab/ec_study.py`: `leak_fraction` (how many early tokens change experts when only later tokens change: 0 on the eval path), `route_mismatch` (overlap of the two selections, tokens with zero experts, the eval path's own MaxVio and dead experts, output difference) and `loss_gap` (causal loss next to the leaky one). The training log gains `zero_tok`, the share of tokens with no expert. Headline = causal eval (what `val` already is), leaky eval only as a footnote. The serving-study router `serve_route` renormalises gates and refuses expert-choice models. Study [#11](https://github.com/sourav-dhar/moe-lab/issues/11).

## How to read the result

Win: causal val within noise or better than the matching raw-gate control (`ec-ctl-k8` for cf1, `ec-ctl-k16` for cf2) and tokens with zero experts reported. Loss: causal val worse by more than 0.09 on both seeds. Inconclusive: the leaky eval looks good but the causal one does not separate.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Code and tests are in; the runs are not done yet ([open issue #11](https://github.com/sourav-dhar/moe-lab/issues/11)).** This page is the pre-registration of what will be tested. Not supported: expert-parallel layers (`EPMoE` refuses the router), balance losses, capacity drop and group limits (balance is by construction); the selection scope is the whole micro-batch.

## Read further

- Expert Choice [2202.09368](https://arxiv.org/abs/2202.09368) sections 3.1 and 7; Expert Threshold Routing [2603.11535](https://arxiv.org/abs/2603.11535); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.2; digest [`02_router_routing_balancing.md`](../../references/hf-moe-blogpost-digest/02_router_routing_balancing.md). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
