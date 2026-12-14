# Load balancing: auxiliary loss versus bias

*Primer. Needs [what an MoE layer is](00-what-is-an-moe-layer.md) and [router scoring](01-router-scoring.md). Parts: Intuition, Mechanism, Math, Worked example, What we measured here, Common mistakes, Where it is in the code.*

## Intuition

A new restaurant opens, and the head waiter starts sending orders to whichever cooks seem good. The cooks who get orders practise, so they get better; the waiter sees they are better and sends them even more. The cooks who got no orders never practise and fall behind. This is a **rich-get-richer loop**, and in an MoE it ends in *collapse*: a few experts do all the work and the rest are *dead* (they receive no tokens). The model has paid for 64 experts and uses a handful.

There are two standard cures. One is a **fine**: add a penalty to the training loss whenever the work is uneven (the *auxiliary loss*). The other is a **thumb on the scale**: after each step, make over-used cooks a little less attractive and under-used cooks a little more attractive when the waiter *chooses* (the *bias* method, also called auxiliary-loss-free). The fine changes what the model is trained to do; the thumb on the scale changes only who gets chosen.

## Mechanism

Each step the layer counts how many tokens each expert received, then one of the cures acts on the counts.

<picture><source media="(prefers-color-scheme: dark)" srcset="figures/balancing-two-cures-dark.svg"><img src="figures/balancing-two-cures-light.svg" alt="Four experts with loads 40, 30, 20 and 10 tokens and mean 25, so MaxVio is 0.6; an auxiliary loss equal to 1.2 adds a penalty to the loss, and a bias nudge of minus 0.001, minus 0.001, plus 0.001, plus 0.001 changes only which experts are selected." width="100%"></picture>

1. **Count.** $`T_i`$ tokens went to expert $`i`$. The yardstick used everywhere in this repo is $`\text{MaxVio}=(\max_iT_i-\bar T)/\bar T`$: 0 is perfectly even, $`E-1`$ is everything on one expert.
2. **Cure 1, the auxiliary loss.** Add $`L_{aux}=\alpha\,E\sum_if_iP_i`$ to the loss. $`f_i`$ is the share of assignments expert $`i`$ got (a count, no gradient), $`P_i`$ the mean router probability for it (a differentiable number). A busy expert with a high probability makes the sum large, and the gradient lowers that probability.
3. **Cure 2, the bias.** Keep a per-expert bias $`b_i`$ in the *selection* score. After each step, $`b_i\leftarrow b_i+u\cdot\text{sign}(\bar T-T_i)`$: under-used experts get a boost, over-used ones a penalty. The bias does not enter the weights, so the language loss never sees it.
4. **Mind the scope.** Counting over one micro-batch, one sequence or many micro-batches changes what "even" means; see [global-batch balancing](global-batch-balancing.md). The other balancers ([quantile, Sinkhorn, hash, expert choice](balancer-shootout.md)) are separate pages.

### When it helps, when it fails

Balance is a speed problem before a quality problem: dead experts waste capacity and an uneven load slows expert-parallel training. The cures fail in their own ways: an auxiliary loss pulls on the language-modelling objective (too strong costs quality), and a bias with too large a step over-steers. The handbook adds that the right bias step depends on the number of experts: 1e-3 gets coarse above 128 experts (digest 02, section 3.3).

## Math

Let $`E`$ be the number of experts, $`k`$ experts per token, $`N`$ tokens, $`T_i`$ the tokens sent to expert $`i`$, $`f_i=T_i/(Nk)`$ (so $`\sum_if_i=1`$) and $`P_i`$ the mean probability the router gives expert $`i`$ (also summing to one).

$$L_{aux}=\alpha\,E\sum_{i=1}^{E}f_iP_i\qquad \text{MaxVio}=\frac{\max_iT_i-\bar T}{\bar T}\qquad b_i\leftarrow b_i+u\,\operatorname{sign}(\bar T-T_i)$$

**Why $`E\sum f_iP_i`$.** With $`f`$ and $`P`$ both uniform each of the $`E`$ terms is $`1/E^2`$, the sum is $`1/E`$ and the loss is exactly $`\alpha`$; with everything on one expert ($`f`$ and $`P`$ both one-hot) it reaches $`\alpha E`$. Because $`f_i`$ carries no gradient, the gradient of the loss with respect to $`P_i`$ is $`\alpha E f_i`$: the busiest expert's probability is pushed down hardest.

**Why a sign step.** $`\operatorname{sign}`$ gives every expert the same size of nudge, $`\pm u`$, whatever the size of its imbalance; `bias_update='linear'` scales the nudge by the relative error instead.

## Worked example

All verified by the test from `moelab.metrics.maxvio` and the Switch-loss definition.

**Measuring.** $`E=4`$, loads $`T=[40,30,20,10]`$: mean 25, $`\text{MaxVio}=(40-25)/25=0.6`$.

**The fine.** With $`f=P=[0.4,0.3,0.2,0.1]`$, $`E\sum f_iP_i=1.2`$; uniform gives 1.0; total collapse with $`f=[1,0,0,0]`$ and $`P=[0.7,0.1,0.1,0.1]`$ gives 2.8. The gradient on $`P`$ (with $`\alpha=1`$) is $`E f=[1.6,1.2,0.8,0.4]`$: the busiest expert's probability is pushed down four times as hard as the idlest one's.

**The thumb on the scale.** One bias step with $`u=0.001`$ moves the four biases by $`[-0.001,-0.001,+0.001,+0.001]`$ (the two experts above the mean go down, the two below go up).

**The bias loop on a skewed router** (a toy: one top-1 layer of 4 experts, 256 fixed tokens whose first feature favours experts 0 and 1; sign bias with $`u=0.01`$, run through the repo's `MoE.route` and `MoE.update_bias`):

| step | loads (tokens per expert) | MaxVio |
|---|---|--:|
| 0 | 159, 88, 2, 7 | 1.484 |
| 10 | 128, 65, 36, 27 | 1.000 |
| 50 | 69, 57, 64, 66 | 0.078 |

The two nearly dead experts (2 and 7 tokens) were brought back into use without touching the loss. After 50 steps the biases are $`[-0.22,-0.09,+0.13,+0.24]`$.

## What we measured here

All from `results/full/run_*.json`, 30M tokens, one seed unless stated (README section 3, Part II).

- **No balancing:** 246 of 768 experts dead on average over the last 10% of training, and 47,650 tokens/s against 103,028 (`bal-bias-seq`) and 137,185 (`bal-aux`) when balanced. Yet the loss (4.6670, `bal-none`) stayed within the seed noise of the balanced runs. Imbalance cost speed before it cost quality, at this size.
- **Over-steering:** bias step $`10^{-2}`$ with the sequence loss (`bal-bias-fast`, 4.7899) against the matched `bal-bias-seq` at $`10^{-3}`$ (4.6569): +0.133, one seed (above 0.09, but one seed is not a verdict). Against `bal-bias`, which has no sequence loss (4.6067), the gap is +0.183.
- **Auxiliary-loss strength:** $`\alpha=0.1`$ gave 4.7187, $`\alpha=0.01`$ 4.7074, $`\alpha=0.001`$ 4.6393 (one seed each): the gaps between them are all under 0.09, so *inconclusive*; the direction (a stronger fine costs loss) is suggestive only.
- **The bias recipe with a sequence loss** (`bal-bias-seq`, the DeepSeek-V3 recipe): 4.6569, MaxVio 0.39 on the section 3 average; more balancers, with two seeds, are in the [balancer shootout](balancer-shootout.md).
- **Seed wave and other scopes:** [global-batch balancing](global-batch-balancing.md), [group-limited routing](group-limited-routing.md).

## Common mistakes

1. **Reading the auxiliary-loss value instead of the load.** A flat router can show a perfect aux loss with a skewed load; read MaxVio and dead experts (handbook 3.3).
2. **Tuning the aux weight like any other loss weight.** A fine that is too strong may degrade the language loss (the three runs above point that way but do not show it).
3. **Expecting the bias to be learned.** It is a controller updated after each step, with no gradient.
4. **Judging balance on one micro-batch.** Batch-scope balance can hide experts that single sequences barely use, and the reverse ([global-batch balancing](global-batch-balancing.md)).
5. **Assuming balanced means useful.** Even load says nothing about whether experts specialise.

## Where it is in the code

`MoECfg` fields `balance` (`none`, `aux`, `bias`), `aux_alpha`, `aux_scope`, `seq_aux`, `bias_gamma`, `bias_update`, `z_loss`, `capacity_factor` in [`moelab/moe.py`](../../moelab/moe.py). `_switch_loss` is the Switch loss, `MoE.balance_loss` assembles the loss terms, `MoE.update_bias` is the sign (or linear) bias update that runs after each step (`GPT.update_bias` calls it for every layer), and `moelab.metrics.maxvio` is the yardstick. The results are the `bal-*` runs (README section 3 tables the seventeen 30M-token variants). Examples: [`tools/learn_examples.py`](../../tools/learn_examples.py) (`balance_example`, `aux_gradient`, `bias_loop`), checked by `tests/unit/test_learn_examples.py`.

**Glossary links:** [Load balancing](../GLOSSARY.md#load-balancing) · [Auxiliary loss (Switch)](../GLOSSARY.md#auxiliary-loss-switch) · [Aux-loss-free bias balancing](../GLOSSARY.md#aux-loss-free-bias-balancing) · [MaxVio](../GLOSSARY.md#maxvio) · [Dead experts](../GLOSSARY.md#dead-experts) · [Collapse (routing collapse)](../GLOSSARY.md#collapse-routing-collapse) · [Expert load](../GLOSSARY.md#expert-load) · [Sequence-level balance loss](../GLOSSARY.md#sequence-level-balance-loss)

## Read further

- Switch Transformers [2101.03961](https://arxiv.org/abs/2101.03961); Auxiliary-loss-free balancing, DeepSeek [2408.15664](https://arxiv.org/abs/2408.15664) (papers in [`papers/deepseek/INDEX.md`](../../papers/deepseek/INDEX.md)); DeepSeek-V3 [2412.19437](https://arxiv.org/abs/2412.19437); Demons in the Detail [2501.11873](https://arxiv.org/abs/2501.11873).
- Handbook section 3.3 "Load balancing". Library: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md). The cost of imbalance on real GPUs is study [#25](https://github.com/sourav-dhar/moe-lab/issues/25).
