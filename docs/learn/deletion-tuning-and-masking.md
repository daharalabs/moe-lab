# Deletion tuning and masking on MoE

*Study [#13](https://github.com/daharalabs/moe-lab/issues/13). Part of the [technique guide](README.md).*

## The idea in one paragraph

Pruning shrinks a trained model by deleting parts of it. In an MoE there are two natural places: delete whole experts, or zero out individual weights *inside* experts. A third route merges similar experts. Deletion Tuning goes further and *learns* which weights to zero instead of fine-tuning them. This study asks which kind of deletion hurts least at the same number of removed parameters, and whether the masks follow what the router does.

## How it works

Wanda scores each weight by its magnitude times the norm of the input it multiplies, $|W_{ij}|\cdot\|x_j\|_2$, then zeroes the lowest scores in each row. For MoE, the activations $x$ come only from the tokens the router actually sent to that expert (a test checks this). Expert deletion ranks experts by REAP (router-weighted expert activation pruning: the average, over tokens sent to the expert, of router weight times output norm), frequency or at random and removes the lowest; merging averages expert weights.

Worked example (verified): a 2×4 matrix $W=[[0.2,-1.0,0.5,0.1],[0.9,0.3,-0.2,0.6]]$ with input norms $x=[4,0.4,1,3]$. Wanda scores are $[[0.8,0.4,0.5,0.3],[3.6,0.12,0.2,1.8]]$. Keeping half of each row, row 0 keeps entries 0 and 2 whereas pure magnitude would keep entries 1 and 2: the large input on column 0 rescues the small weight 0.2. Row 1 keeps entries 0 and 3 under both rules. The rules differ exactly where a small weight meets a large input.

## Why it might help and when it fails

README already shows that removal is model-dependent: removing half the experts costs +0.5% in the upcycled model and +5.7% from scratch (REAP, which the literature reports as under 2% loss). Within-expert masking spreads damage across all experts; whole-expert deletion removes capacity in lumps. Merging identical experts is exact, so merging helps most where clones stayed similar.

## What moe-lab tests

Analysis `analysis.prune2` on `up-shared` and `moe-scratch`, matched removed parameters 12.5 / 25 / 50%; optional learnable soft masks on a short post-training stage. Later on public MoEs (see the public-MoE study). Study [#13](https://github.com/daharalabs/moe-lab/issues/13).

## How to read the result

Win for a method: lower Δppl at the same removed parameters, with the ranking the same on both models. Loss: it ranks last on both. Inconclusive / honest finding: the ranking flips between models, reported as model-dependent.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Results in Part II of the README (one seed per arm).** The first run (v1) tuned on text the checkpoint had already seen in pretraining; it is superseded and was a flawed design (it plateaued). v2 uses unseen WikiText-103 text: one-shot Wanda and one-shot REAP expert deletion change loss by at most 0.003, while mask-only deletion tuning lowers the target loss by 0.70 (eta 1/32) and 0.66 (eta 1/2048) and raises off-domain loss by 0.20 and 0.16. Every arm is one seed, so by the pass rule each is inconclusive (one seed) although the effect sizes are far above 0.09: large but unreplicated. The arms used different learning rates, so there is no ranking against full fine-tuning.

## Read further

- Deleting Weights in LLM Post-Training [2611.10866](https://arxiv.org/abs/2611.10866); Not All Experts are Equal [2402.14800](https://arxiv.org/abs/2402.14800); MC-SMoE [2310.01334](https://arxiv.org/abs/2310.01334); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) (pruning is outside its scope). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
