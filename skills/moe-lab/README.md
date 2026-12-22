# moe-lab skill

An agent skill that lets anyone (or an agent) replicate a moe-lab study, ablation or benchmark: list the studies, estimate cost, dry-run, rehearse on a CPU for free, and run on Modal behind a cost guard.

## Install

The skill is the `skills/moe-lab/` directory (`SKILL.md` plus `scripts/` and `references/`). It finds the repo root relative to itself, so keep it inside a clone of moe-lab, or symlink the folder.

```bash
git clone https://github.com/daharalabs/moe-lab && cd moe-lab

# user-level skills directory (pi and other agents that read ~/.agents/skills)
mkdir -p ~/.agents/skills
ln -s "$PWD/skills/moe-lab" ~/.agents/skills/moe-lab      # symlink (recommended: scripts keep working)
# or copy the instructions only (scripts then need the clone: run them from the repo root)
# cp -r skills/moe-lab ~/.agents/skills/moe-lab
```

Project-level: pi also reads `.agents/skills/` or `.pi/skills/` inside a project; symlink there the same way.

## Try it

```bash
pip install torch numpy tiktoken           # CPU is enough for the rehearsal
skills/moe-lab/scripts/replicate.sh --rehearse
skills/moe-lab/scripts/replicate.sh hash --dry-run
```

Real runs need the Modal CLI (`pip install modal && modal setup`) and cost real money; read `SKILL.md` first.
