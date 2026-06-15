# A Lightweight RL Prover for Lean 4

A reinforcement-learning prover that selects Lean 4 proof tactics. A small policy is trained against a symbolic proof environment and paired with best-first search at proof time. The trained policy is on the order of ten thousand parameters and trains on CPU. Two domains are included: propositional natural deduction and Peano arithmetic.

## Requirements

- Python 3.9 or newer, with `torch` and `numpy`.
- Lean 4 with Mathlib, for verifying learned proofs and serving the policy as a tactic.

Training runs on CPU; the trainer sets `CUDA_VISIBLE_DEVICES=""`, so no GPU is needed.

## Layout

- `train.py` — training and evaluation entry point.
- `prop_nd.py` — problem generation, difficulty tiers, and Lean verification (`verify`).
- `prop_env.py` — the symbolic proof environment (`PropEnv`).
- `prop_encoding.py` — proof-state featurization.
- `policy.py` — the masked actor-critic (`ActorCritic`).
- `solver.py` — bounded search that generates behavior-cloning demonstrations.
- `search.py` — policy-guided best-first search, used at evaluation.

The Peano arithmetic domain is handled by an analogous set of modules.

## Usage

The trainer samples problems by difficulty tier, generates behavior-cloning (BC) demonstrations by bounded search over the symbolic environment, behavior-clones the policy, then runs PPO. It reports the solve rate under three decoders: greedy, best-first search, and best-of-k sampling. With `--save_dir` set, it writes `bc.pt` and `ppo.pt`.

The Peano domain adds the `trivial` and `max` tiers and a reward-shaping term. The configuration reported in the paper was:

```
python train.py \
    --domain pa --train_trivial --train_easy \
    --train_medium --train_hard --train_max \
    --test_max --n_train 500 --curriculum_learning \
    --warm_start --search_budget 150 --n_eval 50 \
    --shaping 0.1 --save_dir checkpoints/pa
```

Here `--domain` selects the domain and `--shaping` sets the weight of the partial-credit reward. The `max` tier holds the problems the bounded data generator cannot solve, so it carries no supervised data and is used only for held-out evaluation.

### Output

The run prints the untrained solve rate, the number of BC demonstrations, the solve rate after BC (greedy and under search), the PPO iteration log, the solve rate after PPO, and the best-of-k rate. Each saved checkpoint stores the policy weights together with `max_hyps` and `hidden`.

## Verification and serving

Training never calls Lean; it runs entirely on the symbolic environment. To confirm that a learned proof type-checks, replay it in Lean 4 with `prop_nd.verify`. A trained checkpoint can then be hosted behind a small tactic server and invoked from Lean 4 as a custom closer tactic.

## Reproducing the ablation

The main ablation is over `--warm_start` and `--curriculum_learning`. Curriculum learning without a warm start gives the best held-out solve rate; a warm start caps the policy at the BC baseline.

Our results for this ablation are shown in the following table:


    |  | With Warm Start | Without Warm Start |
    | --- | --- | --- |
    | With Curriculum Learning | 80% (36%) | 100% (46%) |
    | Without Curriculum Learning | 80% (36%) | 48% (0%) |

Please reach out to Creighton Glasscock at cglassco@ucsc.edu with any questions.