"""Tactic server for the PA domain: read a JSON goal on stdin, run a saved PA
policy (greedy or policy-guided search) in the symbolic PAEnv, and print the
resulting Lean tactic block on stdout. The PA analogue of nd_serve.py.

Request JSON: {"goal": "∀ (n : Nat), n + 0 = n"}  (any "hyps" key is ignored:
the PA env starts from the closed goal and the policy introduces binders itself).
Invoked by the Lean `pa_*_prover` tactics as a subprocess.
"""
from __future__ import annotations

import argparse
import json
import sys

import torch

from pa import PAProblem, render
from pa_env import PAEnv
from pa_parse import parse
from policy import ActorCritic
from search import _search_core, replay_tactics


def load_policy(path):
    ck = torch.load(path, map_location="cpu")
    # Checkpoints store max_hyps + hidden (see train.save_ckpt); max_terms is not
    # persisted, so fall back to the PAEnv default the training run used.
    env = PAEnv(max_hyps=ck["max_hyps"], max_terms=ck.get("max_terms", 8))
    policy = ActorCritic(env.feature_dim(), env.n_actions, hidden=ck["hidden"])
    policy.load_state_dict(ck["state_dict"])
    policy.eval()
    return policy, env


def greedy(policy, env):
    for _ in range(env.max_steps):
        if not env.stack:
            return list(env.tactics)
        mt = torch.tensor(env.action_mask()).unsqueeze(0)
        if not mt.any():
            return None
        with torch.no_grad():
            feat = torch.tensor(env.featurize(env._obs())).unsqueeze(0)
            logits, _ = policy(feat, mt)
        env.step(int(logits.argmax(-1)))
    return list(env.tactics) if not env.stack else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mode", default="search", choices=["greedy", "search"])
    ap.add_argument("--node-budget", type=int, default=500)
    ap.add_argument("--value-weight", type=float, default=0.0)
    ap.add_argument("--input", default="-", help="request JSON path, or - for stdin")
    args = ap.parse_args()

    raw = sys.stdin.read() if args.input == "-" else open(args.input, encoding="utf-8").read()
    req = json.loads(raw)
    policy, env = load_policy(args.checkpoint)
    try:
        goal = parse(req["goal"])
    except Exception as e:  # noqa: BLE001
        print(f"-- pa: parse error: {e}", file=sys.stderr)
        sys.exit(2)

    problem = PAProblem(f": {render(goal)}", goal, "served")
    env.reset(problem)
    if args.mode == "greedy":
        tactics = greedy(policy, env)
    else:
        actions, _ = _search_core(policy, env, args.node_budget, args.value_weight)
        tactics = None if actions is None else replay_tactics(env, problem, actions)

    if not tactics:
        print("-- pa: no proof found", file=sys.stderr)
        sys.exit(1)
    print("\n".join(tactics))


if __name__ == "__main__":
    main()
