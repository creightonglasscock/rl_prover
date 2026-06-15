"""Tactic server: read a JSON sequent on stdin, run a saved ND policy (greedy or
policy-guided search), and print the resulting Lean tactic block on stdout.

Request JSON: {"hyps": [["h", "A ∧ B"], ...], "goal": "B ∧ A"}
Invoked by the Lean `nd_prove` tactic as a subprocess. Fresh hypotheses are named
with the `nd` prefix so they cannot collide with the user's local hypotheses.
"""
from __future__ import annotations

import argparse
import json
import sys

import torch

from prop_env import PropEnv
from prop_encoding import featurize, feature_dim
from policy import ActorCritic
from prop_parse import parse
from search import _search_core


def load_policy(path):
    ck = torch.load(path, map_location="cpu")
    env = PropEnv(max_hyps=ck["max_hyps"])
    policy = ActorCritic(feature_dim(env.max_hyps), env.n_actions, hidden=ck["hidden"])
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
            logits, _ = policy(torch.tensor(featurize(env._obs(), env.max_hyps)).unsqueeze(0), mt)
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
        context = [(name, parse(t)) for name, t in req.get("hyps", [])]
        goal = parse(req["goal"])
    except Exception as e:  # noqa: BLE001
        print(f"-- nd: parse error: {e}", file=sys.stderr)
        sys.exit(2)

    env.reset_sequent(context, goal, name_prefix="nd")
    if args.mode == "greedy":
        tactics = greedy(policy, env)
    else:
        actions, _ = _search_core(policy, env, args.node_budget, args.value_weight)
        if actions is None:
            tactics = None
        else:
            env.reset_sequent(context, goal, name_prefix="nd")
            for a in actions:
                env.step(a)
            tactics = list(env.tactics)

    if not tactics:
        print("-- nd: no proof found", file=sys.stderr)
        sys.exit(1)
    print("\n".join(tactics))


if __name__ == "__main__":
    main()
