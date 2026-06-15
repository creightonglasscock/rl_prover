"""Shortest-proof search in an env's action space (BFS over masked actions with
state dedup). Returns the action sequence, which provides BC demonstrations and
the optimal-length baseline. Domain-agnostic: any env with the snapshot /
state_key / featurize surface (PropEnv, PAEnv) works."""
from __future__ import annotations

from collections import deque
from typing import Optional


def solve(env, problem, max_steps: int = 16,
          node_budget: int = 50000) -> Optional[list[int]]:
    env.reset(problem)
    seen = {env.state_key()}
    q = deque([(env._snapshot(), [])])
    nodes = 0
    while q and nodes < node_budget:
        snap, actions = q.popleft()
        if len(actions) >= max_steps:
            continue
        env._restore(snap)
        for a in [i for i, m in enumerate(env.action_mask()) if m]:
            env._restore(snap)
            env.step(a)
            nodes += 1
            if not env.stack:
                return actions + [a]
            k = env.state_key()
            if k not in seen:
                seen.add(k)
                q.append((env._snapshot(), actions + [a]))
    return None


def demonstrations(env, problem):
    # Problems carrying a stored proof (PA gated tiers) skip the re-search;
    # a stored () means BFS is not expected to succeed (max tier), skip it.
    actions = getattr(problem, "actions", None)
    if actions is None:
        actions = solve(env, problem)
    if not actions:
        return []
    obs = env.reset(problem)
    data = []
    for a in actions:
        data.append((env.featurize(obs), tuple(obs.action_mask), a))
        env.step(a)
        obs = env._obs()
    return data


def bc_dataset(problems, env):
    data = []
    for gp in problems:
        data += demonstrations(env, gp)
    return data
