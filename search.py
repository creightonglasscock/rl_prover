"""Policy(/value)-guided best-first proof search over a symbolic proof env.

Proof states are expanded in order of cumulative -log pi(action) (most-probable
proof prefix first), optionally adding -value_weight * V(state) as an A*-style
heuristic. This is the search-guided deployment used by the pre-LLM provers
(rlCoP, TacticZero, HOList): the learned policy proposes, the search backs out of
dead ends. It is deterministic, so unlike i.i.d. sampling it gives a reproducible
solve rate, and unlike greedy decoding it does not get stuck on a bad first move.
Domain-agnostic: any env with the snapshot / state_key / featurize surface works.
"""
from __future__ import annotations

import copy
import heapq
import itertools
import os
import threading
import time
from multiprocessing import get_context

import torch
from tqdm import tqdm

# Module-level globals populated before forking; workers inherit via COW.
_g_policy = None
_g_env = None
_g_counter = None


def _init_worker(counter):
    global _g_env, _g_counter
    torch.set_num_threads(1)  # avoid thread over-subscription across workers
    _g_env = copy.deepcopy(_g_env)
    _g_counter = counter


def _search_task(args):
    problem, node_budget, value_weight = args
    return search(_g_policy, _g_env, problem, node_budget, value_weight, _g_counter)


def _legal(env) -> list[int]:
    return [i for i, m in enumerate(env.action_mask()) if m]


def _logp_value(policy, env):
    feat = torch.tensor(env.featurize(env._obs())).unsqueeze(0)
    mask = torch.tensor(env.action_mask()).unsqueeze(0)
    with torch.no_grad():
        logits, value = policy(feat, mask)
        logp = torch.log_softmax(logits, dim=-1)[0]
    return logp, float(value)


def search(policy, env, problem, node_budget: int = 300,
           value_weight: float = 0.0, counter=None):
    env.reset(problem)
    return _search_core(policy, env, node_budget, value_weight, counter)


def _search_core(policy, env, node_budget: int = 300, value_weight: float = 0.0,
                 counter=None):
    if not env.stack:
        return [], 0
    counter_iter = itertools.count()
    frontier = [(0.0, next(counter_iter), env._snapshot(), [], 0.0)]
    seen = {env.state_key()}
    expansions = 0
    while frontier and expansions < node_budget:
        _, _, snap, actions, g = heapq.heappop(frontier)
        env._restore(snap)
        legal = _legal(env)
        if not legal:
            continue
        expansions += 1
        if counter is not None:
            with counter.get_lock():
                counter.value += 1
        logp, _ = _logp_value(policy, env)
        for a in legal:
            env._restore(snap)
            env.step(a)
            child = actions + [a]
            if not env.stack:
                return child, expansions
            if not _legal(env):          # dead end
                continue
            k = env.state_key()
            if k in seen:
                continue
            seen.add(k)
            g2 = g - float(logp[a])
            f = g2
            if value_weight:
                _, v = _logp_value(policy, env)
                f = g2 - value_weight * v
            heapq.heappush(frontier, (f, next(counter_iter), env._snapshot(), child, g2))
    return None, expansions


def replay_tactics(env, problem, actions: list[int]) -> list[str]:
    env.reset(problem)
    for a in actions:
        env.step(a)
    return list(env.tactics)


def solve_rate(policy, problems, env, node_budget: int = 300,
               value_weight: float = 0.0, desc: str = "search eval",
               n_workers: int | None = None):
    global _g_policy, _g_env
    n_workers = 32
    _g_policy = policy
    _g_env = env

    ctx = get_context("fork")
    counter = ctx.Value("l", 0)
    # Upper bound on expansions; solved problems use fewer, so bar may not hit 100%.
    total = len(problems) * node_budget

    with ctx.Pool(n_workers, initializer=_init_worker, initargs=(counter,)) as pool:
        args = [(gp, node_budget, value_weight) for gp in problems]
        stop = threading.Event()

        with tqdm(total=total, desc=desc, leave=False, unit="exp") as pbar:
            def _monitor():
                last = 0
                while not stop.is_set():
                    cur = counter.value
                    if cur > last:
                        pbar.update(cur - last)
                        last = cur
                    time.sleep(0.05)
                cur = counter.value
                pbar.update(cur - last)

            t = threading.Thread(target=_monitor, daemon=True)
            t.start()
            results = list(pool.imap(_search_task, args))
            stop.set()
            t.join()

    solved, lengths, expansions = 0, [], []
    for actions, exps in results:
        expansions.append(exps)
        if actions is not None:
            solved += 1
            lengths.append(len(actions))
    mean_len = sum(lengths) / len(lengths) if lengths else float("nan")
    return solved / len(problems), mean_len, sum(expansions) / len(expansions)


def solve_breakdown(policy, problems, env, node_budget: int = 300,
                    value_weight: float = 0.0, n_workers: int | None = None):
    """Per-problem guided-search results: list of (problem, actions|None, exps),
    aligned with `problems`. actions is the solving sequence or None if unsolved.
    Same search as solve_rate, but keeps the per-problem outcome for analysis."""
    global _g_policy, _g_env
    n_workers = n_workers or 32
    _g_policy, _g_env = policy, env
    ctx = get_context("fork")
    counter = ctx.Value("l", 0)
    with ctx.Pool(n_workers, initializer=_init_worker, initargs=(counter,)) as pool:
        args = [(gp, node_budget, value_weight) for gp in problems]
        results = list(pool.imap(_search_task, args))
    return [(gp, actions, exps)
            for gp, (actions, exps) in zip(problems, results)]
