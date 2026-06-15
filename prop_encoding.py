"""Fixed-width featurization of an ND proof state (main goal + context) for the
policy. Per-hypothesis slots align with the hyp-indexed actions, so a flat MLP
policy can map the features straight to per-action logits."""
from __future__ import annotations

import numpy as np

from prop_nd import And, Atom, Bot, Formula, Iff, Imp, Not, Or
from prop_env import Observation

CONNS = (Atom, Not, And, Or, Imp, Iff, Bot)


def _arrow(f: Formula):
    if isinstance(f, Imp):
        return (f.l, f.r)
    if isinstance(f, Not):
        return (f.sub, Bot())
    return None


def _conn_onehot(f: Formula) -> np.ndarray:
    v = np.zeros(len(CONNS), dtype=np.float32)
    for i, c in enumerate(CONNS):
        if isinstance(f, c):
            v[i] = 1.0
            break
    return v


def _size(f: Formula) -> int:
    match f:
        case Atom() | Bot():
            return 1
        case Not(a):
            return 1 + _size(a)
        case And(l, r) | Or(l, r) | Imp(l, r) | Iff(l, r):
            return 1 + _size(l) + _size(r)
    return 1


def _depth(f: Formula) -> int:
    match f:
        case Atom() | Bot():
            return 1
        case Not(a):
            return 1 + _depth(a)
        case And(l, r) | Or(l, r) | Imp(l, r) | Iff(l, r):
            return 1 + max(_depth(l), _depth(r))
    return 1


def _formula_feats(f: Formula) -> np.ndarray:
    return np.concatenate(
        [_conn_onehot(f), np.array([_size(f) / 10.0, _depth(f) / 6.0], dtype=np.float32)]
    ).astype(np.float32)


GOAL_DIM = len(CONNS) + 2
HYP_DIM = len(CONNS) + 2 + 2  # + (matches goal, arrow-conclusion matches goal)


def feature_dim(max_hyps: int) -> int:
    return GOAL_DIM + max_hyps * HYP_DIM + 2


def featurize(obs: Observation, max_hyps: int) -> np.ndarray:
    if obs.goal is None:
        return np.zeros(feature_dim(max_hyps), dtype=np.float32)
    goal = obs.goal
    parts = [_formula_feats(goal)]
    for i in range(max_hyps):
        if i < len(obs.context):
            f = obs.context[i]
            ar = _arrow(f)
            rel = np.array(
                [1.0 if f == goal else 0.0,
                 1.0 if (ar is not None and ar[1] == goal) else 0.0],
                dtype=np.float32,
            )
            parts.append(np.concatenate([_formula_feats(f), rel]).astype(np.float32))
        else:
            parts.append(np.zeros(HYP_DIM, dtype=np.float32))
    parts.append(np.array([obs.n_goals / 5.0, len(obs.context) / max_hyps], dtype=np.float32))
    return np.concatenate(parts).astype(np.float32)
