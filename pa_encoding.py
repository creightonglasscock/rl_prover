"""Fixed-width featurization of a PA proof state. Per-hypothesis and
per-candidate-term slots align with the hyp- and term-indexed actions, so the
flat MLP policy can map features straight to per-action logits."""
from __future__ import annotations

import numpy as np

from prop_nd import And, Bot, Iff, Imp, Not, Or
from pa import (
    Add, Eq, Exists, Forall, Formula, Le, Lt, Mul, Succ, Term, Var, Zero,
    as_rewrite, free_vars, leaf_tactic, term_vars,
)

TOPS = (Eq, Le, Lt, Forall, Exists, Not, And, Or, Imp, Iff, Bot)


def _arrow_concl(f: Formula):
    if isinstance(f, Imp):
        return f.r
    if isinstance(f, Not):
        return Bot()
    return None


def _tsize(t: Term) -> int:
    match t:
        case Succ(a):
            return 1 + _tsize(a)
        case Add(l, r) | Mul(l, r):
            return 1 + _tsize(l) + _tsize(r)
    return 1


def _fsize(f: Formula) -> int:
    match f:
        case Eq(l, r) | Le(l, r) | Lt(l, r):
            return _tsize(l) + _tsize(r)
        case Forall(_, b) | Exists(_, b) | Not(b):
            return 1 + _fsize(b)
        case And(l, r) | Or(l, r) | Imp(l, r) | Iff(l, r):
            return 1 + _fsize(l) + _fsize(r)
    return 1


def _fdepth(f: Formula) -> int:
    match f:
        case Forall(_, b) | Exists(_, b) | Not(b):
            return 1 + _fdepth(b)
        case And(l, r) | Or(l, r) | Imp(l, r) | Iff(l, r):
            return 1 + max(_fdepth(l), _fdepth(r))
    return 1


def _formula_feats(f: Formula) -> np.ndarray:
    one_hot = np.zeros(len(TOPS), dtype=np.float32)
    for i, c in enumerate(TOPS):
        if isinstance(f, c):
            one_hot[i] = 1.0
            break
    fv = free_vars(f)
    extras = np.array([
        _fsize(f) / 20.0,
        _fdepth(f) / 8.0,
        len(fv) / 4.0,
        1.0 if not fv else 0.0,
        1.0 if leaf_tactic(f) else 0.0,
    ], dtype=np.float32)
    return np.concatenate([one_hot, extras])


FORM_DIM = len(TOPS) + 5
HYP_DIM = FORM_DIM + 3   # + (matches goal, arrow-conclusion matches, is rewrite rule)
TERM_DIM = 6             # present, is var, is zero, size, in goal, in hyps
GLOBAL_DIM = 3


def feature_dim(max_hyps: int, max_terms: int) -> int:
    return FORM_DIM + max_hyps * HYP_DIM + max_terms * TERM_DIM + GLOBAL_DIM


def featurize(obs, max_hyps: int, max_terms: int) -> np.ndarray:
    if obs.goal is None:
        return np.zeros(feature_dim(max_hyps, max_terms), dtype=np.float32)
    goal = obs.goal
    goal_vars = free_vars(goal)
    hyp_vars = set().union(*(free_vars(f) for f in obs.context)) if obs.context else set()
    parts = [_formula_feats(goal)]

    for i in range(max_hyps):
        if i < len(obs.context):
            f = obs.context[i]
            rel = np.array([
                1.0 if f == goal else 0.0,
                1.0 if _arrow_concl(f) == goal else 0.0,
                1.0 if as_rewrite(f) is not None else 0.0,
            ], dtype=np.float32)
            parts.append(np.concatenate([_formula_feats(f), rel]))
        else:
            parts.append(np.zeros(HYP_DIM, dtype=np.float32))

    for i in range(max_terms):
        if i < len(obs.candidates):
            t = obs.candidates[i]
            tv = term_vars(t)
            parts.append(np.array([
                1.0,
                1.0 if isinstance(t, Var) else 0.0,
                1.0 if isinstance(t, Zero) else 0.0,
                _tsize(t) / 8.0,
                1.0 if tv and tv <= goal_vars else 0.0,
                1.0 if tv and tv <= hyp_vars else 0.0,
            ], dtype=np.float32))
        else:
            parts.append(np.zeros(TERM_DIM, dtype=np.float32))

    parts.append(np.array([
        obs.n_goals / 5.0,
        len(obs.context) / max_hyps,
        len(obs.candidates) / max_terms,
    ], dtype=np.float32))
    return np.concatenate(parts).astype(np.float32)
