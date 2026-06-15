"""Symbolic Peano-arithmetic MDP (the prop_env analog, plus first-order moves).

New over the propositional env: a per-state bounded candidate-term list feeds
the term-indexed actions — use (∃-intro), specialize (∀-elim, hyp × term), and
induction (on a candidate that is a free variable of the goal) — plus rewriting
with the fixed PA lemma set and with (∀-prefixed) equation hypotheses in either
direction, and the sound leaf closer (rfl / decide / linear omega).

Optional potential-based shaping (`shaping`) pays for reducing the number of
open goals, densifying the otherwise solve-only reward for PPO cold start.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from prop_nd import And, Bot, Formula, Iff, Imp, Not, Or
from pa import (
    Add, Eq, Exists, Forall, Le, Lt, Mul, PAProblem, Succ, Term, Var, Zero,
    LEMMAS, as_rewrite, free_vars, leaf_tactic, lemma_rewrite, render_term,
    rewrite, subst, term_vars,
)

ZERO_ARG = ["intro", "constructor", "left", "right", "exfalso", "assumption", "leaf"]
HYP_TACTICS = ["apply", "obtain", "rcases", "rw_fwd", "rw_rev"]


def _arrow(f: Formula) -> Optional[tuple[Formula, Formula]]:
    if isinstance(f, Imp):
        return (f.l, f.r)
    if isinstance(f, Not):
        return (f.sub, Bot())
    return None


def _subterms(t: Term) -> list[Term]:
    out = [t]
    match t:
        case Succ(a):
            out += _subterms(a)
        case Add(l, r) | Mul(l, r):
            out += _subterms(l) + _subterms(r)
    return out


def candidate_terms(ctx, goal: Formula, max_terms: int) -> list[Term]:
    """Bounded, deterministically ordered witness/instantiation candidates:
    free variables (goal first), zero, successors of the variables, then
    non-variable subterms of the goal's atoms by size."""
    seen: list[Term] = []

    def add(t: Term):
        if t not in seen and len(seen) < max_terms:
            seen.append(t)

    vs = sorted(free_vars(goal)) + sorted(
        v for _, f in ctx for v in free_vars(f) if v not in free_vars(goal))
    for v in vs:
        add(Var(v))
    add(Zero())
    for v in vs:
        add(Succ(Var(v)))
    from pa import _atom_terms
    subs = [s for t in _atom_terms(goal) for s in _subterms(t)
            if not isinstance(s, Var)]
    for s in sorted(subs, key=lambda s: len(_subterms(s))):
        add(s)
    return seen


@dataclass(frozen=True)
class Observation:
    context: tuple[Formula, ...]
    goal: Optional[Formula]
    n_goals: int
    action_mask: tuple[bool, ...]
    candidates: tuple[Term, ...]


class PAEnv:
    def __init__(self, max_hyps=8, max_terms=8, max_steps=40, solve_reward=1.0,
                 step_cost=0.02, invalid_penalty=0.1, shaping=0.0):
        self.max_hyps = max_hyps
        self.max_terms = max_terms
        self.n_zero = len(ZERO_ARG)
        self._hyp0 = self.n_zero
        self._lemma0 = self._hyp0 + len(HYP_TACTICS) * max_hyps
        self._use0 = self._lemma0 + len(LEMMAS)
        self._spec0 = self._use0 + max_terms
        self._ind0 = self._spec0 + max_hyps * max_terms
        self.n_actions = self._ind0 + max_terms
        self.max_steps = max_steps
        self.solve_reward = solve_reward
        self.step_cost = step_cost
        self.invalid_penalty = invalid_penalty
        self.shaping = shaping
        self.problem: Optional[PAProblem] = None

    # ---- action indexing ---------------------------------------------------
    def hyp_idx(self, tactic: str, hyp: int) -> int:
        return self._hyp0 + HYP_TACTICS.index(tactic) * self.max_hyps + hyp

    def lemma_idx(self, lemma: int) -> int:
        return self._lemma0 + lemma

    def use_idx(self, term: int) -> int:
        return self._use0 + term

    def spec_idx(self, hyp: int, term: int) -> int:
        return self._spec0 + hyp * self.max_terms + term

    def ind_idx(self, term: int) -> int:
        return self._ind0 + term

    # ---- lifecycle ----------------------------------------------------------
    def reset(self, problem: PAProblem) -> Observation:
        self.problem = problem
        self._ready = True
        self.stack: list[tuple[list, Formula]] = [([], problem.formula)]
        self.tactics: list[str] = []
        self._taken = set(free_vars(problem.formula))
        self.steps = 0
        return self._obs()

    def _fresh(self, base: str) -> str:
        name = base
        i = 0
        while name in self._taken:
            name = f"{base}{i}"
            i += 1
        self._taken.add(name)
        return name

    def _snapshot(self):
        return (list(self.stack), list(self.tactics), set(self._taken), self.steps)

    def _restore(self, snap) -> None:
        self.stack = list(snap[0])
        self.tactics = list(snap[1])
        self._taken = set(snap[2])
        self.steps = snap[3]

    def state_key(self):
        return tuple((frozenset(f for _, f in ctx), goal) for ctx, goal in self.stack)

    def featurize(self, obs: Observation):
        from pa_encoding import featurize
        return featurize(obs, self.max_hyps, self.max_terms)

    def feature_dim(self) -> int:
        from pa_encoding import feature_dim
        return feature_dim(self.max_hyps, self.max_terms)

    # ---- observation / masking ----------------------------------------------
    def _candidates(self) -> list[Term]:
        ctx, goal = self.stack[0]
        return candidate_terms(ctx, goal, self.max_terms)

    def action_mask(self) -> tuple[bool, ...]:
        mask = [False] * self.n_actions
        if not self.stack:
            return tuple(mask)
        ctx, goal = self.stack[0]
        cands = self._candidates()
        hyp_vars = set().union(*(free_vars(f) for _, f in ctx)) if ctx else set()

        mask[0] = isinstance(goal, (Imp, Not, Forall))
        mask[1] = isinstance(goal, (And, Iff))
        mask[2] = mask[3] = isinstance(goal, Or)
        mask[4] = goal != Bot()
        mask[5] = any(f == goal for _, f in ctx)
        mask[6] = leaf_tactic(goal) is not None

        for i, (_, f) in enumerate(ctx[:self.max_hyps]):
            ar = _arrow(f)
            mask[self.hyp_idx("apply", i)] = ar is not None and ar[1] == goal
            mask[self.hyp_idx("obtain", i)] = isinstance(f, (And, Iff, Exists))
            mask[self.hyp_idx("rcases", i)] = isinstance(f, Or)
            rw = as_rewrite(f)
            if rw is not None:
                l, r, pv = rw
                mask[self.hyp_idx("rw_fwd", i)] = rewrite(goal, l, r, pv) is not None
                mask[self.hyp_idx("rw_rev", i)] = rewrite(goal, r, l, pv) is not None
            if isinstance(f, Forall):
                for t in range(len(cands)):
                    mask[self.spec_idx(i, t)] = True

        for j in range(len(LEMMAS)):
            mask[self.lemma_idx(j)] = lemma_rewrite(goal, j) is not None

        if isinstance(goal, Exists):
            for t in range(len(cands)):
                mask[self.use_idx(t)] = True

        gv = free_vars(goal)
        for t, c in enumerate(cands):
            mask[self.ind_idx(t)] = (
                isinstance(c, Var) and c.name in gv and c.name not in hyp_vars)
        return tuple(mask)

    def _obs(self) -> Observation:
        if not self.stack:
            return Observation((), None, 0, tuple([False] * self.n_actions), ())
        ctx, goal = self.stack[0]
        return Observation(tuple(f for _, f in ctx), goal, len(self.stack),
                           self.action_mask(), tuple(self._candidates()))

    # ---- stepping -------------------------------------------------------------
    def step(self, action: int):
        if not getattr(self, "_ready", False):
            raise RuntimeError("Call reset() first.")
        self.steps += 1
        truncated = self.steps >= self.max_steps
        if not self.action_mask()[action]:
            return self._obs(), -self.invalid_penalty, False, truncated, {"invalid": True}

        goals_before = len(self.stack)
        self._apply(action)
        reward = self.shaping * (goals_before - len(self.stack))

        if not self.stack:
            return self._obs(), reward + self.solve_reward, True, False, {
                "solved": True, "tactics": tuple(self.tactics)}
        return self._obs(), reward - self.step_cost, False, truncated, {}

    def _apply(self, action: int) -> None:
        ctx, goal = self.stack[0]
        cands = self._candidates()
        if action < self.n_zero:
            self._apply_zero(action, ctx, goal)
        elif action < self._lemma0:
            k, i = divmod(action - self._hyp0, self.max_hyps)
            self._apply_hyp(HYP_TACTICS[k], i, ctx, goal)
        elif action < self._use0:
            j = action - self._lemma0
            self.stack[0] = (ctx, lemma_rewrite(goal, j))
            self.tactics.append(f"rw [{LEMMAS[j][0]}]")
        elif action < self._spec0:
            t = cands[action - self._use0]
            self.stack[0] = (ctx, subst(goal.body, goal.var, t))
            self.tactics.append(f"refine ⟨{render_term(t)}, ?_⟩")
        elif action < self._ind0:
            i, ti = divmod(action - self._spec0, self.max_terms)
            name, f = ctx[i]
            t = cands[ti]
            new = ctx.copy()
            new[i] = (name, subst(f.body, f.var, t))
            self.stack[0] = (new, goal)
            self.tactics.append(f"specialize {name} {render_term(t)}")
        else:
            v = cands[action - self._ind0].name
            ih = self._fresh("ih")
            base = (ctx, subst(goal, v, Zero()))
            step = (ctx + [(ih, goal)], subst(goal, v, Succ(Var(v))))
            self.stack[0:1] = [base, step]
            self.tactics.append(f"induction' {v} with {v} {ih}")

    def _apply_zero(self, a: int, ctx, goal) -> None:
        if a == 0:  # intro
            if isinstance(goal, Forall):
                v = self._fresh(goal.var)
                self.stack[0] = (ctx, subst(goal.body, goal.var, Var(v)))
                self.tactics.append(f"intro {v}")
            else:
                ant, suc = _arrow(goal)
                h = self._fresh("h")
                self.stack[0] = (ctx + [(h, ant)], suc)
                self.tactics.append(f"intro {h}")
        elif a == 1:  # constructor
            if isinstance(goal, And):
                subs = [(ctx, goal.l), (ctx, goal.r)]
            else:  # Iff
                subs = [(ctx, Imp(goal.l, goal.r)), (ctx, Imp(goal.r, goal.l))]
            self.stack[0:1] = subs
            self.tactics.append("constructor")
        elif a == 2:  # left
            self.stack[0] = (ctx, goal.l)
            self.tactics.append("left")
        elif a == 3:  # right
            self.stack[0] = (ctx, goal.r)
            self.tactics.append("right")
        elif a == 4:  # exfalso
            self.stack[0] = (ctx, Bot())
            self.tactics.append("exfalso")
        elif a == 5:  # assumption
            self.stack.pop(0)
            self.tactics.append("assumption")
        else:  # leaf
            self.stack.pop(0)
            self.tactics.append(leaf_tactic(goal))

    def _apply_hyp(self, tactic: str, i: int, ctx, goal) -> None:
        name, f = ctx[i]
        rest = [p for j, p in enumerate(ctx) if j != i]
        if tactic == "apply":
            self.stack[0] = (ctx, _arrow(f)[0])
            self.tactics.append(f"apply {name}")
        elif tactic == "obtain":
            if isinstance(f, Exists):
                w = self._fresh(f.var)
                h = self._fresh("h")
                self.stack[0] = (rest + [(h, subst(f.body, f.var, Var(w)))], goal)
                self.tactics.append(f"obtain ⟨{w}, {h}⟩ := {name}")
            else:
                x, y = self._fresh("h"), self._fresh("h")
                comps = ([(x, f.l), (y, f.r)] if isinstance(f, And)
                         else [(x, Imp(f.l, f.r)), (y, Imp(f.r, f.l))])
                self.stack[0] = (rest + comps, goal)
                self.tactics.append(f"obtain ⟨{x}, {y}⟩ := {name}")
        elif tactic == "rcases":
            x, y = self._fresh("h"), self._fresh("h")
            self.stack[0:1] = [(rest + [(x, f.l)], goal), (rest + [(y, f.r)], goal)]
            self.tactics.append(f"rcases {name} with {x} | {y}")
        else:  # rw_fwd / rw_rev
            l, r, pv = as_rewrite(f)
            if tactic == "rw_rev":
                l, r = r, l
            self.stack[0] = (ctx, rewrite(goal, l, r, pv))
            arrow = "← " if tactic == "rw_rev" else ""
            self.tactics.append(f"rw [{arrow}{name}]")
