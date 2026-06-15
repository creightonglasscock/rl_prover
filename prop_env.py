"""Symbolic natural-deduction MDP over propositional goals.

Steps are pure-Python applications of the ND rules to a goal stack (main goal
first), so training needs no Lean in the loop. The emitted tactic sequence of a
solved episode mirrors Lean's behavior and can be checked with prop_nd.verify.

Action space (fixed): the six zero-argument tactics, plus {apply, obtain, rcases}
each indexed by a hypothesis position (0..max_hyps-1). Reward is solve minus a
per-step cost, so shorter proofs are strictly better.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from prop_nd import (
    And, Atom, Bot, Formula, GeneratedProblem, Iff, Imp, Not, Or, render,
)

ZERO_ARG = ["intro", "constructor", "left", "right", "exfalso", "assumption"]
HYP_TACTICS = ["apply", "obtain", "rcases"]


def _arrow(f: Formula) -> Optional[tuple[Formula, Formula]]:
    if isinstance(f, Imp):
        return (f.l, f.r)
    if isinstance(f, Not):
        return (f.sub, Bot())
    return None


@dataclass(frozen=True)
class Observation:
    context: tuple[Formula, ...]
    goal: Optional[Formula]
    n_goals: int
    action_mask: tuple[bool, ...]


class PropEnv:
    def __init__(self, max_hyps=8, max_steps=30, solve_reward=1.0,
                 step_cost=0.02, invalid_penalty=0.1):
        self.max_hyps = max_hyps
        self.n_zero = len(ZERO_ARG)
        self.n_actions = self.n_zero + len(HYP_TACTICS) * max_hyps
        self.max_steps = max_steps
        self.solve_reward = solve_reward
        self.step_cost = step_cost
        self.invalid_penalty = invalid_penalty
        self.problem: Optional[GeneratedProblem] = None

    def _idx(self, tactic: str, hyp: int) -> int:
        return self.n_zero + HYP_TACTICS.index(tactic) * self.max_hyps + hyp

    def _decode(self, action: int) -> tuple[str, int]:
        k = action - self.n_zero
        return HYP_TACTICS[k // self.max_hyps], k % self.max_hyps

    def reset(self, problem: GeneratedProblem) -> Observation:
        return self.reset_sequent([], problem.formula, problem=problem)

    def reset_sequent(self, context, goal, name_prefix="h", problem=None) -> Observation:
        self.problem = problem
        self._ready = True
        self.stack = [(list(context), goal)]
        self.tactics: list[str] = []
        self._name_prefix = name_prefix
        self._reserved = {name for name, _ in context}
        self._name_n = 0
        self.steps = 0
        return self._obs()

    def _fresh(self) -> str:
        while True:
            name = f"{self._name_prefix}{self._name_n}"
            self._name_n += 1
            if name not in self._reserved:
                self._reserved.add(name)
                return name

    def state_key(self):
        return tuple((frozenset(f for _, f in ctx), goal) for ctx, goal in self.stack)

    def featurize(self, obs: Observation):
        from prop_encoding import featurize
        return featurize(obs, self.max_hyps)

    def feature_dim(self) -> int:
        from prop_encoding import feature_dim
        return feature_dim(self.max_hyps)

    def _snapshot(self):
        return (list(self.stack), list(self.tactics), self._name_n, self.steps)

    def _restore(self, snap) -> None:
        self.stack, tactics, self._name_n, self.steps = (
            list(snap[0]), snap[1], snap[2], snap[3])
        self.tactics = list(tactics)

    def action_mask(self) -> tuple[bool, ...]:
        mask = [False] * self.n_actions
        if not self.stack:
            return tuple(mask)
        ctx, goal = self.stack[0]
        mask[0] = isinstance(goal, (Imp, Not))
        mask[1] = isinstance(goal, (And, Iff))
        mask[2] = isinstance(goal, Or)
        mask[3] = isinstance(goal, Or)
        mask[4] = goal != Bot()
        mask[5] = any(f == goal for _, f in ctx)
        for i, (_, f) in enumerate(ctx):
            if i >= self.max_hyps:
                break
            ar = _arrow(f)
            mask[self._idx("apply", i)] = ar is not None and ar[1] == goal
            mask[self._idx("obtain", i)] = isinstance(f, (And, Iff))
            mask[self._idx("rcases", i)] = isinstance(f, Or)
        return tuple(mask)

    def _obs(self) -> Observation:
        if not self.stack:
            return Observation((), None, 0, tuple([False] * self.n_actions))
        ctx, goal = self.stack[0]
        return Observation(tuple(f for _, f in ctx), goal, len(self.stack), self.action_mask())

    def step(self, action: int):
        if not getattr(self, "_ready", False):
            raise RuntimeError("Call reset() first.")
        self.steps += 1
        truncated = self.steps >= self.max_steps
        if not self.action_mask()[action]:
            return self._obs(), -self.invalid_penalty, False, truncated, {"invalid": True}

        ctx, goal = self.stack[0]
        if action < self.n_zero:
            self._apply_zero(action, ctx, goal)
        else:
            tactic, hyp = self._decode(action)
            self._apply_hyp(tactic, hyp, ctx, goal)

        if not self.stack:
            return self._obs(), self.solve_reward, True, False, {
                "solved": True, "tactics": tuple(self.tactics)}
        return self._obs(), -self.step_cost, False, truncated, {}

    def _apply_zero(self, a: int, ctx, goal) -> None:
        if a == 0:  # intro
            ant, suc = _arrow(goal)
            h = self._fresh()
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
        else:  # assumption
            self.stack.pop(0)
            self.tactics.append("assumption")

    def _apply_hyp(self, tactic: str, i: int, ctx, goal) -> None:
        name, f = ctx[i]
        rest = [p for j, p in enumerate(ctx) if j != i]
        if tactic == "apply":
            self.stack[0] = (ctx, _arrow(f)[0])
            self.tactics.append(f"apply {name}")
        elif tactic == "obtain":
            x, y = self._fresh(), self._fresh()
            comps = ([(x, f.l), (y, f.r)] if isinstance(f, And)
                     else [(x, Imp(f.l, f.r)), (y, Imp(f.r, f.l))])
            self.stack[0] = (rest + comps, goal)
            self.tactics.append(f"obtain ⟨{x}, {y}⟩ := {name}")
        else:  # rcases (Or-elim)
            x, y = self._fresh(), self._fresh()
            self.stack[0:1] = [(rest + [(x, f.l)], goal), (rest + [(y, f.r)], goal)]
            self.tactics.append(f"rcases {name} with {x} | {y}")