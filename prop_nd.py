"""Propositional natural-deduction domain.

Formula AST + Lean rendering, a sound (not complete) randomized intuitionistic
proof search restricted to the tactic set {intro, apply, constructor, left,
right, obtain (and/iff elim), rcases (or elim), exfalso, assumption}, and a
generator that keeps formulas whose proof length falls in a window. The prover
is randomized so the same formula can yield different proofs; soundness is
checked by truth tables (a proved formula must be a classical tautology)."""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Optional


# --------------------------------------------------------------------------- #
# Formula AST
# --------------------------------------------------------------------------- #
class Formula:
    pass


@dataclass(frozen=True)
class Atom(Formula):
    name: str


@dataclass(frozen=True)
class Bot(Formula):
    pass


@dataclass(frozen=True)
class Not(Formula):
    sub: Formula


@dataclass(frozen=True)
class And(Formula):
    l: Formula
    r: Formula


@dataclass(frozen=True)
class Or(Formula):
    l: Formula
    r: Formula


@dataclass(frozen=True)
class Imp(Formula):
    l: Formula
    r: Formula


@dataclass(frozen=True)
class Iff(Formula):
    l: Formula
    r: Formula


def atoms(f: Formula) -> set[str]:
    match f:
        case Atom(n):
            return {n}
        case Bot():
            return set()
        case Not(a):
            return atoms(a)
        case And(l, r) | Or(l, r) | Imp(l, r) | Iff(l, r):
            return atoms(l) | atoms(r)
    return set()


def render(f: Formula) -> str:
    match f:
        case Atom(n):
            return n
        case Bot():
            return "False"
        case Not(a):
            return "¬" + render(a)
        case And(l, r):
            return f"({render(l)} ∧ {render(r)})"
        case Or(l, r):
            return f"({render(l)} ∨ {render(r)})"
        case Imp(l, r):
            return f"({render(l)} → {render(r)})"
        case Iff(l, r):
            return f"({render(l)} ↔ {render(r)})"
    raise ValueError(f)


def evaluate(f: Formula, assign: dict[str, bool]) -> bool:
    match f:
        case Atom(n):
            return assign[n]
        case Bot():
            return False
        case Not(a):
            return not evaluate(a, assign)
        case And(l, r):
            return evaluate(l, assign) and evaluate(r, assign)
        case Or(l, r):
            return evaluate(l, assign) or evaluate(r, assign)
        case Imp(l, r):
            return (not evaluate(l, assign)) or evaluate(r, assign)
        case Iff(l, r):
            return evaluate(l, assign) == evaluate(r, assign)
    raise ValueError(f)


def is_tautology(f: Formula) -> bool:
    names = sorted(atoms(f))
    for bits in itertools.product([False, True], repeat=len(names)):
        if not evaluate(f, dict(zip(names, bits))):
            return False
    return True


DEFAULT_WEIGHTS = {"atom": 1.0, "not": 1.5, "and": 1.0, "or": 2.0, "imp": 2.0, "iff": 0.5}


def random_formula(rng: random.Random, names: list[str], depth: int,
                   weights: Optional[dict[str, float]] = None) -> Formula:
    if depth <= 0:
        return Atom(rng.choice(names))
    w = weights or DEFAULT_WEIGHTS
    kind = rng.choices(list(w), weights=list(w.values()), k=1)[0]
    if kind == "atom":
        return Atom(rng.choice(names))
    if kind == "not":
        return Not(random_formula(rng, names, depth - 1, w))
    sub = lambda: random_formula(rng, names, depth - 1, w)
    return {"and": And, "or": Or, "imp": Imp, "iff": Iff}[kind](sub(), sub())


# --------------------------------------------------------------------------- #
# Proof search (sound, randomized, depth-bounded)
# --------------------------------------------------------------------------- #
@dataclass
class Proof:
    tactic: str
    children: list["Proof"] = field(default_factory=list)


def _as_arrow(f: Formula) -> Optional[tuple[Formula, Formula]]:
    match f:
        case Imp(a, b):
            return (a, b)
        case Not(a):
            return (a, Bot())
    return None


class Prover:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self._names = itertools.count()

    def _fresh(self) -> str:
        return f"h{next(self._names)}"

    def prove(self, ctx: list[tuple[str, Formula]], goal: Formula, depth: int) -> Optional[Proof]:
        if depth < 0:
            return None
        options = list(self._options(ctx, goal, depth))
        self.rng.shuffle(options)
        for build in options:
            proof = build()
            if proof is not None:
                return proof
        return None

    def _options(self, ctx, goal, depth):
        # assumption
        for name, f in ctx:
            if f == goal:
                yield (lambda n=name: Proof("assumption"))

        # right rules (introductions on the goal)
        arrow = _as_arrow(goal)
        if arrow is not None:
            a, b = arrow
            def intro(a=a, b=b):
                h = self._fresh()
                sub = self.prove(ctx + [(h, a)], b, depth - 1)
                return Proof(f"intro {h}", [sub]) if sub else None
            yield intro
        match goal:
            case And(a, b):
                def conj(a=a, b=b):
                    l = self.prove(ctx, a, depth - 1)
                    r = self.prove(ctx, b, depth - 1)
                    return Proof("constructor", [l, r]) if l and r else None
                yield conj
            case Iff(a, b):
                def iff(a=a, b=b):
                    l = self.prove(ctx, Imp(a, b), depth - 1)
                    r = self.prove(ctx, Imp(b, a), depth - 1)
                    return Proof("constructor", [l, r]) if l and r else None
                yield iff
            case Or(a, b):
                def disj_l(a=a):
                    s = self.prove(ctx, a, depth - 1)
                    return Proof("left", [s]) if s else None
                def disj_r(b=b):
                    s = self.prove(ctx, b, depth - 1)
                    return Proof("right", [s]) if s else None
                yield disj_l
                yield disj_r

        # left rules (eliminations on hypotheses)
        for name, f in ctx:
            rest = [p for p in ctx if p[0] != name]
            match f:
                case And(a, b) | Iff(a, b):
                    comps = (a, b) if isinstance(f, And) else (Imp(a, b), Imp(b, a))
                    def elim_conj(name=name, rest=rest, comps=comps):
                        x, y = self._fresh(), self._fresh()
                        sub = self.prove(rest + [(x, comps[0]), (y, comps[1])], goal, depth - 1)
                        return Proof(f"obtain ⟨{x}, {y}⟩ := {name}", [sub]) if sub else None
                    yield elim_conj
                case Or(a, b):
                    def elim_disj(name=name, rest=rest, a=a, b=b):
                        x, y = self._fresh(), self._fresh()
                        l = self.prove(rest + [(x, a)], goal, depth - 1)
                        r = self.prove(rest + [(y, b)], goal, depth - 1)
                        return Proof(f"rcases {name} with {x} | {y}", [l, r]) if l and r else None
                    yield elim_disj
            ar = _as_arrow(f)
            if ar is not None and ar[1] == goal:
                def elim_arrow(name=name, ar=ar):
                    sub = self.prove(ctx, ar[0], depth - 1)
                    return Proof(f"apply {name}", [sub]) if sub else None
                yield elim_arrow

        # exfalso
        if goal != Bot():
            def ef():
                sub = self.prove(ctx, Bot(), depth - 1)
                return Proof("exfalso", [sub]) if sub else None
            yield ef


def linearize(p: Proof) -> list[str]:
    out = [p.tactic]
    for c in p.children:
        out += linearize(c)
    return out


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GeneratedProblem:
    signature: str
    atom_names: tuple[str, ...]
    formula: Formula
    tactics: tuple[str, ...]


def _signature(f: Formula) -> tuple[str, tuple[str, ...]]:
    names = tuple(sorted(atoms(f)))
    binder = f"({' '.join(names)} : Prop)" if names else ""
    return (f"{binder} : {render(f)}", names)


def generate(rng: random.Random, n_atoms=3, form_depth=3, prove_depth=8,
             length=(3, 12), weights=None) -> Optional[GeneratedProblem]:
    names = [chr(ord("A") + i) for i in range(n_atoms)]
    f = random_formula(rng, names, form_depth, weights)
    proof = Prover(rng).prove([], f, prove_depth)
    if proof is None:
        return None
    tactics = linearize(proof)
    if not (length[0] <= len(tactics) <= length[1]):
        return None
    sig, used = _signature(f)
    return GeneratedProblem(sig, used, f, tuple(tactics))


def sample(n: int, rng: random.Random, max_attempts: Optional[int] = None,
           **kw) -> list[GeneratedProblem]:
    max_attempts = max_attempts or 200 * n
    out: list[GeneratedProblem] = []
    for _ in range(max_attempts):
        gp = generate(rng, **kw)
        if gp is not None:
            out.append(gp)
            if len(out) >= n:
                break
    return out


# Difficulty tiers: bigger formulas (more atoms, deeper nesting) and longer
# proof windows raise the BFS-optimal length, widening the gap a learned policy
# must close. All tiers stay (near-)100% BFS-solvable and exercise all nine
# tactics, so harder only means deeper search, not unsolvable.
DIFFICULTY: dict[str, dict] = {
    "easy":   dict(n_atoms=3, form_depth=3, length=(3, 12)),
    "medium": dict(n_atoms=4, form_depth=4, length=(6, 16)),
    "hard":   dict(n_atoms=5, form_depth=5, length=(10, 24)),
}


def sample_by_level(n: int, rng: random.Random, levels: list[str],
                    **kw) -> dict[str, list[GeneratedProblem]]:
    """Sample n problems split as evenly as possible across the named difficulty
    tiers (remainder goes to the earlier tiers), grouped by tier. Extra kwargs
    override the tier's generator parameters."""
    if not levels:
        raise ValueError("no difficulty levels selected")
    out: dict[str, list[GeneratedProblem]] = {}
    k = len(levels)
    for i, lvl in enumerate(levels):
        n_i = n // k + (1 if i < n % k else 0)
        out[lvl] = sample(n_i, rng, **{**DIFFICULTY[lvl], **kw})
    return out


def sample_levels(n: int, rng: random.Random, levels: list[str],
                  **kw) -> list[GeneratedProblem]:
    """Flat pool across the named difficulty tiers (see sample_by_level)."""
    grouped = sample_by_level(n, rng, levels, **kw)
    return [gp for lvl in levels for gp in grouped[lvl]]


def tactic_histogram(problems: list[GeneratedProblem]) -> dict[str, int]:
    hist: dict[str, int] = {}
    for gp in problems:
        for t in gp.tactics:
            head = t.split()[0]
            hist[head] = hist.get(head, 0) + 1
    return hist


def balanced_sample(n: int, rng: random.Random, pool_factor: int = 10,
                    **kw) -> list[GeneratedProblem]:
    pool = sample(n * pool_factor, rng, **kw)
    chosen: list[GeneratedProblem] = []
    hist: dict[str, int] = {}
    remaining = list(pool)
    while remaining and len(chosen) < n:
        def richness(gp):
            return sum(1.0 / (1 + hist.get(t.split()[0], 0)) for t in gp.tactics)
        best = max(remaining, key=richness)
        remaining.remove(best)
        chosen.append(best)
        for t in best.tactics:
            head = t.split()[0]
            hist[head] = hist.get(head, 0) + 1
    return chosen


def verify(gp: GeneratedProblem, session) -> bool:
    """Replay the proof in Lean; True iff it closes. Requires a Lean session."""
    session.reset(gp.signature)
    last = None
    for t in gp.tactics:
        last = session.step(t)
        if not last.success:
            return False
    return bool(last and last.done)