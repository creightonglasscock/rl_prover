"""Peano-arithmetic domain: term/formula AST, Lean rendering, substitution,
rewriting, a sound-but-incomplete leaf closer, and a tiered template generator.

Atoms are =, ≤, < over Nat terms (0, succ, +, ×, variables); quantifiers ∀/∃
sit above the propositional connectives reused from prop_nd. PA is undecidable,
so unlike the propositional domain there is no closer and max-tier problems
need not be solvable by bounded search — that is the point. The leaf closer is
deliberately weak on equations (rfl / ground evaluation only) so identities
like 0 + n = n still require induction and rewriting; on ≤ / < it additionally
accepts linear goals valid by monomial comparison (rendered as omega in Lean).

Soundness gates (Lean-free): every generated formula must survive bounded
falsification, and gated tiers (all but max) are kept only if the BFS
solver proves them in the symbolic env (their tactics are stored for BC and
for Lean replay via verify)."""
from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import product
from typing import Optional

from prop_nd import And, Bot, Formula, Iff, Imp, Not, Or


# --------------------------------------------------------------------------- #
# Terms
# --------------------------------------------------------------------------- #
class Term:
    pass


@dataclass(frozen=True)
class Var(Term):
    name: str


@dataclass(frozen=True)
class Zero(Term):
    pass


@dataclass(frozen=True)
class Succ(Term):
    t: Term


@dataclass(frozen=True)
class Add(Term):
    l: Term
    r: Term


@dataclass(frozen=True)
class Mul(Term):
    l: Term
    r: Term


def num(n: int) -> Term:
    t: Term = Zero()
    for _ in range(n):
        t = Succ(t)
    return t


def as_num(t: Term) -> Optional[int]:
    n = 0
    while isinstance(t, Succ):
        n, t = n + 1, t.t
    return n if isinstance(t, Zero) else None


# --------------------------------------------------------------------------- #
# Formulas (atoms + quantifiers; connectives come from prop_nd)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Eq(Formula):
    l: Term
    r: Term


@dataclass(frozen=True)
class Le(Formula):
    l: Term
    r: Term


@dataclass(frozen=True)
class Lt(Formula):
    l: Term
    r: Term


@dataclass(frozen=True)
class Forall(Formula):
    var: str
    body: Formula


@dataclass(frozen=True)
class Exists(Formula):
    var: str
    body: Formula


ATOMS = (Eq, Le, Lt)
QUANTS = (Forall, Exists)


def forall(names: list[str], body: Formula) -> Formula:
    for v in reversed(names):
        body = Forall(v, body)
    return body


# --------------------------------------------------------------------------- #
# Rendering (Lean syntax)
# --------------------------------------------------------------------------- #
def render_term(t: Term) -> str:
    n = as_num(t)
    if n is not None:
        return str(n)
    match t:
        case Var(name):
            return name
        case Succ(s):
            return f"({render_term(s)} + 1)"
        case Add(l, r):
            return f"({render_term(l)} + {render_term(r)})"
        case Mul(l, r):
            return f"({render_term(l)} * {render_term(r)})"
    raise ValueError(t)


_REL = {Eq: "=", Le: "≤", Lt: "<"}


def render(f: Formula) -> str:
    match f:
        case Eq() | Le() | Lt():
            return f"{render_term(f.l)} {_REL[type(f)]} {render_term(f.r)}"
        case Forall(v, b):
            return f"(∀ {v} : Nat, {render(b)})"
        case Exists(v, b):
            return f"(∃ {v} : Nat, {render(b)})"
        case Bot():
            return "False"
        case Not(a):
            return f"¬{render(a)}"
        case And(l, r):
            return f"({render(l)} ∧ {render(r)})"
        case Or(l, r):
            return f"({render(l)} ∨ {render(r)})"
        case Imp(l, r):
            return f"({render(l)} → {render(r)})"
        case Iff(l, r):
            return f"({render(l)} ↔ {render(r)})"
    raise ValueError(f)


# --------------------------------------------------------------------------- #
# Free variables and substitution
# --------------------------------------------------------------------------- #
def term_vars(t: Term) -> set[str]:
    match t:
        case Var(n):
            return {n}
        case Succ(s):
            return term_vars(s)
        case Add(l, r) | Mul(l, r):
            return term_vars(l) | term_vars(r)
    return set()


def free_vars(f: Formula) -> set[str]:
    match f:
        case Eq(l, r) | Le(l, r) | Lt(l, r):
            return term_vars(l) | term_vars(r)
        case Forall(v, b) | Exists(v, b):
            return free_vars(b) - {v}
        case Not(a):
            return free_vars(a)
        case And(l, r) | Or(l, r) | Imp(l, r) | Iff(l, r):
            return free_vars(l) | free_vars(r)
    return set()


def subst_term(t: Term, var: str, s: Term) -> Term:
    match t:
        case Var(n):
            return s if n == var else t
        case Succ(a):
            return Succ(subst_term(a, var, s))
        case Add(l, r):
            return Add(subst_term(l, var, s), subst_term(r, var, s))
        case Mul(l, r):
            return Mul(subst_term(l, var, s), subst_term(r, var, s))
    return t


def subst(f: Formula, var: str, s: Term) -> Formula:
    match f:
        case Eq(l, r) | Le(l, r) | Lt(l, r):
            return type(f)(subst_term(l, var, s), subst_term(r, var, s))
        case Forall(v, b) | Exists(v, b):
            if v == var:
                return f
            if v in term_vars(s):  # capture: rename the binder first
                w = _fresh_name(v, free_vars(b) | term_vars(s) | {var})
                b = subst(b, v, Var(w))
                v = w
            return type(f)(v, subst(b, var, s))
        case Not(a):
            return Not(subst(a, var, s))
        case And(l, r) | Or(l, r) | Imp(l, r) | Iff(l, r):
            return type(f)(subst(l, var, s), subst(r, var, s))
    return f


def _fresh_name(base: str, taken: set[str]) -> str:
    i = 0
    while f"{base}{i}" in taken:
        i += 1
    return f"{base}{i}"


# --------------------------------------------------------------------------- #
# Evaluation (bounded falsification — a soundness gate, not a proof)
# --------------------------------------------------------------------------- #
def eval_term(t: Term, env: dict[str, int]) -> int:
    match t:
        case Var(n):
            return env[n]
        case Zero():
            return 0
        case Succ(s):
            return eval_term(s, env) + 1
        case Add(l, r):
            return eval_term(l, env) + eval_term(r, env)
        case Mul(l, r):
            return eval_term(l, env) * eval_term(r, env)
    raise ValueError(t)


def eval_formula(f: Formula, env: dict[str, int], bound: int) -> bool:
    match f:
        case Eq(l, r):
            return eval_term(l, env) == eval_term(r, env)
        case Le(l, r):
            return eval_term(l, env) <= eval_term(r, env)
        case Lt(l, r):
            return eval_term(l, env) < eval_term(r, env)
        case Forall(v, b):
            return all(eval_formula(b, {**env, v: k}, bound) for k in range(bound))
        case Exists(v, b):
            # Wider window than ∀: a witness may be a term over the ∀-bound
            # values (e.g. n + 3). Wider is always safe — it can only find
            # genuine witnesses — it just weakens the falsifier slightly.
            return any(eval_formula(b, {**env, v: k}, bound)
                       for k in range(bound * bound + 8))
        case Bot():
            return False
        case Not(a):
            return not eval_formula(a, env, bound)
        case And(l, r):
            return eval_formula(l, env, bound) and eval_formula(r, env, bound)
        case Or(l, r):
            return eval_formula(l, env, bound) or eval_formula(r, env, bound)
        case Imp(l, r):
            return (not eval_formula(l, env, bound)) or eval_formula(r, env, bound)
        case Iff(l, r):
            return eval_formula(l, env, bound) == eval_formula(r, env, bound)
    raise ValueError(f)


def _deep_atom_terms(f: Formula) -> list[Term]:
    match f:
        case Eq(l, r) | Le(l, r) | Lt(l, r):
            return [l, r]
        case Forall(_, b) | Exists(_, b) | Not(b):
            return _deep_atom_terms(b)
        case And(l, r) | Or(l, r) | Imp(l, r) | Iff(l, r):
            return _deep_atom_terms(l) + _deep_atom_terms(r)
    return []


def bounded_true(f: Formula, bound: int = 4) -> bool:
    """True unless some assignment of free vars in [0, bound) (with quantifiers
    ranging over the same window) falsifies f. False return = f is invalid for
    ∀/free-var counterexamples; the window is widened past every constant in
    the formula so a true ∃ is never missed for lack of a large witness."""
    consts = [eval_term(t, {v: 0 for v in term_vars(t)})
              for t in _deep_atom_terms(f)] or [0]
    bound = max(bound, max(consts) + 2)
    fv = sorted(free_vars(f))
    return all(eval_formula(f, dict(zip(fv, vals)), bound)
               for vals in product(range(bound), repeat=len(fv)))


# --------------------------------------------------------------------------- #
# Leaf closer (sound, deliberately weak on equations)
# --------------------------------------------------------------------------- #
def _poly(t: Term) -> Optional[dict[tuple[str, ...], int]]:
    """Term as a polynomial {sorted-var-monomial: coeff}; () is the constant."""
    match t:
        case Zero():
            return {}
        case Var(n):
            return {(n,): 1}
        case Succ(s):
            p = _poly(s)
            if p is None:
                return None
            return {**p, (): p.get((), 0) + 1}
        case Add(l, r):
            pl, pr = _poly(l), _poly(r)
            if pl is None or pr is None:
                return None
            out = dict(pl)
            for m, c in pr.items():
                out[m] = out.get(m, 0) + c
            return out
        case Mul(l, r):
            pl, pr = _poly(l), _poly(r)
            if pl is None or pr is None:
                return None
            out: dict[tuple[str, ...], int] = {}
            for m1, c1 in pl.items():
                for m2, c2 in pr.items():
                    m = tuple(sorted(m1 + m2))
                    out[m] = out.get(m, 0) + c1 * c2
            return out
    return None


def leaf_tactic(goal: Formula) -> Optional[str]:
    """Lean tactic that closes the goal, or None. Equations close only by rfl
    (syntactic identity) or decide (ground); ≤/< additionally by a linear
    monomial comparison (every monomial coefficient ≤, rendered as omega)."""
    if not isinstance(goal, ATOMS):
        return None
    ground = not (term_vars(goal.l) | term_vars(goal.r))
    if ground:
        return "decide" if eval_formula(goal, {}, 0) else None
    if isinstance(goal, Eq):
        return "rfl" if goal.l == goal.r else None
    pl, pr = _poly(goal.l), _poly(goal.r)
    if pl is None or pr is None:
        return None
    if any(len(m) > 1 for m in list(pl) + list(pr)):  # omega is linear-only
        return None
    if isinstance(goal, Lt):
        pl = {**pl, (): pl.get((), 0) + 1}
    if all(c <= pr.get(m, 0) for m, c in pl.items()):
        return "omega"
    return None


# --------------------------------------------------------------------------- #
# Pattern matching and rewriting
# --------------------------------------------------------------------------- #
def match_term(pat: Term, t: Term, pvars: frozenset[str],
               sub: dict[str, Term]) -> Optional[dict[str, Term]]:
    if isinstance(pat, Var) and pat.name in pvars:
        bound = sub.get(pat.name)
        if bound is None:
            return {**sub, pat.name: t}
        return sub if bound == t else None
    if type(pat) is not type(t):
        return None
    match pat:
        case Var(n):
            return sub if n == t.name else None
        case Zero():
            return sub
        case Succ(a):
            return match_term(a, t.t, pvars, sub)
        case Add(l, r) | Mul(l, r):
            s = match_term(l, t.l, pvars, sub)
            return None if s is None else match_term(r, t.r, pvars, s)
    return None


def _find_instance(t: Term, lhs: Term, pvars: frozenset[str]) -> Optional[dict[str, Term]]:
    sub = match_term(lhs, t, pvars, {})
    if sub is not None:
        return sub
    for child in {Succ: lambda: [t.t], Add: lambda: [t.l, t.r],
                  Mul: lambda: [t.l, t.r]}.get(type(t), list)():
        sub = _find_instance(child, lhs, pvars)
        if sub is not None:
            return sub
    return None


def _replace_all(t: Term, old: Term, new: Term) -> Term:
    if t == old:
        return new
    match t:
        case Succ(a):
            return Succ(_replace_all(a, old, new))
        case Add(l, r):
            return Add(_replace_all(l, old, new), _replace_all(r, old, new))
        case Mul(l, r):
            return Mul(_replace_all(l, old, new), _replace_all(r, old, new))
    return t


def _atom_terms(f: Formula) -> list[Term]:
    """Terms of the atoms in f, skipping quantified subformulas (Lean's rw
    cannot rewrite under binders)."""
    match f:
        case Eq(l, r) | Le(l, r) | Lt(l, r):
            return [l, r]
        case Not(a):
            return _atom_terms(a)
        case And(l, r) | Or(l, r) | Imp(l, r) | Iff(l, r):
            return _atom_terms(l) + _atom_terms(r)
    return []


def _map_atoms(f: Formula, fn) -> Formula:
    match f:
        case Eq(l, r) | Le(l, r) | Lt(l, r):
            return type(f)(fn(l), fn(r))
        case Not(a):
            return Not(_map_atoms(a, fn))
        case And(l, r) | Or(l, r) | Imp(l, r) | Iff(l, r):
            return type(f)(_map_atoms(l, fn), _map_atoms(r, fn))
    return f


def rewrite(f: Formula, lhs: Term, rhs: Term, pvars: frozenset[str]) -> Optional[Formula]:
    """Rewrite f with lhs = rhs: find the first matching instance (leftmost in
    the atoms, outermost-first in each term), then — like Lean's rw — replace
    every occurrence of that instantiated lhs. None if no match or no change."""
    for t in _atom_terms(f):
        sub = _find_instance(t, lhs, pvars)
        if sub is not None:
            old, new = lhs, rhs
            for v, s in sub.items():
                old, new = subst_term(old, v, s), subst_term(new, v, s)
            if term_vars(new) & pvars:  # rhs pattern var the lhs never bound
                return None
            out = _map_atoms(f, lambda u: _replace_all(u, old, new))
            return out if out != f else None
    return None


def as_rewrite(f: Formula) -> Optional[tuple[Term, Term, frozenset[str]]]:
    """View a (∀-prefixed) equation hypothesis as a rewrite rule."""
    pvars = []
    while isinstance(f, Forall):
        pvars.append(f.var)
        f = f.body
    if isinstance(f, Eq):
        return f.l, f.r, frozenset(pvars)
    return None


_a, _b = Var("@a"), Var("@b")  # pattern vars; @ cannot collide with object vars
LEMMAS: list[tuple[str, Term, Term]] = [
    ("Nat.add_zero", Add(_a, Zero()), _a),
    ("Nat.add_succ", Add(_a, Succ(_b)), Succ(Add(_a, _b))),
    ("Nat.succ_add", Add(Succ(_a), _b), Succ(Add(_a, _b))),
    ("Nat.mul_zero", Mul(_a, Zero()), Zero()),
    ("Nat.mul_succ", Mul(_a, Succ(_b)), Add(Mul(_a, _b), _a)),
]
_PVARS = frozenset({"@a", "@b"})


def lemma_rewrite(f: Formula, lemma_idx: int) -> Optional[Formula]:
    _, lhs, rhs = LEMMAS[lemma_idx]
    return rewrite(f, lhs, rhs, _PVARS)


# --------------------------------------------------------------------------- #
# Problem generation: per-tier template pools
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PAProblem:
    signature: str
    formula: Formula
    tier: str
    tactics: Optional[tuple[str, ...]] = None  # BFS proof when the tier is gated
    # Same proof as env actions, for BC. None = unknown (BFS on demand);
    # () = ungated tier, BFS not expected to succeed, skip it.
    actions: Optional[tuple[int, ...]] = None


def _trivial(rng: random.Random) -> Formula:
    n, c = Var("n"), rng.randint(1, 4)
    return rng.choice([
        lambda: Forall("n", Eq(Add(n, Zero()), n)),
        lambda: Forall("n", Eq(Add(Zero(), n), n)),
        lambda: Forall("n", Eq(Mul(n, Zero()), Zero())),
        lambda: Forall("n", Eq(Mul(Zero(), n), Zero())),
        lambda: Forall("n", Eq(Add(n, num(c)), Succ(Add(n, num(c - 1))))),
        lambda: Forall("n", Le(n, Add(n, num(c)))),
        lambda: Exists("m", Eq(Var("m"), Add(num(rng.randint(0, 5)), num(c)))),
        lambda: Exists("m", Lt(num(rng.randint(0, 5)), Var("m"))),
    ])()


def _easy(rng: random.Random) -> Formula:
    n, m, c = Var("n"), Var("m"), rng.randint(2, 4)
    comm = forall(["a", "b"], Eq(Add(Var("a"), Var("b")), Add(Var("b"), Var("a"))))
    return rng.choice([
        lambda: Forall("n", Eq(Mul(num(1), n), n)),
        lambda: Forall("n", Eq(Mul(n, num(1)), n)),
        lambda: Forall("n", Eq(Add(Succ(n), num(c)), Succ(Add(n, num(c))))),
        lambda: Imp(comm, Forall("n", Eq(Add(n, num(c)), Add(num(c), n)))),
        lambda: Forall("n", Exists("m", Eq(m, Add(n, num(c))))),
        lambda: Forall("n", Exists("m", Lt(n, m))),
        lambda: Exists("m", Forall("n", Le(m, n))),
        lambda: Forall("n", And(Le(Zero(), n), Le(n, Add(n, num(c))))),
    ])()


def _medium(rng: random.Random) -> Formula:
    """First bridge tier above the quantifier/×-identity goals: single-induction
    lemmas with a constant coefficient/offset (proof length ~7-11, BFS-solvable
    so the tier yields BC demos). Each is a stepping stone to a
    variable-on-variable max goal — n+c=c+n bootstraps commutativity,
    n+(m+d)=(n+m)+d associativity, 2·n=n+n the doubling and distribution
    facts."""
    n, m = Var("n"), Var("m")
    c, d = rng.randint(1, 3), rng.randint(1, 2)
    return rng.choice([
        lambda: Forall("n", Eq(Add(n, num(c)), Add(num(c), n))),
        lambda: forall(["n", "m"],
                       Eq(Add(n, Add(m, num(d))), Add(Add(n, m), num(d)))),
        lambda: Forall("n", Eq(Mul(num(2), n), Add(n, n))),
        lambda: Forall("n", Eq(Mul(num(2), Succ(n)), Succ(Succ(Add(n, n))))),
    ])()


def _hard(rng: random.Random) -> Formula:
    """Second bridge tier, the skill midpoint between medium and max. The
    medium→max gap is one specific skill: medium's single inductions carry a
    *constant* hypothesis (n+c=c+n), whereas max needs the induction hypothesis
    to carry a second universally-quantified *variable* (n+m=m+n). Each hard
    goal is a constrained instance of a max identity — associativity with a
    repeated/passenger variable, or distribution of a fixed coefficient 2 — so
    it exercises exactly that variable-carrying IH yet stays BFS-solvable
    (proof length ~16-20, gated, yields BC demos). Excluded are the
    succ_add/add_succ-shaped lemmas, which collapse to a single built-in
    rewrite and so teach no induction at all."""
    n, m = Var("n"), Var("m")
    return rng.choice([
        lambda: forall(["n", "m"], Eq(Add(Add(n, m), m), Add(n, Add(m, m)))),
        lambda: forall(["n", "m"], Eq(Add(m, Add(n, n)), Add(Add(m, n), n))),
        lambda: forall(["n", "m"],
                       Eq(Mul(num(2), Add(n, m)),
                          Add(Mul(num(2), n), Mul(num(2), m)))),
        lambda: forall(["n", "m"], Eq(Add(Mul(num(2), n), m), Add(n, Add(n, m)))),
    ])()


def _max(rng: random.Random) -> Formula:
    """Top tier: variable-on-variable identities that need an induction
    hypothesis carrying a second universally-quantified variable. Every
    template is in-env provable (a BFS proof exists, so guided search can
    close it) — the earlier mul_comm / distributivity / n+m=0→n=0 templates
    were dropped because they have no proof in this action space (missing
    zero_mul/succ_mul, degree-2 monomial reasoning, and succ_ne_zero
    respectively) and so were dead weight in the eval. What is left spans a
    difficulty range that resists greedy BC at the top end (multi-variable
    rearrangements with len-16..21 proofs and nested induction) while staying
    reachable under the search budget — "possible but not all solved by BC."."""
    n, m, k, l = Var("n"), Var("m"), Var("k"), Var("l")
    return rng.choice([
        # inherently nested (no single-induction proof in this env)
        lambda: forall(["n", "m"], Eq(Add(n, m), Add(m, n))),
        lambda: Forall("n", Exists("m", Eq(Add(m, m), Mul(num(2), n)))),
        # single-induction anchors (greedy BC reaches these)
        lambda: forall(["n", "m", "k"], Eq(Add(Add(n, m), k), Add(n, Add(m, k)))),
        lambda: Forall("n", Eq(Mul(n, num(2)), Add(n, n))),
        # harder multi-variable rearrangements: provable (BFS len 16..21) but
        # past the greedy horizon, so they keep BC off the ceiling
        lambda: forall(["n", "m", "k"], Eq(Add(n, Add(m, k)), Add(k, Add(m, n)))),
        lambda: forall(["n", "m", "k"], Eq(Add(Add(n, m), k), Add(k, Add(n, m)))),
        lambda: forall(["n", "m", "k", "l"],
                       Eq(Add(Add(n, m), Add(k, l)), Add(n, Add(m, Add(k, l))))),
    ])()


# Tiers: trivial = single-var identities needing rewrites and at most one
# induction (the PPO cold-start tier); easy = ×-identities, quantifier
# alternation, and instantiating a quantified helper hypothesis; medium =
# single inductions whose hypothesis carries a constant (n+c=c+n) — the first
# bootstrapping bridge; hard = constrained instances of the max identities
# (associativity with a repeated variable, distribution of a fixed coefficient)
# whose induction hypothesis carries a second variable — the same skill max
# needs, restricted enough to stay BFS-solvable; medium and hard are both
# gate=True so they produce BC demos and a BFS baseline; max = unrestricted
# variable-on-variable commutativity/associativity and multi-variable
# rearrangements (all in-env provable, len 12..21), gate=False so the tier is
# used only for eval — guided search reaches them but greedy BC tops out below.
DIFFICULTY: dict[str, dict] = {
    "trivial": dict(template=_trivial, gate=True),
    "easy":    dict(template=_easy, gate=True),
    "medium":  dict(template=_medium, gate=True),
    "hard":    dict(template=_hard, gate=True),
    "max":     dict(template=_max, gate=False),
}


def _signature(f: Formula) -> str:
    return f": {render(f)}"


def generate(rng: random.Random, tier: str, solve_budget: int = 30000,
             max_steps: int = 30) -> Optional[PAProblem]:
    spec = DIFFICULTY[tier]
    f = spec["template"](rng)
    assert bounded_true(f), f"generated invalid formula: {render(f)}"
    tactics, actions = None, ()
    if spec["gate"]:
        from pa_env import PAEnv  # deferred: pa_env imports this module
        from solver import solve
        env = PAEnv(max_steps=max_steps)
        found = solve(env, PAProblem(_signature(f), f, tier),
                      max_steps=max_steps, node_budget=solve_budget)
        if found is None:
            return None
        env.reset(PAProblem(_signature(f), f, tier))
        for a in found:
            env.step(a)
        tactics, actions = tuple(env.tactics), tuple(found)
    return PAProblem(_signature(f), f, tier, tactics, actions)


def sample(n: int, rng: random.Random, tier: str,
           max_attempts: Optional[int] = None, **kw) -> list[PAProblem]:
    try:
        from tqdm import tqdm
    except ImportError:  # progress bar is optional
        def tqdm(*_a, **_k):
            import contextlib
            return contextlib.nullcontext(type("_B", (), {"update": lambda s, k: None})())
    max_attempts = max_attempts or 50 * n
    out: list[PAProblem] = []
    with tqdm(total=n, desc=f"sample {tier}", unit="prob") as bar:
        for _ in range(max_attempts):
            p = generate(rng, tier, **kw)
            if p is not None:
                out.append(p)
                bar.update(1)
                if len(out) >= n:
                    break
    return out


def sample_by_level(n: int, rng: random.Random, levels: list[str],
                    **kw) -> dict[str, list[PAProblem]]:
    if not levels:
        raise ValueError("no difficulty levels selected")
    out: dict[str, list[PAProblem]] = {}
    k = len(levels)
    for i, lvl in enumerate(levels):
        n_i = n // k + (1 if i < n % k else 0)
        out[lvl] = sample(n_i, rng, lvl, **kw)
    return out


def sample_levels(n: int, rng: random.Random, levels: list[str],
                  **kw) -> list[PAProblem]:
    grouped = sample_by_level(n, rng, levels, **kw)
    return [p for lvl in levels for p in grouped[lvl]]


def verify(p: PAProblem, session) -> bool:
    """Replay the stored BFS proof in Lean; True iff it closes."""
    if p.tactics is None:
        return False
    session.reset(p.signature)
    last = None
    for t in p.tactics:
        last = session.step(t)
        if not last.success:
            return False
    return bool(last and last.done)
