"""Parse Lean-printed propositional formulas back into the Formula AST.

Lean prints with Unicode connectives and minimal parentheses by precedence
(¬ tightest, then ∧, ∨, →, ↔; ∧ ∨ → ↔ right-associative). The parser implements
that grammar; `lean_pp` renders the same minimal-paren form for round-trip tests.
"""
from __future__ import annotations

from prop_nd import And, Atom, Bot, Formula, Iff, Imp, Not, Or

_SYMBOLS = {"∧", "∨", "→", "¬", "↔", "(", ")"}


def _tokens(s: str) -> list[str]:
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
        elif c in _SYMBOLS:
            out.append(c)
            i += 1
        else:
            j = i
            while j < len(s) and (s[j].isalnum() or s[j] in "_'"):
                j += 1
            if j == i:
                raise ValueError(f"bad char {c!r} in {s!r}")
            out.append(s[i:j])
            i = j
    return out


class _P:
    def __init__(self, toks):
        self.toks, self.i = toks, 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def eat(self, t=None):
        cur = self.peek()
        if t is not None and cur != t:
            raise ValueError(f"expected {t!r}, got {cur!r}")
        self.i += 1
        return cur

    def iff(self):
        left = self.imp()
        if self.peek() == "↔":
            self.eat()
            return Iff(left, self.iff())
        return left

    def imp(self):
        left = self.or_()
        if self.peek() == "→":
            self.eat()
            return Imp(left, self.imp())
        return left

    def or_(self):
        left = self.and_()
        if self.peek() == "∨":
            self.eat()
            return Or(left, self.or_())
        return left

    def and_(self):
        left = self.not_()
        if self.peek() == "∧":
            self.eat()
            return And(left, self.and_())
        return left

    def not_(self):
        if self.peek() == "¬":
            self.eat()
            return Not(self.not_())
        return self.atom()

    def atom(self):
        t = self.peek()
        if t == "(":
            self.eat("(")
            inner = self.iff()
            self.eat(")")
            return inner
        if t in ("False", "⊥"):
            self.eat()
            return Bot()
        if t is None or t in _SYMBOLS:
            raise ValueError(f"unexpected {t!r}")
        self.eat()
        return Atom(t)


def parse(s: str) -> Formula:
    p = _P(_tokens(s))
    f = p.iff()
    if p.peek() is not None:
        raise ValueError(f"trailing tokens in {s!r}")
    return f


_PREC = {Iff: 0, Imp: 1, Or: 2, And: 3, Not: 4, Atom: 5, Bot: 5}
_OP = {And: "∧", Or: "∨", Imp: "→", Iff: "↔"}


def lean_pp(f: Formula, parent_prec: int = -1) -> str:
    match f:
        case Atom(n):
            return n
        case Bot():
            return "False"
        case Not(a):
            return "¬" + lean_pp(a, _PREC[Not])
        case _:
            op = _OP[type(f)]
            p = _PREC[type(f)]
            # right-associative: left child needs strictly higher prec, right child equal ok
            s = f"{lean_pp(f.l, p + 1)} {op} {lean_pp(f.r, p)}"
            return f"({s})" if p < parent_prec else s
