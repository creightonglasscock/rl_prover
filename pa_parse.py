"""Parse Lean-printed PA formulas back into the pa.Formula/Term AST.

The inverse of `pa.render`, robust to how Lean's pretty-printer actually shows a
goal (which is what the served tactic feeds us, not the source text): binders
may be grouped and parenthesised with an explicit type (`∀ (n m : ℕ),`), the
type may be `Nat` or `ℕ` or dropped (`∃ m,`), and terms carry only the
parentheses precedence requires.

Grammar (loosest first). Connective precedence/associativity matches Lean and
prop_parse: ↔, →, ∨, ∧ right-associative, ¬ tightest; relations (=, ≤, <) bind
looser than the term operators + (left-assoc) and * (left-assoc, tighter than +).

    formula := iff
    iff     := imp ('↔' iff)?
    imp     := or  ('→' imp)?
    or      := and ('∨' or)?
    and     := unary ('∧' and)?
    unary   := '¬' unary | quantifier | atom
    quant   := ('∀'|'∃') binders ',' formula
    atom    := 'False' | '⊥' | '(' formula ')' | relation
    relation:= term ('='|'≤'|'<') term
    term    := mul ('+' mul)*
    mul     := factor ('*' factor)*
    factor  := '(' term ')' | number | ident

`render` is lossy: both Succ(t) and Add(t, 1) print as `t + 1`, so this parser
canonicalises every `t + 1` / numeral to the Add/num reading. (Same fidelity
caveat the handoff already records for the engine↔Lean boundary.)
"""
from __future__ import annotations

from pa import (
    Add, Eq, Exists, Forall, Le, Lt, Mul, Term, Var, Zero, num,
)
from prop_nd import And, Bot, Formula, Iff, Imp, Not, Or

# Single-codepoint tokens. `:` and `,` only appear inside binders.
_SYMBOLS = set("∀∃¬∧∨→↔≤<=+*⊥():,")
_REL = {"=": Eq, "≤": Le, "<": Lt}
_TYPE_NAMES = {"Nat", "ℕ"}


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
            while j < len(s) and (s[j].isalnum() or s[j] in "_'") and s[j] not in _SYMBOLS:
                j += 1
            if j == i:
                raise ValueError(f"bad char {c!r} in {s!r}")
            out.append(s[i:j])
            i = j
    return out


class _P:
    def __init__(self, toks: list[str]):
        self.toks, self.i = toks, 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def eat(self, t=None):
        cur = self.peek()
        if t is not None and cur != t:
            raise ValueError(f"expected {t!r}, got {cur!r}")
        self.i += 1
        return cur

    # ---- formula levels -----------------------------------------------------
    def iff(self) -> Formula:
        left = self.imp()
        if self.peek() == "↔":
            self.eat()
            return Iff(left, self.iff())
        return left

    def imp(self) -> Formula:
        left = self.or_()
        if self.peek() == "→":
            self.eat()
            return Imp(left, self.imp())
        return left

    def or_(self) -> Formula:
        left = self.and_()
        if self.peek() == "∨":
            self.eat()
            return Or(left, self.or_())
        return left

    def and_(self) -> Formula:
        left = self.unary()
        if self.peek() == "∧":
            self.eat()
            return And(left, self.and_())
        return left

    def unary(self) -> Formula:
        t = self.peek()
        if t == "¬":
            self.eat()
            return Not(self.unary())
        if t in ("∀", "∃"):
            return self.quantifier(t)
        return self.atom()

    def quantifier(self, kind: str) -> Formula:
        self.eat(kind)
        names: list[str] = []
        while self.peek() != ",":
            tok = self.peek()
            if tok is None:
                raise ValueError("unterminated quantifier binder")
            if tok == "(":                      # ( names : Type )
                self.eat("(")
                while self.peek() not in (":", ")"):
                    names.append(self.eat())
                if self.peek() == ":":
                    self.eat()
                    while self.peek() != ")":   # skip the type annotation
                        self.eat()
                self.eat(")")
            elif tok == ":":                    # bare `names : Type`
                self.eat()
                while self.peek() != ",":       # skip the type annotation
                    self.eat()
            else:                               # bare binder name
                names.append(self.eat())
        self.eat(",")
        body = self.iff()
        ctor = Forall if kind == "∀" else Exists
        for v in reversed(names):
            if v not in _TYPE_NAMES:
                body = ctor(v, body)
        return body

    def atom(self) -> Formula:
        t = self.peek()
        if t in ("False", "⊥"):
            self.eat()
            return Bot()
        if t == "(":
            # Ambiguous: a parenthesised formula, or a relation whose first term
            # is parenthesised. Try the relation; on failure, rewind and read a
            # grouped formula (the term parser rejects connective tokens).
            save = self.i
            try:
                return self.relation()
            except ValueError:
                self.i = save
                self.eat("(")
                inner = self.iff()
                self.eat(")")
                return inner
        return self.relation()

    def relation(self) -> Formula:
        left = self.term()
        op = self.peek()
        if op not in _REL:
            raise ValueError(f"expected a relation, got {op!r}")
        self.eat()
        return _REL[op](left, self.term())

    # ---- term levels --------------------------------------------------------
    def term(self) -> Term:
        left = self.mul()
        while self.peek() == "+":
            self.eat()
            left = Add(left, self.mul())
        return left

    def mul(self) -> Term:
        left = self.factor()
        while self.peek() == "*":
            self.eat()
            left = Mul(left, self.factor())
        return left

    def factor(self) -> Term:
        t = self.peek()
        if t == "(":
            self.eat("(")
            inner = self.term()
            self.eat(")")
            return inner
        if t is None or t in _SYMBOLS:
            raise ValueError(f"unexpected {t!r} in term")
        self.eat()
        if t.isdigit():
            return num(int(t))
        return Var(t)


def parse(s: str) -> Formula:
    p = _P(_tokens(s))
    f = p.iff()
    if p.peek() is not None:
        raise ValueError(f"trailing tokens {p.toks[p.i:]} in {s!r}")
    return f
