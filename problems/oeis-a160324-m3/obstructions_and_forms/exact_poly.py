"""Exact multivariate polynomial arithmetic over Q (fractions.Fraction)
and canonical OEIS A160324 (m=3) witness/identity verification library.

Zero floating point. Designed to catch bracket-expansion, sign,
and congruence errors deterministically.
"""
from __future__ import annotations
from fractions import Fraction
from typing import Dict, Tuple, Iterable, Mapping

Monomial = Tuple[Tuple[str, int], ...]


def _norm_monom(items: Iterable[Tuple[str, int]]) -> Monomial:
    acc: Dict[str, int] = {}
    for var, exp in items:
        if exp < 0:
            raise ValueError(f"Negative exponent {exp} for {var}")
        if exp > 0:
            acc[var] = acc.get(var, 0) + exp
    return tuple(sorted(acc.items()))


class Poly:
    """Exact multivariate polynomial over Q."""

    def __init__(self, terms: Mapping[Monomial, Fraction | int] | None = None):
        self.terms: Dict[Monomial, Fraction] = {}
        if terms:
            for m, c in terms.items():
                fc = Fraction(c)
                if fc != 0:
                    nm = _norm_monom(m)
                    self.terms[nm] = self.terms.get(nm, Fraction(0)) + fc
                    if self.terms[nm] == 0:
                        del self.terms[nm]

    @staticmethod
    def const(c: int | Fraction) -> "Poly":
        return Poly({(): Fraction(c)})

    @staticmethod
    def var(name: str) -> "Poly":
        return Poly({((name, 1),): Fraction(1)})

    def __bool__(self) -> bool:
        return bool(self.terms)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (int, Fraction)):
            other = Poly.const(other)
        if not isinstance(other, Poly):
            return NotImplemented
        return self.terms == other.terms

    def __neg__(self) -> "Poly":
        return Poly({m: -c for m, c in self.terms.items()})

    def __add__(self, other: "Poly | int | Fraction") -> "Poly":
        if isinstance(other, (int, Fraction)):
            other = Poly.const(other)
        res = dict(self.terms)
        for m, c in other.terms.items():
            res[m] = res.get(m, Fraction(0)) + c
        return Poly(res)

    def __radd__(self, other: "int | Fraction") -> "Poly":
        return self.__add__(other)

    def __sub__(self, other: "Poly | int | Fraction") -> "Poly":
        if isinstance(other, (int, Fraction)):
            other = Poly.const(other)
        return self + (-other)

    def __rsub__(self, other: "int | Fraction") -> "Poly":
        return Poly.const(other) - self

    def __mul__(self, other: "Poly | int | Fraction") -> "Poly":
        if isinstance(other, (int, Fraction)):
            other = Poly.const(other)
        res: Dict[Monomial, Fraction] = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                nm = _norm_monom(list(m1) + list(m2))
                res[nm] = res.get(nm, Fraction(0)) + c1 * c2
        return Poly(res)

    def __rmul__(self, other: "int | Fraction") -> "Poly":
        return self.__mul__(other)

    def __truediv__(self, other: "int | Fraction") -> "Poly":
        if isinstance(other, (int, Fraction)):
            f = Fraction(other)
            if f == 0:
                raise ZeroDivisionError("Division by zero")
            return Poly({m: c / f for m, c in self.terms.items()})
        return NotImplemented

    def __pow__(self, exp: int) -> "Poly":
        if not isinstance(exp, int) or exp < 0:
            raise ValueError("Exponent must be a non-negative integer")
        res = Poly.const(1)
        base = self
        e = exp
        while e > 0:
            if e & 1:
                res = res * base
            base = base * base
            e >>= 1
        return res

    def eval(self, env: Mapping[str, int | Fraction]) -> Fraction:
        total = Fraction(0)
        for m, c in self.terms.items():
            val = c
            for var, exp in m:
                val *= Fraction(env[var]) ** exp
            total += val
        return total

    def subs(self, env: Mapping[str, "Poly | int | Fraction"]) -> "Poly":
        total = Poly.const(0)
        for m, c in self.terms.items():
            term = Poly.const(c)
            for var, exp in m:
                sub = env.get(var, Poly.var(var))
                if isinstance(sub, (int, Fraction)):
                    sub = Poly.const(sub)
                term = term * (sub ** exp)
            total = total + term
        return total

    def __repr__(self) -> str:
        if not self.terms:
            return "0"
        parts = []
        for m in sorted(self.terms.keys(), key=lambda k: (-sum(e for _, e in k), k)):
            c = self.terms[m]
            mstr = "*".join(f"{v}^{e}" if e > 1 else v for v, e in m)
            if not mstr:
                parts.append(str(c))
            elif c == 1:
                parts.append(mstr)
            elif c == -1:
                parts.append(f"-{mstr}")
            else:
                parts.append(f"{c}*{mstr}")
        return " + ".join(parts).replace("+ -", "- ")


def vars_poly(*names: str) -> Tuple[Poly, ...]:
    return tuple(Poly.var(n) for n in names)


# --- Canonical A160324 (m=3) exact predicates ---

def P5(y: int) -> int:
    return y * (3 * y - 1) // 2


def P6(z: int) -> int:
    return z * (2 * z - 1)


def verify_xyz(n: int, x: int, y: int, z: int) -> bool:
    """Strictly verify n = x^2 + P_5(y) + P_6(z) with x, y, z >= 0 integers."""
    if not (isinstance(n, int) and isinstance(x, int) and isinstance(y, int) and isinstance(z, int)):
        return False
    if n < 0 or x < 0 or y < 0 or z < 0:
        return False
    return x * x + P5(y) + P6(z) == n


def verify_uvx(M: int, u: int, v: int, x: int) -> Tuple[bool, Tuple[int, int, int] | None]:
    """Verify 4M = 24x^2 + u^2 + 3v^2 with valid signs/residues, returning (ok, (x,y,z))."""
    if M < 1 or (M - 1) % 6 != 0:
        return False, None
    n = (M - 1) // 6
    if 24 * x * x + u * u + 3 * v * v != 4 * M:
        return False, None
    if u % 6 != 5 or u < -1:
        return False, None
    if v % 4 != 3 or v < -1:
        return False, None
    xyz = (abs(x), (u + 1) // 6, (v + 1) // 4)
    return verify_xyz(n, *xyz), xyz


def verify_sphere_point(M: int, A: int, B: int, C: int) -> Tuple[bool, Tuple[int, int, int] | None]:
    """Verify A^2+B^2+C^2 = 2M and target sector conditions."""
    if A * A + B * B + C * C != 2 * M:
        return False, None
    S = A + B + C
    U = A - B
    V = A + B - 2 * C
    if S % 6 != 0 or U % 6 != 5 or V % 12 != 9:
        return False, None
    if U < -1 or V < -3:
        return False, None
    n = (M - 1) // 6
    xyz = (abs(S) // 6, (U + 1) // 6, (V + 3) // 12)
    return verify_xyz(n, *xyz), xyz


if __name__ == "__main__":
    # Self-test canonical identities symbolically
    x, y, z, A, B, C, a, b = vars_poly("x", "y", "z", "A", "B", "C", "a", "b")
    lhs = 24 * (x**2 + (3 * y**2 - y) / 2 + 2 * z**2 - z) + 4
    rhs = 24 * x**2 + (6 * y - 1)**2 + 3 * (4 * z - 1)**2
    assert lhs == rhs, f"Mismatch: {lhs - rhs}"

    S = A + B + C
    U = A - B
    V = A + B - 2 * C
    assert 2 * S**2 + 3 * U**2 + V**2 == 6 * (A**2 + B**2 + C**2)

    # 9-reduction identity
    assert 9 * (a**2 + 8 * b**2) == (3 * a)**2 + 8 * (3 * b)**2
    assert 9 * (a**2 + 8 * b**2) == (a + 8 * b)**2 + 8 * (a - b)**2

    # 25-reduction identity
    assert 25 * (a**2 + 24 * b**2) == (5 * a)**2 + 24 * (5 * b)**2
    assert 25 * (a**2 + 24 * b**2) == (a + 24 * b)**2 + 24 * (a - b)**2

    print("exact_poly.py self-tests PASSED.")
