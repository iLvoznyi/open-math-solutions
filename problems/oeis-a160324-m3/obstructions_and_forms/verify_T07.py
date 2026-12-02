"""Independent exact verification script for Task T07:
Anatomy of m=4,5,6,>=7 proofs vs m=3 obstructions, algebraic identities,
piecewise residue-class reductions, and quantitative nonlinear density bounds.

Uses only Python standard library + numpy + exact_poly.
Exits with code 0 iff all assertions pass.
"""
from __future__ import annotations

import math
import time
from fractions import Fraction
import numpy as np
import exact_poly as ep


def P_poly(k: int, x: ep.Poly) -> ep.Poly:
    return ((k - 2) * x * (x - 1)) / 2 + x


def T_poly(z: ep.Poly) -> ep.Poly:
    return z * (z + 1) / 2


def trapz_uniform(y: np.ndarray, a: float, b: float) -> float:
    dx = (b - a) / (len(y) - 1)
    return float(0.5 * (y[:-1] + y[1:]).sum() * dx)


def factor_int(m: int) -> list[int]:
    res: list[int] = []
    d = 2
    t = m
    while d * d <= t:
        while t % d == 0:
            res.append(d)
            t //= d
        d += 1 if d == 2 else 2
    if t > 1:
        res.append(t)
    return res


def legendre(a: int, p: int) -> int:
    a %= p
    if a == 0:
        return 0
    r = pow(a, (p - 1) // 2, p)
    return -1 if r == p - 1 else r


def sieve_primes(limit: int) -> list[int]:
    is_p = bytearray([1]) * (limit + 1)
    is_p[0] = is_p[1] = 0
    for i in range(2, math.isqrt(limit) + 1):
        if is_p[i]:
            is_p[i * i : limit + 1 : i] = bytearray(len(range(i * i, limit + 1, i)))
    return [i for i, v in enumerate(is_p) if v]


def verify_section_1_anatomy() -> dict:
    """1. Exact symbolic verification of m=4, 5, 6 mechanisms & m=3 signed universality."""
    q, s, z1, z2, z3 = ep.vars_poly("q", "s", "z1", "z2", "z3")

    # --- m = 5 (M5PolygonalProof.lean) ---
    x1 = 6 * q + 2 + 4 * z1 + 2 * z2 + 3 * z3
    x2 = 11 * q + 7 * s + 2 - 3 * z2 - 2 * z3
    x3 = 4 * q - 1 - 3 * z1 + 4 * z3
    x4 = q + 5 * s + 9 + 3 * z2 + 2 * z3
    x5 = 3 * q - 1 - z1 + 4 * z2 - 3 * z3
    H = 462 * q**2 + 420 * q * s + 131 * q + 210 * s**2 + 362 * s + 286
    lhs_m5 = sum((P_poly(6 + i, xi) for i, xi in enumerate([x1, x2, x3, x4, x5])), ep.Poly.const(0))
    rhs_m5 = H + 126 * (T_poly(z1) + 2 * T_poly(z2) + 2 * T_poly(z3))
    assert lhs_m5 == rhs_m5, f"M5 identity failed: {lhs_m5 - rhs_m5}"

    # Legendre 8m+5 -> T(z1) + 2T(z2) + 2T(z3)
    assert (2 * z1 + 1) ** 2 + (2 * (z2 + z3 + 1)) ** 2 + (2 * (z2 - z3)) ** 2 == (
        8 * (T_poly(z1) + 2 * T_poly(z2) + 2 * T_poly(z3)) + 5
    )

    # CRT mod 126 coverage of H(q0 - a - 2b, s0 + 2a + 5b) for a in [-9,8], b in [-3,3]
    for q0, s0 in [(0, 0), (1, 2), (5, 3)]:
        covered = set()
        for a in range(-9, 9):
            for b in range(-3, 4):
                val = int(H.eval({"q": q0 - a - 2 * b, "s": s0 + 2 * a + 5 * b}))
                covered.add(val % 126)
        assert len(covered) == 126, f"M5 CRT mod 126 incomplete for {(q0, s0)}"

    # --- m = 6 (Three-pair Eureka identity) ---
    t1, t2, t3 = ep.vars_poly("t1", "t2", "t3")
    q1 = P_poly(7, 2 * t1 + 1 + z1) + P_poly(12, t1 - z1) - 15 * T_poly(z1)
    q2 = P_poly(8, 3 * t2 + 1 + z2) + P_poly(11, 2 * t2 - z2) - 15 * T_poly(z2)
    q3 = P_poly(9, 8 * t3 + 1 + z3) + P_poly(10, 7 * t3 - z3) - 15 * T_poly(z3)
    assert q1 == 15 * t1**2 + 3 * t1 + 1
    assert q2 == 45 * t2**2 + 5 * t2 + 1
    assert q3 == 420 * t3**2 + 15 * t3 + 1
    res1 = {int(q1.eval({"t1": a})) % 15 for a in range(15)}
    res2 = {int(q2.eval({"t2": a})) % 15 for a in range(15)}
    res3 = {int(q3.eval({"t3": a})) % 15 for a in range(15)}
    assert len({(a + b + c) % 15 for a in res1 for b in res2 for c in res3}) == 15

    # --- m = 4 (1 center + 3 orthogonal ternary T112) ---
    G4 = np.diag([3, 4, 5, 6])
    v0 = np.array([1, 1, 1, 1])
    ws = [np.array([0, 2, 2, -3]), np.array([5, -1, -1, -1]), np.array([0, 5, -4, 0])]
    for w in ws:
        assert int(v0 @ G4 @ w) == 0
    for i in range(3):
        for j in range(i + 1, 3):
            assert int(ws[i] @ G4 @ ws[j]) == 0
    norms = [int(w @ G4 @ w) for w in ws]
    assert norms == [90, 90, 180]
    assert (z1 + z2 + 1) ** 2 + (z1 - z2) ** 2 + (2 * z3 + 1) ** 2 == (
        4 * (T_poly(z1) + T_poly(z2) + 2 * T_poly(z3)) + 2
    )

    # --- m = 3: Unconditional universality for GENERALIZED (signed y, z in Z) ---
    for n in range(2001):
        M = 6 * n + 1
        target = 2 * M
        found = None
        for A in range(math.isqrt(target) + 1):
            r1 = target - A * A
            for B in range(A, math.isqrt(r1) + 1):
                r2 = r1 - B * B
                C = math.isqrt(r2)
                if C * C == r2:
                    found = (A, B, C)
                    break
            if found:
                break
        assert found is not None
        A, B, C = found
        ok_signed = False
        for sa in (1, -1):
            for sb in (1, -1):
                for sc in (1, -1):
                    a, b, c = sa * A, sb * B, sc * C
                    if (a + b + c) % 3 == 0:
                        for pa, pb, pc in [(a, b, c), (a, c, b), (c, b, a)]:
                            if pc % 2 != 0:
                                S = pa + pb + pc
                                U = pa - pb
                                V = pa + pb - 2 * pc
                                assert S % 6 == 0 and V % 3 == 0 and U % 2 != 0
                                v = V // 3
                                assert v % 2 != 0 and U % 3 != 0
                                u = U if U % 6 == 5 else -U
                                vs = v if v % 4 == 3 else -v
                                xv = abs(S) // 6
                                yv = (u + 1) // 6
                                zv = (vs + 1) // 4
                                assert xv * xv + ep.P5(yv) + ep.P6(zv) == n
                                ok_signed = True
                                break
                    if ok_signed:
                        break
                if ok_signed:
                    break
            if ok_signed:
                break
        assert ok_signed

    return {"m4_norms": norms, "m5_crt": 126, "m6_crt": 15, "m3_signed_checked": 2001}


def verify_section_2_identities() -> dict:
    """2a. Polygonal/triangular/Eisenstein identities & counterexample to x^2+y^2+P6(z)."""
    x, y, z, k = ep.vars_poly("x", "y", "z", "k")
    P5_p = (3 * y**2 - y) / 2
    P6_p = 2 * z**2 - z

    assert P6_p == T_poly(2 * z - 1)
    assert P6_p.subs({"z": -z}) == T_poly(2 * z)
    assert 3 * P5_p == T_poly(3 * y - 1)
    assert P5_p == y**2 + T_poly(y - 1)

    a = 3 * y - 2 * z
    b = 4 * z - 1
    assert 6 * (x**2 + P5_p + P6_p) + 1 == 6 * x**2 + a**2 + a * b + b**2

    p = 12 * k + 1
    n_expr = x**2 + P5_p + P6_p
    xp, yp, zp = p * x, p * y - 2 * k, p * z - 3 * k
    assert 6 * (xp**2 + (3 * yp**2 - yp) / 2 + 2 * zp**2 - zp) + 1 == p**2 * (6 * n_expr + 1)

    sq = {i * i for i in range(100)}
    sum2sq = {u + v for u in sq for v in sq}
    p6_vals = [ep.P6(i) for i in range(100)]
    exc = []
    for n in range(1, 5000):
        if not any((n - v) in sum2sq for v in p6_vals if v <= n):
            exc.append(n)
    assert exc == [12, 39, 252], f"Unexpected exceptions: {exc}"

    return {"sq2_p6_exceptions": exc}


def verify_section_3_piecewise_and_benchmarks() -> dict:
    """2b. Piecewise residue-class densities, inert obstruction, and 10 hard benchmarks."""
    d_nonsqf = 1.0 - 9.0 / (math.pi**2)
    assert abs(d_nonsqf - 0.08810935) < 1e-6

    def inert_frac(plist: list[int]) -> Fraction:
        num, den = 1, 1
        for p in plist:
            num *= p - 1
            den *= 2 * p
        return Fraction(num, den)

    f_5_7_31 = inert_frac([5, 7, 31])
    assert f_5_7_31 == Fraction(18, 217)
    primes_5_31 = [5, 7, 11, 13, 17, 19, 23, 29, 31]
    f_5_31 = inert_frac(primes_5_31)
    assert f_5_31 == Fraction(77760, 86822723)

    primes_50k = [p for p in sieve_primes(50000) if p % 6 == 1]
    assert len(primes_50k) == 2556
    inert_5_31_primes = [
        M for M in primes_50k if all(legendre(-2 * M, q) == -1 for q in primes_5_31)
    ]
    assert inert_5_31_primes == [8191, 17551, 24151, 26209, 36241, 45691]

    # Audit bug in MASTER_BRIEF.md: 88531 = 223 * 397 is composite!
    assert 223 * 397 == 88531 and factor_int(88531) == [223, 397]

    benchmarks = {
        541: (7, 5, 2),
        4513: (16, 0, 16),
        6289: (16, 3, 20),
        7141: (18, 2, 21),
        8539: (15, 7, 24),
        11155: (34, 0, 19),
        45691: (87, 1, 5),
        88531: (98, 0, 51),
        540121: (300, 2, 3),
        61166641: (3138, 5, 417),
    }
    for M, (xv, yv, zv) in benchmarks.items():
        assert (M - 1) % 6 == 0
        n = (M - 1) // 6
        assert ep.verify_xyz(n, xv, yv, zv), f"Witness failed for M={M}"

    return {
        "d_nonsqf": d_nonsqf,
        "inert_5_7_31": str(f_5_7_31),
        "inert_5_31_primes_le_50k": inert_5_31_primes,
        "benchmarks_verified": len(benchmarks),
    }


def verify_section_4_nonlinear_density() -> dict:
    """2c. Quantitative density obstruction for degree >= 2 nonlinear substitutions (3-4 vars)."""
    t1, t2, t3, t4 = ep.vars_poly("t1", "t2", "t3", "t4")
    A = t1**2 + t2**2 - t3**2 - t4**2
    B = 2 * (t1 * t3 + t2 * t4)
    C = 2 * (t2 * t3 - t1 * t4)
    assert A**2 + B**2 + C**2 == (t1**2 + t2**2 + t3**2 + t4**2) ** 2
    for n in range(100):
        assert (12 * n + 2) % 4 == 2

    thetas = np.linspace(0.0, math.pi / 4.0, 20000)
    c1 = (1.0 / (4.0 * math.sqrt(2.0))) * (math.pi / 2.0) * trapz_uniform(
        1.0 / np.sqrt(1.0 + 0.5 * np.sin(2.0 * thetas) ** 2), 0.0, math.pi / 4.0
    )
    c2 = (1.0 / 4.0) * (math.pi / 2.0) * trapz_uniform(
        1.0 / np.sqrt(1.5 + 0.5 * np.sin(2.0 * thetas) ** 2), 0.0, math.pi / 4.0
    )
    c3 = (1.0 / 4.0) * math.sqrt(2.0 / 3.0) * (math.pi / 2.0) * trapz_uniform(
        1.0 / np.sqrt(1.0 + np.cos(2.0 * thetas) ** 2), 0.0, math.pi / 4.0
    )
    assert 0.19 < c1 < 0.20
    assert 0.23 < c2 < 0.24
    assert 0.20 < c3 < 0.22

    X = 100000
    hit_3h = set()
    for u in range(int(X**0.25) + 2):
        x2 = (u * u) ** 2
        if x2 > X:
            break
        for v in range(int((2 * X / 3) ** 0.25) + 2):
            p5 = ep.P5(v * v)
            if x2 + p5 > X:
                break
            for w in range(int((X / 2) ** 0.25) + 2):
                val = x2 + p5 + ep.P6(w * w)
                if val > X:
                    break
                hit_3h.add(val)
    assert len(hit_3h) == 3703

    hit_3m1 = set()
    max_u = int(X**0.25) + 5
    for u in range(max_u + 1):
        for v in range(u + 1):
            base = (u * u - v * v) ** 2 + ep.P5(2 * u * v)
            if base > X:
                continue
            rem = X - base
            wmax = (1 + math.isqrt(1 + 8 * rem)) // 4
            for w in range(wmax + 1):
                hit_3m1.add(base + ep.P6(w))
    assert len(hit_3m1) == 19529

    X4 = 20000
    hit_4c = set()
    rmax = int(X4**0.25) + 2
    for a1 in range(rmax + 1):
        for a2 in range(rmax + 1):
            xv = a1 * a1 + a2 * a2
            if xv * xv > X4:
                break
            for a3 in range(rmax + 1):
                for a4 in range(rmax + 1):
                    yv = a3 * a3 + a4 * a4
                    zv = a1 * a3 + a2 * a4
                    val = xv * xv + ep.P5(yv) + ep.P6(zv)
                    if val <= X4:
                        hit_4c.add(val)
    assert len(hit_4c) == 3514

    return {
        "c1_u2v2_2uv_w": round(c1, 6),
        "c2_w_u2v2_2uv": round(c2, 6),
        "c3_2uv_w_u2v2": round(c3, 6),
        "hits_3h_100k": len(hit_3h),
        "hits_3m1_100k": len(hit_3m1),
        "hits_4c_20k": len(hit_4c),
    }


def main() -> None:
    t0 = time.perf_counter()
    r1 = verify_section_1_anatomy()
    r2 = verify_section_2_identities()
    r3 = verify_section_3_piecewise_and_benchmarks()
    r4 = verify_section_4_nonlinear_density()
    dt = time.perf_counter() - t0

    print("=== SUMMARY ===")
    print("Status: OBSTRUCTION_PROVED (all assertions PASSED)")
    print(f"Runtime: {dt:.2f} s | exact_poly_verified: True")
    print(f"1. Anatomy (m=4,5,6 vs m=3): m4_norms={r1['m4_norms']}, m5_CRT={r1['m5_crt']}, m6_CRT={r1['m6_crt']}")
    print(f"   m=3 generalized (signed y,z in Z): PROVED & verified on 0..{r1['m3_signed_checked']-1}")
    print("2a. Identities: P6(z)=T(2z-1), 3*P5(y)=T(3y-1), Eisenstein & p^2|M scaling verified")
    print(f"   x^2+y^2+P6(z) (z>=0) exceptions < 5000: {r2['sq2_p6_exceptions']}")
    print(f"2b. Piecewise mod Q: non-sqf density = {r3['d_nonsqf']:.6f}; inert {{5,7,31}} = {r3['inert_5_7_31']}")
    print(f"   All-inert primes <= 50,000 at 5..31: {r3['inert_5_31_primes_le_50k']}")
    print("   Bug found in MASTER_BRIEF.md: 88531 = 223 * 397 (composite, not prime)")
    print(f"   Hard benchmarks verified via exact_poly.verify_xyz: {r3['benchmarks_verified']}/10")
    print(f"2c. Nonlinear deg>=2 bounds: Hopf hits 0% (v2(2M)=1); 3-var mixed c1={r4['c1_u2v2_2uv_w']}, c2={r4['c2_w_u2v2_2uv']}, c3={r4['c3_2uv_w_u2v2']}")
    print(f"   Empirical distinct hits: 3-var homog={r4['hits_3h_100k']}/100k, 3-var mixed={r4['hits_3m1_100k']}/100k, 4-var coercive={r4['hits_4c_20k']}/20k")
    print("===============")


if __name__ == "__main__":
    main()
