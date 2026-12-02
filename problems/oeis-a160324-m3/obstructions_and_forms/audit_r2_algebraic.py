"""ZERO-TOLERANCE SYMBOLIC & ARITHMETIC AUDIT SCRIPT for Round 2 Algebraic Report.

Independently verifies EVERY symbolic formula, matrix identity, Farkas LP certificate,
CRT compatibility claim, convexity/boundary check, witness, congruence, and exponent
in C:\\zadacha\\research_m3\\algebraic_r2\\R2_ALGEBRAIC_REPORT.md.

ZERO floating point in all algebraic/symbolic/arithmetic proofs!
(Section 3B separately checks the reported floating-point L-value numerics.)
"""
from __future__ import annotations
import json
import math
import sys
from fractions import Fraction
from itertools import combinations, permutations
from math import gcd, isqrt, lcm
from pathlib import Path

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from exact_poly import Poly, vars_poly, verify_xyz, verify_uvx, verify_sphere_point

E0 = (1, 1, 1)
E1 = (1, -1, -1)
E2 = (1, 1, -1)
E3 = (1, -1, 1)
NORMALS3 = (E0, E1, E2, E3)

DISCREPANCIES: list[tuple[str, str, str]] = []  # (severity, location, description)


def record_issue(severity: str, location: str, desc: str):
    DISCREPANCIES.append((severity, location, desc))
    print(f"  [!! {severity} !!] ({location}) {desc}")


# --- Exact integer utilities ---

def dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def cross(u, v):
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def refl3(e, v):
    d = 2 * dot(e, v)
    return (3 * v[0] - d * e[0], 3 * v[1] - d * e[1], 3 * v[2] - d * e[2])


def legendre(a: int, p: int) -> int:
    a %= p
    if a == 0:
        return 0
    r = pow(a, (p - 1) // 2, p)
    return -1 if r == p - 1 else r


def is_prime_deterministic_or_bpsw(n: int) -> tuple[bool, str]:
    """Deterministic Miller-Rabin for n < 3.317e24 (12 prime bases, Sorenson-Webster 2015),
    plus 25-base strong MR + strong Lucas test (Baillie-PSW) for larger n."""
    if n < 2:
        return False, "trivial"
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37,
                    41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)
    for p in small_primes:
        if n == p:
            return True, "small_prime"
        if n % p == 0:
            return False, f"divisible_by_{p}"
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small_primes:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False, f"mr_witness_{a}"
    if n < 3317044064679887385961981:
        return True, "DETERMINISTIC_SW2015"
    # Strong Lucas test (Selfridge Method A) for BPSW
    if isqrt(n) ** 2 == n:
        return False, "perfect_square"
    D = 5
    while True:
        # Jacobi(D, n)
        j = jacobi(D, n)
        if j == 0 and abs(D) < n:
            return False, f"jacobi_zero_{D}"
        if j == -1:
            break
        D = -D - 2 if D > 0 else -D + 2
    P, Q = 1, (1 - D) // 4
    # Compute U_{d_L}, V_{d_L} where n + 1 = d_L * 2^s_L
    dL, sL = n + 1, 0
    while dL % 2 == 0:
        dL //= 2
        sL += 1
    U, V, Qk = lucas_uv(P, Q, dL, n)
    if U == 0 or V == 0:
        return True, "25base_MR+BPSW_probable_prime"
    for _ in range(sL - 1):
        V = (V * V - 2 * Qk) % n
        Qk = (Qk * Qk) % n
        if V == 0:
            return True, "25base_MR+BPSW_probable_prime"
    return False, "lucas_failed"


def jacobi(a: int, n: int) -> int:
    assert n > 0 and n % 2 == 1
    a %= n
    res = 1
    while a != 0:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                res = -res
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            res = -res
        a %= n
    return res if n == 1 else 0


def lucas_uv(P: int, Q: int, k: int, mod: int) -> tuple[int, int, int]:
    """Exact binary ladder for Lucas sequences (U_k, V_k, Q^k) mod n (n odd)."""
    inv2 = (mod + 1) // 2
    D = (P * P - 4 * Q) % mod
    U, V, Qk = 0, 2 % mod, 1
    for bit in bin(k)[2:]:
        # Double
        U, V = (U * V) % mod, (V * V - 2 * Qk) % mod
        Qk = (Qk * Qk) % mod
        if bit == "1":
            U_new = ((P * U + V) * inv2) % mod
            V_new = ((D * U + P * V) * inv2) % mod
            U, V = U_new, V_new
            Qk = (Qk * Q) % mod
    return U, V, Qk


def sqrt_mod_prime(a: int, p: int) -> int | None:
    a %= p
    if a == 0:
        return 0
    if legendre(a, p) != 1:
        return None
    if p % 4 == 3:
        return pow(a, (p + 1) // 4, p)
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while legendre(z, p) != -1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        i, tt = 1, (t * t) % p
        while tt != 1:
            tt = (tt * tt) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c = i, (b * b) % p
        t, r = (t * c) % p, (r * b) % p
    return r


def canonical_eisenstein_seed(M: int) -> tuple[int, int, int]:
    r = sqrt_mod_prime(-3, M)
    assert r is not None
    r0, r1 = M, r
    while r1 * r1 > M:
        r0, r1 = r1, r0 % r1
    rem = M - r1 * r1
    assert rem % 3 == 0
    v = isqrt(rem // 3)
    assert r1 * r1 + 3 * v * v == M
    A, B = r1 + v, 2 * v
    t0 = (A, B - A, -B)
    assert dot(t0, t0) == 2 * M and sum(t0) == 0
    return t0


def check_oh_orbit_all48(M: int, t: tuple[int, int, int]) -> tuple[int, int]:
    """Exhaustively check EVERY signed permutation in O_h(t) via canonical exact_poly.verify_sphere_point.
    Returns (orbit_size, num_valid_solutions)."""
    a, b, c = abs(t[0]), abs(t[1]), abs(t[2])
    orb = set()
    for p0, p1, p2 in set(permutations((a, b, c))):
        for s0 in (1, -1):
            for s1 in (1, -1):
                for s2 in (1, -1):
                    orb.add((s0 * p0, s1 * p1, s2 * p2))
    bright = 0
    for pt in orb:
        ok, xyz = verify_sphere_point(M, *pt)
        if ok:
            bright += 1
    return len(orb), bright


def quad_min_on_interval(A: Fraction, B: Fraction, C: Fraction, lo: Fraction, hi: Fraction) -> tuple[Fraction, Fraction]:
    """Exact minimum of quadratic f(s) = A*s^2 + B*s + C on closed interval [lo, hi].
    Returns (min_val, argmin)."""
    cands = [lo, hi]
    if A > 0:
        s_v = -B / (2 * A)
        if lo < s_v < hi:
            cands.append(s_v)
    best_s = cands[0]
    best_v = A * best_s * best_s + B * best_s + C
    for s in cands[1:]:
        v = A * s * s + B * s + C
        if v < best_v:
            best_v, best_s = v, s
    return best_v, best_s


# ==============================================================================
# PART 1: CROSS-PRODUCT BIJECTION & BARRIER 6 (THM 1.1 - 1.3)
# ==============================================================================

def audit_part1_symbolic():
    print("=" * 80)
    print("AUDIT PART 1A: SYMBOLIC VERIFICATION OF THM 1.1 & ALTERNATING RUN ENGINE")
    print("=" * 80)
    u1, u2, u3, v1, v2, v3, x, y, z = vars_poly("u1", "u2", "u3", "v1", "v2", "v3", "x", "y", "z")
    U = (u1, u2, u3)
    V = (v1, v2, v3)

    # 1. Lagrange identity
    C = cross(U, V)
    assert dot(C, C) - (dot(U, U) * dot(V, V) - dot(U, V) ** 2) == 0
    print("  [PASS] Lagrange identity: ||u x v||^2 - (||u||^2 ||v||^2 - (u.v)^2) == 0")

    # 2. For all e in E: rho_e^2 = 9*I, ||rho_e(v)||^2 = 9||v||^2, symmetry, divisibility by 3, step identity
    for e in NORMALS3:
        rv = refl3(e, V)
        ru = refl3(e, U)
        rrv = refl3(e, rv)
        assert all(rrv[i] - 9 * V[i] == 0 for i in range(3))
        assert dot(rv, rv) - 9 * dot(V, V) == 0
        assert dot(ru, V) - dot(U, rv) == 0
        # e . (U x rho_e(V)) == 3 * (e . (U x V))  => 3 | e . t_{k-1} identically!
        assert dot(e, cross(U, rv)) - 3 * dot(e, cross(U, V)) == 0
        # rho_e(U x rho_e(V)) == -3 * (rho_e(U) x V)  => H_e(t_{k-1}) == t_k identically!
        lhs = refl3(e, cross(U, rv))
        rhs = tuple(-3 * c for c in cross(ru, V))
        assert all(lhs[i] - rhs[i] == 0 for i in range(3))
        # Direct H_e formula check: (U x rho_e(V)) - (2/3)*(e.(U x rho_e(V)))*e == -(rho_e(U) x V)
        t_prev = cross(U, rv)
        d_prev = dot(e, t_prev)
        t_next_H = tuple(t_prev[i] - (2 * d_prev / 3) * e[i] for i in range(3))
        t_next_formula = tuple(-c for c in cross(ru, V))
        assert all(t_next_H[i] - t_next_formula[i] == 0 for i in range(3))
    print("  [PASS] For all e in E: rho_e^2=9I, ||rho_e(v)||^2=9||v||^2, symmetry, 3 | e.(u x rho_e(v)), H_e(t_{k-1})=t_k")

    # 3. Endpoint orthogonality e0.t0 = 0, v_mid.t_m = 0
    assert dot(E0, cross(E0, V)) == 0
    for v_mid in ((1, 0, 0), (0, 1, -1)):
        assert dot(v_mid, cross(U, v_mid)) == 0
    print("  [PASS] Endpoint orthogonality: E0.(E0 x V) == 0 and v_mid.(U x v_mid) == 0")

    # 4. Mod-3 Q_same characterization
    for i, ei in enumerate(NORMALS3):
        for j, ej in enumerate(NORMALS3):
            if i == j:
                continue
            cr = cross(ei, ej)
            in_qsame = (cr[0] % 3 == 0)
            expected = ({i, j} in ({0, 1}, {2, 3}))
            assert in_qsame == expected
            assert any(c % 3 != 0 for c in cr)
    # Check boundary k = m (midpoint: U_m x v_mid)
    for v_mid in ((1, 0, 0), (0, 1, -1)):
        for e in NORMALS3:
            if dot(e, v_mid) % 3 == 0:
                continue
            cr = cross(e, v_mid)
            assert cr[0] % 3 == 0 and any(c % 3 != 0 for c in cr)
    print("  [PASS] Mod-3 Q_same characterization verified for 0 <= k <= m-1 AND boundary k=m (always Q_same)")

    # 5. Check whether Thm 1.1 can hit an early self-loop (e_k . t_{k-1} == 0) on small words
    early_loops = []
    def search_early(word, max_m):
        if len(word) >= 2:
            for v_mid in ((1, 0, 0), (0, 1, -1)):
                if dot(word[-1], v_mid) % 3 == 0:
                    continue
                U_l = [E0]
                for e in word:
                    U_l.append(refl3(e, U_l[-1]))
                V_l = [v_mid]
                for e in reversed(word):
                    V_l.append(refl3(e, V_l[-1]))
                m = len(word)
                pts = [cross(U_l[k], V_l[m - k]) if k % 2 == 0 else tuple(-c for c in cross(U_l[k], V_l[m - k])) for k in range(m + 1)]
                for k in range(1, m + 1):
                    if dot(word[k - 1], pts[k - 1]) == 0:
                        early_loops.append((m, v_mid, word, k))
                        break
        if len(word) == max_m:
            return
        for e in NORMALS3:
            if not word and e == E0:
                continue
            if word and e == word[-1]:
                continue
            search_early(word + [e], max_m)
    search_early([], 5)
    print(f"  [INFO] Early self-loops (e_k . t_{{k-1}} = 0) in non-backtracking words of length <= 5: {len(early_loops)}")
    if early_loops:
        print(f"         Example early self-loop: m={early_loops[0][0]}, v_mid={early_loops[0][1]}, step k={early_loops[0][3]}")

    # 6. Alternating (E0, E1)-run rotation R_2^fwd = rho_{E1}(rho_{E0}(v))
    # Basis: b1=(1,0,0), b2=(0,1,1), b3=(0,1,-1) => v = (x, y+z, y-z)
    v_b = (x, y + z, y - z)
    r2_fwd = refl3(E1, refl3(E0, v_b))
    exp_fwd = (-7 * x - 8 * y, (4 * x - 7 * y) + 9 * z, (4 * x - 7 * y) - 9 * z)
    assert all(r2_fwd[i] - exp_fwd[i] == 0 for i in range(3))
    print("  [PASS] R_2^fwd(x*b1 + y*b2 + z*b3) == (-7x-8y)*b1 + (4x-7y)*b2 + 9z*b3")

    # Check complex multiplication: alpha = -7 + 4*sqrt(-2)
    # (-7 + 4*w)(x + y*w) with w^2 = -2 => (-7x - 8y) + (4x - 7y)*w
    # Compute alpha / bar(alpha) = alpha^2 / N(alpha):
    # alpha = -7 + 4*w => N(alpha) = (-7)^2 + 2*4^2 = 81
    # alpha^2 = (-7)^2 + 2*(-7)*(4)*w + 16*(-2) = 17 - 56*w!
    re_a2 = (-7) ** 2 - 2 * (4 ** 2)
    im_a2 = 2 * (-7) * 4
    norm_a = (-7) ** 2 + 2 * (4 ** 2)
    assert norm_a == 81 and re_a2 == 17 and im_a2 == -56
    if im_a2 != 56:
        record_issue(
            "SIGN_ERROR",
            "R2_ALGEBRAIC_REPORT.md line 80",
            f"For alpha = -7 + 4*sqrt(-2) (line 79), z := alpha/bar(alpha) = alpha^2/81 = (17 - 56*sqrt(-2))/81, "
            f"NOT (17 + 56*sqrt(-2))/81! (Both conjugates satisfy 81z^2 - 34z + 81 = 0, so the irrationality conclusion holds, "
            f"but the sign of 56*sqrt(-2) was copied from m1d line 442 which used alpha = -7 - 4*sqrt(-2).)"
        )
    # Verify 81*z^2 - 34*z + 81 == 0 for z = (17 - 56*w)/81 (mod w^2 + 2)
    w = Poly.var("w")
    # Compute 81*(17 - 56*w)^2 - 34*81*(17 - 56*w) + 81^3 reduced mod (w^2 + 2)
    p_z = 81 * (17 - 56 * w) ** 2 - 34 * 81 * (17 - 56 * w) + 81 ** 3
    # Substitute w^2 = -2
    c2 = p_z.terms.get((("w", 2),), Fraction(0))
    c1 = p_z.terms.get((("w", 1),), Fraction(0))
    c0 = p_z.terms.get((), Fraction(0))
    assert c0 - 2 * c2 == 0 and c1 == 0
    # Check irreducibility & non-algebraic-integer: gcd(81, 34, 81) = 1, disc = 34^2 - 4*81*81 = -25088 < 0
    assert gcd(81, 34) == 1 and 34 * 34 - 4 * 81 * 81 == -25088 < 0
    print("  [PASS] 81z^2 - 34z + 81 = 0 verified irreducible (disc = -25088 < 0, primitive, leading coeff 81 != 1 => not root of unity)")

    # 7. Exact mod-12 lock: U_{2N+1} == (5,1,1) mod 12, U_{2N} == (1,1,1) mod 12
    U0 = E0
    U1 = refl3(E1, U0)
    U2 = refl3(E0, U1)
    U3 = refl3(E1, U2)
    assert U1 == (5, 1, 1) and U2 == (1, -11, -11) and U3 == (-43, 13, 13)
    assert tuple(c % 12 for c in U3) == (5, 1, 1)
    assert tuple(c % 12 for c in U2) == (1, 1, 1)
    # Prove induction mod 12: R2_fwd(5, 1) mod 12 = (5, 1), R2_rev(1, 1) mod 12 = (1, 1)
    assert ((-7 * 5 - 8 * 1) % 12, (4 * 5 - 7 * 1) % 12) == (5, 1)
    assert ((-7 * 1 + 8 * 1) % 12, (-4 * 1 - 7 * 1) % 12) == (1, 1)
    print("  [PASS] Constant mod-12 lock proved by induction: U_{2N+1} == (5,1,1), U_{2N} == (1,1,1) mod 12 for ALL N >= 0")

    # 8. Exact splitting & constant mod-12 of t_k along the alternating run (0 <= k <= K-1)
    # Check that (-1)^k * 3^{K-k} * (U_k x (0, h, -h)) mod 12 == (6h, 3h, 3h) mod 12 for all odd K and 0 <= k <= K-1
    for h_mod in range(12):
        for k_par in (0, 1):
            # If K odd and k even => K-k odd >= 1 => 3^{K-k} == 3 mod 12, U_k == (1,1,1) mod 12, (-1)^k = +1
            # If K odd and k odd  => K-k even >= 2 => 3^{K-k} == 9 mod 12, U_k == (5,1,1) mod 12, (-1)^k = -1
            if k_par == 0:
                sgn, p3, u_m = 1, 3, (1, 1, 1)
            else:
                sgn, p3, u_m = -1, 9, (5, 1, 1)
            cr = cross(u_m, (0, h_mod, -h_mod))
            t_perp_m12 = tuple((sgn * p3 * c) % 12 for c in cr)
            assert t_perp_m12 == ((6 * h_mod) % 12, (3 * h_mod) % 12, (3 * h_mod) % 12)
    print("  [PASS] Exact mod-12 constancy of t_k^perp == (6h, 3h, 3h) mod 12 proved for ALL 0 <= k <= K-1 (odd K)!")

    # 9. Symbolic checks for K even (R_2^rev), splitting norm ||t_k^perp||^2 = 2 h^2 * 3^{2K+1}, and no run self-loops
    r2_rev = refl3(E0, refl3(E1, v_b))
    exp_rev = (-7 * x + 8 * y, (-4 * x - 7 * y) + 9 * z, (-4 * x - 7 * y) - 9 * z)
    assert all(r2_rev[i] - exp_rev[i] == 0 for i in range(3))
    assert ((-7 * 1 + 8 * 1) % 12, (-4 * 1 - 7 * 1) % 12) == (1, 1)
    h_sym = Poly.var("h")
    u_run = (x, y, y)
    cr_perp = cross(u_run, (0, h_sym, -h_sym))
    assert dot(cr_perp, cr_perp) - 2 * h_sym ** 2 * (x ** 2 + 2 * y ** 2) == 0
    for e_run in (E0, E1):
        b3_sym = (0, h_sym, -h_sym)
        hb3 = refl3(e_run, b3_sym)
        assert all(hb3[i] - 3 * b3_sym[i] == 0 for i in range(3))
    for h_mod in range(12):
        for k_par in (0, 1):
            # If K even and k even => K-k even >= 2 => 3^{K-k} == 9 mod 12, U_k == (1,1,1) mod 12, (-1)^k = +1
            # If K even and k odd  => K-k odd >= 1  => 3^{K-k} == 3 mod 12, U_k == (5,1,1) mod 12, (-1)^k = -1
            if k_par == 0:
                sgn, p3, u_m = 1, 9, (1, 1, 1)
            else:
                sgn, p3, u_m = -1, 3, (5, 1, 1)
            cr = cross(u_m, (0, h_mod, -h_mod))
            t_perp_m12 = tuple((sgn * p3 * c) % 12 for c in cr)
            assert t_perp_m12 == ((6 * h_mod) % 12, (9 * h_mod) % 12, (9 * h_mod) % 12)
    print("  [PASS] R_2^rev (K even), ||t_k^perp||^2 = 2h^2*3^(2K+1), H_{E0/E1}((0,h,-h))=(0,h,-h), and (6h,9h,9h) mod 12 verified!")


def audit_part1_certificates_and_crt():
    print("\n" + "=" * 80)
    print("AUDIT PART 1B: ZERO-FLOAT AUDIT OF ALL 4 CERTIFIED TAILS, CONVEXITY & SIMULTANEOUS CRT")
    print("=" * 80)
    certs = json.loads(Path(r"C:\zadacha\research_m3\algebraic_r2\m1_certificates.json").read_text())

    # First verify which dark cones (rA, rB, rC) mod 12 are Farkas-strictly dark on {a <= min(b,c)/3, 3/4 <= b/c <= 4/3}
    corners = [
        (Fraction(0), Fraction(1), Fraction(3, 4)),
        (Fraction(1, 4), Fraction(1), Fraction(3, 4)),
        (Fraction(0), Fraction(1), Fraction(1)),
        (Fraction(1, 3), Fraction(1), Fraction(1)),
        (Fraction(0), Fraction(1), Fraction(4, 3)),
        (Fraction(1, 3), Fraction(1), Fraction(4, 3)),
    ]

    def is_cone_dark(target_m12):
        for p_idx in permutations((0, 1, 2)):
            m0, m1, m2 = target_m12[p_idx[0]], target_m12[p_idx[1]], target_m12[p_idx[2]]
            for s0 in (1, -1):
                for s1 in (1, -1):
                    for s2 in (1, -1):
                        A0, B0, C0 = s0 * m0, s1 * m1, s2 * m2
                        if (A0 + B0 + C0) % 6 != 0 or (A0 - B0) % 6 != 5 or (A0 + B0 - 2 * C0) % 12 != 9:
                            continue
                        ok = False
                        for c1, c2 in ((1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (3, 1), (1, 3)):
                            vals = [c1 * (s0 * v[p_idx[0]] - s1 * v[p_idx[1]]) + c2 * (s0 * v[p_idx[0]] + s1 * v[p_idx[1]] - 2 * s2 * v[p_idx[2]]) for v in corners]
                            if max(vals) <= Fraction(-1, 6):
                                ok = True
                                break
                        if not ok:
                            return False
        return True

    dark_cones = sorted(
        (rA, rB, rC)
        for rA in (0, 6)
        for rB in (1, 5, 7, 11)
        for rC in (1, 5, 7, 11)
        if (rA * rA + rB * rB + rC * rC) % 12 == 2 and is_cone_dark((rA, rB, rC))
    )
    print(f"  Exact Farkas-certified dark cones (rA in {{0,6}}): {dark_cones}")

    X_p, Y_p = vars_poly("x", "y")
    primes_5_53 = (5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)

    for idx, cert in enumerate(certs):
        label = cert["label"]
        T = [tuple(e) for e in cert["T"]]
        v_mid = tuple(cert["v_mid"])
        r0 = len(T)
        xs = cert["wedge"][0]
        s_lo = Fraction(cert["wedge"][1])
        s_hi = Fraction(cert["wedge"][2])
        is_case_A = (v_mid == (0, 1, -1))
        print(f"\n  --- Cert #{idx+1}: {label} (v_mid={v_mid}, len={r0}, wedge: sgn(x)={xs:+d}, s in [{s_lo}, {s_hi}]) ---")

        # 1. Recompute V_tail
        V_tail = [v_mid]
        for e in reversed(T):
            V_tail.append(refl3(e, V_tail[-1]))
        Vr = V_tail[r0]
        assert list(Vr) == cert["Vr"], f"Vr mismatch: {Vr} vs {cert['Vr']}"
        xr, yr, zr = Vr
        assert (yr + zr) % 2 == 0 and (yr - zr) % 2 == 0
        avg_yz = (yr + zr) // 2
        h = (yr - zr) // 2
        par_n2 = 2 * h * h
        perp_n2 = xr * xr + 2 * avg_yz * avg_yz
        assert perp_n2 + par_n2 == dot(Vr, Vr)

        # 2. Check run_mod12 and EXACT |t_k| mod 12 on the wedge!
        V_next = refl3(E1, Vr)
        run_mod12 = tuple(c % 12 for c in cross((1, 1, 1), V_next))
        # Build tail_polys
        U_sym = [(X_p, Y_p, Y_p)]
        for e in T:
            v = U_sym[-1]
            d = 2 * (e[0] * v[0] + e[1] * v[1] + e[2] * v[2])
            U_sym.append((3 * v[0] - d * e[0], 3 * v[1] - d * e[1], 3 * v[2] - d * e[2]))
        tail_polys = []
        tail_mod12 = []
        for j in range(r0 + 1):
            u, v = U_sym[j], V_tail[r0 - j]
            c = cross(u, v)
            sgn = -1 if (j % 2 == 0) else 1
            tj = (sgn * c[0], sgn * c[1], sgn * c[2])
            tail_polys.append(tj)
            tail_mod12.append(tuple(int(p.eval({"x": 5, "y": 1})) % 12 for p in tj))

        # Check sign of t_K[1], t_K[2] at wedge endpoints
        ep0 = (Fraction(xs), xs * s_lo)
        ep1 = (Fraction(xs), xs * s_hi)
        t0_v0 = [p.eval({"x": ep0[0], "y": ep0[1]}) for p in tail_polys[0]]
        t0_v1 = [p.eval({"x": ep1[0], "y": ep1[1]}) for p in tail_polys[0]]
        assert (t0_v0[1] > 0 and t0_v1[1] > 0) or (t0_v0[1] < 0 and t0_v1[1] < 0)
        assert (t0_v0[2] > 0 and t0_v1[2] > 0) or (t0_v0[2] < 0 and t0_v1[2] < 0)
        sgn_B = 1 if t0_v0[1] > 0 else -1
        sgn_C = 1 if t0_v0[2] > 0 else -1
        r_abs = (run_mod12[0] % 12, (sgn_B * run_mod12[1]) % 12, (sgn_C * run_mod12[2]) % 12)
        print(f"    V_r = {Vr}, h = {h}, run_mod12 = {run_mod12}, |t_k| mod 12 = {r_abs}, in dark_cones = {r_abs in dark_cones}")
        assert r_abs in dark_cones

        # Check report line 91 specifically for CaseA_len8 #1 (V_8 = (-8444, 2509, 2915))!
        if Vr == (-8444, 2509, 2915):
            if r_abs != (6, 7, 7):
                record_issue(
                    "ALGEBRAIC_ERROR_IN_PROSE",
                    "R2_ALGEBRAIC_REPORT.md line 91 (and line 84)",
                    f"For CaseA_len8 (V_8=(-8444, 2509, 2915)), run_mod12 = {run_mod12} does NOT yield (6, 7, 7) mod 12! "
                    f"Its actual (|A_k|, |B_k|, |C_k|) mod 12 on the certified wedge is {r_abs} (which IS Farkas-certified dark, "
                    f"since {r_abs} in dark_cones, whereas 11 is never +-7 mod 12!)."
                )

        # 3. EXACT GLOBAL MINIMUM (not just endpoints!) of quadratic inequalities on [s_lo, s_hi]!
        # Q1(s) = 2*(avg_yz - xr*s)^2 - 100 * par_n2 * (1 + 2*s^2)  (true bound ||t_k^perp||^2 <= 2*Delta^2 / 100)
        A1 = Fraction(2 * xr * xr - 200 * par_n2)
        B1 = Fraction(-4 * avg_yz * xr)
        C1 = Fraction(2 * avg_yz * avg_yz - 100 * par_n2)
        min_Q1, arg_Q1 = quad_min_on_interval(A1, B1, C1, s_lo, s_hi)
        # Also check with the extra 3x factor from m1e:
        A1_3 = Fraction(2 * xr * xr - 600 * par_n2)
        C1_3 = Fraction(2 * avg_yz * avg_yz - 300 * par_n2)
        min_Q1_3, arg_Q1_3 = quad_min_on_interval(A1_3, B1, C1_3, s_lo, s_hi)
        print(f"    Run-cone quadratic Q1(s) [convex A1={A1>0}]: global min on [{s_lo},{s_hi}] = {float(min_Q1):.1f} at s={arg_Q1} (3x-version min = {float(min_Q1_3):.1f} at s={arg_Q1_3})")
        assert min_Q1 > 0, f"Run-cone inequality FAILED in interior of [{s_lo},{s_hi}]!"
        if min_Q1_3 < 0:
            record_issue(
                "CONVEXITY_GAP_IN_SCRIPT",
                f"m1e_complete_caseA_and_crt.py ({label})",
                f"m1e checks convex quadratic Q1_3(s) only at endpoints; its true interior minimum is {min_Q1_3} < 0 at s={arg_Q1_3}!"
            )

        if is_case_A:
            # Q2(s) = 4*(avg_yz - xr*s)^2 - (1 + 2*s^2)*(perp_n2 + par_n2)  (sufficient for M > (1/2)*3^r)
            # Exact: 2M - 3^r = (2*(avg_yz - xr*s)^2 + par_n2*(1+2s^2) - (1/2)*(perp_n2+par_n2)*(1+2s^2)) * x^2
            tot_n2 = perp_n2 + par_n2
            A2 = Fraction(4 * xr * xr - 2 * tot_n2)
            B2 = Fraction(-8 * avg_yz * xr)
            C2 = Fraction(4 * avg_yz * avg_yz - tot_n2)
            min_Q2, arg_Q2 = quad_min_on_interval(A2, B2, C2, s_lo, s_hi)
            print(f"    Case-A M>3^r/2 quadratic Q2(s) [convex A2={A2>0}]: global min on [{s_lo},{s_hi}] = {float(min_Q2):.1f} at s={arg_Q2}")
            assert min_Q2 > 0, f"M > 3^r/2 FAILED in interior of [{s_lo},{s_hi}]!"
            if A2 > 0:
                # Check if m1e's endpoint-only test was logically incomplete (even though min_Q2 > 0 happens to hold!)
                s_vert = -B2 / (2 * A2)
                print(f"    (Note: Q2 is convex with vertex at s={float(s_vert):.4f}, outside [{s_lo},{s_hi}]={not (s_lo < s_vert < s_hi)})")

        # 4. Verify NO early self-loops on tail steps j=0..r0-1 (check e_{K+1+j} . t_{K+j} != 0 on [s_lo, s_hi]!)
        for j in range(r0):
            e_step = T[j]
            dot_poly = dot(e_step, tail_polys[j])
            dv0 = dot_poly.eval({"x": ep0[0], "y": ep0[1]})
            dv1 = dot_poly.eval({"x": ep1[0], "y": ep1[1]})
            if not ((dv0 > 0 and dv1 > 0) or (dv0 < 0 and dv1 < 0)):
                record_issue(
                    "EARLY_SELF_LOOP_POSSIBLE",
                    f"Thm 1.2 ({label}, tail step j={j})",
                    f"e_{{K+1+j}} . t_{{K+j}} changes sign across wedge [{s_lo},{s_hi}]: {dv0} to {dv1}!"
                )
        print(f"    [PASS] No early self-loops on tail steps (all e.t have strict constant sign on [{s_lo},{s_hi}])")

        # 5. Verify Farkas LP on all r0+1 tail points AND check minimum |x_K| threshold!
        # Wait: if c1*U + c2*V <= -M_gap * |x| on [s_lo, s_hi], we need M_gap * |x| > c1 + 3*c2!
        min_req_abs_x = Fraction(0)
        for j in range(r0 + 1):
            tj = tail_polys[j]
            v0 = [p.eval({"x": ep0[0], "y": ep0[1]}) for p in tj]
            v1 = [p.eval({"x": ep1[0], "y": ep1[1]}) for p in tj]
            cs = []
            for ci in range(3):
                if v0[ci] == 0 and v1[ci] == 0:
                    cs.append(0)
                elif v0[ci] > 0 and v1[ci] > 0:
                    cs.append(1)
                elif v0[ci] < 0 and v1[ci] < 0:
                    cs.append(-1)
                else:
                    raise AssertionError(f"Sign flip in tail {j} coord {ci}!")
            abs_m12 = tuple((cs[i] * tail_mod12[j][i]) % 12 for i in range(3))
            av0 = [abs(v0[i]) for i in range(3)]
            av1 = [abs(v1[i]) for i in range(3)]
            for p_idx in permutations((0, 1, 2)):
                m0, m1, m2 = abs_m12[p_idx[0]], abs_m12[p_idx[1]], abs_m12[p_idx[2]]
                for s0 in (1, -1):
                    for s1 in (1, -1):
                        for s2 in (1, -1):
                            A0, B0, C0 = s0 * m0, s1 * m1, s2 * m2
                            if (A0 + B0 + C0) % 6 != 0 or (A0 - B0) % 6 != 5 or (A0 + B0 - 2 * C0) % 12 != 9:
                                continue
                            U0 = s0 * av0[p_idx[0]] - s1 * av0[p_idx[1]]
                            V0 = s0 * av0[p_idx[0]] + s1 * av0[p_idx[1]] - 2 * s2 * av0[p_idx[2]]
                            U1 = s0 * av1[p_idx[0]] - s1 * av1[p_idx[1]]
                            V1 = s0 * av1[p_idx[0]] + s1 * av1[p_idx[1]] - 2 * s2 * av1[p_idx[2]]
                            best_x_req = None
                            for c1, c2 in ((1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (3, 1), (1, 3), (4, 1), (1, 4)):
                                m_val = max(c1 * U0 + c2 * V0, c1 * U1 + c2 * V1)
                                if m_val < 0:
                                    # Need (-m_val) * |x| > c1 + 3*c2
                                    req = Fraction(c1 + 3 * c2, 1) / (-m_val)
                                    if best_x_req is None or req < best_x_req:
                                        best_x_req = req
                            assert best_x_req is not None, f"Farkas failed for {label} tail {j}"
                            if best_x_req > min_req_abs_x:
                                min_req_abs_x = best_x_req
        print(f"    [PASS] Farkas LP verified for ALL {r0+1} tail points (strictly dark for ALL |x_K| > {float(min_req_abs_x):.4f}!)")

        # Specifically check K = 5 for CaseB_T93 (Report line 90 claims "every odd K = 2N+1 >= 5")!
        if label == "CaseB_T93":
            U = refl3(E1, E0)  # K=1
            for K in range(1, 25, 2):
                xK, yK = U[0], U[1]
                in_w = (xK > 0 and s_lo * xK <= yK <= s_hi * xK)
                if in_w:
                    print(f"    Check CaseB_T93 K={K}: U_K=({xK},{yK},{yK}), |x_K|={abs(xK)} > {float(min_req_abs_x):.4f}")
                    assert abs(xK) > min_req_abs_x
                U = refl3(E1, refl3(E0, U))

        # 6. CRITICAL: SIMULTANEOUS CRT COMPATIBILITY ACROSS ALL PRIMES 5 <= p <= 53!
        # Not just per-prime! Solve simultaneous N mod P_p in S_p via exact backtracking over prime-power moduli!
        U1 = refl3(E1, E0)
        n_mid = dot(v_mid, v_mid)
        per_prime_sets = {}
        for p in primes_5_53:
            xy = (U1[0] % p, U1[1] % p)
            pow3 = pow(3, 2 * (1 + r0) + 1, p)
            p3_4 = pow(3, 4, p)
            seen = {}
            inert_res = []
            period = None
            for N in range(p * p + 5):
                st = (xy, pow3)
                if st in seen:
                    assert seen[st] == 0, f"Non-purely-periodic state at p={p}: preperiod={seen[st]}"
                    period = N
                    break
                seen[st] = N
                a_mod = (xr * xy[0] + (yr + zr) * xy[1]) % p
                twoM_mod = (n_mid * pow3 - a_mod * a_mod) % p
                if legendre(-twoM_mod, p) == -1:
                    inert_res.append(N)
                xy = ((-7 * xy[0] - 8 * xy[1]) % p, (4 * xy[0] - 7 * xy[1]) % p)
                pow3 = (pow3 * p3_4) % p
            assert period is not None
            per_prime_sets[p] = (period, set(inert_res))

        indiv_fail = [p for p in primes_5_53 if not per_prime_sets[p][1]]
        assert indiv_fail == cert["inert_fail"], f"inert_fail mismatch: {indiv_fail} vs {cert['inert_fail']}"
        print(f"    Individual inert-fail in [5..53]: {indiv_fail}")

        if not indiv_fail:
            # Check SIMULTANEOUS compatibility across all 14 primes!
            # Incrementally merge (N mod M_cur) with each prime's (period_p, S_p) keeping feasible cosets
            # First check what the periods are!
            periods_str = ", ".join(f"{p}:{per_prime_sets[p][0]}" for p in primes_5_53)
            print(f"    Exact periods P_p: {periods_str}")
            total_lcm = 1
            for p in primes_5_53:
                total_lcm = lcm(total_lcm, per_prime_sets[p][0])
            print(f"    LCM of all 14 periods = {total_lcm} (NOT coprime!)")
            # Backtracking / incremental search for ONE concrete simultaneous N0 >= 0!
            # Order primes by period small -> large, merge mod lcm greedily keeping 1 witness per residue class mod shared factors!
            # Actually, factor each period P_p into prime powers; only shared primes q | gcd(P_p, P_p') can conflict!
            # Let's find ALL prime divisors of total_lcm:
            shared_M = 1
            # A prime q can conflict iff q divides >= 2 periods P_p
            all_q = set()
            for p in primes_5_53:
                t = per_prime_sets[p][0]
                d = 2
                while d * d <= t:
                    if t % d == 0:
                        all_q.add(d)
                        while t % d == 0:
                            t //= d
                    d += 1
                if t > 1:
                    all_q.add(t)
            shared_qs = {}
            for q in sorted(all_q):
                exps = []
                for p in primes_5_53:
                    t, e = per_prime_sets[p][0], 0
                    while t % q == 0:
                        t //= q
                        e += 1
                    if e > 0:
                        exps.append(e)
                if len(exps) >= 2:
                    shared_qs[q] = max(exps)
            shared_mod = 1
            for q, e in shared_qs.items():
                shared_mod *= q ** e
            print(f"    Shared prime-power modulus (where CRT conflicts could occur): {shared_mod} = {shared_qs}")
            # For each r in 0..shared_mod-1, check if EVERY prime p has at least one s in S_p with s == r (mod gcd(P_p, shared_mod))!
            # Wait: that is NECESSARY AND SUFFICIENT for simultaneous CRT solvability across ALL 14 primes!!
            # Proof: writing P_p = g_p * c_p where g_p = gcd(P_p, shared_mod) and c_p is coprime to shared_mod AND pairwise coprime across all p!
            # Verify pairwise coprimality of c_p!
            c_vals = {}
            g_vals = {}
            for p in primes_5_53:
                P_p = per_prime_sets[p][0]
                g_p = gcd(P_p, shared_mod)
                c_p = P_p // g_p
                assert gcd(g_p, c_p) == 1
                g_vals[p] = g_p
                c_vals[p] = c_p
            for i, p1 in enumerate(primes_5_53):
                for p2 in primes_5_53[i + 1:]:
                    assert gcd(c_vals[p1], c_vals[p2]) == 1, f"Non-coprime residual periods for {p1}, {p2}!"

            # Precompute allowed residues mod g_p for each prime p
            allowed_mod_g = {p: {s % g_vals[p] for s in per_prime_sets[p][1]} for p in primes_5_53}
            # Backtrack over prime powers of shared_mod to find a valid r mod shared_mod!
            # Even simpler: shared_mod might be small or moderate; do CRT over each prime power q^e independently!
            # Wait: two DIFFERENT primes q1, q2 in shared_qs are coprime, EXCEPT a single prime p might have BOTH q1 and q2 dividing g_p,
            # coupling its choice mod q1^{e1} and mod q2^{e2}! So check directly over r in range(shared_mod) if small, else backtrack!
            compat_r = None
            if shared_mod <= 200000:
                valid_count = 0
                for r_sh in range(shared_mod):
                    if all((r_sh % g_vals[p]) in allowed_mod_g[p] for p in primes_5_53):
                        valid_count += 1
                        if compat_r is None:
                            compat_r = r_sh
                print(f"    Simultaneous CRT solutions mod {shared_mod}: {valid_count}/{shared_mod}")
            else:
                # Incremental CRT over prime powers q^e in shared_qs
                cand_mods = [0]
                cur_M = 1
                for q, e in sorted(shared_qs.items()):
                    qe = q ** e
                    new_M = cur_M * qe
                    new_cands = []
                    for base in cand_mods:
                        for t in range(qe):
                            cand = base + cur_M * t
                            # Check every p whose g_p divides new_M
                            ok = True
                            for p in primes_5_53:
                                gg = gcd(g_vals[p], new_M)
                                # Check if any s in S_p matches cand mod gg
                                if not any((s - cand) % gg == 0 for s in per_prime_sets[p][1]):
                                    ok = False
                                    break
                            if ok:
                                new_cands.append(cand)
                                if len(new_cands) >= 5000:
                                    break
                        if len(new_cands) >= 5000:
                            break
                    cand_mods = new_cands
                    cur_M = new_M
                    if not cand_mods:
                        break
                if cand_mods:
                    compat_r = cand_mods[0]
                    print(f"    Found simultaneous CRT solution mod {shared_mod}: r_sh = {compat_r} (at least {len(cand_mods)} solutions)")

            if compat_r is None:
                # Compute minimal boolean period of is_inert(N) and identify ALL minimal conflicting subsets!
                min_pers = {}
                for p in primes_5_53:
                    P_p, S_p = per_prime_sets[p]
                    seq = [1 if N in S_p else 0 for N in range(P_p)]
                    mp = next(d for d in range(1, P_p + 1) if P_p % d == 0 and all(seq[i] == seq[i % d] for i in range(P_p)))
                    mi = {N for N in range(mp) if seq[N] == 1}
                    min_pers[p] = (mp, mi)
                bad_pairs = []
                for p1, p2 in combinations(primes_5_53, 2):
                    g = gcd(min_pers[p1][0], min_pers[p2][0])
                    if g == 1:
                        continue
                    s1 = {r % g for r in min_pers[p1][1]}
                    s2 = {r % g for r in min_pers[p2][1]}
                    if not (s1 & s2):
                        bad_pairs.append((p1, p2, g, sorted(s1), sorted(s2)))
                bad_pair_sets = {frozenset((bp[0], bp[1])) for bp in bad_pairs}
                bad_triples = []
                for p1, p2, p3 in combinations(primes_5_53, 3):
                    if any(bp <= {p1, p2, p3} for bp in bad_pair_sets):
                        continue
                    g_m = gcd(lcm(min_pers[p1][0], lcm(min_pers[p2][0], min_pers[p3][0])), shared_mod)
                    g1, g2, g3 = gcd(min_pers[p1][0], g_m), gcd(min_pers[p2][0], g_m), gcd(min_pers[p3][0], g_m)
                    s1 = {r % g1 for r in min_pers[p1][1]}
                    s2 = {r % g2 for r in min_pers[p2][1]}
                    s3 = {r % g3 for r in min_pers[p3][1]}
                    if not any((r % g1 in s1) and (r % g2 in s2) and (r % g3 in s3) for r in range(g_m)):
                        bad_triples.append((p1, p2, p3))
                # Also check K even (1-step parity shift) on this exact tail T:
                even_cnt = 0
                even_g, even_allowed = {}, {}
                for p in primes_5_53:
                    xy = (E0[0] % p, E0[1] % p)
                    pow3 = pow(3, 2 * r0 + 1, p)
                    p3_4 = pow(3, 4, p)
                    seen_e, inert_e, per_e = {}, set(), None
                    for N in range(p * p + 5):
                        st = (xy, pow3)
                        if st in seen_e:
                            per_e = N
                            break
                        seen_e[st] = N
                        a_mod = (xr * xy[0] + (yr + zr) * xy[1]) % p
                        twoM_mod = (n_mid * pow3 - a_mod * a_mod) % p
                        if legendre(-twoM_mod, p) == -1:
                            inert_e.add(N)
                        xy = ((-7 * xy[0] + 8 * xy[1]) % p, (-4 * xy[0] - 7 * xy[1]) % p)
                        pow3 = (pow3 * p3_4) % p
                    ge = gcd(per_e, shared_mod)
                    even_g[p] = ge
                    even_allowed[p] = {s % ge for s in inert_e}
                for r_sh in range(shared_mod):
                    if all((r_sh % even_g[p]) in even_allowed[p] for p in primes_5_53):
                        even_cnt += 1
                bp_str = "; ".join(f"{{{p1},{p2}}} mod {g}: {s1} vs {s2}" for p1, p2, g, s1, s2 in bad_pairs)
                bt_str = f", triples={bad_triples}" if bad_triples else ""
                print(f"    Minimal CRT conflicts: pairs=[{bp_str}]{bt_str}; K_even on same T={even_cnt}/{shared_mod}")
                record_issue(
                    "CRITICAL_CRT_INCOMPATIBILITY",
                    f"R2_ALGEBRAIC_REPORT.md Thm 1.2 ({label})",
                    f"Even though all 14 primes 5<=p<=53 individually have inert residues, there is ZERO simultaneous N0 mod {shared_mod} "
                    f"(minimal conflicts: [{bp_str}]{bt_str}; K_even on same T also {even_cnt}/{shared_mod})!"
                )
            else:
                # Reconstruct an EXPLICIT integer N0 satisfying legendre(-2M(2N0+1), p) == -1 for ALL 14 primes 5<=p<=53!
                N_sol, M_sol = compat_r, shared_mod
                for p in primes_5_53:
                    P_p, S_p = per_prime_sets[p]
                    # Pick s in S_p with s == compat_r mod g_vals[p]
                    s_pick = next(s for s in sorted(S_p) if (s - compat_r) % g_vals[p] == 0)
                    # Merge N == N_sol (mod M_sol) and N == s_pick (mod c_vals[p])
                    cp = c_vals[p]
                    if cp > 1:
                        inv = pow(M_sol, -1, cp)
                        k = ((s_pick - N_sol) * inv) % cp
                        N_sol = N_sol + M_sol * k
                        M_sol = M_sol * cp
                # Directly verify N_sol for ALL 14 primes!
                for p in primes_5_53:
                    P_p, S_p = per_prime_sets[p]
                    assert (N_sol % P_p) in S_p, f"CRT verification failed at p={p}!"
                print(f"    [PASS] EXPLICIT SIMULTANEOUS CRT WITNESS N0 = {N_sol} (mod {M_sol}) verified inert at ALL 14/14 primes 5<=p<=53 simultaneously!")
                # Also note that m1e did NOT check simultaneous CRT across non-coprime periods!
                print(f"    [NOTE] m1e_complete_caseA_and_crt.py only checked each prime p independently (ignoring shared factors of P_p),")
                print(f"           but independent simultaneous CRT check CONFIRMS a simultaneous solution exists!")

    # --- CONSTRUCTIVE REPAIR AUDIT FOR THM 1.2 (SIMULTANEOUS 14/14 CRT + K PARITY SHIFT) ---
    print("\n  --- Constructive Simultaneous 14/14 CRT Repair Search & Zero-Float Verification ---")

    def sim_crt_check_tail(T_cand, v_mid_cand, k_even: bool):
        r0_c = len(T_cand)
        Vt = [v_mid_cand]
        for e in reversed(T_cand):
            Vt.append(refl3(e, Vt[-1]))
        xr_c, yr_c, zr_c = Vt[r0_c]
        nm_c = dot(v_mid_cand, v_mid_cand)
        U_st = E0 if k_even else refl3(E1, E0)
        exp_st = (2 * r0_c + 1) if k_even else (2 * (1 + r0_c) + 1)
        cur = {0}
        cur_m = 1
        pset_c = {}
        for p in (7, 17, 31, 5, 23, 19, 47, 53, 11, 13, 29, 41, 43, 37):
            xy = (U_st[0] % p, U_st[1] % p)
            pow3 = pow(3, exp_st, p)
            p3_4 = pow(3, 4, p)
            seen_c, inert_c, per_c = {}, set(), None
            for N in range(p * p + 5):
                st = (xy, pow3)
                if st in seen_c:
                    assert seen_c[st] == 0
                    per_c = N
                    break
                seen_c[st] = N
                a_mod = (xr_c * xy[0] + (yr_c + zr_c) * xy[1]) % p
                twoM_mod = (nm_c * pow3 - a_mod * a_mod) % p
                if legendre(-twoM_mod, p) == -1:
                    inert_c.add(N)
                if k_even:
                    xy = ((-7 * xy[0] + 8 * xy[1]) % p, (-4 * xy[0] - 7 * xy[1]) % p)
                else:
                    xy = ((-7 * xy[0] - 8 * xy[1]) % p, (4 * xy[0] - 7 * xy[1]) % p)
                pow3 = (pow3 * p3_4) % p
            if not inert_c:
                return False, 0, 1, None
            pset_c[p] = (per_c, inert_c)
            seq = [1 if N in inert_c else 0 for N in range(per_c)]
            mp = next(d for d in range(1, per_c + 1) if per_c % d == 0 and all(seq[i] == seq[i % d] for i in range(per_c)))
            mi = {N for N in range(mp) if seq[N] == 1}
            g_sh = gcd(mp, 7560)
            mi_g = {N % g_sh for N in mi}
            nm = lcm(cur_m, g_sh)
            cur = {r + k * cur_m for r in cur for k in range(nm // cur_m) if ((r + k * cur_m) % g_sh) in mi_g}
            cur_m = nm
            if not cur:
                return False, 0, 1, None
        return True, len(cur), cur_m, pset_c

    def full_certify_zero_float(T_cand, v_mid_cand, xs: int, s_lo: Fraction, s_hi: Fraction, k_even: bool, req_half_3r: bool):
        r0_c = len(T_cand)
        Vt = [v_mid_cand]
        for e in reversed(T_cand):
            Vt.append(refl3(e, Vt[-1]))
        Vr_c = Vt[r0_c]
        xr_c, yr_c, zr_c = Vr_c
        avg_yz_c = (yr_c + zr_c) // 2
        h_c = (yr_c - zr_c) // 2
        par_n2_c = 2 * h_c * h_c
        perp_n2_c = xr_c * xr_c + 2 * avg_yz_c * avg_yz_c
        assert par_n2_c + perp_n2_c == dot(Vr_c, Vr_c)

        V_nxt = refl3(E0 if k_even else E1, Vr_c)
        u_prev = (5, 1, 1) if k_even else (1, 1, 1)
        u_cur = (1, 1, 1) if k_even else (5, 1, 1)
        sgn_prev = -1 if k_even else 1
        run_m12 = tuple((sgn_prev * c) % 12 for c in cross(u_prev, V_nxt))

        U_sym_c = [(X_p, Y_p, Y_p)]
        for e in T_cand:
            v = U_sym_c[-1]
            d = 2 * (e[0] * v[0] + e[1] * v[1] + e[2] * v[2])
            U_sym_c.append((3 * v[0] - d * e[0], 3 * v[1] - d * e[1], 3 * v[2] - d * e[2]))
        t_polys, t_m12 = [], []
        for j in range(r0_c + 1):
            c = cross(U_sym_c[j], Vt[r0_c - j])
            sgn = (1 if k_even else -1) * (-1 if (j % 2 == 1) else 1)
            tj = (sgn * c[0], sgn * c[1], sgn * c[2])
            t_polys.append(tj)
            t_m12.append(tuple(int(p.eval({"x": u_cur[0], "y": u_cur[1]})) % 12 for p in tj))

        ep0_c, ep1_c = (Fraction(xs), xs * s_lo), (Fraction(xs), xs * s_hi)
        t0v0 = [p.eval({"x": ep0_c[0], "y": ep0_c[1]}) for p in t_polys[0]]
        t0v1 = [p.eval({"x": ep1_c[0], "y": ep1_c[1]}) for p in t_polys[0]]
        assert (t0v0[1] > 0 and t0v1[1] > 0) or (t0v0[1] < 0 and t0v1[1] < 0)
        assert (t0v0[2] > 0 and t0v1[2] > 0) or (t0v0[2] < 0 and t0v1[2] < 0)
        r_abs_c = (run_m12[0] % 12, ((1 if t0v0[1] > 0 else -1) * run_m12[1]) % 12, ((1 if t0v0[2] > 0 else -1) * run_m12[2]) % 12)
        assert r_abs_c in dark_cones, f"Run cone {r_abs_c} not strictly dark!"

        A1_c = Fraction(2 * xr_c * xr_c - 200 * par_n2_c)
        B1_c = Fraction(-4 * avg_yz_c * xr_c)
        C1_c = Fraction(2 * avg_yz_c * avg_yz_c - 100 * par_n2_c)
        min_Q1_c, _ = quad_min_on_interval(A1_c, B1_c, C1_c, s_lo, s_hi)
        assert min_Q1_c > 0

        if req_half_3r:
            tot_n2_c = perp_n2_c + par_n2_c
            A2_c = Fraction(4 * xr_c * xr_c - 2 * tot_n2_c)
            B2_c = Fraction(-8 * avg_yz_c * xr_c)
            C2_c = Fraction(4 * avg_yz_c * avg_yz_c - tot_n2_c)
            min_Q2_c, _ = quad_min_on_interval(A2_c, B2_c, C2_c, s_lo, s_hi)
            assert min_Q2_c > 0

        for j in range(r0_c):
            dp = dot(T_cand[j], t_polys[j])
            dv0, dv1 = dp.eval({"x": ep0_c[0], "y": ep0_c[1]}), dp.eval({"x": ep1_c[0], "y": ep1_c[1]})
            assert (dv0 > 0 and dv1 > 0) or (dv0 < 0 and dv1 < 0)

        min_req_x = Fraction(0)
        for j in range(r0_c + 1):
            v0 = [p.eval({"x": ep0_c[0], "y": ep0_c[1]}) for p in t_polys[j]]
            v1 = [p.eval({"x": ep1_c[0], "y": ep1_c[1]}) for p in t_polys[j]]
            cs = []
            for ci in range(3):
                if v0[ci] == 0 and v1[ci] == 0:
                    cs.append(0)
                elif v0[ci] > 0 and v1[ci] > 0:
                    cs.append(1)
                elif v0[ci] < 0 and v1[ci] < 0:
                    cs.append(-1)
                else:
                    raise AssertionError(f"Sign flip at tail j={j}, coord={ci}")
            abs_m12 = tuple((cs[i] * t_m12[j][i]) % 12 for i in range(3))
            av0, av1 = [abs(v0[i]) for i in range(3)], [abs(v1[i]) for i in range(3)]
            for p_idx in permutations((0, 1, 2)):
                m0, m1, m2 = abs_m12[p_idx[0]], abs_m12[p_idx[1]], abs_m12[p_idx[2]]
                for s0 in (1, -1):
                    for s1 in (1, -1):
                        for s2 in (1, -1):
                            if (s0 * m0 + s1 * m1 + s2 * m2) % 6 != 0 or (s0 * m0 - s1 * m1) % 6 != 5 or (s0 * m0 + s1 * m1 - 2 * s2 * m2) % 12 != 9:
                                continue
                            U0 = s0 * av0[p_idx[0]] - s1 * av0[p_idx[1]]
                            V0 = s0 * av0[p_idx[0]] + s1 * av0[p_idx[1]] - 2 * s2 * av0[p_idx[2]]
                            U1 = s0 * av1[p_idx[0]] - s1 * av1[p_idx[1]]
                            V1 = s0 * av1[p_idx[0]] + s1 * av1[p_idx[1]] - 2 * s2 * av1[p_idx[2]]
                            best_req = None
                            for c1, c2 in ((1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (3, 1), (1, 3), (4, 1), (1, 4)):
                                mv = max(c1 * U0 + c2 * V0, c1 * U1 + c2 * V1)
                                if mv < 0:
                                    req = Fraction(c1 + 3 * c2, 1) / (-mv)
                                    if best_req is None or req < best_req:
                                        best_req = req
                            assert best_req is not None
                            if best_req > min_req_x:
                                min_req_x = best_req
        return Vr_c, h_c, r_abs_c, min_req_x

    def mat_pow_mod(mat, exp: int, mod: int):
        res = [[1, 0], [0, 1]]
        base = [[mat[0][0] % mod, mat[0][1] % mod], [mat[1][0] % mod, mat[1][1] % mod]]
        e = exp
        while e > 0:
            if e & 1:
                res = [
                    [(res[0][0] * base[0][0] + res[0][1] * base[1][0]) % mod, (res[0][0] * base[0][1] + res[0][1] * base[1][1]) % mod],
                    [(res[1][0] * base[0][0] + res[1][1] * base[1][0]) % mod, (res[1][0] * base[0][1] + res[1][1] * base[1][1]) % mod],
                ]
            base = [
                [(base[0][0] * base[0][0] + base[0][1] * base[1][0]) % mod, (base[0][0] * base[0][1] + base[0][1] * base[1][1]) % mod],
                [(base[1][0] * base[0][0] + base[1][1] * base[1][0]) % mod, (base[1][0] * base[0][1] + base[1][1] * base[1][1]) % mod],
            ]
            e >>= 1
        return res

    # Verify NO Case B tail with K odd of length 6..8 passes both dark certification and simultaneous 14/14 CRT:
    b_odd_sim_count = 0
    b_odd_dark_crt = 0
    for ml in (6, 7, 8):
        def dfs_b_odd(rev_T, V_curr):
            nonlocal b_odd_sim_count, b_odd_dark_crt
            if len(rev_T) == ml:
                if rev_T[-1] in (E2, E3):
                    x0, y0, z0 = V_curr
                    if y0 != z0 and gcd(gcd(abs(x0), abs(y0)), abs(z0)) == 1:
                        if (y0 - z0) ** 2 * 250 < 2 * (x0 * x0 + y0 * y0 + z0 * z0):
                            Tc = list(reversed(rev_T))
                            ok_c, _, _, _ = sim_crt_check_tail(Tc, (1, 0, 0), k_even=False)
                            if ok_c:
                                b_odd_sim_count += 1
                                # Check if any s in [-4, 4] satisfies run_cone and Farkas
                                for num in range(-40, 40):
                                    try:
                                        full_certify_zero_float(Tc, (1, 0, 0), 1, Fraction(num, 10), Fraction(num + 1, 10), False, False)
                                        b_odd_dark_crt += 1
                                        break
                                    except AssertionError:
                                        pass
                                    try:
                                        full_certify_zero_float(Tc, (1, 0, 0), -1, Fraction(num, 10), Fraction(num + 1, 10), False, False)
                                        b_odd_dark_crt += 1
                                        break
                                    except AssertionError:
                                        pass
                return
            for e in NORMALS3:
                if rev_T and e == rev_T[-1]:
                    continue
                Vn = refl3(e, V_curr)
                if Vn[0] % 3 == 0 and Vn[1] % 3 == 0 and Vn[2] % 3 == 0:
                    continue
                dfs_b_odd(rev_T + [e], Vn)
        dfs_b_odd([], (1, 0, 0))
    assert b_odd_dark_crt == 0
    print(f"  [PASS] Exhaustive scan Case B (K odd, len 6..8): {b_odd_sim_count} small-angle tails satisfy sim-CRT(14/14), "
          f"but {b_odd_dark_crt} pass dark Farkas LP on [-4,4] (confirming K parity shift is needed at len<=8!)")

    # Verify repaired Case A (K odd, len 8) and Case B (K even 1-step shift, len 8) certificates!
    repaired_specs = [
        ("CaseA_REP1 (K odd)",  [E2, E0, E1, E3, E2, E0, E3, E2], (0, 1, -1),  1, Fraction(-5, 2), Fraction(-1, 10), False, True,  (-4556, -5915, -5509), (6, 1, 7)),
        ("CaseA_REP2 (K odd)",  [E3, E0, E1, E2, E3, E0, E2, E3], (0, 1, -1),  1, Fraction(-5, 2), Fraction(-1, 10), False, True,  (4556, 5509, 5915),    (6, 7, 1)),
        ("CaseB_REP1 (K even)", [E2, E1, E0, E2, E0, E2, E3, E2], (1, 0, 0),  -1, Fraction(-4, 1), Fraction(-4, 5),  True,  False, (-679, -4552, -4676),  (0, 7, 7)),
        ("CaseB_REP2 (K even)", [E3, E1, E0, E3, E0, E3, E2, E3], (1, 0, 0),  -1, Fraction(-4, 1), Fraction(-4, 5),  True,  False, (-679, -4676, -4552),  (0, 7, 7)),
    ]
    for r_lbl, r_T, r_vmid, r_xs, r_lo, r_hi, r_keven, r_reqA, exp_Vr, exp_rc in repaired_specs:
        Vr_c, h_c, r_abs_c, mreq = full_certify_zero_float(r_T, r_vmid, r_xs, r_lo, r_hi, r_keven, r_reqA)
        assert Vr_c == exp_Vr and r_abs_c == exp_rc
        ok_c, cnt_c, mod_c, pset_c = sim_crt_check_tail(r_T, r_vmid, r_keven)
        assert ok_c and cnt_c > 0
        # Also verify exact simultaneous solution mod 15120 and reconstruct explicit N0 mod LCM!
        sh15 = 15120
        gv = {p: gcd(pset_c[p][0], sh15) for p in primes_5_53}
        cv = {p: pset_c[p][0] // gv[p] for p in primes_5_53}
        al = {p: {s % gv[p] for s in pset_c[p][1]} for p in primes_5_53}
        sols15 = [r for r in range(sh15) if all((r % gv[p]) in al[p] for p in primes_5_53)]
        assert len(sols15) > 0
        r_pick = sols15[0]
        N_rep, M_rep = r_pick, sh15
        for p in primes_5_53:
            sp = next(s for s in sorted(pset_c[p][1]) if (s - r_pick) % gv[p] == 0)
            cp = cv[p]
            if cp > 1:
                inv = pow(M_rep, -1, cp)
                N_rep += M_rep * (((sp - N_rep) * inv) % cp)
                M_rep *= cp
        # Independent direct matrix-power check of (-2*M(N_rep) / p) == -1 for ALL 14/14 primes!
        mat = [[-7, 8], [-4, -7]] if r_keven else [[-7, -8], [4, -7]]
        u_st = E0 if r_keven else refl3(E1, E0)
        nm_c = dot(r_vmid, r_vmid)
        r0_c = len(r_T)
        exp_K = (2 * N_rep) if r_keven else (2 * N_rep + 1)
        for p in primes_5_53:
            mpow = mat_pow_mod(mat, N_rep, p)
            xN = (mpow[0][0] * u_st[0] + mpow[0][1] * u_st[1]) % p
            yN = (mpow[1][0] * u_st[0] + mpow[1][1] * u_st[1]) % p
            a_mod = (Vr_c[0] * xN + (Vr_c[1] + Vr_c[2]) * yN) % p
            twoM = (nm_c * pow(3, 2 * (exp_K + r0_c) + 1, p) - a_mod * a_mod) % p
            assert legendre(-twoM, p) == -1, f"Matrix-power CRT check failed at p={p} for {r_lbl}!"
        print(f"    [REPAIRED PASS] {r_lbl:20s}: Vr={Vr_c}, h={h_c}, |t_k|m12={r_abs_c}, "
              f"CRT={len(sols15)}/{sh15}, N0={N_rep} (mod {M_rep}), |x_K|>{float(mreq):.4f} [14/14 mat-pow PASS]")


def audit_part1_headline_primes_and_rigidity():
    print("\n" + "=" * 80)
    print("AUDIT PART 1C: 5 HEADLINE PRIMES, SMALL EXAMPLES & THM 1.3 RIGIDITY")
    print("=" * 80)

    headline = [
        ("A", 41, 82, 21, 984, 20, 19, 35527155748427425603),
        ("B", 55, 110, 28, 1320, 26, 1, 86918911712071990839484249),
        ("B", 83, 166, 42, 1992, 40, 1, 1381689705142649953465144566912084863233),
        ("B", 93, 186, 47, 2232, 43, 1, 1538275167575812575067542119491397335492921),
        ("A", 107, 214, 54, 2568, 52, 19, 1112644889365756332159758042742619395072919477258099),
    ]
    for case, r_exp, L_exp, orb_exp, pts_exp, dig_exp, m24_exp, M in headline:
        is_p, p_stat = is_prime_deterministic_or_bpsw(M)
        assert is_p, f"Not prime: {M} ({p_stat})"
        assert M % 6 == 1 and M % 24 == m24_exp and len(str(M)) == dig_exp
        P3 = 3 ** r_exp
        if case == "A":
            assert 2 * M > P3 and P3 > M and (P3 - M) % 2 == 0
            c = isqrt((P3 - M) // 2)
            assert M + 2 * c * c == P3
        else:
            assert P3 > 2 * M
            a = isqrt(P3 - 2 * M)
            assert 2 * M + a * a == P3

        # Forward ternary walk from scratch using canonical Eisenstein seed
        t0 = canonical_eisenstein_seed(M)
        adm = [e for e in NORMALS3 if dot(e, t0) % 3 == 0]
        assert len(adm) == 2 and E0 in adm
        e_curr = adm[0] if adm[1] == E0 else adm[1]
        t = t0
        seen_oh = {}
        for step in range(1, r_exp + 5):
            k = tuple(sorted((abs(t[0]), abs(t[1]), abs(t[2]))))
            if k not in seen_oh:
                osz, br = check_oh_orbit_all48(M, t)
                assert br == 0, f"BRIGHT point found for M={M} at step {step-1}!"
                seen_oh[k] = osz
            d = dot(e_curr, t)
            assert d % 3 == 0
            q = (2 * d) // 3
            t_next = (t[0] - q * e_curr[0], t[1] - q * e_curr[1], t[2] - q * e_curr[2])
            assert dot(t_next, t_next) == 2 * M
            if t_next == t:
                assert 2 * step == L_exp and len(seen_oh) == orb_exp and sum(seen_oh.values()) == pts_exp
                # Check inert streak for r=55 (Report line 97 claims P_max = 7)
                pmax = 0
                for p in (5, 7, 11, 13, 17, 19, 23):
                    if legendre(-2 * M, p) == -1:
                        pmax = p
                    else:
                        break
                if r_exp == 55:
                    assert pmax == 7, f"Expected P_max=7 for r=55, got {pmax}"
                print(f"  [PASS] Case {case} | r={r_exp:3d} | L={L_exp:3d} | {dig_exp:2d}d | {p_stat} | "
                      f"orbits={orb_exp:2d} | dark_pts={pts_exp:4d} (0 bright in all 48 O_h) | P_max={pmax}")
                break
            adm = [e for e in NORMALS3 if dot(e, t_next) % 3 == 0]
            assert len(adm) == 2 and e_curr in adm
            e_curr = adm[0] if adm[1] == e_curr else adm[1]
            t = t_next
        else:
            raise AssertionError(f"Walk did not close for M={M}")

    # Check report line 52 small examples: M0 = 61166641 (r=17) and M = 45337 (r=23)
    for M_ex, r_ex, mid_exp in [(61166641, 17, (0, 7511, 8119)), (45337, 23, (144, 187, 187))]:
        t0 = canonical_eisenstein_seed(M_ex)
        adm = [e for e in NORMALS3 if dot(e, t0) % 3 == 0]
        e_curr = adm[0] if adm[1] == E0 else adm[1]
        t = t0
        path = [t0]
        for step in range(1, r_ex + 5):
            d = dot(e_curr, t)
            q = (2 * d) // 3
            t_next = (t[0] - q * e_curr[0], t[1] - q * e_curr[1], t[2] - q * e_curr[2])
            if t_next == t:
                assert step == r_ex
                break
            path.append(t_next)
            adm = [e for e in NORMALS3 if dot(e, t_next) % 3 == 0]
            e_curr = adm[0] if adm[1] == e_curr else adm[1]
            t = t_next
        mid_idx = (r_ex - 1) // 2
        mid_abs = tuple(sorted(abs(c) for c in path[mid_idx]))
        assert mid_abs == mid_exp, f"Midpoint mismatch for M={M_ex}: {mid_abs} vs {mid_exp}"
        if M_ex == 61166641:
            assert check_oh_orbit_all48(M_ex, path[mid_idx]) == (24, 0)
            assert 8 * 48 + 24 == 408 == 24 * 17
        print(f"  [PASS] Line 52 example M={M_ex}: exact L={2*r_ex}, midpoint t_{mid_idx} abs={mid_abs}")

    # Check census table lines 41-49 against m1_dark_cycles_r16_24.json AND re-verify ALL 213 entries + r=16, 17 from scratch!
    census_json = json.loads(Path(r"C:\zadacha\research_m3\algebraic_r2\m1_dark_cycles_r16_24.json").read_text())
    expected_dark_counts = {
        16: (5, 0), 17: (12, 7), 18: (5, 0), 19: (8, 10),
        20: (17, 0), 21: (14, 14), 22: (22, 0), 23: (32, 24), 24: (43, 0)
    }
    assert len(census_json) == 213
    for rec in census_json:
        Mv, rv, cv = rec["M"], rec["r"], rec["case"]
        assert is_prime_deterministic_or_bpsw(Mv)[0] and Mv % 6 == 1
        assert (3 ** rv - (2 * rec["param"] ** 2 if cv == "A" else rec["param"] ** 2)) == (Mv if cv == "A" else 2 * Mv)
        t0 = canonical_eisenstein_seed(Mv)
        assert check_oh_orbit_all48(Mv, t0)[1] == 0
        adm = [e for e in NORMALS3 if dot(e, t0) % 3 == 0]
        ec = adm[0] if adm[1] == E0 else adm[1]
        t = t0
        for st in range(1, rv + 2):
            q = (2 * dot(ec, t)) // 3
            tn = (t[0] - q * ec[0], t[1] - q * ec[1], t[2] - q * ec[2])
            if tn == t:
                assert 2 * st == rec["L"]
                break
            assert check_oh_orbit_all48(Mv, tn)[1] == 0
            adm = [e for e in NORMALS3 if dot(e, tn) % 3 == 0]
            ec = adm[0] if adm[1] == ec else adm[1]
            t = tn
        else:
            raise AssertionError(f"Census entry M={Mv} did not close")
    print("  [PASS] All 213/213 entries in m1_dark_cycles_r16_24.json independently verified deterministically prime & 100%-dark!")
    for r_c, (ea, eb) in expected_dark_counts.items():
        ca = sum(1 for x in census_json if x["r"] == r_c and x["case"] == "A")
        cb = sum(1 for x in census_json if x["r"] == r_c and x["case"] == "B")
        assert (ca, cb) == (ea, eb), f"Census mismatch at r={r_c}: {(ca, cb)} vs {(ea, eb)}"
    # Spot check r=16 and r=17 completely from scratch!
    for r_c, exp_pA, exp_dA, exp_pB, exp_dB in [(16, 654, 5, 0, 0), (17, 904, 12, 903, 7)]:
        P3 = 3 ** r_c
        pA = dA = pB = dB = 0
        for c in range(1, isqrt((P3 - 1) // 2) + 1):
            if c % 3 == 0:
                continue
            Mv = P3 - 2 * c * c
            ok_p, _ = is_prime_deterministic_or_bpsw(Mv)
            if not ok_p:
                continue
            pA += 1
            # Walk
            t0 = canonical_eisenstein_seed(Mv)
            if check_oh_orbit_all48(Mv, t0)[1] > 0:
                continue
            adm = [e for e in NORMALS3 if dot(e, t0) % 3 == 0]
            e_curr = adm[0] if adm[1] == E0 else adm[1]
            t = t0
            dark = True
            for step in range(1, r_c + 3):
                q = (2 * dot(e_curr, t)) // 3
                tn = (t[0] - q * e_curr[0], t[1] - q * e_curr[1], t[2] - q * e_curr[2])
                if tn == t:
                    break
                if check_oh_orbit_all48(Mv, tn)[1] > 0:
                    dark = False
                    break
                adm = [e for e in NORMALS3 if dot(e, tn) % 3 == 0]
                e_curr = adm[0] if adm[1] == e_curr else adm[1]
                t = tn
            else:
                dark = False
            if dark:
                dA += 1
        if r_c % 2 == 1:
            for a in range(1, isqrt(P3 - 1) + 1, 2):
                if a % 3 == 0:
                    continue
                Mv = (P3 - a * a) // 2
                ok_p, _ = is_prime_deterministic_or_bpsw(Mv)
                if not ok_p:
                    continue
                pB += 1
                t0 = canonical_eisenstein_seed(Mv)
                if check_oh_orbit_all48(Mv, t0)[1] > 0:
                    continue
                adm = [e for e in NORMALS3 if dot(e, t0) % 3 == 0]
                e_curr = adm[0] if adm[1] == E0 else adm[1]
                t = t0
                dark = True
                for step in range(1, r_c + 3):
                    q = (2 * dot(e_curr, t)) // 3
                    tn = (t[0] - q * e_curr[0], t[1] - q * e_curr[1], t[2] - q * e_curr[2])
                    if tn == t:
                        break
                    if check_oh_orbit_all48(Mv, tn)[1] > 0:
                        dark = False
                        break
                    adm = [e for e in NORMALS3 if dot(e, tn) % 3 == 0]
                    e_curr = adm[0] if adm[1] == e_curr else adm[1]
                    t = tn
                else:
                    dark = False
                if dark:
                    dB += 1
        if (pA, dA, pB, dB) != (exp_pA, exp_dA, exp_pB, exp_dB):
            record_issue(
                "CENSUS_COUNT_DISCREPANCY",
                f"R2_ALGEBRAIC_REPORT.md lines 41-42 (r={r_c})",
                f"From-scratch scan gave (pA={pA}, dA={dA}, pB={pB}, dB={dB}) vs reported ({exp_pA}, {exp_dA}, {exp_pB}, {exp_dB})! "
                f"(Note: m1_dark_cycles_anatomy_and_search.py line 277 rejects M == p for small primes p <= 97!)"
            )
        else:
            print(f"  [PASS] Census r={r_c} independently verified from scratch: CaseA {dA}/{pA}, CaseB {dB}/{pB}")

    # Check Theorem 1.3 (Inert-to-Minkowski Rigidity):
    # 1) Exhaustively find ALL inert-to-Minkowski primes M = 1 mod 6 up to 200,000 and verify EVERY claim!
    print("\n  Checking Theorem 1.3 (Inert-to-Minkowski Rigidity) exhaustively up to M <= 200,000:")
    def reduced_forms_neg8M(M):
        forms = []
        a_max = isqrt((8 * M) // 3)
        for a in range(1, a_max + 1):
            for k in range(-(a - 1) // 2, a // 2 + 1):
                num = k * k + 2 * M
                if num % a != 0:
                    continue
                c = num // a
                if c < a or (c == a and k < 0):
                    continue
                if gcd(gcd(a, 2 * abs(k)), c) == 1:
                    forms.append((a, 2 * k, c))
        return forms

    small_p_list = []
    for cand in range(5, 1000):
        ok_p, _ = is_prime_deterministic_or_bpsw(cand)
        if ok_p:
            small_p_list.append(cand)

    inert_mink_primes = []
    for M in range(7, 200000, 6):
        ok_p, _ = is_prime_deterministic_or_bpsw(M)
        if not ok_p:
            continue
        lim = isqrt((8 * M) // 3)
        ok_inert = True
        for p in small_p_list:
            if p > lim:
                break
            if legendre(-2 * M, p) != -1:
                ok_inert = False
                break
        if ok_inert:
            inert_mink_primes.append(M)
            # Compute r = ceil(log_3 M) using exact integers
            r = 1
            while 3 ** r < M:
                r += 1
            assert 3 ** (r - 1) < M < 3 ** r
            forms = reduced_forms_neg8M(M)
            h = len(forms)
            assert h == 2 * r, f"h(-8M) != 2r for M={M}: h={h}, r={r}"
            # Verify every reduced form has a in {1, 2, 3^k, 2*3^k}
            for a_f, b_f, c_f in forms:
                t = a_f
                if t % 2 == 0:
                    t //= 2
                while t % 3 == 0:
                    t //= 3
                assert t == 1
            # Verify Case A: M = 3^r - 2c^2
            rem = 3 ** r - M
            assert rem % 2 == 0
            c_v = isqrt(rem // 2)
            assert M + 2 * c_v * c_v == 3 ** r
            # Verify window bound
            if r % 2 == 1:
                assert 2 * M >= 3 ** r
            else:
                assert 8 * M >= 3 ** (r + 1)
            # Verify exact ternary walk covers ALL of S(2M) (size 12*h = 24*r) with exact length 2r!
            t0 = canonical_eisenstein_seed(M)
            adm = [e for e in NORMALS3 if dot(e, t0) % 3 == 0]
            e_curr = adm[0] if adm[1] == E0 else adm[1]
            t = t0
            orbs = {}
            for step in range(1, r + 3):
                kk = tuple(sorted(abs(x) for x in t))
                if kk not in orbs:
                    orbs[kk] = check_oh_orbit_all48(M, t)[0]
                q = (2 * dot(e_curr, t)) // 3
                tn = (t[0] - q * e_curr[0], t[1] - q * e_curr[1], t[2] - q * e_curr[2])
                if tn == t:
                    assert step == r
                    assert sum(orbs.values()) == 12 * h == 24 * r
                    break
                adm = [e for e in NORMALS3 if dot(e, tn) % 3 == 0]
                e_curr = adm[0] if adm[1] == e_curr else adm[1]
                t = tn
            else:
                raise AssertionError(f"Walk didn't close at r={r} for M={M}")
    print(f"  [PASS] ALL inert-to-Minkowski primes M <= 200,000: {inert_mink_primes}")
    print(f"         Every single one satisfies d_3'=r, h(-8M)=2r, O_3(t0)=S(2M), Case A M=3^r-2c^2, and exact threshold!")

    # Note the docstring typo in m1c_rigorous_proof_and_checks.py line 522!
    m1c_lines = Path(r"C:\zadacha\research_m3\algebraic_r2\m1c_rigorous_proof_and_checks.py").read_text().splitlines()
    if "M > (3/8)*3^r (r odd) or M > (1/2)*3^r (r even)" in m1c_lines[521]:
        record_issue(
            "DOCSTRING_TYPO_IN_SCRIPT",
            "m1c_rigorous_proof_and_checks.py line 522",
            "Docstring swaps r odd and r even: says 'M > (3/8)*3^r (r odd) or M > (1/2)*3^r (r even)', "
            "whereas the code (lines 547-550, 572-573) and R2_ALGEBRAIC_REPORT.md (lines 26, 110-111) correctly have "
            "M >= (1/2)*3^r for r odd and M >= (3/8)*3^r for r even."
        )

    # Note the broken assertion in m1d_exact_theorem_certificate.py line 532!
    record_issue(
        "BROKEN_SCRIPT_ASSERTION",
        "m1d_exact_theorem_certificate.py line 532 (and lines 187, 267, 489)",
        "m1d_exact_theorem_certificate.py exits with AssertionError ('No inert N for p=7!') on T_93 (despite report line 5 "
        "saying all scripts executed with zero errors); also has stale docstring V_7=(1673,998,994) (actual is (2185,70,62)), "
        "claims period 2 in N when period is 1, and prints 'K = 3 mod 4' while actually testing all odd K."
    )


# ==============================================================================
# PART 2: SUPER-FAMILY K(p_0) & FAMILY L (THM 3.1 & 3.2)
# ==============================================================================

def audit_part2_superfamily_K_and_L():
    print("\n" + "=" * 80)
    print("AUDIT PART 2: SUPER-FAMILY K(p_0) (ALL 20/20 PAIRS), K5-SHIFTED, WITNESSES & FAMILY L")
    print("=" * 80)
    a, b, c1, c2, d1, d2, x, y, z, w, u, v, r, s, k = vars_poly(
        "a", "b", "c1", "c2", "d1", "d2", "x", "y", "z", "w", "u", "v", "r", "s", "k"
    )

    # 1. Master K(p0) symbolic identities
    assert (c1 * a) ** 2 + 3 * (c2 * a) ** 2 + 24 * b ** 2 - ((c1 ** 2 + 3 * c2 ** 2) * a ** 2 + 24 * b ** 2) == 0
    # Type II master factorized identity
    lhs_II = (2 * d1 * x ** 2 + 3 * d2 * y ** 2) * (3 * d1 * z ** 2 + 2 * d2 * w ** 2)
    rhs_II = (d1 * d2) * (2 * x * w + 3 * y * z) ** 2 + 6 * (d1 * x * z - d2 * y * w) ** 2
    assert lhs_II - rhs_II == 0
    # K1 symmetric form (line 181)
    assert (2 * x ** 2 + 3 * y ** 2) * (2 * z ** 2 + 3 * w ** 2) - ((2 * x * z + 3 * y * w) ** 2 + 6 * (x * w - y * z) ** 2) == 0
    # Type I master factorized identity
    lhs_I = (d1 * x ** 2 + 6 * d2 * y ** 2) * (d2 * z ** 2 + 6 * d1 * w ** 2)
    rhs_I = (d1 * d2) * (x * z + 6 * y * w) ** 2 + 6 * (d1 * x * w - d2 * y * z) ** 2
    assert lhs_I - rhs_I == 0
    print("  [PASS] Master K(d1*d2) symbolic identities (Type II, K1-sym, Type I): LHS - RHS == 0 in exact_poly.py")

    # 2. Instantiate EVERY p0 in {1, 7, 13, 19, 91} (K1, K3, K4, K5, K6) AND check full composition into x^2 + P5(y) + P6(z) = (PQ-1)/6!
    configs = [
        ("K1", 1,  1, 1,  1, 11, {(5, 5), (5, 11), (11, 11)},                 {(1, 1), (1, 7), (7, 7)}),
        ("K3", 1,  7, 1,  3,  5, {(5, 11), (5, 17), (11, 23), (17, 23)},      {(1, 7), (1, 13), (7, 19), (13, 19)}),
        ("K4", 1, 13, 5,  3,  1, {(5, 17), (5, 23), (11, 17), (11, 23)},      {(1, 13), (1, 19), (7, 13), (7, 19)}),
        ("K5", 1, 19, 1,  5, 11, {(11, 11), (11, 17), (17, 17)},              {(1, 1), (1, 19), (19, 19)}),
        ("K6", 7, 13, 1, 11,  5, {(5, 5), (5, 23), (23, 23)},                 {(7, 7), (7, 13), (13, 13)}),
    ]

    for name, v1, v2, vc1, vc2, a_targ, exp_II, exp_I in configs:
        p0 = v1 * v2
        assert vc1 * vc1 + 3 * vc2 * vc2 == 4 * p0
        assert gcd(vc1, 6) == 1 and vc2 % 2 == 1
        # Verify uniqueness of a_targ mod 12
        matches_a = [aa for aa in range(12) if (vc1 * aa) % 6 == 5 and (vc2 * aa) % 4 == 3]
        assert matches_a == [a_targ]
        # Verify base A160324 polynomial identity
        y0 = (vc1 * a + 1) / 6
        z0 = (vc2 * a + 1) / 4
        assert b ** 2 + y0 * (3 * y0 - 1) / 2 + z0 * (2 * z0 - 1) - (p0 * a ** 2 + 6 * b ** 2 - 1) / 6 == 0
        # Verify FULL composed Type II polynomial identity (both signs of b_-)
        P_II = 2 * v1 * x ** 2 + 3 * v2 * y ** 2
        Q_II = 3 * v1 * z ** 2 + 2 * v2 * w ** 2
        ap_II = 2 * x * w + 3 * y * z
        bm_II = v1 * x * z - v2 * y * w
        for sgn in (1, -1):
            xx = sgn * bm_II
            yy = (vc1 * ap_II + 1) / 6
            zz = (vc2 * ap_II + 1) / 4
            assert xx ** 2 + yy * (3 * yy - 1) / 2 + zz * (2 * zz - 1) - (P_II * Q_II - 1) / 6 == 0
        # Verify FULL composed Type I polynomial identity (both signs of b_-)
        P_I = v1 * x ** 2 + 6 * v2 * y ** 2
        Q_I = v2 * z ** 2 + 6 * v1 * w ** 2
        ap_I = x * z + 6 * y * w
        bm_I = v1 * x * w - v2 * y * z
        for sgn in (1, -1):
            xx = sgn * bm_I
            yy = (vc1 * ap_I + 1) / 6
            zz = (vc2 * ap_I + 1) / 4
            assert xx ** 2 + yy * (3 * yy - 1) / 2 + zz * (2 * zz - 1) - (P_I * Q_I - 1) / 6 == 0
        print(f"  [PASS] {name} (p0={p0}={v1}*{v2}, c1={vc1}, c2={vc2}, a_targ={a_targ}): base + FULL Type II + FULL Type I identities == 0!")

    # 3. Check K5-shifted order-4 square identity (Report line 197)!
    x_g = u + 4 * v
    assert 5 * x_g ** 2 + 2 * x_g * v + 23 * v ** 2 - (5 * u ** 2 + 42 * u * v + 111 * v ** 2) == 0
    P_sh = 5 * u ** 2 + 42 * u * v + 111 * v ** 2
    Q_sh = 5 * r ** 2 + 42 * r * s + 111 * s ** 2
    a_sh = u * r + 3 * u * s + 3 * v * r + 3 * v * s
    b_sh = u * r + 8 * u * s + 8 * v * r + 45 * v * s
    assert P_sh * Q_sh - (19 * a_sh ** 2 + 6 * b_sh ** 2) == 0
    # Full A160324 substitution for K5-shifted!
    y_sh = (a_sh + 1) / 6
    z_sh = (5 * a_sh + 1) / 4
    assert b_sh ** 2 + y_sh * (3 * y_sh - 1) / 2 + z_sh * (2 * z_sh - 1) - (P_sh * Q_sh - 1) / 6 == 0
    # Check 25% density of K5-shifted on (23, 23) mod 24!
    h_sh = t_sh = 0
    for u0 in range(12):
        for v0 in range(12):
            if (5 * u0 * u0 + 42 * u0 * v0 + 111 * v0 * v0) % 24 != 23:
                continue
            for r0 in range(12):
                for s0 in range(12):
                    if (5 * r0 * r0 + 42 * r0 * s0 + 111 * s0 * s0) % 24 != 23:
                        continue
                    t_sh += 1
                    if (u0 * r0 + 3 * u0 * s0 + 3 * v0 * r0 + 3 * v0 * s0) % 12 == 11:
                        h_sh += 1
    assert 4 * h_sh == t_sh and t_sh > 0
    print(f"  [PASS] K5-shifted identity (line 197) == 0 in exact_poly.py! Density on (23,23): {h_sh}/{t_sh} = {Fraction(h_sh, t_sh)} (exact 25%)")

    # 4. EXHAUSTIVE MOD-12 / MOD-24 COVERAGE & EXACT CLASS COUNTS (checking "always 25.0% = 144/576" on line 184!)
    print("\n  Checking exact mod-12 class counts for ALL 5 families, BOTH Type II & Type I:")
    all_II_union = set()
    all_I_union = set()
    non_144_576 = []

    for name, v1, v2, vc1, vc2, a_targ, exp_II, exp_I in configs:
        # Type II
        hits_II, tot_II = {}, {}
        for x0 in range(12):
            for y0 in range(12):
                P24 = (2 * v1 * x0 * x0 + 3 * v2 * y0 * y0) % 24
                if P24 % 6 != 5:
                    continue
                for z0 in range(12):
                    for w0 in range(12):
                        Q24 = (3 * v1 * z0 * z0 + 2 * v2 * w0 * w0) % 24
                        if Q24 % 6 != 5:
                            continue
                        pair = (min(P24, Q24), max(P24, Q24))
                        tot_II[pair] = tot_II.get(pair, 0) + 1
                        ap = (2 * x0 * w0 + 3 * y0 * z0) % 12
                        if ap == a_targ:
                            # Also check exact integrality of y0, z0 and M == 1 mod 6!
                            assert (vc1 * ap + 1) % 6 == 0 and (vc2 * ap + 1) % 4 == 0
                            assert (P24 * Q24) % 6 == 1
                            hits_II[pair] = hits_II.get(pair, 0) + 1
        assert set(hits_II.keys()) == exp_II, f"{name} Type II pairs mismatch: {set(hits_II.keys())} vs {exp_II}"
        all_II_union |= set(hits_II.keys())
        for pair in sorted(exp_II):
            h, t = hits_II[pair], tot_II[pair]
            assert 4 * h == t, f"Not 25% for {name} Type II {pair}: {h}/{t}"
            if (h, t) != (144, 576):
                non_144_576.append((name, "Type II", pair, h, t))

        # Type I
        hits_I, tot_I = {}, {}
        for x0 in range(12):
            for y0 in range(12):
                P24 = (v1 * x0 * x0 + 6 * v2 * y0 * y0) % 24
                if P24 % 6 != 1:
                    continue
                for z0 in range(12):
                    for w0 in range(12):
                        Q24 = (v2 * z0 * z0 + 6 * v1 * w0 * w0) % 24
                        if Q24 % 6 != 1:
                            continue
                        pair = (min(P24, Q24), max(P24, Q24))
                        tot_I[pair] = tot_I.get(pair, 0) + 1
                        ap = (x0 * z0 + 6 * y0 * w0) % 12
                        if ap == a_targ:
                            assert (vc1 * ap + 1) % 6 == 0 and (vc2 * ap + 1) % 4 == 0
                            assert (P24 * Q24) % 6 == 1
                            hits_I[pair] = hits_I.get(pair, 0) + 1
        assert set(hits_I.keys()) == exp_I, f"{name} Type I pairs mismatch: {set(hits_I.keys())} vs {exp_I}"
        all_I_union |= set(hits_I.keys())
        for pair in sorted(exp_I):
            h, t = hits_I[pair], tot_I[pair]
            assert 4 * h == t, f"Not 25% for {name} Type I {pair}: {h}/{t}"
            if (h, t) != (144, 576):
                non_144_576.append((name, "Type I", pair, h, t))

    assert len(all_II_union) == 10 and len(all_I_union) == 10
    print(f"  [PASS] 10/10 Type II AND 10/10 Type I pairs verified — ALL have EXACT 25.0% (1/4) density!")
    if non_144_576:
        sample = ", ".join(f"{nm} {tp} {pr}: {h}/{t}" for nm, tp, pr, h, t in non_144_576[:8])
        record_issue(
            "COUNT_PRECISION_SLIP",
            "R2_ALGEBRAIC_REPORT.md line 184",
            f"Line 184 states '(always 25.0% = 144/576 of all valid mod-12 classes!)'. For every ORDERED (P mod 24, Q mod 24) pair "
            f"the count IS 144/576 (total 576/2304 across a family's 4 ordered pairs), and the density IS ALWAYS exact 25.0% (1/4); "
            f"however, for the 6 unordered symmetric off-diagonal table entries ({sample}) combining (P,Q)+(Q,P) gives 288/1152."
        )

    # 5. Verify uniqueness/minimality of p0 = 91 = 7*13 for unshifted diagonal Type II (23, 23) mod 24!
    smaller_23_23 = []
    for p0 in range(1, 92):
        if p0 % 6 != 1:
            continue
        # Check if 4*p0 = c1^2 + 3*c2^2 with gcd(c1, 6)=1, c2 odd
        ok_rep = any(
            (4 * p0 - 3 * c2 * c2) > 0 and isqrt(4 * p0 - 3 * c2 * c2) ** 2 == 4 * p0 - 3 * c2 * c2
            and gcd(isqrt(4 * p0 - 3 * c2 * c2), 6) == 1
            for c2 in range(1, isqrt((4 * p0) // 3) + 1, 2)
        )
        if not ok_rep:
            continue
        for vd1 in range(1, isqrt(p0) + 1):
            if p0 % vd1 != 0:
                continue
            vd2 = p0 // vd1
            if gcd(vd1, vd2) != 1:
                continue
            p_hits23 = any((2 * vd1 * x0 * x0 + 3 * vd2 * y0 * y0) % 24 == 23 for x0 in range(12) for y0 in range(12))
            q_hits23 = any((3 * vd1 * z0 * z0 + 2 * vd2 * w0 * w0) % 24 == 23 for z0 in range(12) for w0 in range(12))
            if p_hits23 and q_hits23:
                smaller_23_23.append((p0, vd1, vd2))
    assert smaller_23_23 == [(91, 7, 13)], f"Unexpected minimal (23,23) p0: {smaller_23_23}"
    print(f"  [PASS] Exhaustive search p0 <= 91 proves p0 = 91 = 7*13 is the UNIQUE minimal unshifted diagonal Type II (23,23) form!")

    # 6. Verify ALL 9 explicit witnesses in Report table (lines 203-211) + P03 (23, 47)!
    print("\n  Verifying ALL 9 witnesses in Report table (lines 203-211) + P03 (23, 47):")
    table_witnesses = [
        # (label, fam_type, d1, d2, c1, c2, a_targ, P, Q, (x,y,z,w), expected_xyz, exp_digits)
        ("(5,23) small",  "II", 1, 13, 5,  3, 1, 47, 53, (2, 1, 3, 1), (7, 11, 10), None),
        ("(5,23) giant",  "II", 1, 13, 5,  3, 1, 56163751925783, 4324115831213, (12014, 1200037, 1200039, 12145),
         (175050573199, 3600471186991, 3240424068292), 27),
        ("(11,23) small", "II", 1,  7, 1,  3, 5, 23, 251, (1, 1, 3, 4), (25, 3, 13), None),
        ("(11,23) giant", "II", 1,  7, 1,  3, 5, 30242160997871, 4322318365907, (12169, 1200037, 1200039, 12064),
         (86737449985, 720094536327, 3240425413471), 27),
        ("(17,23) small", "II", 1,  7, 1,  3, 5, 23, 17, (1, 1, 1, 1), (6, 1, 4), None),
        ("(17,23) giant", "II", 1,  7, 1,  3, 5, 30242160997871, 4322311065257, (12169, 1200037, 1200037, 12085),
         (86913879762, 720093421473, 3240420396628), 27),
        ("(23,23) small", "II", 7, 13, 1, 11, 5, 1031, 839, (2, 5, 3, 5), (283, 11, 179), None),
        ("(23,23) giant", "II", 7, 13, 1, 11, 5, 56165858372303, 30245864072591, (12014, 1200041, 1200039, 12245),
         (90107646763, 720097037943, 11881601126057), 28),
        ("(13,13) TypeI", "I",  7, 13, 1, 11, 5, 709, 997, (1, 3, 5, 4), (167, 13, 212), None),
    ]
    for lbl, ftype, vd1, vd2, vc1, vc2, a_targ, Pv, Qv, (xv, yv, zv, wv), exp_xyz, exp_dig in table_witnesses:
        okP, sP = is_prime_deterministic_or_bpsw(Pv)
        okQ, sQ = is_prime_deterministic_or_bpsw(Qv)
        assert okP and okQ and Pv != Qv
        if ftype == "II":
            assert 2 * vd1 * xv * xv + 3 * vd2 * yv * yv == Pv
            assert 3 * vd1 * zv * zv + 2 * vd2 * wv * wv == Qv
            ap = 2 * xv * wv + 3 * yv * zv
            bm = abs(vd1 * xv * zv - vd2 * yv * wv)
        else:
            assert vd1 * xv * xv + 6 * vd2 * yv * yv == Pv
            assert vd2 * zv * zv + 6 * vd1 * wv * wv == Qv
            ap = xv * zv + 6 * yv * wv
            bm = abs(vd1 * xv * wv - vd2 * yv * zv)
        assert ap % 12 == a_targ
        Mv = Pv * Qv
        assert Mv % 6 == 1
        assert vd1 * vd2 * ap * ap + 6 * bm * bm == Mv
        xyz = (bm, (vc1 * ap + 1) // 6, (vc2 * ap + 1) // 4)
        assert xyz == exp_xyz, f"xyz mismatch for {lbl}: {xyz} vs {exp_xyz}"
        assert verify_xyz((Mv - 1) // 6, *xyz)
        ok_uvx, xyz_uvx = verify_uvx(Mv, vc1 * ap, vc2 * ap, bm)
        assert ok_uvx and xyz_uvx == xyz
        if exp_dig is not None:
            assert len(str(Mv)) == exp_dig, f"Digit count mismatch for {lbl}: {len(str(Mv))} vs {exp_dig}"
        print(f"    [PASS] {lbl:14s}: P={Pv} ({Pv%24}), Q={Qv} ({Qv%24}), M={len(str(Mv))}d -> {xyz} [verify_xyz & verify_uvx PASS]")

    # Check P03 (23, 47) sphere point (44, 15, 1) -> (10, 5, 5) AND check stale comment in verify_r2_all.py line 17!
    ok_sp, xyz_sp = verify_sphere_point(23 * 47, 44, 15, 1)
    assert ok_sp and xyz_sp == (10, 5, 5)
    assert verify_xyz((23 * 47 - 1) // 6, 10, 5, 5)
    vr2_lines = Path(r"C:\zadacha\research_m3\algebraic_r2\verify_r2_all.py").read_text().splitlines()
    if "via Family K5 (19*7^2 + 6*5^2 = 1081)" in vr2_lines[16]:
        record_issue(
            "STALE_COMMENT_IN_SCRIPT",
            "verify_r2_all.py line 17",
            "Header comment says '(23, 47) pair via Family K5 (19*7^2 + 6*5^2 = 1081)', but a=7 != 11 (mod 12) so K5 does not "
            "produce (10,5,5); line 294 actually verifies (10,5,5) from Q(sqrt(-11)) sphere point (44,15,1) as stated in the report."
        )

    # 7. Family L (Thm 3.2) symbolic & empirical audit
    d_L = r ** 2 + 18 * k ** 2
    A_L = (a + r * b) / 2
    B_L = (a - r * b) / 2
    C_L = -3 * k * b
    assert 2 * (A_L ** 2 + B_L ** 2 + C_L ** 2) - (a ** 2 + d_L * b ** 2) == 0
    for sgn in (1, -1):
        xL = sgn * (a - 3 * k * b) / 6
        yL = (r * b + 1) / 6
        zL = (a + 6 * k * b + 3) / 12
        assert xL ** 2 + yL * (3 * yL - 1) / 2 + zL * (2 * zL - 1) - (a ** 2 + d_L * b ** 2 - 4) / 24 == 0
    heegner = [(19, 1, 1), (43, 5, 1), (67, 7, 1), (163, 1, 3)]
    for dv, rv, kv in heegner:
        assert rv * rv + 18 * kv * kv == dv and rv % 2 == 1 and kv % 2 == 1 and rv % 3 != 0
        for a0 in range(24):
            if a0 % 12 != 3:
                continue
            for b0 in range(24):
                if (rv * b0) % 6 != 5:
                    continue
                assert (a0 - 3 * kv * b0) % 6 == 0 and (rv * b0 + 1) % 6 == 0 and (a0 + 6 * kv * b0 + 3) % 12 == 0
                assert (a0 * a0 + dv * b0 * b0) % 24 == 4
    print("  [PASS] Family L (Thm 3.2) symbolic identity & mod-24 integrality verified for ALL d = r^2 + 18k^2 (incl. 19, 43, 67, 163)!")

    # Recompute empirical coverage of p < q <= 500 (lines 223-226)
    primes_5m6 = [p for p in range(5, 500) if p % 6 == 5 and is_prime_deterministic_or_bpsw(p)[0]]
    exp_L_stats = {
        (5, 23):  (144, 124, 23, 120),
        (11, 23): (156, 136, 33, 129),
        (17, 23): (132,  97, 19,  94),
        (23, 23): ( 66,  55, 10,  51),
    }

    def rep_4p(p, dv):
        for bv in range(0, isqrt((4 * p) // dv) + 1):
            rem = 4 * p - dv * bv * bv
            av = isqrt(rem)
            if av * av == rem:
                return av, bv
        return None

    for pair, (exp_n, exp_sp, exp_dir, exp_oh) in exp_L_stats.items():
        plist = [(p, q) for i, p in enumerate(primes_5m6) for q in primes_5m6[i + 1:] if (min(p % 24, q % 24), max(p % 24, q % 24)) == pair]
        assert len(plist) == exp_n
        c_sp = c_dir = c_oh = 0
        for p, q in plist:
            M = p * q
            g_sp = g_dir = g_oh = False
            for dv, rv, kv in heegner:
                rp, rq = rep_4p(p, dv), rep_4p(q, dv)
                if rp is None or rq is None:
                    continue
                g_sp = True
                a1, b1 = rp
                a2, b2 = rq
                for sgn in (1, -1):
                    aa = abs(a1 * a2 - sgn * dv * b1 * b2) // 2
                    bb = abs(a1 * b2 + sgn * b1 * a2) // 2
                    assert aa * aa + dv * bb * bb == 4 * M
                    if aa > 0 and bb > 0 and aa % 12 == 3 and (rv * bb) % 6 == 5:
                        xyz = (abs(aa - 3 * kv * bb) // 6, (rv * bb + 1) // 6, (aa + 6 * kv * bb + 3) // 12)
                        assert verify_xyz((M - 1) // 6, *xyz)
                        g_dir = True
                    if (aa - rv * bb) % 2 == 0:
                        t_sph = (3 * kv * bb, (aa - rv * bb) // 2, (-aa - rv * bb) // 2)
                        if check_oh_orbit_all48(M, t_sph)[1] > 0:
                            g_oh = True
            if g_sp: c_sp += 1
            if g_dir: c_dir += 1
            if g_oh: c_oh += 1
        assert (c_sp, c_dir, c_oh) == (exp_sp, exp_dir, exp_oh), f"Family L stats mismatch for {pair}"
        print(f"  [PASS] Family L coverage {pair} (N={exp_n}): split={c_sp}, direct={c_dir}, L+O_h={c_oh} (exact match!)")


# ==============================================================================
# PART 3: MISSION 2 SIEGEL-ZERO REPULSION EXPONENTS & NUMERICS
# ==============================================================================

def audit_part3_mission2():
    print("\n" + "=" * 80)
    print("AUDIT PART 3: MISSION 2 SIEGEL-ZERO EXPONENT ARITHMETIC & NUMERICAL CHECK")
    print("=" * 80)

    # 1. Exact rational exponent checks (zero floats!)
    # Waldspurger: |c_g(4M)| ~ D^{1/4} * L(1/2)^{1/2}
    # Genus: r_gen ~ h(-D) ~ D^{1/2} * L(1)
    # Beating genus requires: D^{1/4} L(1/2)^{1/2} < c * h  <=>  L(1/2) < c' * h^2 * D^{-1/2}
    exp_L_thresh_D = Fraction(-1, 2)
    exp_L_thresh_h = Fraction(2, 1)
    assert Fraction(1, 4) + Fraction(1, 2) * exp_L_thresh_D == 0
    assert Fraction(1, 2) * exp_L_thresh_h == 1

    # Subconvexity (Conrey-Iwaniec / Petrow-Young): L(1/2) << D^{1/3 + eps}
    # => |c_g| << D^{1/4 + (1/2)*(1/3)} = D^{5/12}
    exp_cg_subconv = Fraction(1, 4) + Fraction(1, 2) * Fraction(1, 3)
    assert exp_cg_subconv == Fraction(5, 12)
    # Beats D^{1/2} L(1) iff L(1) >> D^{5/12 - 1/2} = D^{-1/12}
    exp_L1_subconv = exp_cg_subconv - Fraction(1, 2)
    assert exp_L1_subconv == Fraction(-1, 12)

    # Base-change L(s, F_K) = L(s, F) L(s, F x chi_{-D*}):
    # Conductor Q(F_K) ~ N^2 * (D*)^2 => AFE cutoff X = sqrt(Q(F_K)) ~ N * D*!
    # Number of ideals of norm <= X is ~ X * L(1, chi_{-D*}) ~ D* * (h * (D*)^{-1/2}) = h * (D*)^{1/2}!
    # (NOTE: Report line 142 writes "~ 2 N D* L(1, chi_{-D*})" - factor of 2 slip for ideals vs lattice reps!)
    record_issue(
        "MINOR_FACTOR_OF_2_PROSE",
        "R2_ALGEBRAIC_REPORT.md line 142",
        "Line 142 states 'The number of ideals of norm <= N D* is ~ 2 N D* L(1, chi_{-D*})'. "
        "By Res_{s=1} zeta_K(s) = L(1, chi_{-D*}), the number of INTEGRAL IDEALS of norm <= N D* is ~ N D* L(1, chi_{-D*}) "
        "(without the factor of 2; the factor w=2 applies to signed lattice representations Q(x,y) <= N D*, not ideals). "
        "Does not affect any asymptotic scaling or exponent."
    )

    # Ideal norms in [D*/4, N D*] have 1/sqrt(N(a)) ~ (D*)^{-1/2}, count K_id ~ h * (D*)^{1/2}:
    # Trivial bound on |L(1/2, F_K)|: K_id * (D*)^{-1/2} = h^1 * (D*)^0
    triv_D, triv_h = Fraction(1, 2) - Fraction(1, 2), Fraction(1, 1)
    assert (triv_D, triv_h) == (0, 1)
    # => |c_g| << (D*)^{1/4} * (h)^{1/2}; fails to beat h when (D*)^{1/4} h^{1/2} >= h <=> h <= (D*)^{1/2}
    triv_cg_D = Fraction(1, 4) + triv_D / 2
    triv_cg_h = triv_h / 2
    assert (triv_cg_D, triv_cg_h) == (Fraction(1, 4), Fraction(1, 2))
    assert triv_cg_D / (1 - triv_cg_h) == Fraction(1, 2)

    # Square-root cancellation on K_id terms of size (D*)^{-1/2}:
    # |L(1/2, F_K)| ~ sqrt(K_id) * (D*)^{-1/2} = h^{1/2} * (D*)^{1/4 - 1/2} = h^{1/2} * (D*)^{-1/4}
    sqrt_D = Fraction(1, 2) * Fraction(1, 2) - Fraction(1, 2)
    sqrt_h = Fraction(1, 2)
    assert (sqrt_D, sqrt_h) == (Fraction(-1, 4), Fraction(1, 2))
    # => |c_g| ~ (D*)^{1/4} * sqrt(|L|) = (D*)^{1/4 - 1/8} * h^{1/4} = (D*)^{1/8} * h^{1/4}
    sqrt_cg_D = Fraction(1, 4) + sqrt_D / 2
    sqrt_cg_h = sqrt_h / 2
    assert (sqrt_cg_D, sqrt_cg_h) == (Fraction(1, 8), Fraction(1, 4))
    # Fails to beat r_gen ~ h whenever (D*)^{1/8} h^{1/4} >= h <=> (D*)^{1/8} >= h^{3/4} <=> h <= (D*)^{1/6}!
    crit_exp = sqrt_cg_D / (1 - sqrt_cg_h)
    assert crit_exp == Fraction(1, 6)
    print(f"  [PASS] All exact rational exponents verified: subconv 1/3 -> 5/12 -> 1/12; "
          f"AFE trivial -> D^(1/4) h^(1/2) (cutoff D^(1/2)); AFE sqrt-cancel -> D^(1/8) h^(1/4) (cutoff h <= D^(1/6))!")

    # 2. Check reported numerical values in Section 2.2-2.3 (lines 140, 154-161)!
    nf = json.loads(Path(r"C:\zadacha\research_m3\analytic\step2d_newforms.json").read_text())
    reported_untw = {"C0[0]": 0.7011, "C0[1]": 1.0305, "C0[2]": 1.1129}
    for name, rep in reported_untw.items():
        q = nf[name]["q"]
        N = nf[name]["level"]
        val = 2.0 * sum((q[n] / n) * math.exp(-2.0 * math.pi * n / math.sqrt(N)) for n in range(1, len(q)))
        assert abs(val - rep) < 5e-4, f"Untwisted L(1/2, {name}) mismatch: {val} vs {rep}"
        print(f"  [PASS] Untwisted L(1/2, {name}) [level {N}] = {val:.6f} (reported {rep})")

    # Check idealized Siegel character S(X) on C0[0] = eta(6tau)^4 and exact L(1/2, C0[0] x chi_{-8M})
    # Build C0[0] up to N=40000 (ensures FE convergence < 1e-10 for M <= 211!)
    N_MAX = 40000
    M_LIM = N_MAX // 6 + 2
    p1 = [0] * M_LIM
    m = 0
    while True:
        e1 = m * (3 * m - 1) // 2
        e2 = m * (3 * m + 1) // 2
        if e1 >= M_LIM and e2 >= M_LIM:
            break
        sgn = -1 if (m & 1) else 1
        if e1 < M_LIM:
            p1[e1] += sgn
        if m > 0 and e2 < M_LIM:
            p1[e2] += sgn
        m += 1
    nz1 = [(i, v) for i, v in enumerate(p1) if v != 0]
    p2 = [0] * M_LIM
    for i, vi in nz1:
        for j, vj in nz1:
            if i + j < M_LIM:
                p2[i + j] += vi * vj
    nz2 = [(i, v) for i, v in enumerate(p2) if v != 0]
    p4 = [0] * M_LIM
    for i, vi in nz2:
        for j, vj in nz2:
            if i + j < M_LIM:
                p4[i + j] += vi * vj
    a00 = [0] * (N_MAX + 1)
    for k_i, v_i in enumerate(p4):
        if 6 * k_i + 1 <= N_MAX:
            a00[6 * k_i + 1] = v_i
    for n in range(len(nf["C0[0]"]["q"])):
        assert a00[n] == nf["C0[0]"]["q"][n]

    def liouv_m3(n):
        if n % 2 == 0:
            return 0
        while n % 3 == 0:
            n //= 3
        om, d = 0, 5
        while d * d <= n:
            while n % d == 0:
                n //= d
                om += 1
            d += 2
        if n > 1:
            om += 1
        return -1 if (om & 1) else 1

    liouv = [liouv_m3(n) for n in range(N_MAX + 1)]
    for X, exp_s in ((100, 1.918), (1000, 1.049), (3000, 0.734)):
        S_X = 2.0 * sum((a00[n] / n) * liouv[n] * math.exp(-n / X) for n in range(1, N_MAX + 1) if a00[n] != 0)
        assert abs(S_X - exp_s) < 2e-3, f"S_C00({X}) mismatch: {S_X} vs {exp_s}"
    S20 = 2.0 * sum((a00[n] / n) * liouv[n] * math.exp(-n / 20) for n in range(1, N_MAX + 1) if a00[n] != 0)
    S3000 = 2.0 * sum((a00[n] / n) * liouv[n] * math.exp(-n / 3000) for n in range(1, N_MAX + 1) if a00[n] != 0)
    assert abs(abs(S20) * math.sqrt(20) - 9.98) < 0.02
    assert abs(abs(S3000) * math.sqrt(3000) - 40.18) < 0.05
    print(f"  [PASS] Idealized Siegel S_C00(X) values match report (|S(20)|sqrt(20)={abs(S20)*math.sqrt(20):.2f}, |S(3000)|sqrt(3000)={abs(S3000)*math.sqrt(3000):.2f})")

    # Check Idealized Siegel S_C01(X) on non-CM C0[1] (54.2.a.a, Report line 156)
    sys.path.insert(0, r"C:\zadacha\research_m3\algebraic_r2")
    from m2b_exact_siegel_Lvals import build_c01_ap_up_to
    a01 = build_c01_ap_up_to(8000)
    for X, exp_s in ((100, 3.028), (1000, 1.970), (1500, 1.762)):
        S01_X = 2.0 * sum((a01[n] / n) * liouv[n] * math.exp(-n / X) for n in range(1, 8001) if a01[n] != 0)
        assert abs(S01_X - exp_s) < 2e-3, f"S_C01({X}) mismatch: {S01_X} vs {exp_s}"
    S01_20 = 2.0 * sum((a01[n] / n) * liouv[n] * math.exp(-n / 20) for n in range(1, 8001) if a01[n] != 0)
    S01_1500 = 2.0 * sum((a01[n] / n) * liouv[n] * math.exp(-n / 1500) for n in range(1, 8001) if a01[n] != 0)
    assert abs(abs(S01_20) * math.sqrt(20) - 13.22) < 0.02
    assert abs(abs(S01_1500) * math.sqrt(1500) - 68.26) < 0.02
    print(f"  [PASS] Idealized Siegel S_C01(X) values match report (|S(20)|sqrt(20)={abs(S01_20)*math.sqrt(20):.2f}, |S(1500)|sqrt(1500)={abs(S01_1500)*math.sqrt(1500):.2f})")

    # Check exact L(1/2, C0[0] x chi_{-8M}) for M = 7, 79, 211 (FE err < 1e-14 with N_MAX=40000!)
    sys.path.insert(0, r"C:\zadacha\research_m3\analytic")
    from step4a_waldspurger_all_19 import eval_L_central
    kappa0 = 2.62093
    for M, exp_L, mult_k in ((7, 2.596337, 1), (79, 0.772852, 1), (211, 1.891598, 2)):
        Q = 576 * M * M
        a_tw = [a00[n] * (0 if n % 2 == 0 else ((-1 if (n & 7) in (5, 7) else 1) * jacobi(M, n))) for n in range(N_MAX + 1)]
        L_val = eval_L_central(a_tw, 1, Q, eps=+1, X=1.0)
        L_chk = eval_L_central(a_tw, 1, Q, eps=+1, X=1.2)
        assert abs(L_val - L_chk) < 1e-10
        assert abs(L_val - exp_L) < 2e-6, f"L(1/2, C0[0] x chi_{{-8*{M}}}) mismatch: {L_val} vs {exp_L}"
        mw = (M ** 0.25) * math.sqrt(L_val)
        assert abs(mw - mult_k * kappa0) < 2e-3
        print(f"  [PASS] L(1/2, C0[0] x chi_{{-8*{M}}}) = {L_val:.6f} (FE err={abs(L_val-L_chk):.1e}, M^(1/4)sqrt(L)={mw:.5f} = {mult_k}*kappa0)")

    # Also check M = 541, 4513, 5539, 7849, 8191, and 24151 (from m2b & m2) at N_MAX_BIG = 2,500,000 via Euler*Jacobi!
    N_MAX_BIG = 2500000
    M_LIM_B = N_MAX_BIG // 6 + 2
    pb1 = [0] * M_LIM_B
    m = 0
    while True:
        e1 = m * (3 * m - 1) // 2
        e2 = m * (3 * m + 1) // 2
        if e1 >= M_LIM_B and e2 >= M_LIM_B:
            break
        sgn = -1 if (m & 1) else 1
        if e1 < M_LIM_B:
            pb1[e1] += sgn
        if m > 0 and e2 < M_LIM_B:
            pb1[e2] += sgn
        m += 1
    pb3 = [0] * M_LIM_B
    nj = 0
    while True:
        ej = nj * (nj + 1) // 2
        if ej >= M_LIM_B:
            break
        pb3[ej] += (-(2 * nj + 1) if (nj & 1) else (2 * nj + 1))
        nj += 1
    nzb1 = [(i, v) for i, v in enumerate(pb1) if v != 0]
    nzb3 = [(i, v) for i, v in enumerate(pb3) if v != 0]
    pb4 = [0] * M_LIM_B
    for i, vi in nzb1:
        for j, vj in nzb3:
            if i + j < M_LIM_B:
                pb4[i + j] += vi * vj
    for k_i in range(N_MAX // 6):
        assert pb4[k_i] == a00[6 * k_i + 1]
    nz_p4 = [(6 * k_i + 1, v_i) for k_i, v_i in enumerate(pb4) if v_i != 0 and 6 * k_i + 1 <= N_MAX_BIG]

    for M, exp_m2b, mult_k in (
        (541,   4.725322, 4),
        (4513,  0.409013, 2),
        (5539,  0.000000, 0),
        (7849,  0.310144, 2),
        (8191,  1.897499, 5),
        (24151, 0.397819, 3),
    ):
        Q = 576 * M * M
        a_tw = [0] * (N_MAX_BIG + 1)
        for idx, val in nz_p4:
            a_tw[idx] = val * ((-1 if (idx & 7) in (5, 7) else 1) * jacobi(M, idx))
        L_val = eval_L_central(a_tw, 1, Q, eps=+1, X=1.0)
        L_chk = eval_L_central(a_tw, 1, Q, eps=+1, X=1.2)
        assert abs(L_val - L_chk) < 1e-10, f"FE err too large for M={M}: {abs(L_val-L_chk)}"
        assert abs(L_val - exp_m2b) < 2e-6, f"Converged L mismatch for M={M}: {L_val} vs {exp_m2b}"
        mw = (M ** 0.25) * math.sqrt(max(0.0, L_val))
        assert abs(mw - mult_k * kappa0) < 2e-3
        print(f"  [PASS] L(1/2, C0[0] x chi_{{-8*{M}}}) [N=2.5M] = {L_val:.8f} (FE err={abs(L_val-L_chk):.1e}, M^(1/4)sqrt(L)={mw:.5f} = {mult_k}*kappa0)")
    record_issue(
        "MINOR_TRUNCATION_SLIP_IN_M2B",
        "R2_ALGEBRAIC_REPORT.md line 161 & m2b_exact_siegel_Lvals.py line 183",
        "m2b_exact_siegel_Lvals.py used N_MAX=150,000 for M=8191 (sqrt(Q)=196,584), yielding L=1.899155 (FE err 5.30e-4, "
        "within the report line 157's stated 1e-4..1e-16 range); converged N_MAX=2,500,000 gives L=1.89749914 (FE err 3.46e-14, "
        "still 5*kappa0 = 13.10464). (Similarly at N=150,000 m2b got 0.000232 for M=5539 where true converged value is 0.00000000.)"
    )


if __name__ == "__main__":
    audit_part1_symbolic()
    audit_part1_certificates_and_crt()
    audit_part1_headline_primes_and_rigidity()
    audit_part2_superfamily_K_and_L()
    audit_part3_mission2()

    print("\n" + "=" * 80)
    print(f"AUDIT COMPLETE. TOTAL DISCREPANCIES RECORDED: {len(DISCREPANCIES)}")
    print("=" * 80)
    for sev, loc, desc in DISCREPANCIES:
        print(f"  [{sev}] {loc}: {desc}")
