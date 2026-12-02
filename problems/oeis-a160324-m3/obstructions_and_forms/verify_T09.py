"""Self-contained exact verification script for T09:
Shifted 3-Reduction 4M = u^2 + 9(a^2+2b^2), 25/49/121/k-Reductions,
and 2D+1D Sieve Parity-Barrier Analysis (OEIS A160324, m=3).

Dependencies: Python standard library + exact_poly (zero scipy, zero float in proofs).
"""
from __future__ import annotations
import math
import time
from fractions import Fraction
from itertools import permutations, product
import exact_poly as ep


# ============================================================================
# Exact arithmetic in Q(sqrt(2), sqrt(3)) for zero-float Farkas certification
# ============================================================================
class Q23:
    """Exact element a + b*sqrt(2) + c*sqrt(3) + d*sqrt(6) with a,b,c,d in Q."""
    __slots__ = ("a", "b", "c", "d")

    def __init__(self, a=0, b=0, c=0, d=0):
        self.a = Fraction(a)
        self.b = Fraction(b)
        self.c = Fraction(c)
        self.d = Fraction(d)

    def __add__(self, o: "Q23 | int | Fraction") -> "Q23":
        if not isinstance(o, Q23):
            o = Q23(o)
        return Q23(self.a + o.a, self.b + o.b, self.c + o.c, self.d + o.d)

    def __neg__(self) -> "Q23":
        return Q23(-self.a, -self.b, -self.c, -self.d)

    def __sub__(self, o: "Q23 | int | Fraction") -> "Q23":
        return self + (-o if isinstance(o, Q23) else Q23(-Fraction(o)))

    def __mul__(self, o: "Q23 | int | Fraction") -> "Q23":
        if not isinstance(o, Q23):
            f = Fraction(o)
            return Q23(self.a * f, self.b * f, self.c * f, self.d * f)
        a1, b1, c1, d1 = self.a, self.b, self.c, self.d
        a2, b2, c2, d2 = o.a, o.b, o.c, o.d
        return Q23(
            a1*a2 + 2*b1*b2 + 3*c1*c2 + 6*d1*d2,
            a1*b2 + b1*a2 + 3*c1*d2 + 3*d1*c2,
            a1*c2 + c1*a2 + 2*b1*d2 + 2*d1*b2,
            a1*d2 + d1*a2 + b1*c2 + c1*b2,
        )

    def __rmul__(self, o: "int | Fraction") -> "Q23":
        return self.__mul__(o)

    def __eq__(self, o: object) -> bool:
        if isinstance(o, (int, Fraction)):
            o = Q23(o)
        if not isinstance(o, Q23):
            return NotImplemented
        return (self.a, self.b, self.c, self.d) == (o.a, o.b, o.c, o.d)

    def is_strictly_negative(self) -> bool:
        """Exact sign test: returns True iff a + b*sqrt(2) + c*sqrt(3) + d*sqrt(6) < 0."""
        # Write x = (a + b*sqrt(2)) + (c + d*sqrt(2))*sqrt(3) = P + Q*sqrt(3)
        def sgn_q2(u: Fraction, v: Fraction) -> int:
            if u == 0 and v == 0:
                return 0
            if u >= 0 and v >= 0:
                return 1
            if u <= 0 and v <= 0:
                return -1
            # Opposite signs: compare u^2 vs 2*v^2
            diff = u * u - 2 * v * v
            if diff == 0:
                return 0
            return (1 if u > 0 else -1) if diff > 0 else (1 if v > 0 else -1)

        sp = sgn_q2(self.a, self.b)
        sq = sgn_q2(self.c, self.d)
        if sp <= 0 and sq <= 0:
            return (sp < 0) or (sq < 0)
        if sp >= 0 and sq >= 0:
            return False
        # Opposite signs: compare P^2 vs 3*Q^2 in Q(sqrt(2))
        p2_a = self.a * self.a + 2 * self.b * self.b
        p2_b = 2 * self.a * self.b
        q2_a = 3 * (self.c * self.c + 2 * self.d * self.d)
        q2_b = 6 * self.c * self.d
        sdiff = sgn_q2(p2_a - q2_a, p2_b - q2_b)
        # If sp < 0 < sq: P + Q*sqrt(3) < 0 <=> P^2 > 3*Q^2 <=> sdiff > 0
        # If sq < 0 < sp: P + Q*sqrt(3) < 0 <=> P^2 < 3*Q^2 <=> sdiff < 0
        return (sdiff > 0) if sp < 0 else (sdiff < 0)


S2 = Q23(0, 1, 0, 0)
S3 = Q23(0, 0, 1, 0)
S6 = Q23(0, 0, 0, 1)


def leg(a: int, p: int) -> int:
    a %= p
    if a == 0:
        return 0
    r = pow(a, (p - 1) // 2, p)
    return -1 if r == p - 1 else r


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_rho(n: int) -> int:
    if n % 2 == 0:
        return 2
    for c in range(1, 30):
        x, y, d = 2, 2, 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
        if d != n:
            return d
    return n


def factorize(n: int) -> dict[int, int]:
    res: dict[int, int] = {}
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31):
        while n % p == 0:
            res[p] = res.get(p, 0) + 1
            n //= p
    stack = [n] if n > 1 else []
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            res[m] = res.get(m, 0) + 1
        else:
            d = pollard_rho(m)
            stack.append(d)
            stack.append(m // d)
    return res


def tonelli_shanks(a: int, p: int) -> int | None:
    a %= p
    if a == 0:
        return 0
    if p == 2:
        return a
    if pow(a, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        return pow(a, (p + 1) // 4, p)
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        i, tmp = 1, (t * t) % p
        while tmp != 1:
            tmp = (tmp * tmp) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, (b * b) % p, (t * b * b) % p, (r * b) % p
    return r


def prime_a2_2b2(p: int) -> tuple[int, int]:
    if p == 2:
        return (0, 1)
    r = tonelli_shanks(p - 2, p)
    assert r is not None
    if 2 * r < p:
        r = p - r
    a, b = p, r
    lim = math.isqrt(p)
    while b > lim:
        a, b = b, a % b
    c = math.isqrt((p - b * b) // 2)
    assert b * b + 2 * c * c == p
    return (b, c)


def reps_a2_2b2(N: int) -> list[tuple[int, int]]:
    fac = factorize(N)
    mult = 1
    split_primes = []
    for p, e in fac.items():
        if p % 8 in (5, 7):
            if e % 2 == 1:
                return []
            mult *= p ** (e // 2)
        elif p == 2:
            split_primes.append((0, 1, e))
        else:
            pa, pb = prime_a2_2b2(p)
            split_primes.append((pa, pb, e))
    cur = {(mult, 0)}
    for pa, pb, e in split_primes:
        if pa == 0 and pb == 1:
            for _ in range(e):
                cur = {(-2 * y, x) for x, y in cur}
        else:
            pows_pos = [(1, 0)]
            for _ in range(e):
                x, y = pows_pos[-1]
                pows_pos.append((x * pa - 2 * y * pb, x * pb + y * pa))
            pows_neg = [(1, 0)]
            for _ in range(e):
                x, y = pows_neg[-1]
                pows_neg.append((x * pa + 2 * y * pb, -x * pb + y * pa))
            nxt = set()
            for k in range(e + 1):
                x1, y1 = pows_pos[k]
                x2, y2 = pows_neg[e - k]
                fx, fy = x1 * x2 - 2 * y1 * y2, x1 * y2 + y1 * x2
                for cx, cy in cur:
                    nxt.add((abs(cx * fx - 2 * cy * fy), abs(cx * fy + cy * fx)))
            cur = nxt
    return [(a, b) for a, b in cur if a * a + 2 * b * b == N]


def dim_S_2k_Gamma0(N: int, two_k: int) -> int:
    fac = factorize(N)
    mu = N
    for p in fac:
        mu = mu // p * (p + 1)
    nu2 = 0 if N % 4 == 0 else 1
    if nu2:
        for p in fac:
            if p != 2:
                nu2 *= (1 + (1 if p % 4 == 1 else -1))
    nu3 = 0 if N % 9 == 0 else 1
    if nu3:
        for p in fac:
            if p != 3:
                nu3 *= (1 + (1 if p % 3 == 1 else -1))
    def phi(n: int) -> int:
        r = n
        for p in factorize(n):
            r = r // p * (p - 1)
        return r
    nu_inf = sum(phi(math.gcd(d, N // d)) for d in range(1, N + 1) if N % d == 0)
    g = 1 + Fraction(mu, 12) - Fraction(nu2, 4) - Fraction(nu3, 3) - Fraction(nu_inf, 2)
    assert g.denominator == 1
    g_int = g.numerator
    if two_k == 2:
        return g_int
    return (two_k - 1) * (g_int - 1) + (two_k // 2 - 1) * nu_inf + (two_k // 4) * nu2 + (two_k // 3) * nu3


def main() -> None:
    t0 = time.time()

    # ========================================================================
    # PART 1: SYMBOLIC IDENTITIES (exact_poly.Poly, zero float)
    # ========================================================================
    u, v, a, b, y, z = ep.vars_poly("u", "v", "a", "b", "y", "z")
    P5 = lambda y_: y_ * (3 * y_ - 1) / 2
    P6 = lambda z_: z_ * (2 * z_ - 1)

    # 1a. Shifted 3-Reduction (Branches 1 & 2, full (x,y,z), sphere, O_h Forms 3 & 4)
    assert 24 * ((a - b) / 2)**2 + 3 * (a + 2 * b)**2 == 9 * (a**2 + 2 * b**2)
    assert 24 * ((a + b) / 2)**2 + 3 * (2 * b - a)**2 == 9 * (a**2 + 2 * b**2)
    assert 24 * (((a - b) / 2)**2 + P5(y) + P6((a + 2 * b + 1) / 4)) + 4 == (6 * y - 1)**2 + 9 * (a**2 + 2 * b**2)
    assert 24 * (((a + b) / 2)**2 + P5(y) + P6((2 * b - a + 1) / 4)) + 4 == (6 * y - 1)**2 + 9 * (a**2 + 2 * b**2)
    # Sphere embedding: A=(3a+u)/2, B=(3a-u)/2, C=-3b => 2(A^2+B^2+C^2) = u^2 + 9(a^2+2b^2)
    assert 2 * (((3 * a + u) / 2)**2 + ((3 * a - u) / 2)**2 + (-3 * b)**2) == u**2 + 9 * (a**2 + 2 * b**2)
    # Full O_h Forms 3 & 4 (South Pole & Wedge): 2S^2 + 3U^2 + V^2 = 3(u^2 + 9a^2 + 18b^2)
    quad3 = 3 * (u**2 + 9 * a**2 + 18 * b**2)
    assert 2 * (-3*a + 3*b)**2 + 3 * ((-u - 3*a - 6*b)/2)**2 + ((-3*u + 3*a + 6*b)/2)**2 == quad3
    assert 2 * (3*a + 3*b)**2 + 3 * ((-u - 3*a + 6*b)/2)**2 + ((3*u - 3*a + 6*b)/2)**2 == quad3

    # 1b. Exact congruences mod 8, 9, 27 for Shifted 3-Reduction
    for n0 in range(9):
        for y0 in range(9):
            rem = 4 * (6 * n0 + 1) - (6 * y0 - 1)**2
            assert (rem % 9 == 0) == ((y0 - (n0 - 1)) % 3 == 0)
            assert rem % 8 == 3
    for a0 in range(8):
        for b0 in range(8):
            assert ((a0*a0 + 2*b0*b0) % 8 == 3) == ((a0 % 2 == 1) and (b0 % 2 == 1))

    # 1c. 25-, 49-, 121-, Shifted 7- (Slice Z), and Slice-X 7-reduction symbolic identities
    assert 25 * (a**2 + 24 * b**2) == (5 * a)**2 + 24 * (5 * b)**2
    assert 25 * (a**2 + 24 * b**2) == (a + 24 * b)**2 + 24 * (a - b)**2
    assert 24 * ((5*b)**2 + P5((5*a + 1)/6) + P6(z)) + 4 == 3 * (4*z - 1)**2 + 25 * (a**2 + 24 * b**2)
    assert 24 * ((a - b)**2 + P5((a + 24*b + 1)/6) + P6(z)) + 4 == 3 * (4*z - 1)**2 + 25 * (a**2 + 24 * b**2)

    assert 49 * (a**2 + 24 * b**2) == (7 * a)**2 + 24 * (7 * b)**2
    assert 49 * (a**2 + 24 * b**2) == (5 * a + 24 * b)**2 + 24 * (a - 5 * b)**2
    assert 24 * ((7*b)**2 + P5((7*a + 1)/6) + P6(z)) + 4 == 3 * (4*z - 1)**2 + 49 * (a**2 + 24 * b**2)
    assert 24 * ((a - 5*b)**2 + P5((5*a + 24*b + 1)/6) + P6(z)) + 4 == 3 * (4*z - 1)**2 + 49 * (a**2 + 24 * b**2)

    assert 121 * (a**2 + 24 * b**2) == (48 * b - 5 * a)**2 + 24 * (2 * a + 5 * b)**2
    assert 121 * (a**2 + 8 * b**2) == (24 * b - 7 * a)**2 + 8 * (3 * a + 7 * b)**2

    assert 24 * (((a - b)/2)**2 + P5((a + 6*b + 1)/6) + P6(z)) + 4 == 3 * (4*z - 1)**2 + 7 * (a**2 + 6 * b**2)
    assert 24 * (((a + b)/2)**2 + P5((6*b - a + 1)/6) + P6(z)) + 4 == 3 * (4*z - 1)**2 + 7 * (a**2 + 6 * b**2)
    assert (2*a + 3*b)**2 + 3 * (a - 2*b)**2 == 7 * (a**2 + 3 * b**2)

    # ========================================================================
    # PART 2: ZERO-FLOAT FARKAS REGULAR TETRAHEDRON (NO DEG-1/DEG-2 MINORANT)
    # ========================================================================
    def verify_reg_tetrahedron_2design(pts: list[tuple[Q23, Q23, Q23]]) -> None:
        assert len(pts) == 4
        # 1. Unit norm for all 4 vertices
        for vx, vy, vz in pts:
            assert vx*vx + vy*vy + vz*vz == Q23(1)
        # 2. Sum of vectors = 0 (kills all degree-1 harmonics)
        for j in range(3):
            s = Q23(0)
            for p in pts:
                s = s + p[j]
            assert s == Q23(0)
        # 3. Sum of outer products = (4/3) I_3 (kills all degree-2 harmonics)
        for i in range(3):
            for j in range(3):
                s = Q23(0)
                for p in pts:
                    s = s + p[i] * p[j]
                assert s == (Q23(Fraction(4, 3)) if i == j else Q23(0))

    # 2a. Direct Shifted 3-Reduction (U' = u only): rotation (c, s) = (24/25, 7/25)
    c1, s1 = Fraction(24, 25), Fraction(7, 25)
    e1 = (Q23(c1), Q23(-s1), Q23(0))
    e2 = (Q23(s1), Q23(c1), Q23(0))
    e3 = (Q23(0), Q23(0), Q23(1))
    tet_dir = [
        e1,
        tuple(Fraction(-1, 3)*e1[j] + (Fraction(2, 3)*S2)*e2[j] for j in range(3)),
        tuple(Fraction(-1, 3)*e1[j] - (Fraction(1, 3)*S2)*e2[j] + (Fraction(1, 3)*S6)*e3[j] for j in range(3)),
        tuple(Fraction(-1, 3)*e1[j] - (Fraction(1, 3)*S2)*e2[j] - (Fraction(1, 3)*S6)*e3[j] for j in range(3)),
    ]
    verify_reg_tetrahedron_2design(tet_dir)
    # Verify all 4 vertices are STRICTLY DARK in Direct Shifted 3-Red (X < 0 OR (Y + sqrt(2)Z < 0 AND Y - sqrt(2)Z < 0))
    for vx, vy, vz in tet_dir:
        dark = vx.is_strictly_negative() or ((vy + S2*vz).is_strictly_negative() and (vy - S2*vz).is_strictly_negative())
        assert dark, "Direct tetrahedron vertex not strictly dark!"

    # 2b. Full O_h Shifted 3-Reduction (u = 5 mod 12): (35/37, 12/37) x (60/61, 11/61)
    ca, sa = Fraction(35, 37), Fraction(12, 37)
    cb, sb = Fraction(60, 61), Fraction(11, 61)
    e1_ = (Q23(ca), Q23(-sa), Q23(0))
    e2_ = (Q23(sa), Q23(ca), Q23(0))
    e3_ = (Q23(0), Q23(0), Q23(1))
    trig = [
        (Q23(cb), Q23(sb)),
        (Q23(-cb/2) - (sb/2)*S3, Q23(-sb/2) + (cb/2)*S3),
        (Q23(-cb/2) + (sb/2)*S3, Q23(-sb/2) - (cb/2)*S3),
    ]
    tet_oh = [e1_]
    for ce, se in trig:
        tet_oh.append(tuple(
            Fraction(-1, 3)*e1_[j] + (Fraction(2, 3)*S2)*(ce*e2_[j] + se*e3_[j])
            for j in range(3)
        ))
    verify_reg_tetrahedron_2design(tet_oh)
    for vx, vy, vz in tet_oh:
        # Must fail ALL 4 O_h forms strictly:
        f1_fail = vx.is_strictly_negative() or (vy + S2*vz).is_strictly_negative()
        f2_fail = vx.is_strictly_negative() or (vy - S2*vz).is_strictly_negative()
        f3_fail = (-vx - vy - S2*vz).is_strictly_negative() or (-3*vx + vy + S2*vz).is_strictly_negative()
        f4_fail = (-vx - vy + S2*vz).is_strictly_negative() or (3*vx - vy + S2*vz).is_strictly_negative()
        assert f1_fail and f2_fail and f3_fail and f4_fail, "Full O_h tetrahedron vertex not strictly dark!"

    # ========================================================================
    # PART 3: EXHAUSTIVE SCANS UP TO M <= 200,000 (squarefree, n >= 1)
    # ========================================================================
    LIMIT = 200000
    is_sqf = bytearray([1]) * (LIMIT + 1)
    for p in range(2, math.isqrt(LIMIT) + 1):
        if is_sqf[p]:
            for k in range(p * p, LIMIT + 1, p * p):
                is_sqf[k] = 0

    N3_MAX = (4 * LIMIT) // 9 + 10
    rep_b1 = bytearray(N3_MAX + 1)
    rep_b2 = bytearray(N3_MAX + 1)
    rep_any = bytearray(N3_MAX + 1)
    for aa in range(1, math.isqrt(N3_MAX) + 1, 2):
        a2 = aa * aa
        am4 = aa & 3
        for bb in range(1, math.isqrt((N3_MAX - a2) // 2) + 1, 2):
            val = a2 + 2 * bb * bb
            rep_any[val] = 1
            if am4 == 1:
                rep_b1[val] = 1
            elif 2 * bb >= aa - 1:
                rep_b2[val] = 1

    N9_MAX = (4 * LIMIT) // 27 + 10
    rep_a2_8b2 = bytearray(N9_MAX + 1)
    for aa in range(1, math.isqrt(N9_MAX) + 1, 2):
        a2 = aa * aa
        for bb in range(0, math.isqrt((N9_MAX - a2) // 8) + 1):
            rep_a2_8b2[a2 + 8 * bb * bb] = 1

    N25_MAX = (4 * LIMIT) // 25 + 10
    rep_24 = bytearray(N25_MAX + 1)
    rep_24_121 = bytearray(N25_MAX + 1)
    for aa in range(1, math.isqrt(N25_MAX) + 1):
        if math.gcd(aa, 6) != 1:
            continue
        a2 = aa * aa
        am6 = aa % 6
        for bb in range(0, math.isqrt((N25_MAX - a2) // 24) + 1):
            val = a2 + 24 * bb * bb
            rep_24[val] = 1
            if am6 == 1 or (48 * bb >= 5 * aa - 1):
                rep_24_121[val] = 1

    sqf_count = 0
    fails_9red = []
    fails_3strict = []
    fails_9_and_3 = []
    fails_unres_signed = []
    adm_25, fails_25 = 0, []
    adm_49, fails_49 = 0, []
    adm_121, fails_121 = 0, []

    for n in range(1, (LIMIT - 1) // 6 + 1):
        M = 6 * n + 1
        if not is_sqf[M]:
            continue
        sqf_count += 1
        fourM = 4 * M
        max_u = math.isqrt(fourM)
        y_start = (n - 1) % 3
        hit_9 = hit_3s = hit_unres = False
        for yy in range(y_start, (max_u + 1) // 6 + 1, 3):
            uu = 6 * yy - 1
            rem = fourM - uu * uu
            if rem <= 0:
                break
            N = rem // 9
            if rep_any[N]:
                hit_unres = True
            if rem % 27 == 0:
                if rep_a2_8b2[rem // 27]:
                    hit_9 = True
            else:
                if rep_b1[N] or rep_b2[N]:
                    hit_3s = True
        if not hit_9:
            fails_9red.append(M)
        if not hit_3s:
            fails_3strict.append(M)
        if not (hit_9 or hit_3s):
            fails_9_and_3.append(M)
        if not hit_unres:
            for yy in range(y_start - 3, -(max_u + 7) // 6 - 1, -3):
                uu = 6 * yy - 1
                rem = fourM - uu * uu
                if rem <= 0:
                    break
                if rep_any[rem // 9]:
                    hit_unres = True
                    break
        if not hit_unres:
            fails_unres_signed.append(M)

        # 25-, 49-, 121-reductions (Slice Z)
        max_v = math.isqrt(fourM // 3)
        if leg(-2 * M, 5) == 1:
            adm_25 += 1
            ok25 = False
            for zz in range(0, (max_v + 1) // 4 + 1):
                vv = 4 * zz - 1
                rem = fourM - 3 * vv * vv
                if rem <= 0:
                    break
                if rem % 25 == 0 and rep_24[rem // 25]:
                    ok25 = True
                    break
            if not ok25:
                fails_25.append(M)
        if leg(-2 * M, 7) == 1:
            adm_49 += 1
            ok49 = False
            for zz in range(0, (max_v + 1) // 4 + 1):
                vv = 4 * zz - 1
                rem = fourM - 3 * vv * vv
                if rem <= 0:
                    break
                if rem % 49 == 0 and rep_24[rem // 49]:
                    ok49 = True
                    break
            if not ok49:
                fails_49.append(M)
        if leg(-2 * M, 11) == 1:
            adm_121 += 1
            ok121 = False
            for zz in range(0, (max_v + 1) // 4 + 1):
                vv = 4 * zz - 1
                rem = fourM - 3 * vv * vv
                if rem <= 0:
                    break
                if rem % 121 == 0 and rep_24_121[rem // 121]:
                    ok121 = True
                    break
            if not ok121:
                fails_121.append(M)

    assert sqf_count == 30382
    assert len(fails_9red) == 133 and max(fails_9red) == 88531
    assert len(fails_3strict) == 92 and max(fails_3strict) == 25801
    assert fails_9_and_3 == [19, 85, 109, 211, 469, 511, 1009, 1159, 1381, 1639, 3799]
    assert fails_unres_signed == []
    assert adm_25 == 12659 and len(fails_25) == 107 and max(fails_25) == 94033
    assert adm_49 == 13307 and len(fails_49) == 561 and max(fails_49) == 192139
    assert adm_121 == 13909 and len(fails_121) == 3823 and max(fails_121) == 199549

    # Check Full O_h 3-red on the 11 failures -> only prime M = 1381 remains!
    oh_fails = []
    for M in fails_9_and_3:
        fourM = 4 * M
        lim_u = math.isqrt(fourM)
        u_start = -lim_u
        while u_start % 6 != 5:
            u_start += 1
        found = False
        for uu in range(u_start, lim_u + 1, 6):
            rem = fourM - uu * uu
            if rem <= 0 or rem % 9 != 0:
                continue
            N = rem // 9
            for aa in range(1, math.isqrt(N) + 1, 2):
                r2 = N - aa * aa
                if r2 % 2 != 0:
                    continue
                bb = math.isqrt(r2 // 2)
                if bb > 0 and (bb & 1) and aa * aa + 2 * bb * bb == N:
                    A, B, C = (3 * aa + uu) // 2, (3 * aa - uu) // 2, 3 * bb
                    for perm in permutations((A, B, C)):
                        for s0, s1_, s2_ in product((1, -1), repeat=3):
                            ok, _ = ep.verify_sphere_point(M, s0 * perm[0], s1_ * perm[1], s2_ * perm[2])
                            if ok:
                                found = True
                                break
                        if found:
                            break
                if found:
                    break
            if found:
                break
        if not found:
            oh_fails.append(M)
    assert oh_fails == [1381] and is_prime(1381)

    # ========================================================================
    # PART 4: NON-REGULARITY / S_{3/2}^perp != 0 OF Q_diff & CUSP DIMENSIONS
    # ========================================================================
    def count_qdiff(M: int) -> tuple[int, int]:
        nd = ns = 0
        lim = math.isqrt(2 * M)
        for A in range(-lim, lim + 1):
            r1 = 2 * M - A * A
            l2 = math.isqrt(r1)
            for B in range(-l2, l2 + 1):
                r2 = r1 - B * B
                C = math.isqrt(r2)
                if C * C == r2:
                    for Cs in ((0,) if C == 0 else (-C, C)):
                        c3 = [val for val in (A, B, Cs) if val % 3 == 0]
                        if c3[0] % 2 != 0:
                            nd += 1
                        else:
                            ns += 1
        return nd, nd + ns

    nd7, tot7 = count_qdiff(7)
    nd1381, tot1381 = count_qdiff(1381)
    assert (nd7, tot7) == (48, 48) and Fraction(nd7, tot7) != Fraction(2, 3)
    assert (nd1381, tot1381) == (144, 312) and Fraction(nd1381, tot1381) != Fraction(2, 3)

    # Exact Niwa cusp-form dimensions
    assert (dim_S_2k_Gamma0(72, 2), dim_S_2k_Gamma0(72, 4), dim_S_2k_Gamma0(72, 6), dim_S_2k_Gamma0(72, 8)) == (5, 28, 52, 76)
    assert (dim_S_2k_Gamma0(288, 2), dim_S_2k_Gamma0(288, 4), dim_S_2k_Gamma0(288, 6), dim_S_2k_Gamma0(288, 8)) == (33, 128, 224, 320)
    assert (dim_S_2k_Gamma0(432, 2), dim_S_2k_Gamma0(432, 4), dim_S_2k_Gamma0(432, 6), dim_S_2k_Gamma0(432, 8)) == (55, 198, 342, 486)
    assert (dim_S_2k_Gamma0(576, 2), dim_S_2k_Gamma0(576, 4), dim_S_2k_Gamma0(576, 6), dim_S_2k_Gamma0(576, 8)) == (73, 264, 456, 648)

    # ========================================================================
    # PART 5: ALL 10 HARD BENCHMARKS VERIFIED VIA exact_poly.verify_xyz
    # ========================================================================
    BENCHMARKS = [541, 4513, 6289, 7141, 8539, 11155, 45691, 88531, 540121, 61166641]
    bm_results = {}
    for M in BENCHMARKS:
        n = (M - 1) // 6
        fourM = 4 * M
        max_u = math.isqrt(fourM)
        y_start = (n - 1) % 3
        w3 = None
        w9 = None
        for yy in range(y_start, (max_u + 1) // 6 + 1, 3):
            uu = 6 * yy - 1
            rem = fourM - uu * uu
            if rem <= 0:
                break
            if rem % 27 == 0 and w9 is None:
                N9 = rem // 27
                for aa, bb in reps_a2_2b2(N9):
                    if bb % 2 == 0 and aa > 0:
                        b9 = bb // 2
                        if aa % 4 == 1:
                            vv, xx = 3 * aa, 3 * b9
                        else:
                            vv, xx = aa + 8 * b9, abs(aa - b9)
                        zz = (vv + 1) // 4
                        assert ep.verify_xyz(n, xx, yy, zz)
                        w9 = (xx, yy, zz)
                        break
            elif rem % 27 != 0 and w3 is None:
                N3 = rem // 9
                for aa, bb in reps_a2_2b2(N3):
                    if aa > 0 and bb > 0 and (aa & 1) and (bb & 1):
                        if aa % 4 == 1:
                            vv, xx = aa + 2 * bb, abs(aa - bb) // 2
                            zz = (vv + 1) // 4
                            assert ep.verify_xyz(n, xx, yy, zz)
                            w3 = (xx, yy, zz)
                            break
                        elif 2 * bb >= aa - 1:
                            vv, xx = 2 * bb - aa, (aa + bb) // 2
                            zz = (vv + 1) // 4
                            assert ep.verify_xyz(n, xx, yy, zz)
                            w3 = (xx, yy, zz)
                            break
            if w3 is not None and w9 is not None:
                break
        assert (w3 is not None) or (w9 is not None), f"Benchmark M={M} failed both!"
        bm_results[M] = (w3, w9)

    assert bm_results[45691][0] == (85, 3, 14) and bm_results[45691][1] is None
    assert bm_results[88531][0] == (7, 0, 86) and bm_results[88531][1] is None
    assert bm_results[540121][0] == (115, 34, 194)
    assert bm_results[61166641][0] == (3187, 7, 137)

    # ========================================================================
    # PART 6: EXACT 2D+1D SIEVE DENSITY OMEGA(q) & KAPPA JUMP (ALL 5 SLICES)
    # ========================================================================
    primes_200 = [p for p in range(5, 200) if is_prime(p)]
    slices = [
        ("9-red: (4M-u^2)/27",        lambda t, M: 4*M - (6*t - 1)**2,    -2, 1),
        ("Shifted 3-red: (4M-u^2)/9", lambda t, M: 4*M - (6*t - 1)**2,    -2, 1),
        ("25-red: (4M-3v^2)/25",      lambda t, M: 4*M - 3*(4*t - 1)**2,  -6, 3),
        ("x-slice: M - 6x^2",         lambda t, M: M - 6*t*t,             -3, 6),
        ("z-slice: 4M - 3v^2",        lambda t, M: 4*M - 3*(4*t - 1)**2,  -6, 3),
    ]
    for _, poly_fn, d_bin, d_slice in slices:
        for M_test in (45691, 540121):
            for q in primes_200:
                if M_test % q == 0:
                    continue
                bf = sum(1 for t in range(q) if poly_fn(t, M_test) % q == 0) if leg(d_bin, q) == -1 else 0
                chi_b, chi_s, chi_m2M = leg(d_bin, q), leg(d_slice * M_test, q), leg(-2 * M_test, q)
                assert chi_b * chi_s == chi_m2M
                assert bf == (1 - chi_b + chi_s - chi_m2M) // 2

    # Empirical kappa(10^4) under Siegel zero vs generic prime M = 1000003
    P10k = [p for p in range(5, 10000) if is_prime(p)]
    denom = sum(1.0 / q for q in P10k)
    kappas = {}
    for label, d_bin, d_slice in [("y-slice", -2, 1), ("z-slice", -6, 3), ("x-slice", -3, 6)]:
        k_gen = sum(((1 - leg(d_bin, q)) * (1 + leg(d_slice * 1000003, q)) // 2) / q for q in P10k) / denom
        k_sieg = sum((1 - leg(d_bin, q)) / q for q in P10k) / denom
        assert 0.40 < k_gen < 0.70 and 0.85 < k_sieg < 1.25
        kappas[label] = (k_gen, k_sieg)

    elapsed = time.time() - t0
    print("=== SUMMARY ===")
    print(f"STATUS: ALL ASSERTIONS PASSED in {elapsed:.2f}s (zero float in proofs)")
    print("1. Shifted 3-Red symbolic (B1, B2, sphere, O_h Forms 3-4) & congruences mod 8/9/27: VERIFIED")
    print("2. Exact Q(sqrt(2),sqrt(3)) 4-pt regular tetrahedron Farkas certificates:")
    print("   - Direct Shifted 3-Red (24/25, 7/25): NO deg-1/deg-2 minorant (strictly needs deg >= 3)")
    print("   - Full O_h u=5 (35/37,12/37)x(60/61,11/61): NO deg-1/deg-2 minorant (strictly needs deg >= 3)")
    print("3. Exhaustive M <= 200,000 (30,382 sqf, n>=1):")
    print(f"   - 9-red alone: 133 fails (max 88531); Shifted 3-red (9||) alone: 92 fails (max 25801)")
    print(f"   - {{9-red, Shifted 3-red}}: 11 fails (max 3799); Full O_h 3-red: 1 fail ([1381], prime)")
    print(f"   - 25-red: 107/12659 local fails (max 94033); 49-red: 561/13307 (max 192139); 121-red: 3823/13909")
    print("4. Regularity & Cusp Dims: Q_diff = x^2+4y^2+9z^2 is NOT spinor-regular (M=7: 48/48, M=1381: 144/312 != 2/3)")
    print("   - N=144 (Q_diff): S_{3/2}^perp=5, S_{5/2}=28, S_{7/2}=52, S_{9/2}=76")
    print("   - N=576 (Shifted 3-red Direct): S_{3/2}^perp=33, S_{5/2}=128, S_{7/2}=224, S_{9/2}=320")
    print("   - N=1152 (Shifted 3-red Full O_h): S_{3/2}^perp=73, S_{5/2}=264, S_{7/2}=456, S_{9/2}=648")
    print("5. Hard Benchmarks (all 10 verified via exact_poly.verify_xyz):")
    print(f"   - 45691->3red {bm_results[45691][0]}, 88531->3red {bm_results[88531][0]}, 540121->3red {bm_results[540121][0]}, 61166641->3red {bm_results[61166641][0]}")
    print("6. 2D+1D Sieves (ALL 5 slices): omega(q) = (1 - chi_bin + chi_slice - chi_{-8M})/2 verified 0 mismatches q<=199")
    for k, (kg, ks) in kappas.items():
        print(f"   - {k:8s}: generic kappa(10^4)={kg:.4f} -> Siegel-zero kappa(10^4)={ks:.4f} (parity barrier kappa=1)")


if __name__ == "__main__":
    main()
