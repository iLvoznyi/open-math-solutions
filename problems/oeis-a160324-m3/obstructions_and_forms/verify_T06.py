"""Verification script for Task T06:
Adaptive quaternion descent (p = p(M)) + bridge between Minkowski escape
and Theorem 1.3 rigidity (OEIS A160324, m = 3).

Dependencies: Python 3 standard library + exact_poly.
Runs in < 10 seconds on a standard PC and exits with code 0 iff all assertions pass.
"""
from __future__ import annotations
import itertools
import math
import time
from typing import Dict, List, Optional, Set, Tuple

import exact_poly


# ---------------------------------------------------------------------------
# 1. Exact Hurwitz quaternion arithmetic (doubled coordinates: q = (a,b,c,d)/2)
# ---------------------------------------------------------------------------

Quat = Tuple[int, int, int, int]
Vec3 = Tuple[int, int, int]


def h_mul(q1: Quat, q2: Quat) -> Quat:
    a1, b1, c1, d1 = q1
    a2, b2, c2, d2 = q2
    return (
        (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2) // 2,
        (a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2) // 2,
        (a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2) // 2,
        (a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2) // 2,
    )


def h_conj(q: Quat) -> Quat:
    return (q[0], -q[1], -q[2], -q[3])


def h_norm(q: Quat) -> int:
    return (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) // 4


def _h_round(x: int, n: int) -> int:
    q, r = divmod(x, n)
    return q + 1 if 2 * r > n else q


def h_div_right(a: Quat, b: Quat) -> Tuple[Quat, Quat]:
    nb = h_norm(b)
    ab = h_mul(a, h_conj(b))
    c1 = tuple(2 * _h_round(x, 2 * nb) for x in ab)
    c2 = tuple(2 * _h_round(x - nb, 2 * nb) + 1 for x in ab)
    m1 = h_mul(c1, b)
    m2 = h_mul(c2, b)
    r1 = tuple(a[i] - m1[i] for i in range(4))
    r2 = tuple(a[i] - m2[i] for i in range(4))
    return (c1, r1) if h_norm(r1) <= h_norm(r2) else (c2, r2)


def h_rgcd(a: Quat, b: Quat) -> Quat:
    while h_norm(b) != 0:
        _, r = h_div_right(a, b)
        a, b = b, r
    return a


def _build_hurwitz_units() -> List[Quat]:
    units: List[Quat] = []
    for i in range(4):
        for s in (2, -2):
            u = [0, 0, 0, 0]
            u[i] = s
            units.append((u[0], u[1], u[2], u[3]))
    for s0 in (1, -1):
        for s1 in (1, -1):
            for s2 in (1, -1):
                for s3 in (1, -1):
                    units.append((s0, s1, s2, s3))
    assert len(units) == 24
    return units


HURWITZ_UNITS: List[Quat] = _build_hurwitz_units()


def all_norm_p_left_classes(p: int) -> List[Quat]:
    """Enumerate all p + 1 left-associate classes O_H^x \\ {q in O_H : N(q) = p}."""
    lim = math.isqrt(4 * p)
    seen: Set[Quat] = set()
    reps: List[Quat] = []
    for a in range(-lim, lim + 1):
        rem1 = 4 * p - a * a
        l1 = math.isqrt(rem1)
        for b in range(-l1, l1 + 1):
            if (b - a) & 1:
                continue
            rem2 = rem1 - b * b
            l2 = math.isqrt(rem2)
            for c in range(-l2, l2 + 1):
                if (c - a) & 1:
                    continue
                rem3 = rem2 - c * c
                d = math.isqrt(rem3)
                if d * d == rem3 and ((d - a) & 1) == 0:
                    for dd in ([d] if d == 0 else [d, -d]):
                        q = (a, b, c, dd)
                        if q not in seen:
                            reps.append(q)
                            for u in HURWITZ_UNITS:
                                seen.add(h_mul(u, q))
    assert len(reps) == p + 1
    return reps


# ---------------------------------------------------------------------------
# 2. Number theory helpers (exact integer arithmetic)
# ---------------------------------------------------------------------------

def is_prime_det(n: int) -> bool:
    """Deterministic Miller-Rabin for all n < 3.317e24."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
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


def primes_up_to(limit: int) -> List[int]:
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, math.isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i : limit + 1 : i] = b"\x00" * len(range(i * i, limit + 1, i))
    return [i for i, v in enumerate(sieve) if v]


SMALL_PRIMES: List[int] = primes_up_to(50000)


def tonelli_shanks(n: int, p: int) -> Optional[int]:
    n %= p
    if n == 0:
        return 0
    if p == 2:
        return n
    if pow(n, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        return pow(n, (p + 1) // 4, p)
    s, q = 0, p - 1
    while (q & 1) == 0:
        s += 1
        q >>= 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(n, q, p), pow(n, (q + 1) // 2, p)
    while t != 1:
        i, temp = 1, (t * t) % p
        while temp != 1:
            temp = (temp * temp) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    return r


def jacobi(a: int, n: int) -> int:
    a %= n
    res = 1
    while a != 0:
        while (a & 1) == 0:
            a >>= 1
            if (n & 7) in (3, 5):
                res = -res
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            res = -res
        a %= n
    return res if n == 1 else 0


def chi_neg8M(M: int, n: int) -> int:
    if (n & 1) == 0:
        return 0
    k_neg2 = 1 if (n & 7) in (1, 3) else -1
    return k_neg2 * jacobi(M, n)


def smallest_split_prime(M: int) -> int:
    for p in SMALL_PRIMES:
        if p < 5:
            continue
        if M % p != 0 and pow((-2 * M) % p, (p - 1) // 2, p) == 1:
            return p
    raise RuntimeError(f"No split prime found for M={M}")


def class_number_neg8M(M: int) -> int:
    """Exact class number h(-8M) by counting reduced primitive binary forms."""
    D = -8 * M
    lim = math.isqrt((-D) // 3)
    h = 0
    for a in range(1, lim + 1):
        for b in range(-a + 1, a + 1):
            if (b * b - D) % (4 * a) != 0:
                continue
            c = (b * b - D) // (4 * a)
            if c < a or (c == a and b < 0):
                continue
            if math.gcd(math.gcd(a, abs(b)), c) == 1:
                h += 1
    return h


def cornacchia_eisenstein(p: int) -> Vec3:
    """Eisenstein seed t0 = (A, B-A, -B) on S(2p) for prime p ≡ 1 (mod 6)."""
    r = tonelli_shanks(-3, p)
    assert r is not None
    if (r & 1) == 0:
        r = p - r
    a, b = 2 * p, r
    lim = math.isqrt(4 * p)
    while b > lim:
        a, b = b, a % b
    rem = 4 * p - b * b
    assert rem % 3 == 0
    v = math.isqrt(rem // 3)
    assert b * b + 3 * v * v == 4 * p
    A = (b + v) // 2
    B = v
    t0 = (A, B - A, -B)
    assert t0[0] ** 2 + t0[1] ** 2 + t0[2] ** 2 == 2 * p
    return t0


def canon_oh(t: Vec3) -> Vec3:
    a, b, c = abs(t[0]), abs(t[1]), abs(t[2])
    if a > b:
        a, b = b, a
    if b > c:
        b, c = c, b
    if a > b:
        a, b = b, a
    return (a, b, c)


def is_bright_oh(M: int, t: Vec3) -> Tuple[bool, Optional[Vec3]]:
    """Exact bright-zone check over all 48 O_h symmetries using exact_poly."""
    a0, b0, c0 = abs(t[0]), abs(t[1]), abs(t[2])
    for a, b, c in itertools.permutations((a0, b0, c0)):
        for s1 in (1, -1):
            sa = s1 * a
            for s2 in (1, -1):
                sb = s2 * b
                U = sa - sb
                if U < -1 or U % 6 != 5:
                    continue
                for s3 in (1, -1):
                    sc = s3 * c
                    if (sa + sb + sc) % 6 != 0:
                        continue
                    V = sa + sb - 2 * sc
                    if V >= -3 and V % 12 == 9:
                        ok, xyz = exact_poly.verify_sphere_point(M, sa, sb, sc)
                        if ok:
                            assert xyz is not None
                            assert exact_poly.verify_xyz((M - 1) // 6, *xyz)
                            return True, xyz
    return False, None


def act_prime(M: int, t: Vec3, p: int) -> List[Vec3]:
    """Exact integral Hurwitz conjugation neighbors of t in S(2M) at prime p."""
    r = tonelli_shanks(-2 * M, p)
    if r is None:
        return []
    roots = [r] if r == 0 else [r, p - r]
    res: List[Vec3] = []
    t_h: Quat = (0, 2 * t[0], 2 * t[1], 2 * t[2])
    for rt in roots:
        g = h_rgcd((2 * p, 0, 0, 0), (-2 * rt, 2 * t[0], 2 * t[1], 2 * t[2]))
        assert h_norm(g) == p
        gtg = h_mul(h_mul(g, t_h), h_conj(g))
        assert gtg[0] == 0
        assert all(gtg[i] % (2 * p) == 0 for i in range(1, 4))
        tp = (gtg[1] // (2 * p), gtg[2] // (2 * p), gtg[3] // (2 * p))
        assert tp[0] ** 2 + tp[1] ** 2 + tp[2] ** 2 == 2 * M
        res.append(tp)
    return res


def all_sphere_orbits(M: int) -> List[Vec3]:
    pts: List[Vec3] = []
    lim = math.isqrt(2 * M)
    for a in range(0, lim + 1):
        rem1 = 2 * M - a * a
        for b in range(a, math.isqrt(rem1) + 1):
            c2 = rem1 - b * b
            c = math.isqrt(c2)
            if c >= b and c * c == c2:
                pts.append((a, b, c))
    return pts


# ---------------------------------------------------------------------------
# 3. Verification suites matching REPORT.md
# ---------------------------------------------------------------------------

def verify_part1_extreme_regime() -> Dict[str, object]:
    # 1A. Verify inert-to-Minkowski records {7, 79, 211, 469}
    expected = {
        7: (True, 5, 4, 4),
        79: (True, 23, 8, 8),
        211: (True, 29, 10, 10),
        469: (False, 41, 16, 12),
    }
    for M, (is_p, exp_p1, exp_h, exp_2r) in expected.items():
        assert is_prime_det(M) == is_p
        p1 = smallest_split_prime(M)
        assert p1 == exp_p1 and p1 > math.sqrt(8 * M / 3)
        h = class_number_neg8M(M)
        r = math.ceil(math.log(M, 3))
        assert h == exp_h and 2 * r == exp_2r
        if is_p:
            assert h == 2 * r
        else:
            # Composite M=469=7*67 has ramified 7 <= sqrt(8M/3), so h > 2r
            assert h > 2 * r

    # 1B. Oesterle vs Inert-to-Minkowski gap
    oesterle_coeff = 1.0 / 165.0
    inert_coeff = 2.0 / math.log(3.0)
    gap_ratio = inert_coeff / oesterle_coeff
    assert abs(gap_ratio - 300.3788) < 0.01

    # 1C. Tatuzawa (1951) effective crossover: at eps=0.057, M_Tat < 6.2e6 << 2e14
    eps = 0.057
    M_test = 6_200_000
    assert 8 * M_test >= max(math.exp(1.0 / eps), math.exp(11.2))
    tat_h = (0.655 * eps / math.pi) * ((8.0 * M_test) ** (0.5 - eps))
    upper_h = 2 * math.ceil(math.log(M_test, 3))
    assert tat_h > upper_h

    # At M = 10^8, eps = 0.089: Tatuzawa_h > 84 > 34 = 2*ceil(log_3 10^8)
    tat_h_1e8 = (0.655 * 0.089 / math.pi) * ((8.0e8) ** (0.5 - 0.089))
    assert tat_h_1e8 > 84.0 > 34

    # 1D. Burgess asymmetry demonstration on inert record M = 245911 (p1 = 67)
    M_rec = 245911
    assert is_prime_det(M_rec)
    assert smallest_split_prime(M_rec) == 67
    s = sum(chi_neg8M(M_rec, n) for n in range(1, 5001))
    assert abs(s) / 5000.0 < 0.02

    return {
        "gap_ratio": gap_ratio,
        "tatuzawa_M_test": M_test,
        "tatuzawa_h_at_M_test": tat_h,
        "inert_record_sum_ratio": abs(s) / 5000.0,
    }


def verify_part2_bruhat_tits_integrality() -> None:
    """Verify exact 1 + (-2M/p) integral neighbors among all p + 1 classes on T_p."""
    cases = [
        (4513, (11, 61, 72), 5, +1, 2),
        (11155, (3, 10, 149), 11, +1, 2),
        (11155, (3, 10, 149), 7, -1, 0),
        (11155, (3, 10, 149), 5, 0, 1),
    ]
    for M, t0, p, exp_leg, exp_int in cases:
        reps = all_norm_p_left_classes(p)
        assert len(reps) == p + 1
        t_h: Quat = (0, 2 * t0[0], 2 * t0[1], 2 * t0[2])
        int_cnt = 0
        nonint_cnt = 0
        for q in reps:
            gtg = h_mul(h_mul(q, t_h), h_conj(q))
            assert gtg[0] == 0
            if all(gtg[i] % (2 * p) == 0 for i in range(1, 4)):
                tp = (gtg[1] // (2 * p), gtg[2] // (2 * p), gtg[3] // (2 * p))
                assert tp[0] ** 2 + tp[1] ** 2 + tp[2] ** 2 == 2 * M
                int_cnt += 1
            else:
                nonint_cnt += 1
        assert int_cnt == exp_int
        assert nonint_cnt == (p + 1) - exp_int
        assert int_cnt == 1 + exp_leg


def verify_part3_100pct_dark_clusters_and_p1_witnesses() -> Dict[str, object]:
    # 3A. Constructive 100%-dark (T_3 x T_11) cluster on M = 11155 = 5 * 23 * 97
    M = 11155
    assert M == 5 * 23 * 97
    assert smallest_split_prime(M) == 11
    pts = all_sphere_orbits(M)
    assert len(pts) == 30
    bmap = {t: is_bright_oh(M, t)[0] for t in pts}
    assert sum(bmap.values()) == 13

    # Build T_3 components
    adj3 = {t: {canon_oh(nb) for nb in act_prime(M, t, 3)} for t in pts}
    vis: Set[Vec3] = set()
    comps: List[Set[Vec3]] = []
    for t in pts:
        if t in vis:
            continue
        comp: Set[Vec3] = set()
        q = [t]
        vis.add(t)
        while q:
            u = q.pop()
            comp.add(u)
            for v in adj3[u]:
                if v not in vis:
                    vis.add(v)
                    q.append(v)
        comps.append(comp)
    assert len(comps) == 2
    dark_comp = [c for c in comps if all(not bmap[u] for u in c)]
    assert len(dark_comp) == 1
    comp0 = dark_comp[0]
    assert len(comp0) == 15
    assert (3, 10, 149) in comp0

    # Verify Comp 0 is 100%-closed (and 100%-dark) under T_3 x T_11 x T_31 x T_61 x T_97!
    for p_trapped in (3, 11, 31, 61, 97):
        for u in comp0:
            nbs = [canon_oh(nb) for nb in act_prime(M, u, p_trapped)]
            assert len(nbs) >= 1
            for nb in nbs:
                assert nb in comp0 and not bmap[nb]

    # Verify escape via p = 5 (ramified) and p2 = 29 (second split prime)
    t0 = (3, 10, 149)
    esc5 = [is_bright_oh(M, nb) for nb in act_prime(M, t0, 5)]
    assert any(ok for ok, _ in esc5)
    xyz5 = [xyz for ok, xyz in esc5 if ok][0]
    assert xyz5 is not None and exact_poly.verify_xyz((M - 1) // 6, *xyz5)

    esc29 = [is_bright_oh(M, nb) for nb in act_prime(M, t0, 29)]
    assert all(ok for ok, _ in esc29)
    xyz29 = esc29[0][1]
    assert xyz29 is not None and exact_poly.verify_xyz((M - 1) // 6, *xyz29)

    # 3B. Explicit 0-bright N_{p1}^{int}(t0) prime witnesses for ALL 11 target p1
    p1_witnesses = {
        5: 3793,
        7: 6529,
        11: 12721,
        13: 1009,
        17: 1381,
        19: 94441,
        23: 85381,
        29: 424519,
        31: 350809,
        37: 664771,
        41: 2149351,
    }
    for p1, Mp in p1_witnesses.items():
        assert is_prime_det(Mp) and Mp % 6 == 1
        assert smallest_split_prime(Mp) == p1
        seed = cornacchia_eisenstein(Mp)
        assert not is_bright_oh(Mp, seed)[0]
        nbs = act_prime(Mp, seed, p1)
        assert len(nbs) == 2
        assert all(not is_bright_oh(Mp, nb)[0] for nb in nbs)

    return {
        "M11155_dark_comp_orbits": len(comp0),
        "M11155_xyz_p5": xyz5,
        "M11155_xyz_p29": xyz29,
        "p1_witnesses_verified": len(p1_witnesses),
    }


def verify_part4_primes_50k_and_benchmarks() -> Dict[str, object]:
    # 4A. Scan all 2556 primes M ≡ 1 (mod 6), M <= 50000
    primes_1m6 = [p for p in SMALL_PRIMES if p >= 7 and p % 6 == 1]
    assert len(primes_1m6) == 2556

    dark_seed_cnt = 0
    zero_bright_p1_cnt = 0
    dark_3orb_primes: List[int] = []
    solved_p1_plus_T3 = 0

    for M in primes_1m6:
        t0 = cornacchia_eisenstein(M)
        ok0, _ = is_bright_oh(M, t0)
        if ok0:
            solved_p1_plus_T3 += 1
            continue
        dark_seed_cnt += 1
        p1 = smallest_split_prime(M)
        nbs = act_prime(M, t0, p1)
        if all(not is_bright_oh(M, nb)[0] for nb in nbs):
            zero_bright_p1_cnt += 1

        # Check 3-orbit of t0
        seen = {canon_oh(t0)}
        q = [t0]
        hit3 = False
        while q and len(seen) <= 500:
            u = q.pop()
            if is_bright_oh(M, u)[0]:
                hit3 = True
                break
            for nb in act_prime(M, u, 3):
                c = canon_oh(nb)
                if c not in seen:
                    seen.add(c)
                    q.append(nb)
        if not hit3:
            dark_3orb_primes.append(M)

        # Check p1 + 3-walk
        hit_p1 = False
        seen2 = {canon_oh(nb) for nb in nbs}
        q2 = list(nbs)
        while q2 and len(seen2) <= 500:
            u = q2.pop(0)
            if is_bright_oh(M, u)[0]:
                hit_p1 = True
                break
            for nb in act_prime(M, u, 3):
                c = canon_oh(nb)
                if c not in seen2:
                    seen2.add(c)
                    q2.append(nb)
        if hit_p1:
            solved_p1_plus_T3 += 1

    assert dark_3orb_primes == [4513, 8329, 9199, 37423, 45337]
    assert solved_p1_plus_T3 == len(primes_1m6)

    # 4B. Verify all 10 hard benchmarks
    benchmarks = [541, 4513, 6289, 7141, 8539, 11155, 45691, 88531, 540121, 61166641]
    bench_results = {}
    for M in benchmarks:
        p1 = smallest_split_prime(M)
        if is_prime_det(M):
            t0 = cornacchia_eisenstein(M)
        else:
            t0 = None
            lim = math.isqrt(2 * M)
            for a in range(0, min(lim + 1, 200)):
                rem = 2 * M - a * a
                for b in range(a, math.isqrt(rem // 2) + 1):
                    c2 = rem - b * b
                    c = math.isqrt(c2)
                    if c * c == c2 and not is_bright_oh(M, (a, b, c))[0]:
                        t0 = (a, b, c)
                        break
                if t0 is not None:
                    break
            assert t0 is not None

        ok0, xyz0 = is_bright_oh(M, t0)
        if ok0:
            sol = xyz0
        else:
            nbs = act_prime(M, t0, p1)
            sol = None
            seen = {canon_oh(nb) for nb in nbs}
            q = list(nbs)
            steps = 0
            while q and steps < 50:
                u = q.pop(0)
                steps += 1
                ok, xyz = is_bright_oh(M, u)
                if ok:
                    sol = xyz
                    break
                for x in act_prime(M, u, 3):
                    cx = canon_oh(x)
                    if cx not in seen:
                        seen.add(cx)
                        q.append(x)
        if M == 11155:
            assert sol is None  # trapped in 100%-dark (T_3 x T_11) cluster!
        else:
            assert sol is not None
            assert exact_poly.verify_xyz((M - 1) // 6, *sol)
        bench_results[M] = (p1, sol)

    return {
        "primes_scanned": len(primes_1m6),
        "dark_seeds": dark_seed_cnt,
        "zero_bright_p1": zero_bright_p1_cnt,
        "dark_3orb_primes": dark_3orb_primes,
        "solved_p1_plus_T3": solved_p1_plus_T3,
        "benchmarks_solved_p1_T3": sum(1 for v in bench_results.values() if v[1] is not None),
    }


def main() -> None:
    t0 = time.time()
    p1_res = verify_part1_extreme_regime()
    verify_part2_bruhat_tits_integrality()
    p3_res = verify_part3_100pct_dark_clusters_and_p1_witnesses()
    p4_res = verify_part4_primes_50k_and_benchmarks()
    elapsed = time.time() - t0

    print("=== SUMMARY ===")
    print(f"Elapsed: {elapsed:.2f}s | Status: ALL ASSERTS PASSED (exit 0)")
    print(f"[Part 1] Oesterle vs Inert-to-Minkowski gap: {p1_res['gap_ratio']:.2f}x (same Theta(ln M) order)")
    print(f"[Part 1] Tatuzawa crossover (eps=0.057): M={p1_res['tatuzawa_M_test']:,} (h>{p1_res['tatuzawa_h_at_M_test']:.2f} > 2*ceil(log3 M)) << 2e14")
    print(f"[Part 1] Burgess asymmetry on M=245911 (p1=67): |sum_{{n<=5000}} chi|/5000 = {p1_res['inert_record_sum_ratio']:.4f}")
    print("[Part 2] Bruhat-Tits T_p integrality verified: exactly 1 + (-2M/p) in {0,1,2} integral neighbors among p+1")
    print(f"[Part 3] M=11155 (5*23*97, p1=11): 100%-DARK closed cluster of {p3_res['M11155_dark_comp_orbits']} O_h-orbits (720 pts) on T_3 x T_11 x T_31 x T_61 x T_97")
    print(f"[Part 3] M=11155 escape witnesses (verify_xyz=True): p=5 -> {p3_res['M11155_xyz_p5']}, p2=29 -> {p3_res['M11155_xyz_p29']}")
    print(f"[Part 3] 0-bright N_{{p1}}^{{int}}(t0) prime witnesses verified for {p3_res['p1_witnesses_verified']}/11 target p1 in [5..41]")
    print(f"[Part 4] Primes M <= 50,000: {p4_res['primes_scanned']} scanned, {p4_res['dark_seeds']} dark seeds, {p4_res['zero_bright_p1']} with 0/2 bright T_p1 neighbors")
    print(f"[Part 4] Dark 3-orbit primes <= 50,000: {p4_res['dark_3orb_primes']} (all {p4_res['solved_p1_plus_T3']}/{p4_res['primes_scanned']} solved by p1 + T_3)")
    print(f"[Part 4] Hard benchmarks solved by (p1 + T_3): {p4_res['benchmarks_solved_p1_T3']}/10 (only M=11155 trapped; escaped by p=5 or p2=29)")


if __name__ == "__main__":
    main()
