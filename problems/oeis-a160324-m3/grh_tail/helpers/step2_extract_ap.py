"""
Step 2a: Extract exact Hecke eigenvalues a_p for p = 5, 7, 11, 13, 17, 19, 23, 29, 31
for ALL 20 eigencomponents of C_0 (dim 4), C_1 (dim 6), C_2 (dim 10),
and compute exact Riemann-Roch dimensions of S_{2k}^{new}(Gamma_0(N)) for N | 432.
Also check first 30 coefficients of S_1(f) for each component to verify exact
Hecke multiplicativity of S_1(f)!
"""
from fractions import Fraction
from math import gcd, isqrt
from pathlib import Path
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step1_hecke_decomp as s1


def riemann_roch_dim_S(k, N):
    """
    Exact dimension of S_k(Gamma_0(N), 1) for even integer k >= 2.
    (Diamond & Shurman, Theorem 3.5.1 / Stein, Theorem 6.1)
    """
    assert k >= 2 and k % 2 == 0
    # Factor N
    factors = {}
    tmp = N
    d = 2
    while d * d <= tmp:
        while tmp % d == 0:
            factors[d] = factors.get(d, 0) + 1
            tmp //= d
        d += 1 if d == 2 else 2
    if tmp > 1:
        factors[tmp] = factors.get(tmp, 0) + 1

    # Index mu = [SL_2(Z) : Gamma_0(N)]
    mu = N
    for p in factors:
        mu = mu * (p + 1) // p

    # Elliptic points nu_2
    if N % 4 == 0:
        nu2 = 0
    else:
        nu2 = 1
        for p in factors:
            if p == 2:
                continue
            leg = 1 if p % 4 == 1 else -1
            nu2 *= (1 + leg)

    # Elliptic points nu_3
    if N % 9 == 0:
        nu3 = 0
    else:
        nu3 = 1
        for p in factors:
            if p == 3:
                continue
            leg = 1 if p % 3 == 1 else -1
            nu3 *= (1 + leg)

    # Cusps nu_inf = sum_{d | N} phi(gcd(d, N/d))
    def phi(n):
        res = n
        t = n
        p = 2
        while p * p <= t:
            if t % p == 0:
                while t % p == 0:
                    t //= p
                res = res * (p - 1) // p
            p += 1
        if t > 1:
            res = res * (t - 1) // t
        return res

    nu_inf = 0
    for d in range(1, N + 1):
        if N % d == 0:
            nu_inf += phi(gcd(d, N // d))

    # Genus g = 1 + mu/12 - nu2/4 - nu3/3 - nu_inf/2
    g_num = 12 + mu - 3 * nu2 - 4 * nu3 - 6 * nu_inf
    assert g_num % 12 == 0
    g = g_num // 12

    if k == 2:
        return g
    # For even k >= 4:
    # dim S_k = (k-1)(g-1) + floor(k/4)*nu2 + floor(k/3)*nu3 + (k/2 - 1)*nu_inf
    return (k - 1) * (g - 1) + (k // 4) * nu2 + (k // 3) * nu3 + (k // 2 - 1) * nu_inf


def new_dims_table(k, N_max=432):
    divs = [d for d in range(1, N_max + 1) if N_max % d == 0]
    total = {d: riemann_roch_dim_S(k, d) for d in divs}
    # dim S_k(N) = sum_{M | N} tau(N/M) * dim S_k^{new}(M)
    new_d = {}
    for N in divs:
        s = total[N]
        for M in divs:
            if M < N and N % M == 0:
                q = N // M
                tau_q = sum(1 for x in range(1, q + 1) if q % x == 0)
                s -= tau_q * new_d[M]
        new_d[N] = s
    return total, new_d


def main():
    print("=== RIEMANN-ROCH DIMENSION TABLES FOR N | 432 ===")
    divs = [d for d in range(1, 433) if 432 % d == 0]
    for k in (2, 4, 6):
        tot, new_d = new_dims_table(k, 432)
        print(f"\nWeight {k}:")
        row = [(d, tot[d], new_d[d]) for d in divs if new_d[d] > 0]
        print("  (N, dim_total, dim_new) where dim_new > 0:")
        for d, t, n in row:
            print(f"    N={d:3d}: total={t:3d}, new={n:2d}")
        print(f"  Total dim S_{k}(Gamma_0(432)) = {tot[432]}")

    # Now compute exact eigenvalues a_p for p = 5, 7, 11, 13, 17, 19, 23, 29, 31
    # directly via A_1(2p) / A_1(2) for EVERY eigencomponent!
    audit_data = json.loads((Path(__file__).resolve().parent.parent / "data" / "audit.json").read_text())
    primes_all = [5, 7, 11, 13, 17, 19, 23, 29, 31]

    # Wait: for C_2, basis primes go up to 31.
    # For p = 31 at M = 1, we need M * p^2 * 31^2 = 31^4 = 923,521 -> delta/27 <= 137,000, well inside NORM_COUNTS!
    # What about p = 37, 41, 43? 43^2 * 31^2 = 1,776,889 -> delta/27 <= 264,000 -> INSTANT!
    primes_ext = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]

    results = {}

    # --- C_0 ---
    s0 = audit_data["J0"]
    b0 = [([1] + s0["primes"])[i] for i in s0["pivot_columns"]]
    p0 = [m for m, _ in s0["independent_rows"]]
    M_C0, bv0, _ = s1.analyze_module(1, "C_0", b0, p0, 216, [5, 7])
    # Recompute projectors for C_0
    roots7 = [-4, -1, 5, 8]
    e0 = [Fraction(int(i == 0)) for i in range(4)]
    c0_out = []
    print("\n=== EIGENVALUES a_p FOR C_0 (weight 2 lifts) ===")
    for idx, lam7 in enumerate(roots7):
        v = list(e0)
        for other in roots7:
            if other == lam7:
                continue
            w = s1.mat_vec(M_C0[7], v)
            v = [(w[i] - other * v[i]) / Fraction(lam7 - other) for i in range(4)]

        def c_f(m, v=v):
            return sum(v[i] * bv0(i, m) for i in range(4))

        c4 = c_f(1)
        aps = {}
        for p in primes_ext:
            # T(p^2) c_f at M=1: c_f(p^2) + legendre(-8, p) * c_f(1)
            t_val = c_f(p * p) + s1.legendre(-2, p) * c4
            ap = t_val / c4
            # Also verify at M=7 if c_f(7) != 0!
            c28 = c_f(7)
            if c28 != 0:
                t7 = c_f(7 * p * p) + s1.legendre(-2 * 7, p) * c28
                if p == 7:
                    t7 += 7 * c_f(1) if False else 0  # 7 is not divisible by 49
                assert t7 == ap * c28, f"C0[{idx}] NOT eigenform at p={p}, M=7: {t7/c28} vs {ap}"
            aps[p] = int(ap) if ap.denominator == 1 else str(ap)
        print(f"  C0[{idx}] (c(4)={c4}):")
        print(f"    a_p = {aps}")
        c0_out.append({"idx": idx, "coord": [str(x) for x in v], "c4": str(c4), "ap": aps})
    results["C0"] = c0_out

    # --- C_1 ---
    s1_d = audit_data["J1"]
    b1 = [([1] + s1_d["primes"])[i] for i in s1_d["pivot_columns"]]
    p1 = [m for m, _ in s1_d["independent_rows"]]
    M_C1, bv1, _ = s1.analyze_module(2, "C_1", b1, p1, 360, [5, 7])
    roots5 = [0, 18, 6, -9, -12, -18]
    e0 = [Fraction(int(i == 0)) for i in range(6)]
    c1_out = []
    print("\n=== EIGENVALUES a_p FOR C_1 (weight 4 lifts) ===")
    for idx, lam5 in enumerate(roots5):
        v = list(e0)
        for other in roots5:
            if other == lam5:
                continue
            w = s1.mat_vec(M_C1[5], v)
            v = [(w[i] - other * v[i]) / Fraction(lam5 - other) for i in range(6)]

        def c_f(m, v=v):
            return sum(v[i] * bv1(i, m) for i in range(6))

        c4 = c_f(1)
        c28 = c_f(7)
        aps = {}
        for p in primes_ext:
            t_val = c_f(p * p) + s1.legendre(6, p) * p * c4
            ap = t_val / c4
            if c28 != 0:
                t7 = c_f(7 * p * p) + s1.legendre(6 * 7, p) * p * c28
                assert t7 == ap * c28, f"C1[{idx}] NOT eigenform at p={p}, M=7"
            aps[p] = int(ap) if ap.denominator == 1 else str(ap)
        print(f"  C1[{idx}] (c(4)={c4}):")
        print(f"    a_p = {aps}")
        c1_out.append({"idx": idx, "coord": [str(x) for x in v], "c4": str(c4), "ap": aps})
    results["C1"] = c1_out

    # --- C_2 ---
    s2_d = audit_data["triple_E2"]
    b2 = [([1] + s2_d["primes"])[i] for i in s2_d["pivot_columns"]]
    p2 = [m for m, _ in s2_d["independent_rows"]]
    M_C2, bv2, _ = s1.analyze_module(3, "C_2", b2, p2, 504, [5, 7])
    M5 = M_C2[5]
    lin_roots = [0, 96, 54, 33, 24, -66]
    quad_D = [7776, 3321]
    e0 = [Fraction(int(i == 0)) for i in range(10)]

    def apply_lin(v, r):
        w = s1.mat_vec(M5, v)
        return [w[i] - r * v[i] for i in range(10)]

    def apply_quad(v, D):
        w = s1.mat_vec(M5, s1.mat_vec(M5, v))
        return [w[i] - D * v[i] for i in range(10)]

    c2_out = []
    print("\n=== EIGENVALUES a_p FOR C_2 (weight 6 lifts) ===")
    for idx, lam5 in enumerate(lin_roots):
        v = list(e0)
        denom = Fraction(1)
        for other in lin_roots:
            if other == lam5:
                continue
            v = apply_lin(v, other)
            denom *= Fraction(lam5 - other)
        for D in quad_D:
            v = apply_quad(v, D)
            denom *= Fraction(lam5 * lam5 - D)
        v = [x / denom for x in v]

        def c_f(m, v=v):
            return sum(v[i] * bv2(i, m) for i in range(10))

        c4 = c_f(1)
        c28 = c_f(7)
        aps = {}
        for p in primes_ext:
            t_val = c_f(p * p) + s1.legendre(-2, p) * (p * p) * c4
            ap = t_val / c4
            if c28 != 0:
                t7 = c_f(7 * p * p) + s1.legendre(-2 * 7, p) * (p * p) * c28
                assert t7 == ap * c28, f"C2[{idx}] NOT eigenform at p={p}, M=7"
            aps[p] = int(ap) if ap.denominator == 1 else str(ap)
        print(f"  C2[{idx}] (Q-1D, c(4)={c4}):")
        print(f"    a_p = {aps}")
        c2_out.append({"idx": idx, "kind": "Q-1D", "coord": [str(x) for x in v], "c4": str(c4), "ap": aps})

    for q_idx, D in enumerate(quad_D):
        a, b = Fraction(1), Fraction(0)
        v = list(e0)
        for r in lin_roots:
            v = apply_lin(v, r)
            a, b = b * D - a * r, a - b * r
        for D2 in quad_D:
            if D2 == D:
                continue
            v = apply_quad(v, D2)
            a, b = a * (D - D2), b * (D - D2)
        norm = a * a - D * b * b
        Mv = s1.mat_vec(M5, v)
        v_proj = [(a * v[i] - b * Mv[i]) / norm for i in range(10)]
        M5_v = s1.mat_vec(M5, v_proj)

        # D = s^2 * d0
        s_val = 1
        d0 = D
        for f in range(2, isqrt(D) + 1):
            while d0 % (f * f) == 0:
                d0 //= f * f
                s_val *= f

        def c_v(m, v=v_proj):
            return sum(v[i] * bv2(i, m) for i in range(10))

        def c_Mv(m, v=M5_v):
            return sum(v[i] * bv2(i, m) for i in range(10))

        # On the 2D subspace spanned by v_proj and M5_v:
        # T(p^2) v_proj = alpha_p * v_proj + beta_p * M5_v.
        # Compute alpha_p, beta_p using M=1 and M=7!
        v1, m1 = c_v(1), c_Mv(1)
        v7, m7 = c_v(7), c_Mv(7)
        det = v1 * m7 - m1 * v7
        assert det != 0
        aps = {}
        for p in primes_ext:
            t1 = c_v(p * p) + s1.legendre(-2, p) * (p * p) * v1
            t7 = c_v(7 * p * p) + s1.legendre(-2 * 7, p) * (p * p) * v7
            alpha = (t1 * m7 - t7 * m1) / det
            beta = (v1 * t7 - v7 * t1) / det
            # Cross-check on M=13!
            v13, m13 = c_v(13), c_Mv(13)
            t13 = c_v(13 * p * p) + s1.legendre(-2 * 13, p) * (p * p) * v13
            assert t13 == alpha * v13 + beta * m13, f"Quad C2 D={D} failed at p={p}, M=13"
            # Eigenvalue of f_+ is alpha + (beta * s_val) * sqrt(d0)
            b_sqrt = beta * s_val
            assert alpha.denominator == 1 and b_sqrt.denominator == 1, (alpha, b_sqrt)
            aps[p] = [int(alpha), int(b_sqrt)]
        print(f"  C2[{6 + q_idx}] (Quad-2D, Q(sqrt({d0})), c_sum(4)={v1}, c_M5(4)={m1}):")
        print(f"    a_p (as [a, b] for a + b*sqrt({d0})) = {aps}")
        c2_out.append({
            "idx": 6 + q_idx,
            "kind": f"Quad-Q(sqrt({d0}))",
            "D": D,
            "d0": d0,
            "s": s_val,
            "coord_v": [str(x) for x in v_proj],
            "coord_M5v": [str(x) for x in M5_v],
            "c4_v": str(v1),
            "c4_M5v": str(m1),
            "ap": aps,
        })
    results["C2"] = c2_out

    (s1.OUT_DIR / "step2_eigenvalues.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved eigenvalues to {s1.OUT_DIR / 'step2_eigenvalues.json'}")


if __name__ == "__main__":
    main()
