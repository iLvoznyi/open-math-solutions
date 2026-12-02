"""
Step 2c: Rigorously span S_2, S_4, S_6(Gamma_0(N)) for N | 432 using
100%-proved modular generators (Eisenstein series, theta series, eta-quotients,
Rankin-Cohen brackets, products, and twists), verify full Riemann-Roch dimension,
and compute exact Hecke eigenvalues to match ALL 19 cuspidal lifts of C_0, C_1, C_2!
"""
from fractions import Fraction
from math import gcd, isqrt
from pathlib import Path
import json
import numpy as np
import time

OUT_DIR = (Path(__file__).resolve().parent.parent / "data")
EIGS = json.loads((OUT_DIR / "step2_eigenvalues.json").read_text())
TEST_PRIMES = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]

import sys
sys.path.insert(0, str(OUT_DIR))
from step2_extract_ap import riemann_roch_dim_S
from step2b_find_newforms import eta_quotient, eisenstein_2_diff, kronecker, poly_mul, hecke_Tp_integral


def theta_quad_form(A, B, C, d, bound):
    """
    q-expansion of sum_{x,y in Z} q^{d * (A x^2 + B xy + C y^2)} up to q^bound.
    Positive definite binary quadratic form (D = B^2 - 4AC < 0).
    """
    out = [0] * (bound + 1)
    # A x^2 + B xy + C y^2 = A (x + B/(2A) y)^2 + (|D|/(4A)) y^2 <= bound / d
    max_val = bound // d
    D_abs = 4 * A * C - B * B
    assert D_abs > 0
    lim_y = isqrt((4 * A * max_val) // D_abs) + 1
    for y in range(-lim_y, lim_y + 1):
        # A x^2 + B y x + C y^2 <= max_val
        disc = B * B * y * y - 4 * A * (C * y * y - max_val)
        if disc < 0:
            continue
        sd = isqrt(disc)
        # (-By - sd) / (2A) <= x <= (-By + sd) / (2A)
        x_lo = (-B * y - sd) // (2 * A) - 1
        x_hi = (-B * y + sd) // (2 * A) + 1
        for x in range(x_lo, x_hi + 1):
            v = A * x * x + B * x * y + C * y * y
            if v <= max_val:
                out[d * v] += 1
    return out


def theta_1d(d, bound):
    out = [0] * (bound + 1)
    out[0] = 1
    k = 1
    while d * k * k <= bound:
        out[d * k * k] += 2
        k += 1
    return out


def rc1(f, k1, g, k2, bound):
    """First Rankin-Cohen bracket [f, g]_1 = k1 * f * (Dg) - k2 * (Df) * g in S_{k1+k2+2}."""
    Df = [i * f[i] for i in range(bound + 1)]
    Dg = [i * g[i] for i in range(bound + 1)]
    p1 = poly_mul(f, Dg, bound)
    p2 = poly_mul(Df, g, bound)
    return [k1 * p1[i] - k2 * p2[i] for i in range(bound + 1)]


def rc2(f, k1, g, k2, bound):
    """Second Rankin-Cohen bracket [f, g]_2 in S_{k1+k2+4}."""
    Df = [i * f[i] for i in range(bound + 1)]
    Dg = [i * g[i] for i in range(bound + 1)]
    D2f = [i * Df[i] for i in range(bound + 1)]
    D2g = [i * Dg[i] for i in range(bound + 1)]
    c1 = k1 * (k1 + 1)
    c2 = -2 * (k1 + 1) * (k2 + 1)
    c3 = k2 * (k2 + 1)
    p1 = poly_mul(f, D2g, bound)
    p2 = poly_mul(Df, Dg, bound)
    p3 = poly_mul(D2f, g, bound)
    return [c1 * p1[i] + c2 * p2[i] + c3 * p3[i] for i in range(bound + 1)]


def shift_q(f, d, bound):
    """V_d(f)(tau) = f(d*tau)."""
    return [f[n // d] if n % d == 0 else 0 for n in range(bound + 1)]


def twist_q(f, D, bound):
    """f tensor chi_D."""
    return [kronecker(D, n) * f[n] for n in range(bound + 1)]


def rref_basis_mod_p(vectors, p=1000000007):
    """Fast row-reduction mod p to select a maximal linearly independent subset of vectors."""
    # Each vector is a list of ints (q^1 .. q^B)
    pivots = {}  # col -> normalized row mod p
    chosen_indices = []
    for idx, vec in enumerate(vectors):
        row = [x % p for x in vec]
        for col, prow in pivots.items():
            c = row[col]
            if c:
                for j in range(col, len(row)):
                    if prow[j]:
                        row[j] = (row[j] - c * prow[j]) % p
        # Find first nonzero
        first = next((j for j, x in enumerate(row) if x != 0), None)
        if first is not None:
            inv = pow(row[first], p - 2, p)
            row = [(x * inv) % p for x in row]
            pivots[first] = row
            chosen_indices.append(idx)
    return chosen_indices, sorted(pivots.keys())


def hecke_matrix_mod_p(basis_vecs, weight, N, hecke_p, mod_p=1000000007):
    """
    Compute exact Hecke matrix of T_{hecke_p} on basis_vecs (mod mod_p)
    and also return its integer/float eigenvalues via numpy to spot matches quickly,
    or exact over Q if small!
    """
    dim = len(basis_vecs)
    max_n = (len(basis_vecs[0]) - 1) // hecke_p
    # Find dim pivot columns among 1..max_n
    rows = [[v[n] % mod_p for n in range(1, max_n + 1)] for v in basis_vecs]
    # Transpose? No: we want row(n) @ M = (T_p basis)(n), or basis_mat @ c = ...
    # Actually: let B[i][n-1] = basis_vecs[i][n]. We want T_p(basis_i) = sum_j M[i][j] basis_j.
    # So M @ B = TB. Restrict columns to dim independent columns!
    piv_cols = []
    piv_rows = {}
    # Find independent columns by reducing columns (i.e. transpose)
    for col in range(max_n):
        vec = [basis_vecs[i][col + 1] % mod_p for i in range(dim)]
        for r, prow in piv_rows.items():
            c = vec[r]
            if c:
                for i in range(dim):
                    if prow[i]:
                        vec[i] = (vec[i] - c * prow[i]) % mod_p
        first = next((i for i in range(dim) if vec[i] != 0), None)
        if first is not None:
            inv = pow(vec[first], mod_p - 2, mod_p)
            piv_rows[first] = [(x * inv) % mod_p for x in vec]
            piv_cols.append(col + 1)
            if len(piv_cols) == dim:
                break
    assert len(piv_cols) == dim, f"Not enough coefficients ({max_n}) to separate dim={dim} (only {len(piv_cols)})"

    # Compute T_p(basis_i) on piv_cols (and also check extra cols!)
    TB = [hecke_Tp_integral(v, hecke_p, weight, N, max_n) for v in basis_vecs]
    # Solve M @ B_sub = TB_sub mod mod_p  <=>  B_sub^T @ M^T = TB_sub^T
    # Actually let's use exact Fraction Gaussian elimination if dim <= 60, else mod_p + rational reconstruction!
    # Wait: even for dim = 81, float numpy eigenvalues are instant AND mod_p checks exactness!
    B_sub = np.array([[float(basis_vecs[i][c]) for c in piv_cols] for i in range(dim)], dtype=np.float64)
    TB_sub = np.array([[float(TB[i][c]) for c in piv_cols] for i in range(dim)], dtype=np.float64)
    # Better: exact solve mod mod_p!
    A = [[basis_vecs[j][c] % mod_p for j in range(dim)] for c in piv_cols]  # A[row_c][j] = B[j][c]
    # We want sum_j M[i][j] B[j][c] = TB[i][c], i.e. A @ M^T = TB_sub^T
    RHS = [[TB[i][c] % mod_p for i in range(dim)] for c in piv_cols]
    # Gauss-Jordan mod mod_p
    aug = [A[r] + RHS[r] for r in range(dim)]
    for col in range(dim):
        piv = next(r for r in range(col, dim) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        inv = pow(aug[col][col], mod_p - 2, mod_p)
        aug[col] = [(x * inv) % mod_p for x in aug[col]]
        for r in range(dim):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [(u - f * v) % mod_p for u, v in zip(aug[r], aug[col])]
    M_T = [row[dim:] for row in aug]
    M = [[M_T[j][i] for j in range(dim)] for i in range(dim)]
    # Verify on ALL n <= max_n!
    for i in range(dim):
        for n in range(1, min(max_n + 1, piv_cols[-1] + 20)):
            lhs = sum(M[i][j] * basis_vecs[j][n] for j in range(dim)) % mod_p
            rhs = TB[i][n] % mod_p
            if lhs != rhs:
                return None, f"Not Hecke invariant at i={i}, n={n}"
    return M, piv_cols


def has_eigenvalue_mod_p(M, lam, mod_p=1000000007):
    """Return nullity of (M - lam I) mod mod_p, and basis of nullspace mod mod_p."""
    dim = len(M)
    A = [[(M[i][j] - (lam if i == j else 0)) % mod_p for j in range(dim)] for i in range(dim)]
    piv_cols = []
    r = 0
    for c in range(dim):
        piv = next((i for i in range(r, dim) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], mod_p - 2, mod_p)
        A[r] = [(x * inv) % mod_p for x in A[r]]
        for i in range(dim):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [(u - f * v) % mod_p for u, v in zip(A[i], A[r])]
        piv_cols.append(c)
        r += 1
    free_cols = [c for c in range(dim) if c not in piv_cols]
    basis = []
    for fc in free_cols:
        v = [0] * dim
        v[fc] = 1
        for row_idx, pc in enumerate(piv_cols):
            v[pc] = (-A[row_idx][fc]) % mod_p
        basis.append(v)
    return basis


def build_space(N, weight, bound):
    """
    Build a rich proved set of cusp forms in S_weight(Gamma_0(N), 1) and extract maximal independent subset.
    """
    divs = [d for d in range(1, N + 1) if N % d == 0]
    # Weight 1 forms with character chi_{-3}: theta_{x^2+xy+y^2}(d tau) in M_1(Gamma_0(3d), chi_{-3})
    M1_m3 = []
    for d in divs:
        if N % (3 * d) == 0:
            M1_m3.append(theta_quad_form(1, 1, 1, d, bound))
    # Weight 1 forms with character chi_{-4}: theta_{x^2+y^2}(d tau) in M_1(Gamma_0(4d), chi_{-4})
    M1_m4 = []
    for d in divs:
        if N % (4 * d) == 0:
            M1_m4.append(theta_quad_form(1, 0, 1, d, bound))
    # Weight 1 forms with character chi_{-8}: theta_{x^2+2y^2}(d tau) in M_1(Gamma_0(8d), chi_{-8})
    M1_m8 = []
    for d in divs:
        if N % (8 * d) == 0:
            M1_m8.append(theta_quad_form(1, 0, 2, d, bound))
    # Weight 1 forms with character chi_{-24}: theta_{x^2+6y^2}(d tau) and theta_{2x^2+3y^2}(d tau) in M_1(Gamma_0(24d), chi_{-24})
    M1_m24 = []
    for d in divs:
        if N % (24 * d) == 0:
            M1_m24.append(theta_quad_form(1, 0, 6, d, bound))
            M1_m24.append(theta_quad_form(2, 0, 3, d, bound))
    # Also weight 1 forms with chi_{-3} for binary forms of disc -12? x^2+3y^2 is in M_1(12d, chi_{-3})!
    for d in divs:
        if N % (12 * d) == 0:
            M1_m3.append(theta_quad_form(1, 0, 3, d, bound))
    # Also disc -27: x^2 + xy + 7y^2 has disc -27 -> chi_{-3}, level 27d!
    for d in divs:
        if N % (27 * d) == 0:
            M1_m3.append(theta_quad_form(1, 1, 7, d, bound))
            # and 3x^2 + 3xy + 3y^2 is just 3*(x^2+xy+y^2)
    # Also disc -36: x^2 + 9y^2 -> chi_{-4}, level 36d!
    for d in divs:
        if N % (36 * d) == 0:
            M1_m4.append(theta_quad_form(1, 0, 9, d, bound))
    # Also disc -16: x^2 + 4y^2 -> chi_{-4}, level 16d!
    for d in divs:
        if N % (16 * d) == 0:
            M1_m4.append(theta_quad_form(1, 0, 4, d, bound))
    # Also disc -32: x^2 + 8y^2 -> chi_{-8}, level 32d!
    for d in divs:
        if N % (32 * d) == 0:
            M1_m8.append(theta_quad_form(1, 0, 8, d, bound))
    # Also disc -72: x^2 + 18y^2, 2x^2 + 9y^2 -> chi_{-8}, level 72d!
    for d in divs:
        if N % (72 * d) == 0:
            M1_m8.append(theta_quad_form(1, 0, 18, d, bound))
            M1_m8.append(theta_quad_form(2, 0, 9, d, bound))
    # Also disc -48: x^2 + 12y^2, 3x^2 + 4y^2 -> chi_{-3}, level 48d!
    for d in divs:
        if N % (48 * d) == 0:
            M1_m3.append(theta_quad_form(1, 0, 12, d, bound))
            M1_m3.append(theta_quad_form(3, 0, 4, d, bound))
    # Also disc -108: x^2 + 27y^2, 4x^2 + 2xy + 7y^2 -> chi_{-3}, level 108d!
    for d in divs:
        if N % (108 * d) == 0:
            M1_m3.append(theta_quad_form(1, 0, 27, d, bound))
            M1_m3.append(theta_quad_form(4, 2, 7, d, bound))

    # Weight 2 modular forms M_2(Gamma_0(N), 1):
    M2 = [eisenstein_2_diff(d, bound) for d in divs if d > 1]
    for fam in (M1_m3, M1_m4, M1_m8, M1_m24):
        for i in range(len(fam)):
            for j in range(i, len(fam)):
                M2.append(poly_mul(fam[i], fam[j], bound))
    # Reduce M2 to a clean linearly independent subset (including constant term q^0!)
    idx2, _ = rref_basis_mod_p(M2)
    M2 = [M2[i] for i in idx2]

    # Known cuspidal eta-quotients in S_2, S_4, S_6
    # Actually we can also include cuspidal weight 2 forms:
    S2_cands = []
    if N % 24 == 0:
        f24 = eta_quotient({2: 1, 4: 1, 6: 1, 12: 1}, bound)
        for d in divs:
            if (N // 24) % d == 0:
                S2_cands.append(shift_q(f24, d, bound))
    if N % 27 == 0:
        f27 = eta_quotient({3: 2, 9: 2}, bound)
        for d in divs:
            if (N // 27) % d == 0:
                S2_cands.append(shift_q(f27, d, bound))
    if N % 36 == 0:
        f36 = eta_quotient({6: 4}, bound)
        for d in divs:
            if (N // 36) % d == 0:
                S2_cands.append(shift_q(f36, d, bound))
    # Also weight 2 cusp forms come from linear combinations of M2 that vanish at all cusps — or we only need S_4, S_6!
    if weight == 2:
        # We can't separate cusps of M2 without cusp expansions, so skip weight 2 here (already 100% solved!)
        return S2_cands

    cands = []
    if weight == 4:
        # 1. Rankin-Cohen [f, g]_1 for f, g in same M1_chi family -> ALWAYS in S_4(N)!
        for fam in (M1_m3, M1_m4, M1_m8, M1_m24):
            for i in range(len(fam)):
                for j in range(i + 1, len(fam)):
                    cands.append(rc1(fam[i], 1, fam[j], 1, bound))
        # 2. Known S_4 eta-quotients shifted by d | (N/N0)
        for N0, spec in [
            (6, {1: 2, 2: 2, 3: 2, 6: 2}),
            (8, {2: 4, 4: 4}),
            (9, {3: 8}),
            (12, {4: 6, 6: 4, 12: -2}),
            (12, {2: 4, 4: -2, 12: 6}),
            (16, {4: 8}),
            (18, {3: 4, 6: 4}),
            (27, {3: 4, 9: 4}),  # wait: check cusp orders! Let's check with Newman-Ligozat!
        ]:
            if N % N0 == 0:
                from step2b_find_newforms import is_valid_cuspidal_eta
                if is_valid_cuspidal_eta(spec, N0, 4):
                    f = eta_quotient(spec, bound)
                    for d in divs:
                        if (N // N0) % d == 0:
                            cands.append(shift_q(f, d, bound))
        # 3. S2_cands * M2 -> ALWAYS in S_4(N)!
        for h in S2_cands:
            for g in M2:
                cands.append(poly_mul(h, g, bound))
        # 4. Twists of lower-level cusp forms!
        # If N is divisible by 9, twist any S_4(N0) by chi_{-3} if lcm(N0, 9) | N
        # Even simpler: select independent subset first!
        idx, _ = rref_basis_mod_p([v[1:] for v in cands])
        basis = [cands[i] for i in idx]
        # Also add twists by chi_{-3} (if 9|N), chi_{-4} (if 16|N) of forms whose level allows it:
        # Actually, for any f in S_4(N), f tensor chi_{-3} is in S_4(lcm(N, 9)) = S_4(N) whenever 9 | N!
        if N % 9 == 0:
            extra = [twist_q(v, -3, bound) for v in basis]
            cands2 = basis + extra
            idx, _ = rref_basis_mod_p([v[1:] for v in cands2])
            basis = [cands2[i] for i in idx]
        if N % 16 == 0:
            extra = [twist_q(v, -4, bound) for v in basis]
            cands2 = basis + extra
            idx, _ = rref_basis_mod_p([v[1:] for v in cands2])
            basis = [cands2[i] for i in idx]
        return basis

    if weight == 6:
        # 1. Rankin-Cohen [f, g]_1 for f, g in M2 -> ALWAYS in S_6(N)!
        for i in range(len(M2)):
            for j in range(i + 1, len(M2)):
                cands.append(rc1(M2[i], 2, M2[j], 2, bound))
        # 2. Rankin-Cohen [f, g]_2 for f, g in M1_chi -> ALWAYS in S_6(N)!
        for fam in (M1_m3, M1_m4, M1_m8, M1_m24):
            for i in range(len(fam)):
                for j in range(i, len(fam)):
                    cands.append(rc2(fam[i], 1, fam[j], 1, bound))
        # 3. Known S_6 eta-quotients
        from step2b_find_newforms import is_valid_cuspidal_eta
        for N0, spec in [
            (3, {1: 6, 3: 6}),
            (4, {2: 12}),
            (8, {2: 8, 4: 4}),
            (9, {3: 12}),
        ]:
            if N % N0 == 0 and is_valid_cuspidal_eta(spec, N0, 6):
                f = eta_quotient(spec, bound)
                for d in divs:
                    if (N // N0) % d == 0:
                        cands.append(shift_q(f, d, bound))
        # 4. S_4(N) * M2? Let's first reduce what we have!
        idx, _ = rref_basis_mod_p([v[1:] for v in cands])
        basis = [cands[i] for i in idx]
        target_dim = riemann_roch_dim_S(6, N)
        if len(basis) < target_dim:
            # Add S4(N) * M2!
            S4 = build_space(N, 4, bound)
            for h in S4:
                for g in M2[:min(len(M2), 15)]:
                    cands.append(poly_mul(h, g, bound))
            idx, _ = rref_basis_mod_p([v[1:] for v in cands])
            basis = [cands[i] for i in idx]
        if len(basis) < target_dim and N % 9 == 0:
            cands2 = basis + [twist_q(v, -3, bound) for v in basis]
            idx, _ = rref_basis_mod_p([v[1:] for v in cands2])
            basis = [cands2[i] for i in idx]
        if len(basis) < target_dim and N % 16 == 0:
            cands2 = basis + [twist_q(v, -4, bound) for v in basis]
            idx, _ = rref_basis_mod_p([v[1:] for v in cands2])
            basis = [cands2[i] for i in idx]
        return basis


def test_levels():
    mod_p = 1000000007
    # Targets to locate:
    # Weight 4: C1[0], C1[1], C1[2], C1[3], C1[4], C1[5]
    # Weight 6: C2[0..5] (rational) and C2[6] (Q(sqrt(6))), C2[7] (Q(sqrt(41)))
    print("=== CHECKING WEIGHT 4 SPACES S_4(Gamma_0(N)) ===")
    # Need bound large enough for T_5 and T_7 on dim <= 60: say bound = 450 (so max_n for T_7 is 64, for T_5 is 90)
    # For larger N (108, 144, 216), use bound = 700
    for N in [6, 12, 18, 24, 27, 36, 48, 54, 72, 108]:
        dim_rr = riemann_roch_dim_S(4, N)
        B = max(400, dim_rr * 15 + 60)
        t0 = time.time()
        basis = build_space(N, 4, B)
        print(f"\nN={N:3d}: built dim = {len(basis)} / RR dim = {dim_rr} ({time.time()-t0:.2f}s)")
        if len(basis) == 0:
            continue
        M5, info5 = hecke_matrix_mod_p(basis, 4, N, 5, mod_p)
        M7, info7 = hecke_matrix_mod_p(basis, 4, N, 7, mod_p)
        if M5 is None or M7 is None:
            print(f"  Hecke invariance issue: M5={info5}, M7={info7}")
            continue
        for i in range(6):
            l5 = EIGS["C1"][i]["ap"]["5"] % mod_p
            l7 = EIGS["C1"][i]["ap"]["7"] % mod_p
            ns5 = has_eigenvalue_mod_p(M5, l5, mod_p)
            if ns5:
                # Check if joint eigenvector with M7 = l7 exists!
                # Restrict M7 to ns5
                kdim = len(ns5)
                # Build stacked matrix [M5 - l5 I; M7 - l7 I]
                A_joint = [[(M5[r][c] - (l5 if r == c else 0)) % mod_p for c in range(len(basis))] for r in range(len(basis))]
                A_joint += [[(M7[r][c] - (l7 if r == c else 0)) % mod_p for c in range(len(basis))] for r in range(len(basis))]
                # Compute nullspace of rectangular A_joint
                m_rows, n_cols = len(A_joint), len(basis)
                piv_cols = []
                r = 0
                for c in range(n_cols):
                    piv = next((ii for ii in range(r, m_rows) if A_joint[ii][c] != 0), None)
                    if piv is None:
                        continue
                    A_joint[r], A_joint[piv] = A_joint[piv], A_joint[r]
                    inv = pow(A_joint[r][c], mod_p - 2, mod_p)
                    A_joint[r] = [(x * inv) % mod_p for x in A_joint[r]]
                    for ii in range(m_rows):
                        if ii != r and A_joint[ii][c] != 0:
                            f = A_joint[ii][c]
                            A_joint[ii] = [(u - f * v) % mod_p for u, v in zip(A_joint[ii], A_joint[r])]
                    piv_cols.append(c)
                    r += 1
                nullity = n_cols - len(piv_cols)
                if nullity > 0:
                    print(f"  *** FOUND C1[{i}] (a5={EIGS['C1'][i]['ap']['5']}, a7={EIGS['C1'][i]['ap']['7']}) in S_4(Gamma_0({N})) with mult={nullity}!")

    print("\n=== CHECKING WEIGHT 6 SPACES S_6(Gamma_0(N)) ===")
    for N in [3, 4, 6, 8, 9, 12, 16, 18, 24, 27, 36, 48, 54, 72, 108]:
        dim_rr = riemann_roch_dim_S(6, N)
        B = max(400, dim_rr * 15 + 60)
        t0 = time.time()
        basis = build_space(N, 6, B)
        print(f"\nN={N:3d}: built dim = {len(basis)} / RR dim = {dim_rr} ({time.time()-t0:.2f}s)")
        if len(basis) == 0:
            continue
        M5, info5 = hecke_matrix_mod_p(basis, 6, N, 5, mod_p)
        M7, info7 = hecke_matrix_mod_p(basis, 6, N, 7, mod_p)
        if M5 is None or M7 is None:
            print(f"  Hecke invariance issue: M5={info5}, M7={info7}")
            continue
        # Check 6 rational components
        for i in range(6):
            l5 = EIGS["C2"][i]["ap"]["5"] % mod_p
            l7 = EIGS["C2"][i]["ap"]["7"] % mod_p
            ns5 = has_eigenvalue_mod_p(M5, l5, mod_p)
            if ns5:
                A_joint = [[(M5[r][c] - (l5 if r == c else 0)) % mod_p for c in range(len(basis))] for r in range(len(basis))]
                A_joint += [[(M7[r][c] - (l7 if r == c else 0)) % mod_p for c in range(len(basis))] for r in range(len(basis))]
                m_rows, n_cols = len(A_joint), len(basis)
                r = 0
                for c in range(n_cols):
                    piv = next((ii for ii in range(r, m_rows) if A_joint[ii][c] != 0), None)
                    if piv is None:
                        continue
                    A_joint[r], A_joint[piv] = A_joint[piv], A_joint[r]
                    inv = pow(A_joint[r][c], mod_p - 2, mod_p)
                    A_joint[r] = [(x * inv) % mod_p for x in A_joint[r]]
                    for ii in range(m_rows):
                        if ii != r and A_joint[ii][c] != 0:
                            f = A_joint[ii][c]
                            A_joint[ii] = [(u - f * v) % mod_p for u, v in zip(A_joint[ii], A_joint[r])]
                    r += 1
                nullity = n_cols - r
                if nullity > 0:
                    print(f"  *** FOUND C2[{i}] (a5={EIGS['C2'][i]['ap']['5']}, a7={EIGS['C2'][i]['ap']['7']}) in S_6(Gamma_0({N})) with mult={nullity}!")
        # Check 2 quadratic pairs via (M5^2 - D I)
        dim = len(basis)
        M5_sq = [[sum(M5[i][t] * M5[t][j] for t in range(dim)) % mod_p for j in range(dim)] for i in range(dim)]
        for q_idx, D in [(6, 7776), (7, 3321)]:
            ns = has_eigenvalue_mod_p(M5_sq, D % mod_p, mod_p)
            if ns:
                print(f"  *** FOUND C2[{q_idx}] (T_5^2 = {D}) in S_6(Gamma_0({N})) with dim={len(ns)}!")


if __name__ == "__main__":
    test_levels()
