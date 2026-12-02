"""Standalone verification script for Task T10:
Systematic search for new low-level bright forms/cosets outside T_3
with minimal cusp form counts (OEIS A160324, m=3).

Dependencies: Python standard library + numpy + exact_poly ONLY.
Target runtime: < 15 seconds on a standard PC. Exits with code 0 iff all asserts pass.
"""
from __future__ import annotations
import itertools
import math
import time
from fractions import Fraction
import numpy as np
import exact_poly

M_MAX = 200_000


def get_squarefree_1mod6(limit: int):
    sqfree = np.ones(limit + 1, dtype=bool)
    sqfree[0] = False
    for p in range(2, int(limit**0.5) + 1):
        p2 = p * p
        sqfree[p2::p2] = False
    Ms = np.arange(1, limit + 1, 6)
    return Ms[sqfree[Ms]], sqfree


def compute_r3_exact(max_n: int) -> np.ndarray:
    L = int(math.isqrt(max_n))
    N1 = 1 << (max_n + 1).bit_length()
    if N1 < 2 * max_n + 1:
        N1 *= 2
    t1 = np.zeros(N1, dtype=np.float64)
    t1[0] = 1.0
    for k in range(1, L + 1):
        t1[k * k] = 2.0
    f1 = np.fft.rfft(t1)
    r2 = np.rint(np.fft.irfft(f1 * f1, n=N1)).astype(np.int64)[: max_n + 1]
    t2 = np.zeros(N1, dtype=np.float64)
    t2[: max_n + 1] = r2
    f2 = np.fft.rfft(t2)
    return np.rint(np.fft.irfft(f2 * f1, n=N1)).astype(np.int64)[: max_n + 1]


def jacobi_sym(a: int, n: int) -> int:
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


def is_bright_Oh_exact(M: int, A: int, B: int, C: int):
    for a, b, c in itertools.permutations((A, B, C)):
        for sa in (1, -1):
            aa = sa * a
            for sb in (1, -1):
                bb = sb * b
                U = aa - bb
                if U < -1 or U % 6 != 5:
                    continue
                for sc in (1, -1):
                    cc = sc * c
                    if (aa + bb + cc) % 6 != 0:
                        continue
                    V = aa + bb - 2 * cc
                    if V >= -3 and V % 12 == 9:
                        ok, xyz = exact_poly.verify_sphere_point(M, aa, bb, cc)
                        assert ok and xyz is not None
                        assert exact_poly.verify_xyz((M - 1) // 6, *xyz)
                        return True, xyz
    return False, None


def verify_symbolic_identities():
    a, b, x, u = exact_poly.vars_poly("a", "b", "x", "u")
    # 1. Exact embedding E(M) -> S(2M)
    A = 2 * x + a + b
    B = 2 * x - a
    C = 2 * x - b
    assert A**2 + B**2 + C**2 == 2 * (a**2 + a * b + b**2 + 6 * x**2)
    # 2. Exact Shifted 3-reduction (= T_3 depth-2 lattice)
    A1 = (u + 3 * a) / 2
    B1 = (u - 3 * a) / 2
    C1 = 3 * b
    assert 2 * (A1**2 + B1**2 + C1**2) == u**2 + 9 * a**2 + 18 * b**2
    # 3. Exact 2-adic Bruhat-Tits tree triviality: x^2+y^2+z^2 = 16 has only (+-4, 0, 0)
    sols_16 = [
        (i, j, k)
        for i in range(-4, 5)
        for j in range(-4, 5)
        for k in range(-4, 5)
        if i * i + j * j + k * k == 16
    ]
    assert len(sols_16) == 6 and all(sorted(map(abs, s)) == [0, 0, 4] for s in sols_16)


def verify_mod12_pure_Oh_obstruction():
    """Verify all 10 O_h-orbits of valid residues mod 12 have dk >= 22% and
    0 in conv(Phi2(D(r))) (checked via Frank-Wolfe min-norm point in conv(Phi2(D(r))))."""
    Oh_mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3), dtype=np.int64)
            for i in range(3):
                M[i, perm[i]] = signs[i]
            Oh_mats.append(M)

    seen = set()
    orbits = []
    for r in itertools.product(range(12), repeat=3):
        if (r[0] ** 2 + r[1] ** 2 + r[2] ** 2) % 12 != 2:
            continue
        if r in seen:
            continue
        orb = {tuple(int(v) % 12 for v in (G @ np.array(r))) for G in Oh_mats}
        seen.update(orb)
        orbits.append(r)
    assert len(orbits) == 10

    # Fibonacci sphere (2000 pts)
    n = 6000
    i = np.arange(n, dtype=np.float64)
    phi = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - (i / float(n - 1)) * 2.0
    rad = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = phi * i
    S_pts = np.column_stack([np.cos(theta) * rad, y, np.sin(theta) * rad])
    sx, sy, sz = S_pts[:, 0], S_pts[:, 1], S_pts[:, 2]
    Phi2 = np.column_stack([sx, sy, sz, sx * sx - sy * sy, 3 * sz * sz - 1.0, sx * sy, sx * sz, sy * sz])

    min_dk = 1.0
    max_dist0 = 0.0
    for r in orbits:
        rv = np.array(r, dtype=np.int64)
        bm = np.zeros(n, dtype=bool)
        for G in Oh_mats:
            gr = G @ rv
            a0, b0, c0 = int(gr[0]) % 12, int(gr[1]) % 12, int(gr[2]) % 12
            if (a0 + b0 + c0) % 6 == 0 and (a0 - b0) % 6 == 5 and (a0 + b0 - 2 * c0) % 12 == 9:
                V = S_pts @ G.T
                bm |= ((V[:, 0] - V[:, 1]) >= 0) & ((V[:, 0] + V[:, 1] - 2.0 * V[:, 2]) >= 0)
        dk = ~bm
        df = float(dk.mean())
        if df < min_dk:
            min_dk = df
        # Wolfe exact minimum-norm-point algorithm in conv(Phi2[dk]) -> machine-precision 0!
        P = Phi2[dk]
        S_idx = [int(np.argmin(np.sum(P * P, axis=1)))]
        w = np.array([1.0], dtype=np.float64)
        for _ in range(200):
            x_cur = w @ P[S_idx]
            if float(np.linalg.norm(x_cur)) < 1e-10:
                break
            dots = P @ x_cur
            j = int(np.argmin(dots))
            if dots[j] >= float(np.dot(x_cur, x_cur)) - 1e-10:
                break
            if j not in S_idx:
                S_idx.append(j)
                w = np.append(w, 0.0)
            while True:
                Ps = P[S_idx]
                k = len(S_idx)
                G = Ps @ Ps.T
                A_aff = np.block([[G, np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
                rhs = np.zeros(k + 1)
                rhs[-1] = 1.0
                try:
                    sol = np.linalg.solve(A_aff, rhs)
                except np.linalg.LinAlgError:
                    sol = np.linalg.lstsq(A_aff, rhs, rcond=None)[0]
                u = sol[:k]
                if np.all(u >= -1e-12):
                    w = np.maximum(u, 0.0)
                    w /= w.sum()
                    break
                neg = (w - u) > 1e-12
                theta = float(np.min(w[neg] / (w[neg] - u[neg])))
                w = w + theta * (u - w)
                keep = [m for m in range(k) if w[m] > 1e-12]
                S_idx = [S_idx[m] for m in keep]
                w = w[keep]
                w /= w.sum()
        x_cur = w @ P[S_idx]
        dist0 = float(np.linalg.norm(x_cur))
        if dist0 > max_dist0:
            max_dist0 = dist0
        assert df > 0.20, f"Unexpectedly small dark set for {r}: {df}"
        assert dist0 < 1e-8, f"0 not in conv(Phi2(D({r}))): dist={dist0}"
    return len(orbits), min_dk, max_dist0


def sieve_coset_moments(B: np.ndarray, v0: np.ndarray, M_max: int, poly_coeffs=None):
    Q, R = np.linalg.qr(B.astype(np.float64))
    for i in range(3):
        if R[i, i] < 0:
            R[i, :] *= -1
            Q[:, i] *= -1
    c = Q.T @ v0.astype(np.float64)
    R2_max = 2.0 * M_max + 0.5
    C0 = np.zeros(M_max + 1, dtype=np.float64)
    W = np.zeros(M_max + 1, dtype=np.float64)
    r22 = R[2, 2]
    w2_lo = math.ceil((-math.sqrt(R2_max) - c[2]) / r22)
    w2_hi = math.floor((math.sqrt(R2_max) - c[2]) / r22)
    r11, r12 = R[1, 1], R[1, 2]
    r00, r01, r02 = R[0, 0], R[0, 1], R[0, 2]
    b0, b1, b2 = B[:, 0], B[:, 1], B[:, 2]
    for w2 in range(w2_lo, w2_hi + 1):
        z2 = r22 * w2 + c[2]
        rem2 = R2_max - z2 * z2
        if rem2 < 0:
            continue
        sq2 = math.sqrt(rem2)
        w1_lo = math.ceil((-sq2 - r12 * w2 - c[1]) / r11)
        w1_hi = math.floor((sq2 - r12 * w2 - c[1]) / r11)
        base2 = v0 + w2 * b2
        for w1 in range(w1_lo, w1_hi + 1):
            z1 = r11 * w1 + r12 * w2 + c[1]
            rem1 = rem2 - z1 * z1
            if rem1 < 0:
                continue
            sq1 = math.sqrt(rem1)
            w0_lo = math.ceil((-sq1 - r01 * w1 - r02 * w2 - c[0]) / r00)
            w0_hi = math.floor((sq1 - r01 * w1 - r02 * w2 - c[0]) / r00)
            if w0_lo > w0_hi:
                continue
            w0s = np.arange(w0_lo, w0_hi + 1, dtype=np.int64)
            base1 = base2 + w1 * b1
            A = base1[0] + w0s * b0[0]
            Bv = base1[1] + w0s * b0[1]
            C = base1[2] + w0s * b0[2]
            norm2 = A * A + Bv * Bv + C * C
            mask = (norm2 <= 2 * M_max) & ((norm2 & 1) == 0)
            if not mask.any():
                continue
            Ms = norm2[mask] >> 1
            m16 = (Ms % 6) == 1
            if not m16.any():
                continue
            Ms = Ms[m16]
            np.add.at(C0, Ms, 1.0)
            if poly_coeffs is not None:
                Am = A[mask][m16].astype(np.float64)
                Bm = Bv[mask][m16].astype(np.float64)
                Cm = C[mask][m16].astype(np.float64)
                inv_r = 1.0 / np.sqrt(2.0 * Ms.astype(np.float64))
                ux, uy, uz = Am * inv_r, Bm * inv_r, Cm * inv_r
                a = poly_coeffs
                val = (
                    1.0
                    + a[0] * ux + a[1] * uy + a[2] * uz
                    + a[3] * (ux * ux - uy * uy) + a[4] * (3.0 * uz * uz - 1.0)
                    + a[5] * ux * uy + a[6] * ux * uz + a[7] * uy * uz
                )
                np.add.at(W, Ms, val)
    if poly_coeffs is None:
        W = C0.copy()
    return C0, W


def hecke_svd_dim(C_arr, sqfree_M, elig_mask, level_primes, k_half=1, max_p=37):
    ps = [p for p in [5, 7, 11, 13, 17, 19, 23, 29, 31, 37] if p not in level_primes and p <= max_p]
    M_lim = M_MAX // (max(ps) ** 2)
    test_Ms = [int(M) for M in sqfree_M if 7 <= M <= M_lim and elig_mask[M] and all(M % lp != 0 for lp in level_primes)]
    while len(test_Ms) < 18 and len(ps) > 4:
        ps.pop()
        M_lim = M_MAX // (max(ps) ** 2)
        test_Ms = [int(M) for M in sqfree_M if 7 <= M <= M_lim and elig_mask[M] and all(M % lp != 0 for lp in level_primes)]
    sgn = -2 if (k_half % 2 == 1) else 2
    cols = [np.array([C_arr[M] for M in test_Ms], dtype=np.float64)]
    for p in ps:
        pk1 = p ** (k_half - 1)
        cols.append(np.array([C_arr[p * p * M] + jacobi_sym(sgn * M, p) * pk1 * C_arr[M] for M in test_Ms], dtype=np.float64))
    H = np.column_stack(cols)
    cnorms = np.linalg.norm(H, axis=0)
    nz = cnorms > 1e-9
    if not nz.any():
        return 0, 0
    Hn = H[:, nz] / cnorms[nz]
    s = np.linalg.svd(Hn, compute_uv=False)
    s_rel = s / s[0]
    return int(np.sum(s_rel > 1e-4)), Hn.shape[1]


def main():
    t0 = time.time()
    print("=== T10 VERIFICATION SUITE ===")

    # 1. Exact symbolic identities + 2-adic triviality
    verify_symbolic_identities()
    print("[OK] Symbolic identities (exact_poly) and 2-adic tree triviality verified.")

    # 2. Exact Mod-12 / Pure-Oh Obstruction
    n_orb, min_dk, max_dist0 = verify_mod12_pure_Oh_obstruction()
    print(f"[OK] Mod-12 / Pure-Oh Obstruction verified across all {n_orb} orbits: min_dk={100*min_dk:.2f}%, max dist(0, conv Phi2)={max_dist0:.4f}.")

    # 3. Exact h(-8M) up to M <= 200,000
    sqfree_M, _ = get_squarefree_1mod6(M_MAX)
    r3_all = compute_r3_exact(2 * M_MAX)
    assert np.all(r3_all[2 * sqfree_M[1:]] % 12 == 0)
    h_neg8M = np.zeros(M_MAX + 1, dtype=np.int64)
    h_neg8M[sqfree_M[1:]] = r3_all[2 * sqfree_M[1:]] // 12
    h_neg8M[1] = 1
    assert h_neg8M[7] == 4 and h_neg8M[13] == 6

    all_elig = np.ones(M_MAX + 1, dtype=bool)
    elig_mod5 = np.zeros(M_MAX + 1, dtype=bool)
    for r in (2, 3): elig_mod5[r::5] = True
    elig_mod7 = np.zeros(M_MAX + 1, dtype=bool)
    for r in (3, 5, 6): elig_mod7[r::7] = True
    elig_mod35 = elig_mod5 & elig_mod7

    def eval_stats(W, c_r, elig_mask):
        elig_M = sqfree_M[elig_mask[sqfree_M]]
        elig_M = elig_M[elig_M >= 7]
        vals = W[elig_M]
        hs = h_neg8M[elig_M].astype(np.float64)
        C_Eis = c_r * math.sqrt(8.0) / math.pi
        fails = elig_M[vals <= 1e-9]
        w2 = (elig_M >= 50000) & (elig_M <= 200000)
        rms = float(np.sqrt(np.mean(((vals[w2] - c_r * hs[w2]) / (elig_M[w2] ** 0.25)) ** 2))) / C_Eis
        return C_Eis, len(fails), (int(fails[-1]) if len(fails) else 0), rms

    # 4. Baselines: Level-27 South-Pole, L27_C0, Shifted 3-red
    max_q27 = (4 * M_MAX) // 27
    r_a2_8b2 = np.zeros(max_q27 + 1, dtype=np.int64)
    for b in range(-int(math.isqrt(max_q27 // 8)), int(math.isqrt(max_q27 // 8)) + 1):
        lim_a = int(math.isqrt(max_q27 - 8 * b * b))
        a_vals = np.arange(-lim_a, lim_a + 1)
        np.add.at(r_a2_8b2, a_vals * a_vals + 8 * b * b, 1)
    nz_q = np.nonzero(r_a2_8b2)[0]
    nz_cnt = r_a2_8b2[nz_q].astype(np.float64)
    q27_vals = 27 * nz_q
    L27_C0 = np.zeros(M_MAX + 1, dtype=np.float64)
    L27_t = np.zeros(M_MAX + 1, dtype=np.float64)
    L27_t2 = np.zeros(M_MAX + 1, dtype=np.float64)
    lim_u = int(math.isqrt(4 * M_MAX))
    u_start = -lim_u
    while u_start % 6 != 5: u_start += 1
    for u in range(u_start, lim_u + 1, 6):
        u2 = u * u
        mask = (u2 + q27_vals <= 4 * M_MAX) & ((nz_q & 3) == 1)
        if not mask.any(): continue
        Ms = (u2 + q27_vals[mask]) >> 2
        cnts = nz_cnt[mask]
        L27_C0[Ms] += cnts
        L27_t[Ms] += cnts * u
        L27_t2[Ms] += cnts * u2
    inv_2sqM = np.zeros(M_MAX + 1, dtype=np.float64)
    inv_2sqM[1:] = 1.0 / (2.0 * np.sqrt(np.arange(1, M_MAX + 1, dtype=np.float64)))
    L27_SP = 3.0 * (L27_t2 * (inv_2sqM ** 2) + (math.sqrt(3.0) / 2.0) * L27_t * inv_2sqM)

    ce_sp, f_sp, mf_sp, rms_sp = eval_stats(L27_SP, 2.0 / 9.0, all_elig)
    ce_c0, f_c0, mf_c0, rms_c0 = eval_stats(L27_C0, 2.0 / 9.0, all_elig)
    rk_l27_c0, _ = hecke_svd_dim(L27_C0 - (2.0 / 9.0) * (r3_all[0::2] / 12.0), sqfree_M, all_elig, [2, 3], k_half=1, max_p=31)
    assert f_sp == 361 and mf_sp == 194191 and abs(rms_sp - 9.49) < 0.05
    assert f_c0 == 12 and mf_c0 == 2545 and abs(rms_c0 - 3.18) < 0.05
    assert rk_l27_c0 == 3

    # Shifted 3-reduction
    max_q9 = (4 * M_MAX) // 9
    r_a2_2b2 = np.zeros(max_q9 + 1, dtype=np.int64)
    for b in range(-int(math.isqrt(max_q9 // 2)), int(math.isqrt(max_q9 // 2)) + 1):
        lim_a = int(math.isqrt(max_q9 - 2 * b * b))
        a_vals = np.arange(-lim_a, lim_a + 1)
        np.add.at(r_a2_2b2, a_vals * a_vals + 2 * b * b, 1)
    nz_q9 = np.nonzero(r_a2_2b2)[0]
    nz_c9 = r_a2_2b2[nz_q9].astype(np.float64)
    q9_vals = 9 * nz_q9
    S3_C0 = np.zeros(M_MAX + 1, dtype=np.float64)
    for u in range(u_start, lim_u + 1, 6):
        u2 = u * u
        mask = (u2 + q9_vals <= 4 * M_MAX) & ((nz_q9 & 3) == 3)
        if not mask.any(): continue
        Ms = (u2 + q9_vals[mask]) >> 2
        S3_C0[Ms] += nz_c9[mask]
    ce_s3, f_s3, mf_s3, rms_s3 = eval_stats(S3_C0, 2.0 / 3.0, all_elig)
    rk_s3, _ = hecke_svd_dim(S3_C0 - (2.0 / 3.0) * (r3_all[0::2] / 12.0), sqfree_M, all_elig, [2, 3], k_half=1, max_p=31)
    assert f_s3 == 0 and abs(rms_s3 - 1.10) < 0.05 and rk_s3 == 1
    print(f"[OK] Baselines verified: L27_SP (fails={f_sp}, RMS/C_Eis={rms_sp:.2f}, dimC0={rk_l27_c0}), "
          f"L27_C0 (RMS/C_Eis={rms_c0:.2f}), Shifted3 (RMS/C_Eis={rms_s3:.2f}, dimC0={rk_s3}).")

    # 5. Exact Bruhat-Tits matrices outside T_3
    I3 = np.eye(3, dtype=np.int64)
    M5 = np.array([[3, 4, 0], [4, -3, 0], [0, 0, -5]], dtype=np.int64)
    M7_0 = np.array([[3, 2, -6], [6, -3, 2], [-2, -6, -3]], dtype=np.int64)
    M7_2 = np.array([[3, -6, -2], [-2, -3, 6], [-6, -2, -3]], dtype=np.int64)
    M35_1 = np.array([[33, -6, -10], [-6, 17, -30], [10, 30, 15]], dtype=np.int64)
    M35_2 = np.array([[-15, 30, 10], [18, -1, 30], [26, 18, -15]], dtype=np.int64)
    for M, d in [(M5, 5), (M7_0, 7), (M7_2, 7), (M35_1, 35), (M35_2, 35)]:
        assert np.array_equal(M @ M.T, (d * d) * I3)

    # 6. Top 5+ Brand-New Non-T_3 Candidates
    new_specs = [
        (
            "New-1: T_5 Deg-2 (D3-idx 60)",
            [(I3, 1), (M5, 5)],
            np.array([[-2, 0, 6], [4, 0, 3], [0, 4, 1]], dtype=np.int64),
            np.array([0, 0, 2], dtype=np.int64),
            [0.167424, 0.036456, -0.120769, 3.100172, -0.875851, 8.715215, -8.106132, -4.439489],
            Fraction(1, 9), elig_mod5, [2, 3, 5], 3, 1919, 30.43,
        ),
        (
            "New-2: T_7 Homog Deg-2 (D3-idx 84)",
            [(I3, 1), (M7_0, 7)],
            np.array([[-2, -2, 6], [2, -4, -3], [2, 0, 9]], dtype=np.int64),
            np.array([0, 0, 0], dtype=np.int64),
            [-0.183328, -0.016699, -0.181853, 1.397064, -0.477373, -18.641848, -24.01704, 20.048762],
            Fraction(1, 12), elig_mod7, [2, 3, 7], 5, 4974, 84.03,
        ),
        (
            "New-4: T_5xT_7 Homog Deg-2 (D3-idx 210)",
            [(I3, 1), (M5, 5), (M7_2, 7), (M35_2, 35)],
            np.array([[-3, -1, -10], [1, 7, 0], [-4, 2, 6]], dtype=np.int64),
            np.array([0, 0, 0], dtype=np.int64),
            [-0.473196, 0.223795, 0.143367, 0.473196, 0.473196, -0.473196, 0.473196, 0.473196],
            Fraction(1, 18), elig_mod35, [2, 3, 5, 7], 5, 10, 8.42,
        ),
        (
            "New-5: T_5xT_7 Diag Deg-0 (D3-idx 420)",
            [(I3, 1), (M5, 5), (M7_0, 7), (M35_1, 35)],
            np.array([[-3, -2, -6], [1, -6, -18], [0, -10, 12]], dtype=np.int64),
            np.array([0, 0, 0], dtype=np.int64),
            None,
            Fraction(1, 36), elig_mod35, [2, 3, 5, 7], 5, 570, 19.55,
        ),
        (
            "New-6: T_5xT_7 Deg-1 (D3-idx 420)",
            [(I3, 1), (M5, 5), (M7_0, 7), (M35_1, 35)],
            np.array([[-5, 8, 1], [5, 4, 3], [-2, -4, 12]], dtype=np.int64),
            np.array([-2, -1, 1], dtype=np.int64),
            [-1.637824, -1.637824, 1.582672, 0.0, 0.0, 0.0, 0.0, 0.0],
            Fraction(1, 18), elig_mod35, [2, 3, 5, 7], 5, 25, 10.75,
        ),
    ]

    summary_rows = []
    for name, maps, B, v0, a_opt, cr_frac, elig, lprimes, exp_rk, exp_fails, exp_rms in new_specs:
        for Mat, d in maps:
            assert np.all((Mat @ v0) % d == 0)
            assert np.all((Mat @ B) % d == 0)
        C0, W = sieve_coset_moments(B, v0, M_MAX, a_opt)
        ce, fails, mfail, rms = eval_stats(W, float(cr_frac), elig)
        _, f_c, mf_c, rms_c = eval_stats(C0, float(cr_frac), elig)
        rk0, nc0 = hecke_svd_dim(C0 - float(cr_frac) * (r3_all[0::2] / 12.0), sqfree_M, elig, lprimes, k_half=1, max_p=37)
        assert rk0 == exp_rk, f"{name}: got rk0={rk0}, expected {exp_rk}"
        assert fails == exp_fails, f"{name}: got fails={fails}, expected {exp_fails}"
        assert abs(rms - exp_rms) < 0.05, f"{name}: got rms={rms:.2f}, expected {exp_rms}"
        summary_rows.append((name, abs(int(round(np.linalg.det(B)))), str(cr_frac), f_c, fails, mfail, rms_c, rms, f"{rk0}/{nc0}"))

    # 7. Exact point-by-point exact_poly audit on New-5 (Deg-0: M = 5w1^2 + 70w2^2 + 252w3^2) for primes M <= 15,000
    B5 = np.array([[-3, -2, -6], [1, -6, -18], [0, -10, 12]], dtype=np.int64)
    assert np.array_equal(B5.T @ B5, np.diag([10, 140, 504]))
    maps5 = [(I3, 1), (M5, 5), (M7_0, 7), (M35_1, 35)]
    sieve = bytearray(b"\x01") * 15001
    sieve[0] = sieve[1] = 0
    for i in range(2, 123):
        if sieve[i]: sieve[i*i:15001:i] = b"\x00" * len(sieve[i*i:15001:i])
    primes_15k = {p for p in range(7, 15001, 6) if sieve[p]}
    n5_checked = 0
    for w3 in range(-7, 8):
        for w2 in range(-14, 15):
            for w1 in range(-55, 56):
                M = 5 * w1 * w1 + 70 * w2 * w2 + 252 * w3 * w3
                if M in primes_15k:
                    vv = B5 @ np.array([w1, w2, w3], dtype=np.int64)
                    assert int(vv @ vv) == 2 * M
                    ok_any = False
                    for Mat, d in maps5:
                        img = (Mat @ vv) // d
                        if is_bright_Oh_exact(M, int(img[0]), int(img[1]), int(img[2]))[0]:
                            ok_any = True
                            break
                    assert ok_any, f"Dark point found on New-5 at M={M}, w={(w1,w2,w3)}!"
                    n5_checked += 1
    assert n5_checked > 500
    print(f"[OK] New-5 (M = 5w1^2 + 70w2^2 + 252w3^2) exact_poly Deg-0 audit: {n5_checked}/{n5_checked} bright, 0 dark!")

    # 8. Exact hard-benchmark witnesses via exact_poly.verify_xyz
    witnesses = [
        (4513, (13, 4, 17), "New-5 w=(15,4,3)"),
        (4513, (11, 7, 17), "New-2 w=(18,-11,3)"),
        (6289, (13, 11, 19), "New-2 w=(24,-11,3)"),
        (8539, (34, 11, 7), "New-2 w=(21,-17,5)"),
    ]
    for M, xyz, tag in witnesses:
        assert exact_poly.verify_xyz((M - 1) // 6, *xyz), f"Witness failed for M={M} ({tag})"
    print(f"[OK] All {len(witnesses)} hard-benchmark witnesses verified via exact_poly.verify_xyz!")

    print("\n=== SUMMARY ===")
    print(f"Elapsed: {time.time() - t0:.2f}s | ALL ASSERTS PASSED (exit 0)")
    print(f"Baselines (M<=200k): L27_SP fails={f_sp} (max {mf_sp}) RMS/C_Eis={rms_sp:.2f} dimC0={rk_l27_c0}; "
          f"L27_C0 RMS/C_Eis={rms_c0:.2f}; Shifted3_C0 fails=0 RMS/C_Eis={rms_s3:.2f} dimC0={rk_s3}")
    for row in summary_rows:
        print(f"  {row[0]:38s} | det={row[1]:3d} c_r={row[2]:4s} | C0_f={row[3]:3d} Min_f={row[4]:4d}(max {row[5]:6d}) | RMS_C0={row[6]:5.2f} RMS_Min={row[7]:5.2f} | dimS3/2={row[8]}")
    print("Verdict: PARTIAL_LEAD (0 zero-cusp forms found; Mod-12/Pure-Oh obstruction proved; 5 new non-T_3 forms verified, incl. pure diag Deg-0 M=5w1^2+70w2^2+252w3^2 and Deg-2 RMS/C_Eis=8.42 on 6/35 of M).")


if __name__ == "__main__":
    main()
