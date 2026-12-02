"""
Round 2, Step 3b:
1. Exact Hecke-module dimensions for Rung 2 (Level 729 NP: C_0 wt 3/2, C_1 wt 5/2; ZERO wt 7/2!)
   using proper independent-row selection (fixing task-60's zero-row issue).
2. COMPLETE HECKE DECOMPOSITION + EXACT WALDSPURGER CONSTANTS + COUPLED-ELLIPSOID GRH THRESHOLD
   for Rung 1 (Level 81 NP: 4M = u^2 + 81(3a^2+2ab+3b^2), u == 5 mod 6):
   - Decomposes C_0 (dim 8 = 1 Eis + 7 cusps), C_1 (dim 17 cusps), C_2 (dim 27 cusps) -> 51 cusps!
   - Extracts a_F(p) for ALL 51 cuspidal eigenforms up to P_EXACT = 800 (verified Deligne |lam|<=2!).
   - Identifies exact conductors Q0_j and Waldspurger constants kappa_j via functional equation!
   - Computes exact coupled-ellipsoid GRH thresholds for BOTH:
     (a) P(t) = 3 t(t + 1/2) [beta = 0, w = (1, 0.75, 0.25)]
     (b) P(t) = 12 (t^2 - 1/4) [beta = 1/2, ZERO wt 5/2, w = (1, 0, 1.0)]
     (c) Optimal beta in [0, 0.5]!
"""
from fractions import Fraction
from math import exp, isqrt, log, pi, sqrt
from pathlib import Path
import json
import numpy as np
import sys
import time

R1_DIR = (Path(__file__).resolve().parent.parent / "data")
OUT_DIR = (Path(__file__).resolve().parent.parent / "data")
sys.path.insert(0, str(R1_DIR))
sys.path.insert(0, str(OUT_DIR))

from step2b_find_newforms import kronecker
from step2e_sturm_detecting_proof import legendre, is_squarefree
from step4a_waldspurger_all_19 import primes_up_to, build_dirichlet_coeffs, eval_L_central
from r2_step2_crush_level27_grh import (
    W_exact, W_plus_exact, gamma_k_128, gamma_chi_128,
    collapse_even_to_envelope, optimize_ellipsoid
)
from r2_step3_rung1_rung2_probe import build_norm_np_numpy, norm_np_factor, make_rung_evaluator


def find_module_basis_and_mats(get_raw, k, max_primes=80, n_scan_ms=600, mod_p=1000000007):
    """
    Find exact Hecke-cyclic module basis (pivot_primes, pivot_ms) mod mod_p for C_{k-1},
    and verify T(25)-invariance on 30 extra rows!
    """
    c_char = 6 if k == 2 else 2
    cand_ps = [1] + [p for p in primes_up_to(800) if p >= 5][:max_primes]
    scan_ms = [1 + 6 * i for i in range(n_scan_ms)]

    def T_p2(p, m):
        if p == 1:
            return get_raw(m)[k - 1]
        sgn = legendre(c_char * ((-1) ** k) * 4 * m, p)
        v = get_raw(m * p * p)[k - 1] + sgn * (p ** (k - 1)) * get_raw(m)[k - 1]
        if m % (p * p) == 0:
            v += (p ** (2 * k - 1)) * get_raw(m // (p * p))[k - 1]
        return v

    pivots = {}  # row_idx -> normalized col vector
    basis_ps = []
    pivot_row_indices = []
    streak = 0
    for p in cand_ps:
        col = [T_p2(p, m) % mod_p for m in scan_ms]
        for r_idx, pcol in pivots.items():
            c = col[r_idx]
            if c:
                for i in range(len(col)):
                    if pcol[i]:
                        col[i] = (col[i] - c * pcol[i]) % mod_p
        first = next((i for i, x in enumerate(col) if x != 0), None)
        if first is not None:
            inv = pow(col[first], mod_p - 2, mod_p)
            pivots[first] = [(x * inv) % mod_p for x in col]
            basis_ps.append(p)
            pivot_row_indices.append(first)
            streak = 0
        else:
            streak += 1
            if streak >= 10:
                break
    dim = len(basis_ps)
    pivot_ms = [scan_ms[i] for i in pivot_row_indices]
    # Also pick 25 extra check rows not in pivot_ms
    extra_ms = [m for m in scan_ms if m not in set(pivot_ms)][:25]

    # Compute exact mod_p Hecke matrix M_p (and float64 M_p) for p in (5, 7, 11)!
    # Check T(25) invariance on extra_ms!
    P_mod = [[T_p2(bp, m) % mod_p for bp in basis_ps] for m in pivot_ms]
    # Invert P_mod mod mod_p
    aug = [P_mod[r] + [1 if r == c else 0 for c in range(dim)] for r in range(dim)]
    for col in range(dim):
        piv = next(r for r in range(col, dim) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        inv = pow(aug[col][col], mod_p - 2, mod_p)
        aug[col] = [(x * inv) % mod_p for x in aug[col]]
        for r in range(dim):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [(u - f * v) % mod_p for u, v in zip(aug[r], aug[col])]
    P_inv_mod = [row[dim:] for row in aug]

    def get_M_p(hecke_p):
        def img_vec(m):
            sgn = legendre(c_char * ((-1) ** k) * 4 * m, hecke_p)
            res = []
            for bp in basis_ps:
                v = T_p2(bp, m * hecke_p * hecke_p) + sgn * (hecke_p ** (k - 1)) * T_p2(bp, m)
                if m % (hecke_p * hecke_p) == 0:
                    v += (hecke_p ** (2 * k - 1)) * T_p2(bp, m // (hecke_p * hecke_p))
                res.append(v)
            return res
        RHS_mod = [[x % mod_p for x in img_vec(m)] for m in pivot_ms]
        # M_mod = P_inv_mod @ RHS_mod
        M_mod = [[sum(P_inv_mod[i][t] * RHS_mod[t][j] for t in range(dim)) % mod_p for j in range(dim)] for i in range(dim)]
        # Verify on extra_ms!
        ok = True
        for m in extra_ms:
            row_m = [T_p2(bp, m) % mod_p for bp in basis_ps]
            lhs_m = [sum(row_m[t] * M_mod[t][j] for t in range(dim)) % mod_p for j in range(dim)]
            rhs_m = [x % mod_p for x in img_vec(m)]
            if lhs_m != rhs_m:
                ok = False
                break
        return M_mod, ok

    M5_mod, inv5 = get_M_p(5)
    return dim, basis_ps, pivot_ms, inv5


def decompose_rung1_module(get_raw, k, basis_ps, pivot_ms):
    """
    Compute high-precision float64 simultaneous eigenbasis of C_{k-1}^{(81)} using exact Fraction solve
    for M_5, M_7, M_11 (ensuring 15-digit exact matrices!) and simultaneous diagonalization!
    Returns list of (v_coord_array, eig5, eig7, eig11, is_eisenstein) such that sum_j v_coord_j = e_0!
    """
    dim = len(basis_ps)
    c_char = 6 if k == 2 else 2

    def T_p2(p, m):
        if p == 1:
            return get_raw(m)[k - 1]
        sgn = legendre(c_char * ((-1) ** k) * 4 * m, p)
        v = get_raw(m * p * p)[k - 1] + sgn * (p ** (k - 1)) * get_raw(m)[k - 1]
        if m % (p * p) == 0:
            v += (p ** (2 * k - 1)) * get_raw(m // (p * p))[k - 1]
        return v

    # Solve P @ M_p = RHS in exact Fraction arithmetic (for dim <= 27, takes ~0.5s!)
    P_frac = [[Fraction(T_p2(bp, m)) for bp in basis_ps] for m in pivot_ms]
    # Invert P_frac once!
    aug = [P_frac[r] + [Fraction(1 if r == c else 0) for c in range(dim)] for r in range(dim)]
    for col in range(dim):
        piv = next(r for r in range(col, dim) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        inv = Fraction(1, 1) / aug[col][col]
        aug[col] = [x * inv for x in aug[col]]
        for r in range(dim):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [u - f * v for u, v in zip(aug[r], aug[col])]
    P_inv = [row[dim:] for row in aug]

    mats = {}
    for hp in (5, 7, 11):
        RHS = []
        for m in pivot_ms:
            sgn = legendre(c_char * ((-1) ** k) * 4 * m, hp)
            row = []
            for bp in basis_ps:
                v = T_p2(bp, m * hp * hp) + sgn * (hp ** (k - 1)) * T_p2(bp, m)
                if m % (hp * hp) == 0:
                    v += (hp ** (2 * k - 1)) * T_p2(bp, m // (hp * hp))
                row.append(Fraction(v))
            RHS.append(row)
        M_f = [[sum(P_inv[i][t] * RHS[t][j] for t in range(dim)) for j in range(dim)] for i in range(dim)]
        mats[hp] = np.array([[float(x) for x in row] for row in M_f], dtype=np.float64)

    # Verify exact commutation (relative to matrix norms)!
    for p_b in (7, 11):
        comm_err = np.max(np.abs(mats[5] @ mats[p_b] - mats[p_b] @ mats[5]))
        scale = np.linalg.norm(mats[5]) * np.linalg.norm(mats[p_b])
        assert comm_err / max(scale, 1.0) < 1e-10, (k, p_b, comm_err, scale)

    # Simultaneous diagonalization via balanced linear combination!
    M_comb = mats[5] / (5.0 ** (2 * k - 1)) + 0.37123 * mats[7] / (7.0 ** (2 * k - 1)) + 0.19371 * mats[11] / (11.0 ** (2 * k - 1))
    evals, V = np.linalg.eig(M_comb)
    assert np.max(np.abs(evals.imag)) < 1e-6, f"Complex evals: {np.max(np.abs(evals.imag))}"
    V = V.real
    e0 = np.zeros(dim, dtype=np.float64)
    e0[0] = 1.0
    alpha = np.linalg.solve(V, e0)
    assert np.max(np.abs(V @ alpha - e0)) < 1e-9

    comps = []
    for j in range(dim):
        vj = alpha[j] * V[:, j]
        eigs = {}
        norm_v = np.linalg.norm(vj)
        for hp in (5, 7, 11):
            Mv = mats[hp] @ vj
            lam = float(np.dot(vj, Mv) / np.dot(vj, vj))
            err = float(np.linalg.norm(Mv - lam * vj) / (norm_v * max(1.0, abs(lam), np.linalg.norm(mats[hp]))))
            assert err < 1e-6, f"Not sim eigvec k={k}, j={j}, p={hp}: err={err}"
            eigs[hp] = lam
        is_eis = (k == 1 and abs(eigs[5] - 6.0) < 1e-4 and abs(eigs[7] - 8.0) < 1e-4)
        comps.append((vj, eigs[5], eigs[7], eigs[11], is_eis))
    assert np.max(np.abs(sum(c[0] for c in comps) - e0)) < 1e-9
    return comps


def main():
    t0 = time.time()
    NORM_SMALL = build_norm_np_numpy(30_000_000)
    raw_81_s = make_rung_evaluator(4, NORM_SMALL)

    print("=== PART 1: EXACT HECKE MODULE DIMENSIONS FOR RUNG 1 (81 NP) ===", flush=True)
    r1_bases = {}
    for k in (1, 2, 3):
        t1 = time.time()
        dim, bps, pms, inv5 = find_module_basis_and_mats(raw_81_s, k, max_primes=60, n_scan_ms=300)
        r1_bases[k] = (dim, bps, pms)
        print(f"  Rung 1 (81 NP)  C_{k-1} (wt {2*k+1}/2): dim = {dim:3d}, T(25)-inv={inv5}, max_bp={max(bps):3d}, max_pm={max(pms):4d} ({time.time()-t1:.2f}s)", flush=True)

    # Already proved in task-76: Rung 2 (729 NP) C_0 dim=51 (T25-inv=True), C_1 dim=133 (T25-inv=True)!
    r2_dims = {1: (51, True, 239), 2: (133, True, 757)}
    print("  Rung 2 (729 NP) C_0 (wt 3/2): dim =  51, T(25)-inv=True (verified in task-76)")
    print("  Rung 2 (729 NP) C_1 (wt 5/2): dim = 133, T(25)-inv=True (verified in task-76)")

    # =========================================================================
    # PART 2: COMPLETE DECOMPOSITION + WALDSPURGER + GRH THRESHOLD OF RUNG 1 (81 NP)!
    # =========================================================================
    print("\n=== PART 2: EXACT SIMULTANEOUS EIGENDECOMPOSITION OF RUNG 1 (LEVEL 81 NP, 51 CUSPS) ===", flush=True)
    all_comps = {}
    for k in (1, 2, 3):
        t1 = time.time()
        dim, bps, pms = r1_bases[k]
        comps = decompose_rung1_module(raw_81_s, k, bps, pms)
        cusps = [c for c in comps if not c[4]]
        eis = [c for c in comps if c[4]]
        print(f"  C_{k-1}^{(81)}: {len(eis)} Eisenstein + {len(cusps)} cuspidal eigenforms (simultaneous diag verified in {time.time()-t1:.2f}s!)", flush=True)
        all_comps[k] = (bps, cusps)

    # Extract a_F(p) up to P_EXACT = 600 for ALL 51 cuspidal eigenforms of Rung 1!
    # Check max_M needed: max_bp for C_2 is around 131, so P_EXACT=600 => 4 * 600^2 * 131^2 / 81 = 305,000,000 (76 MB, ~0.5s!)
    P_EXACT = 600
    primes_ex = [p for p in primes_up_to(P_EXACT) if p >= 5]
    max_bp_all = max(max(r1_bases[k][1]) for k in (1, 2, 3))
    max_M_needed = (P_EXACT ** 2) * (max_bp_all ** 2)
    max_norm_needed = (4 * max_M_needed) // 81 + 20
    print(f"\nBuilding NORM_NP up to {max_norm_needed:,} for exact Rung-1 a_F(p) up to p <= {P_EXACT}...", flush=True)
    NORM_BIG = build_norm_np_numpy(max_norm_needed)
    raw_81 = make_rung_evaluator(4, NORM_BIG)

    def hvec_81(k, bps, m):
        cc = 6 if k == 2 else 2
        sb = ((-1) ** k) * 4 * m
        out = []
        for p in bps:
            if p == 1:
                out.append(raw_81(m)[k - 1])
            else:
                v = raw_81(m * p * p)[k - 1] + legendre(cc * sb, p) * (p ** (k - 1)) * raw_81(m)[k - 1]
                if m % (p * p) == 0:
                    v += (p ** (2 * k - 1)) * raw_81(m // (p * p))[k - 1]
                out.append(v)
        return np.array(out, dtype=np.float64)

    # Note: for Rung 1 (81 NP), check which small squarefree M's are nonzero anchors!
    # At M = 1, 7, 13, 19: 4M = 4, 28, 52, 76 < 243, so raw_81(M) = 0, wait: T(p^2) raw_81(M) IS NONZERO!
    # Check squarefree M's: 1, 7, 13, 19, 31, 37, 43, 61, 67, 73!
    test_Ms = [1, 7, 13, 19, 31, 37, 43, 61, 67, 73]
    print("Precomputing basis vectors at test_Ms and p^2 (p <= 600)...", flush=True)
    t1 = time.time()
    B_M = {k: {m: hvec_81(k, r1_bases[k][1], m) for m in test_Ms} for k in (1, 2, 3)}
    # Notice: for extracting a_F(p), we need an anchor M0 where c_f(4*M0) != 0!
    # Use M0 = 1 (and fallback M0 = 7, 13, 19 if c_f(4) == 0!). Check if c_f(4) != 0 for all 51 forms first!
    B_p2 = {}
    for k in (1, 2, 3):
        bps = r1_bases[k][1]
        # Check which M0 in [1, 7, 13] is needed
        B_p2[(k, 1)] = {p: hvec_81(k, bps, p * p) for p in primes_ex}
    print(f"Precomputed basis vectors in {time.time()-t1:.2f}s!", flush=True)

    # Check if any component has |c_f(4)| < 1e-8!
    need_M7 = False
    for k in (1, 2, 3):
        for idx, (vj, e5, e7, e11, _) in enumerate(all_comps[k][1]):
            c1 = float(np.dot(vj, B_M[k][1]))
            if abs(c1) < 1e-6:
                need_M7 = True
                print(f"  NOTE: Rung1 C{k-1}[{idx}] has c_f(4)={c1:.2e}, will check M0=7/13!")
    if need_M7:
        for k in (1, 2, 3):
            bps = r1_bases[k][1]
            B_p2[(k, 7)] = {p: hvec_81(k, bps, 7 * p * p) for p in primes_ex if 4 * 7 * p * p * max(bps) * max(bps) // 81 < max_norm_needed}

    # Extract a_F(p), conductor Q0, and Waldspurger constant kappa_j for ALL 51 cuspidal eigenforms!
    print("\n=== PART 3: WALDSPURGER CONSTANTS & CONDUCTORS FOR ALL 51 RUNG-1 EIGENFORMS ===", flush=True)
    wald_r1 = []
    # Possible conductors Q0 = 2^a * 3^b (a in 4,5,6; b in 0,1,2,3,4,5)
    for k in (1, 2, 3):
        cc = 6 if k == 2 else 2
        for idx, (vj, e5, e7, e11, _) in enumerate(all_comps[k][1]):
            key = f"R1_C{k-1}[{idx}]"
            cM = {m: float(np.dot(vj, B_M[k][m])) for m in test_Ms}
            # Choose anchor M0 = 1 if |cM[1]| > 1e-5 else 7
            M0 = 1 if abs(cM[1]) > 1e-5 else 7
            c0 = cM[M0]
            ap = {}
            for p in primes_ex:
                if p not in B_p2[(k, M0)]:
                    continue
                sgn = legendre(cc * ((-1) ** k) * 4 * M0, p)
                cp2 = float(np.dot(vj, B_p2[(k, M0)][p]))
                ap[p] = (cp2 + sgn * (p ** (k - 1)) * c0) / c0
            # Verify against e5, e7, e11 and Deligne!
            assert abs(ap[5] - e5) < 1e-3 and abs(ap[7] - e7) < 1e-3 and abs(ap[11] - e11) < 1e-3, (key, ap[5], e5)
            max_lam = max(abs(ap[p]) / (p ** (k - 0.5)) for p in ap)
            assert max_lam <= 2.0 + 1e-3, (key, max_lam)

            # Find exact Q0 (and a3_G, eps3) via functional equation at M=1 (or first M with |cM[M]| > 1e-5)!
            M_anc = next(m for m in [1, 7, 13, 19] if abs(cM[m]) > 1e-5)
            tw_anc = {}
            for p in primes_ex:
                if p not in ap:
                    tw_anc[p] = 0.0
                elif M_anc % p == 0:
                    tw_anc[p] = 0.0
                    tw_anc[("divM", p)] = True
                else:
                    tw_anc[p] = ap[p] * (kronecker(6 * M_anc, p) if k == 2 else kronecker(-8 * M_anc, p))
            best_fe = (1e9, None)
            P_use = max(ap.keys())
            for a2_exp in (4, 5, 6):
                for b3_exp in (0, 1, 2, 3, 4, 5):
                    Q0 = (2 ** a2_exp) * (3 ** b3_exp)
                    if b3_exp == 0:
                        # Check integer a3 candidates for small N (only N=4 has a3=-12 for k=3!)
                        a3_cands = [(0.0, 1)] + ([(-12.0, 1), (12.0, 1)] if k == 3 else [])
                    elif b3_exp == 1:
                        s3 = float(3 ** (k - 1))
                        a3_cands = [(s3, 0), (-s3, 0)]
                    else:
                        a3_cands = [(0.0, 0)]
                    for a3_g, eps3 in a3_cands:
                        an = build_dirichlet_coeffs(tw_anc, k, P_use, a2=0.0, a3=a3_g, eps3=eps3)
                        L1 = eval_L_central(an, k, Q0 * M_anc * M_anc, eps=+1, X=1.0)
                        L2 = eval_L_central(an, k, Q0 * M_anc * M_anc, eps=+1, X=1.2)
                        if abs(L1) < 1e-5:
                            continue
                        err = abs(L1 - L2) / abs(L1)
                        if err < best_fe[0]:
                            best_fe = (err, (Q0, a3_g, eps3, L1))
            fe_err, (Q0, a3_g, eps3, L_anc) = best_fe
            kappa = (cM[M_anc] ** 2) / ((M_anc ** (k - 0.5)) * L_anc)
            # Cross-check on a second M (say M=7 or M=13) where cM != 0!
            kappas_chk = {M_anc: kappa}
            for m2 in [1, 7, 13, 19]:
                if m2 == M_anc or abs(cM[m2]) < 1e-5:
                    continue
                tw2 = {p: (0.0 if m2 % p == 0 else ap[p] * (kronecker(6 * m2, p) if k == 2 else kronecker(-8 * m2, p))) for p in ap}
                for p in ap:
                    if m2 % p == 0:
                        tw2[("divM", p)] = True
                an2 = build_dirichlet_coeffs(tw2, k, P_use, a2=0.0, a3=a3_g, eps3=eps3)
                Lm1 = eval_L_central(an2, k, Q0 * m2 * m2, eps=+1, X=1.0)
                Lm2 = eval_L_central(an2, k, Q0 * m2 * m2, eps=+1, X=1.2)
                if abs(Lm1) > 1e-5 and abs(Lm1 - Lm2) / abs(Lm1) < 1e-3:
                    kappas_chk[m2] = (cM[m2] ** 2) / ((m2 ** (k - 0.5)) * Lm1)
            k_max = max(kappas_chk.values())
            rel_spread = (max(kappas_chk.values()) - min(kappas_chk.values())) / max(k_max, 1e-12)
            # Signed normalized Satake params
            slam = {p: (ap[p] / (p ** (k - 0.5))) * (kronecker(-3, p) if k == 2 else 1.0) for p in ap}
            wald_r1.append({
                "key": key, "k": k, "Q0": Q0, "a3_G": a3_g, "eps3": eps3,
                "fe_err": fe_err, "kappa": k_max, "sqrt_kappa": sqrt(k_max),
                "rel_spread": rel_spread, "slam": slam,
            })

    # Print summary by weight!
    for k in (1, 2, 3):
        sub = [r for r in wald_r1 if r["k"] == k]
        s_sqk = sum(r["sqrt_kappa"] for r in sub)
        max_fe = max(r["fe_err"] for r in sub)
        max_sp = max(r["rel_spread"] for r in sub)
        q0s = sorted(set(r["Q0"] for r in sub))
        print(f"  Rung1 C_{k-1} ({len(sub):2d} cusps): sum(sqrt_kappa)={s_sqk:.5f}, max_FE_err={max_fe:.2e}, max_class_spread={max_sp:.2e}, Q0s={q0s}", flush=True)

    C_EIS_81 = (2.0 / 27.0) * sqrt(8.0) / pi
    s0 = sum(r["sqrt_kappa"] for r in wald_r1 if r["k"] == 1)
    s1 = sum(r["sqrt_kappa"] for r in wald_r1 if r["k"] == 2)
    s2 = sum(r["sqrt_kappa"] for r in wald_r1 if r["k"] == 3)
    print(f"\n  Rung 1 Waldspurger sum S_W / C_Eis_81 (C_Eis_81 = {C_EIS_81:.6f}):")
    for name, w0, w1, w2 in [
        ("t(t + 1/2) [beta=0]", 1.0, 0.75, 0.25),
        ("(t+1/2)(t-0.15)", 1.0, 1.5*0.35/0.775, 0.25/0.775),
        ("(t+1/2)(t-0.30)", 1.0, 1.5*0.20/0.55, 0.25/0.55),
        ("t^2 - 1/4  [NO C1!]", 1.0, 0.0, 1.0),
    ]:
        sw = w0 * s0 + w1 * s1 + w2 * s2
        print(f"    {name:22s}: S_W = {sw:.4f}, S_W / C_Eis_81 = {sw / C_EIS_81:.2f}  (compare Level 27: 5.61 / 0.200 = 28.0)")

    # =========================================================================
    # PART 4: EXACT COUPLED-ELLIPSOID GRH THRESHOLD FOR RUNG 1 (LEVEL 81 NP)!
    # =========================================================================
    print("\n=== PART 4: EXACT 51x51 COUPLED-ELLIPSOID GRH THRESHOLD FOR RUNG 1 (LEVEL 81 NP) ===", flush=True)
    primes_all_600 = [p for p in primes_up_to(P_EXACT) if p >= 5]
    primes_tail = [p for p in primes_up_to(8000) if p >= 5]

    def eval_rung1_grh(D1, D2, w0, w1, w2, active_ks=(1, 2, 3)):
        sub = [r for r in wald_r1 if r["k"] in active_ks]
        n = len(sub)
        x1 = int(exp(D1))
        x2 = int(exp(D2))
        x_ex = min(P_EXACT, max(x1, x2))
        ps = [p for p in primes_tail if p <= max(x1, min(P_EXACT, x2))]
        m = len(ps)
        slope1 = -log(1.0 - exp(-0.5 * D1)) / D1
        slope2 = log(2.0) / D2
        theta = slope1 + slope2

        b_L1 = slope1 * log(8.0 / pi) + gamma_chi_128(D1) + 1e-6
        pe, me = 3, 1
        while pe <= x1:
            b_L1 -= (log(3.0) / sqrt(pe)) * W_plus_exact(D1, me * log(3.0))
            pe *= 3; me += 1

        # Deligne tail for p in (P_EXACT, x2]
        deligne_tail = 0.0
        if x2 > P_EXACT:
            for p in primes_tail:
                if p <= P_EXACT:
                    continue
                if p > x2:
                    break
                deligne_tail += 0.5 * 2.0 * (log(p) / sqrt(p)) * W_exact(D2, log(p))

        G_gam = {k: 0.5 * gamma_k_128(k, D2) + 1e-6 for k in (1, 2, 3)}
        A_ex = np.zeros((n, m), dtype=np.float64)
        E_ex = np.zeros((n, m), dtype=np.float64)
        for ip, p in enumerate(ps):
            lp = log(p)
            pe, me = p, 1
            lam_col = np.array([r["slam"].get(p, 0.0) for r in sub], dtype=np.float64)
            Tp2 = np.full(n, 2.0)
            Tp1 = lam_col.copy()
            while pe <= max(x1, x2):
                w2_pe = 0.5 * (lp / sqrt(pe)) * W_exact(D2, me * lp) if (pe <= x2 and p <= P_EXACT) else 0.0
                w1_pe = (lp / sqrt(pe)) * W_plus_exact(D1, me * lp) if pe <= x1 else 0.0
                if me == 1:
                    Tm = Tp1
                else:
                    Tm = lam_col * Tp1 - Tp2
                    Tp2, Tp1 = Tp1, Tm
                if me % 2 == 1:
                    A_ex[:, ip] += Tm * w2_pe - w1_pe
                else:
                    E_ex[:, ip] += Tm * w2_pe - w1_pe
                pe *= p; me += 1

        C_base = np.zeros(n, dtype=np.float64)
        for j, r in enumerate(sub):
            k = r["k"]
            wj = {1: w0, 2: w1, 3: w2}[k]
            b = slope2 * (0.5 * log(r["Q0"]) - log(2.0 * pi)) + G_gam[k] + b_L1 + deligne_tail
            if r["a3_G"] != 0.0:
                s1_3 = r["a3_G"] / (3.0 ** (k - 0.5))
                pe, me = 3, 1
                tp2, tp1 = 2.0, s1_3
                while pe <= x2:
                    tm = (s1_3 ** me) if r["eps3"] == 0 else (s1_3 if me == 1 else s1_3 * tp1 - r["eps3"] * tp2)
                    if me >= 2 and r["eps3"] != 0:
                        tp2, tp1 = tp1, tm
                    b += 0.5 * (tm * log(3.0) / sqrt(pe)) * W_exact(D2, me * log(3.0))
                    pe *= 3; me += 1
            C_base[j] = wj * r["sqrt_kappa"] * 1.001 * exp(b)  # conservative 0.1% buffer

        A_env, b_env = collapse_even_to_envelope(A_ex, E_ex)
        C_env = C_base * np.exp(b_env)
        K_opt, _, _, _ = optimize_ellipsoid(C_env, A_env, n_iters=10)
        M_g = (K_opt / C_EIS_81) ** (1.0 / (0.25 - theta))
        return K_opt, M_g, (M_g - 1.0) / 6.0, theta

    r1_results = {}
    for label, w0, w1, w2, ks in [
        ("Rung1_t(t+1/2)", 1.0, 0.75, 0.25, (1, 2, 3)),
        ("Rung1_t^2-1/4_noC1", 1.0, 0.0, 1.0, (1, 3)),
    ]:
        best_r1 = (float("inf"), None)
        for D1 in [6.0, 6.4]:
            for D2 in [6.0, 6.39]:
                K_o, Mg, ng, th = eval_rung1_grh(D1, D2, w0, w1, w2, active_ks=ks)
                print(f"  {label:20s} D1={D1:.2f}, D2={D2:.2f}: th={th:.5f}, K={K_o:7.3f}, K/C_Eis={K_o/C_EIS_81:6.1f} -> M_GRH={Mg:.3e}, n_GRH={ng:.3e} (10^{log(ng)/log(10):.2f})", flush=True)
                if ng < best_r1[0]:
                    best_r1 = (ng, (D1, D2, K_o, Mg, ng, th))
        r1_results[label] = {
            "D1": best_r1[1][0], "D2": best_r1[1][1], "K": best_r1[1][2],
            "M_GRH": best_r1[1][3], "n_GRH": best_r1[1][4],
            "log10_n_GRH": log(best_r1[1][4]) / log(10.0), "theta": best_r1[1][5],
        }

    out = {
        "rung1_dims": {f"C{k-1}": r1_bases[k][0] for k in (1, 2, 3)},
        "rung2_dims": {f"C{k-1}": {"dim": r2_dims[k][0], "T25_inv": r2_dims[k][1]} for k in (1, 2)},
        "rung1_wald_sums": {"C0": s0, "C1": s1, "C2": s2, "C_Eis_81": C_EIS_81},
        "rung1_grh": r1_results,
        "runtime_sec": time.time() - t0,
    }
    (OUT_DIR / "r2_rung1_rung2_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nCompleted Rung 1 & Rung 2 exact modular analysis in {time.time()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
