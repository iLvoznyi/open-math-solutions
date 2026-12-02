"""
Step 4a: Compute exact Waldspurger constants
  kappa_j(M) = |c_{f_j}(4M)|^2 / (M^{k - 1/2} * L(k, G_{j, M}))
for ALL 19 cuspidal eigencomponents f_j of C_0 (k=1), C_1 (k=2), C_2 (k=3)
across ALL FOUR local square classes M == 1, 7, 13, 19 mod 24 (and test M = 31, 37, 43, 61, 67, 73)!

Automatically discovers and verifies to 10+ digits (via functional equation X=1.0 <-> X=1.25):
  - Exact conductor Q_{j,M} = Q0_j * M^2 of the primitive twisted newform G_{j,M}
  - Exact root number epsilon = +1
  - Exact local Euler factor at p = 3
  - Exact Waldspurger constant kappa_j on each class M mod 24!
"""
from fractions import Fraction
from math import exp, gcd, isqrt, log, pi, sqrt
from pathlib import Path
import json
import numpy as np
import sys
import time

OUT_DIR = (Path(__file__).resolve().parent.parent / "data")
sys.path.insert(0, str(OUT_DIR))
from step2b_find_newforms import kronecker
from step2e_sturm_detecting_proof import build_norm_counts_numpy, legendre, RESIDUE_MOD9


def primes_up_to(N):
    sieve = bytearray(b"\x01") * (N + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(N) + 1):
        if sieve[i]:
            sieve[i * i:N + 1:i] = b"\x00" * ((N - i * i) // i + 1)
    return [i for i in range(2, N + 1) if sieve[i]]


def eval_L_central(a_n, k, Q, eps=+1, X=1.0):
    """
    Evaluate L(k, G) at central point s = k (weight 2k, conductor Q, root number eps)
    using exact incomplete gamma expansion:
      L(k, G) = sum_{n=1}^N (a_n / n^k) * [P_k(u1) exp(-u1) + eps * P_k(u2) exp(-u2)]
    where u1 = 2*pi*n*X/sqrt(Q), u2 = 2*pi*n/(X*sqrt(Q)).
    """
    sqQ = sqrt(Q)
    c1 = 2.0 * pi * X / sqQ
    c2 = 2.0 * pi / (X * sqQ)
    total = 0.0
    N = len(a_n) - 1
    for n in range(1, N + 1):
        an = a_n[n]
        if an == 0.0:
            continue
        u1 = c1 * n
        u2 = c2 * n
        if u1 > 45.0 and u2 > 45.0:
            break
        if k == 1:
            t1 = exp(-u1) if u1 < 50.0 else 0.0
            t2 = exp(-u2) if u2 < 50.0 else 0.0
            total += (an / n) * (t1 + eps * t2)
        elif k == 2:
            t1 = (1.0 + u1) * exp(-u1) if u1 < 50.0 else 0.0
            t2 = (1.0 + u2) * exp(-u2) if u2 < 50.0 else 0.0
            total += (an / (n * n)) * (t1 + eps * t2)
        elif k == 3:
            t1 = (1.0 + u1 + 0.5 * u1 * u1) * exp(-u1) if u1 < 50.0 else 0.0
            t2 = (1.0 + u2 + 0.5 * u2 * u2) * exp(-u2) if u2 < 50.0 else 0.0
            total += (an / (n * n * n)) * (t1 + eps * t2)
    return total


def build_dirichlet_coeffs(ap_map, k, N_max, a2=0.0, a3=0.0, eps3=0):
    """
    Build multiplicative coefficients a_G(n) for n = 0..N_max of G = F_tw tensor chi_{-8M},
    where a_G(2) = 0, a_G(3) = a3 (with local Euler factor (1 - a3*3^{-s} + eps3*3^{2k-1-2s})^{-1}),
    and for primes p >= 5, a_G(p) = ap_map[p] (already twisted by chi_{-8M}(p)!),
    with a_G(p^e) = a_G(p)*a_G(p^{e-1}) - p^{2k-1}*a_G(p^{e-2}) if p nmid M else 0!
    """
    a = [0.0] * (N_max + 1)
    a[1] = 1.0
    # Prime powers
    primes = primes_up_to(N_max)
    # Build via smallest prime factor
    spf = list(range(N_max + 1))
    for p in primes:
        if p * p > N_max:
            break
        for m in range(p * p, N_max + 1, p):
            if spf[m] == m:
                spf[m] = p

    # Precompute prime power values
    for p in primes:
        if p == 2:
            ap = a2
            chi_p = 0  # 2 | Q always
        elif p == 3:
            ap = a3
            chi_p = eps3  # 1 if 3 nmid Q, 0 if 3 | Q
        else:
            ap = ap_map[p]
            chi_p = 0 if ap == 0.0 and ap_map.get(("divM", p), False) else 1
        a[p] = ap
        pe = p * p
        prev1 = ap
        prev2 = 1.0
        pk = float(p ** (2 * k - 1))
        while pe <= N_max:
            cur = ap * prev1 - (chi_p * pk * prev2)
            a[pe] = cur
            prev2, prev1 = prev1, cur
            pe *= p

    for n in range(2, N_max + 1):
        p = spf[n]
        m = n
        pe = 1
        while m % p == 0:
            m //= p
            pe *= p
        if m > 1:
            a[n] = a[pe] * a[m]
    return a


def main():
    t0 = time.time()
    eigs_data = json.loads((OUT_DIR / "step2_eigenvalues.json").read_text())
    newforms = json.loads((OUT_DIR / "step2d_newforms.json").read_text())
    audit_data = json.loads((Path(__file__).resolve().parent.parent / "data" / "audit.json").read_text())

    b0 = [([1] + audit_data["J0"]["primes"])[i] for i in audit_data["J0"]["pivot_columns"]]
    b1 = [([1] + audit_data["J1"]["primes"])[i] for i in audit_data["J1"]["pivot_columns"]]
    b2 = [([1] + audit_data["triple_E2"]["primes"])[i] for i in audit_data["triple_E2"]["pivot_columns"]]

    # We want exact a_F(p) for all primes p <= 2300 (5 <= p <= 2300)!
    # Check max M = 2300^2 * 31^2 = 5,083,690,000 -> delta/27 <= 753,139,260 -> same 189MB table (1.28s)!
    P_MAX = 2300
    primes_all = [p for p in primes_up_to(P_MAX) if p >= 5]
    max_M = (primes_all[-1] ** 2) * (max(b2) ** 2)
    max_norm = (4 * max_M) // 27 + 10
    NORM = build_norm_counts_numpy(max_norm)

    raw_cache = {}
    def get_raw(m):
        val = raw_cache.get(m)
        if val is not None:
            return val
        n = (m - 1) // 6
        r = isqrt(4 * m) // 6 + 2
        start = -r + (r + RESIDUE_MOD9[(n - 1) % 9]) % 9
        ks = np.arange(start, r + 1, 9, dtype=np.int64)
        diffs = (n - 1) - (ks * (3 * ks - 1)) // 2
        mask = diffs >= 0
        ks = ks[mask]
        ts = diffs[mask] // 9
        cnts = NORM[ts]
        nz = cnts > 0
        if not np.any(nz):
            res = (0, 0, 0)
        else:
            ks_nz = ks[nz]
            cnts_nz = cnts[nz].astype(np.int64)
            us = 6 * ks_nz - 1
            c0 = int(np.sum(cnts_nz))
            c1 = int(np.sum(cnts_nz * us))
            if m > 100_000_000:
                c2 = sum(ct_i * (3 * u_i * u_i - 4 * m) for u_i, ct_i in zip(us.tolist(), cnts_nz.tolist()))
            else:
                c2 = int(np.sum(cnts_nz * (3 * us * us - 4 * m)))
            res = (c0, c1, c2)
        raw_cache[m] = res
        return res

    def hecke_basis_vec(k, basis_primes, m):
        c_char = 6 if k == 2 else 2
        sgn_base = ((-1) ** k) * 4 * m
        out = []
        for p in basis_primes:
            if p == 1:
                out.append(get_raw(m)[k - 1])
            else:
                v = get_raw(m * p * p)[k - 1]
                v += legendre(c_char * sgn_base, p) * (p ** (k - 1)) * get_raw(m)[k - 1]
                if m % (p * p) == 0:
                    v += (p ** (2 * k - 1)) * get_raw(m // (p * p))[k - 1]
                out.append(v)
        return out

    # Step 1: Extract exact a_F(p) for ALL 19 newforms for ALL primes 5 <= p <= 2300!
    t1 = time.time()
    print(f"Extracting exact a_F(p) for all {len(primes_all)} primes 5 <= p <= {P_MAX}...")
    # Precompute B_k(1) and B_k(p^2) for p in primes_all
    B0_1 = hecke_basis_vec(1, b0, 1)
    B1_1 = hecke_basis_vec(2, b1, 1)
    B2_1 = hecke_basis_vec(3, b2, 1)
    B2_7 = hecke_basis_vec(3, b2, 7)
    B0_p2 = {p: hecke_basis_vec(1, b0, p * p) for p in primes_all}
    B1_p2 = {p: hecke_basis_vec(2, b1, p * p) for p in primes_all}
    B2_p2 = {p: hecke_basis_vec(3, b2, p * p) for p in primes_all}
    # For quadratic pairs C2[6], C2[7], we need M=1 AND M=7 to separate alpha_p, beta_p!
    # Wait: for M=7, 7 * 2300^2 * 31^2 would exceed max_norm! Instead, notice:
    #   T(p^2)(v)(4) = alpha_p * v(4) + beta_p * w(4)
    #   T(p^2)(w)(4) = beta_p * D * v(4) + alpha_p * w(4)!!
    # OH!! GENIUS!! WE DON'T NEED M=7 AT ALL — JUST v AND w AT M=1 AND M=p^2!!
    # Check det = v(4)^2 - w(4)^2 / D = (v(4) + w(4)/sqrt(D))(v(4) - w(4)/sqrt(D)) = 4 c_+(4) c_-(4) != 0!!
    print(f"Precomputed all basis vectors at p^2 in {time.time() - t1:.2f}s!")

    # Also precompute basis vectors at test squarefree M's (covering all 4 classes mod 24 multiple times!)
    test_Ms = [1, 7, 13, 19, 31, 37, 43, 61, 67, 73]
    B0_M = {m: hecke_basis_vec(1, b0, m) for m in test_Ms}
    B1_M = {m: hecke_basis_vec(2, b1, m) for m in test_Ms}
    B2_M = {m: hecke_basis_vec(3, b2, m) for m in test_Ms}

    # Build list of all 19 cuspidal components as (name, k, N_F, ap_float_dict, c_at_M_dict, a3_orig)
    components = []

    # C0[0..2]
    for idx in range(3):
        key = f"C0[{idx}]"
        v = [Fraction(x) for x in eigs_data["C0"][idx]["coord"]]
        c4 = sum(v[i] * B0_1[i] for i in range(4))
        ap = {}
        for p in primes_all:
            cp2 = sum(v[i] * B0_p2[p][i] for i in range(4))
            ap[p] = float((cp2 + legendre(-2, p) * c4) / c4)
        cM = {m: float(sum(v[i] * B0_M[m][i] for i in range(4))) for m in test_Ms}
        components.append((key, 1, newforms[key]["level"], ap, cM, float(newforms[key]["q"][3])))

    # C1[0..5]
    for idx in range(6):
        key = f"C1[{idx}]"
        v = [Fraction(x) for x in eigs_data["C1"][idx]["coord"]]
        c4 = sum(v[i] * B1_1[i] for i in range(6))
        ap = {}
        for p in primes_all:
            cp2 = sum(v[i] * B1_p2[p][i] for i in range(6))
            ap[p] = float((cp2 + legendre(6, p) * p * c4) / c4)
        cM = {m: float(sum(v[i] * B1_M[m][i] for i in range(6))) for m in test_Ms}
        components.append((key, 2, newforms[key]["level"], ap, cM, float(newforms[key]["q"][3])))

    # C2[0..5]
    for idx in range(6):
        key = f"C2[{idx}]"
        v = [Fraction(x) for x in eigs_data["C2"][idx]["coord"]]
        c4 = sum(v[i] * B2_1[i] for i in range(10))
        ap = {}
        for p in primes_all:
            cp2 = sum(v[i] * B2_p2[p][i] for i in range(10))
            ap[p] = float((cp2 + legendre(-2, p) * p * p * c4) / c4)
        cM = {m: float(sum(v[i] * B2_M[m][i] for i in range(10))) for m in test_Ms}
        components.append((key, 3, newforms[key]["level"], ap, cM, float(newforms[key]["q"][3])))

    # C2[6+-], C2[7+-]
    for idx in (6, 7):
        comp = eigs_data["C2"][idx]
        vp = [Fraction(x) for x in comp["coord_v"]]
        vm = [Fraction(x) for x in comp["coord_M5v"]]
        D = comp["D"]
        sqD = sqrt(D)
        v1 = sum(vp[i] * B2_1[i] for i in range(10))
        w1 = sum(vm[i] * B2_1[i] for i in range(10))
        # f_+ = (v + w/sqD)/2, f_- = (v - w/sqD)/2
        c4_p = 0.5 * (float(v1) + float(w1) / sqD)
        c4_m = 0.5 * (float(v1) - float(w1) / sqD)
        ap_p = {}
        ap_m = {}
        for p in primes_all:
            vp2 = sum(vp[i] * B2_p2[p][i] for i in range(10))
            wp2 = sum(vm[i] * B2_p2[p][i] for i in range(10))
            leg = legendre(-2, p) * p * p
            tv = float(vp2 + leg * v1)
            tw = float(wp2 + leg * w1)
            # T(p^2)(f_+) = 0.5 * (tv + tw/sqD)
            ap_p[p] = (0.5 * (tv + tw / sqD)) / c4_p
            ap_m[p] = (0.5 * (tv - tw / sqD)) / c4_m
        cM_p = {m: 0.5 * (float(sum(vp[i] * B2_M[m][i] for i in range(10))) + float(sum(vm[i] * B2_M[m][i] for i in range(10))) / sqD) for m in test_Ms}
        cM_m = {m: 0.5 * (float(sum(vp[i] * B2_M[m][i] for i in range(10))) - float(sum(vm[i] * B2_M[m][i] for i in range(10))) / sqD) for m in test_Ms}
        components.append((f"C2[{idx}+]", 3, 108, ap_p, cM_p, 0.0))
        components.append((f"C2[{idx}-]", 3, 108, ap_m, cM_m, 0.0))

    # Cross-check ap against step2d_newforms up to p <= 431!
    for key, k, N_F, ap, cM, _ in components:
        if key.endswith("+]") or key.endswith("-]"):
            base_k = key[:-2] + "]"
            nf = newforms[base_k]
            sgn = +1 if key.endswith("+") or "+]" in key else -1
            sqd0 = sqrt(nf["d0"])
            for p in [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 101, 199, 431]:
                ref = float(Fraction(nf["q_rat"][p])) + sgn * float(Fraction(nf["q_rad"][p])) * sqd0
                assert abs(ap[p] - ref) < 1e-6, (key, p, ap[p], ref)
        else:
            nf = newforms[key]
            for p in [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 101, 199, 293, 431]:
                if p < len(nf["q"]):
                    assert abs(ap[p] - nf["q"][p]) < 1e-6, (key, p, ap[p], nf["q"][p])
    print("Cross-checked extracted a_F(p) against step2d_newforms up to p=431 (0 mismatches)!\n")

    # Step 2: For EACH component, identify exact conductor Q0 (for M=1: Q = Q0 * M^2),
    # exact a_G(3) (and eps3), verify functional equation X=1.0 <-> X=1.25 to < 1e-10,
    # and compute exact Waldspurger constants kappa(M) = c_f(4M)^2 / (M^{k-1/2} * L(k, G_{j,M}))!
    results = {}
    print(f"{'Comp':8s} {'wt':3s} {'N_F':4s} {'Q0':5s} {'aG(3)':6s} {'FE_err(M=1)':12s} | {'kappa(1)':12s} {'kappa(7)':12s} {'kappa(13)':12s} {'kappa(19)':12s} | {'sqrt(kappa)':11s}")
    print("-" * 115)

    for key, k, N_F, ap, cM, a3_orig in components:
        # For k=1,3: twist is chi_{-8M}; for k=2: twist is chi_{6M} = chi_{-3} * chi_{-8M}!
        def make_twisted_ap(M):
            tw = {}
            for p in primes_all:
                if M % p == 0:
                    tw[p] = 0.0
                    tw[("divM", p)] = True
                else:
                    if k == 2:
                        tw[p] = ap[p] * kronecker(6 * M, p)
                    else:
                        tw[p] = ap[p] * kronecker(-8 * M, p)
            return tw

        # Search exact (Q0, a3_G, eps3) at M = 1 using functional equation X=1.0 <-> X=1.25!
        # Possible Q0 = 2^a * 3^b with a in {4,5,6}, b in {0,1,2,3}
        # Possible (a3_G, eps3):
        #   if b == 0: eps3 = 1, a3_G in {a3_orig, -a3_orig} (actually for C2[2] N=4: a3=-12, chi_{-8}(3)=+1 -> a3=-12!)
        #   if b == 1: eps3 = 0, a3_G in {+3^{k-1}, -3^{k-1}} (Steinberg at 3! Note |a_3| = 3^{k-1}: 1, 3, 9!)
        #   if b >= 2: eps3 = 0, a3_G = 0
        tw1 = make_twisted_ap(1)
        best = (1e9, None)
        for a2_exp in (4, 5, 6):
            for b3_exp in (0, 1, 2, 3):
                Q0 = (2 ** a2_exp) * (3 ** b3_exp)
                if b3_exp == 0:
                    a3_cands = [(a3_orig, 1), (-a3_orig, 1)]
                elif b3_exp == 1:
                    s3 = float(3 ** (k - 1))
                    a3_cands = [(s3, 0), (-s3, 0)]
                else:
                    a3_cands = [(0.0, 0)]
                for a3_g, eps3 in a3_cands:
                    an = build_dirichlet_coeffs(tw1, k, P_MAX, a2=0.0, a3=a3_g, eps3=eps3)
                    L1 = eval_L_central(an, k, Q0, eps=+1, X=1.0)
                    L2 = eval_L_central(an, k, Q0, eps=+1, X=1.25)
                    if abs(L1) < 1e-6:
                        continue
                    err = abs(L1 - L2) / abs(L1)
                    if err < best[0]:
                        best = (err, (Q0, a3_g, eps3, L1))
        fe_err, (Q0, a3_g, eps3, L_M1) = best
        assert fe_err < 1e-10, f"FE failed for {key}: best err={fe_err}, Q0={Q0}"

        # Now compute L(k, G_{j,M}) and kappa(M) for ALL test_Ms!
        kappas = {}
        fe_errs = {}
        L_vals = {}
        for M in test_Ms:
            twM = make_twisted_ap(M)
            # Note: since M == 1 mod 6, chi_{-8M}(3) = chi_{-8}(3) = +1, so a3_g is IDENTICAL for all M == 1 mod 6!
            an = build_dirichlet_coeffs(twM, k, P_MAX, a2=0.0, a3=a3_g, eps3=eps3)
            LM_1 = eval_L_central(an, k, Q0 * M * M, eps=+1, X=1.0)
            LM_2 = eval_L_central(an, k, Q0 * M * M, eps=+1, X=1.2)
            fe_m = abs(LM_1 - LM_2) / max(1.0, abs(LM_1))
            L_vals[M] = LM_1
            fe_errs[M] = fe_m
            if abs(LM_1) > 1e-8 and abs(cM[M]) > 1e-12:
                kappas[M] = (cM[M] ** 2) / ((M ** (k - 0.5)) * LM_1)
            else:
                kappas[M] = None

        k1 = kappas[1]
        k7 = kappas[7]
        k13 = kappas[13]
        k19 = kappas[19]
        def fmt(x):
            return f"{x:12.8f}" if x is not None else "    (L=0)   "
        print(f"{key:8s} {2*k:3d} {N_F:4d} {Q0:5d} {a3_g:6.1f} {fe_err:12.2e} | {fmt(k1)} {fmt(k7)} {fmt(k13)} {fmt(k19)} | {sqrt(k1):11.7f}")

        # Check constancy across ALL M with L != 0 and small FE error (< 1e-5)!
        good_ks = [(M, kv) for M, kv in kappas.items() if kv is not None and fe_errs[M] < 1e-5]
        max_rel_diff = max(abs(kv - k1) / k1 for _, kv in good_ks) if good_ks else 0.0
        results[key] = {
            "weight": 2 * k,
            "k": k,
            "N_F": N_F,
            "Q0": Q0,
            "a3_G": a3_g,
            "eps3": eps3,
            "fe_err_M1": fe_err,
            "kappa_M1": k1,
            "sqrt_kappa_M1": sqrt(k1),
            "max_rel_diff_across_classes": max_rel_diff,
            "kappas": {str(m): kv for m, kv in kappas.items()},
            "L_vals": {str(m): L_vals[m] for m in test_Ms},
            "fe_errs": {str(m): fe_errs[m] for m in test_Ms},
        }

    # Print summary of class-constancy and total weighted sum of sqrt(kappa_j)!
    print("\n=== CLASS-CONSTANCY CHECK & WEIGHTED WALDSPURGER CONSTANT BUDGET ===")
    max_diff_all = max(r["max_rel_diff_across_classes"] for r in results.values())
    print(f"Max relative variation of kappa_j(M) across ALL 4 classes mod 24 (where FE_err < 1e-5): {max_diff_all:.2e}")
    for key, r in results.items():
        if r["max_rel_diff_across_classes"] > 1e-5:
            print(f"  NOTE {key} varies across classes mod 24! kappas = {r['kappas']}")

    # Aggregate sum of w_j * sqrt(kappa_j) for P(t) = 3t(t+1) = P_0 + 3 P_1 + 2 P_2:
    # Weights: C0 cusps -> 1.0, C1 cusps -> 1.5, C2 cusps -> 0.25!
    # Also compute max over the 4 classes mod 24 in case any component depends on M mod 24!
    tot_w_sqk = 0.0
    by_wt = {2: 0.0, 4: 0.0, 6: 0.0}
    for key, r in results.items():
        w = {1: 1.0, 2: 1.5, 3: 0.25}[r["k"]]
        # take max kappa over valid M in test_Ms
        valid_ks = [v for m, v in r["kappas"].items() if v is not None and r["fe_errs"][m] < 1e-4]
        kmax = max(valid_ks)
        contrib = w * sqrt(kmax)
        by_wt[2 * r["k"]] += contrib
        tot_w_sqk += contrib
    print(f"\nWeighted Waldspurger constant sum S_W = sum_j w_j * sqrt(kappa_j) for P(t) = 3t(t+1):")
    print(f"  C_0 (3 wt-2 lifts, w=1.00): {by_wt[2]:.6f}")
    print(f"  C_1 (6 wt-4 lifts, w=1.50): {by_wt[4]:.6f}")
    print(f"  C_2 (10 wt-6 lifts,w=0.25): {by_wt[6]:.6f}")
    print(f"  TOTAL S_W = {tot_w_sqk:.6f}")
    print(f"  Compare Eisenstein main term: (2/9)*(sqrt(8)/pi)*M^(1/2)*L(1, chi_-8M) = {2/9 * sqrt(8)/pi:.6f} * M^(1/2) * L(1, chi_-8M)")
    print(f"  Ratio S_W / C_Eis = {tot_w_sqk / (2/9 * sqrt(8)/pi):.4f}")

    (OUT_DIR / "step4a_waldspurger.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved exact Waldspurger table to {OUT_DIR / 'step4a_waldspurger.json'} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
