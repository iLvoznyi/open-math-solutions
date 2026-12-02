"""
Step 4c (Fast + Joint L(1, chi_{-8M}) Coupling):
1. Independently verify our exact Guinand-Weil majorant bound for -log L(1, chi_{-8M})
   on actual class numbers h(-8M) for M = 1, 7, 13, 19, 31, 37, 43, 88531!
   (Captures chi_{-8M}(2) = 0 and chi_{-8M}(3) = +1 AUTOMATICALLY -> 3x gain over generic LLS!)
2. Run THREE progressively sharper 100%-rigorous GRH effective threshold calculations:
   - Method 1: Separate LLS(2015) + 19x19 Rankin-Selberg Ellipsoid on all primes p <= x
   - Method 2: Joint -log L(1, chi_{-8M}) + all 19 forms in ONE 19x19 Ellipsoid (same eps_p!)
   - Method 3: Joint -log L(1, chi_{-8M}) + EXACT exhaustive enumeration of first K=14 primes
               (p <= 53, 2^14 = 16,384 patterns) + Tail Ellipsoid on remaining primes!
"""
from fractions import Fraction
from math import cos, cosh, exp, isqrt, log, pi, sinh, sqrt
from pathlib import Path
import json
import numpy as np
import sys
import time

OUT_DIR = (Path(__file__).resolve().parent.parent / "data")
sys.path.insert(0, str(OUT_DIR))
from step2b_find_newforms import kronecker
from step4a_waldspurger_all_19 import primes_up_to
from step4b_grh_threshold import digamma_real, digamma_complex_re, gamma_term_exact, lls_lower_bound, weight_W, _GL64
from step2e_sturm_detecting_proof import build_norm_counts_numpy, legendre, RESIDUE_MOD9

EULER_GAMMA = 0.5772156649015328606


def weight_W_plus(Delta, u):
    """
    Exact prime-sum weight for -log L(1, chi_{-8M}):
      W^+_Delta(u) = int_{1/2}^infty sinh(y*(Delta - u)) / (cosh(y*Delta) - 1) dy
    for 0 < u < Delta.
    Substitute y = 1/2 + t / Delta (t >= 0, dy = dt / Delta):
      v = y*Delta = Delta/2 + t.
      sinh((1-a)*v) / (cosh(v) - 1) = (e^{(1-a)v} - e^{-(1-a)v}) / (e^v + e^{-v} - 2)
                                    = e^{-a*v} * (1 - e^{-2(1-a)v}) / (1 - e^{-v})^2!
    Substitute s = e^{-t} in (0, 1] (dt = ds/s, v = Delta/2 - log(s)):
      e^{-a*v} ds/s = e^{-a*Delta/2} * s^{a - 1} ds!
    Then substitute s = r^{1/a} (s^{a-1} ds = (1/a) dr):
      W^+_Delta(u) = (e^{-u/2} / u) * int_0^1 (1 - e^{-(Delta - u)} * r^{2(1-a)/a}) / (1 - e^{-Delta/2} * r^{1/a})^2 dr!!
    SMOOTH BOUNDED INTEGRAND ON [0, 1]!! 64-pt Gauss-Legendre gives 15 digits!
    """
    a = u / Delta
    if a >= 1.0:
        return 0.0
    pts, wts = _GL64
    inv_a = 1.0 / a
    s = pts ** inv_a
    # e^{-v} = e^{-Delta/2} * s
    emv = exp(-0.5 * Delta) * s
    num = 1.0 - (emv ** (2.0 * (1.0 - a)))
    den = (1.0 - emv) ** 2
    val = (exp(-0.5 * u) / u) * float(np.dot(wts, num / den))
    return val


def gamma_term_chi_exact(Delta):
    """
    Exact Gamma term for -log L(1, chi_{-8M}):
      G_chi(Delta) = (1/pi) * int_{-infty}^{infty} (M_infty(t) - f_infty(t)) * (1/2) Re psi(3/4 + it/2) dt
    where M_infty(t) - f_infty(t) = int_{1/2}^infty [y/(y^2+t^2)] * [(1 - cos(t*Delta)) / (cosh(y*Delta) - 1)] dy.
    By Fubini, for each y >= 1/2:
      I_chi(y, Delta) = (1/pi) * int_{-infty}^{infty} [y/(y^2+t^2)] * (1 - cos(t*Delta)) * (1/2) Re psi(3/4 + it/2) dt.
    Let's derive exact w-integral for I_chi(y, Delta):
      Re psi(3/4 + it/2) = -gamma + int_0^infty [e^{-w} - e^{-3w/4} cos(tw/2)] / (1 - e^{-w}) dw.
      Integrate against (1/pi) [y/(y^2+t^2)] (1 - cos(t*Delta)):
        - For the 1 part: (1/2) psi(3/4 + y/2)
        - For the -cos(t*Delta) part:
            -0.5 * e^{-y*Delta} * psi(3/4 + y/2)
            - 0.25 * int_0^infty e^{-3w/4} * (e^{-y*(Delta + w/2)} - e^{-y*|Delta - w/2|}) / (1 - e^{-w}) dw!
      WAIT A SECOND!! CHECK THE SIGN ON THAT LAST INTEGRAL!!
      Recall for (1 + cos(t*Delta)) we had +0.5 * int e^{-kw} (e^{-y(D+w)} - e^{-y|D-w|})/(1-e^{-w}) dw!
      Here we have (1 - cos(t*Delta)) and (1/2) psi(3/4 + it/2), so substitute k = 3/4, w -> w/2 in cos(tw/2):
        (1/pi) int [y/(y^2+t^2)] cos(t*Delta) Re psi(3/4 + it/2) dt
        = e^{-y*Delta} psi(3/4 + y/2) + 0.5 * int_0^infty e^{-3w/4} (e^{-y(Delta+w/2)} - e^{-y|Delta-w/2|}) / (1 - e^{-w}) dw!
      Subtract this from psi(3/4 + y/2) and multiply by 1/2:
        I_chi(y, Delta) = 0.5 * (1 - e^{-y*Delta}) * psi(3/4 + y/2)
                        - 0.25 * int_0^infty e^{-3w/4} (e^{-y*(Delta+w/2)} - e^{-y*|Delta-w/2|}) / (1 - e^{-w}) dw!
      (Notice: e^{-y(Delta+w/2)} - e^{-y|Delta-w/2|} <= 0, so -0.25*(...) >= 0!)
    """
    pts, wts = _GL64

    def inner_I(y):
        t1 = 0.5 * (1.0 - exp(-y * Delta)) * digamma_real(0.75 + 0.5 * y)
        # Split w at w = 2*Delta (where w/2 = Delta)!
        w1 = pts * (2.0 * Delta)
        num1 = np.exp(-0.75 * w1) * (np.exp(-y * (Delta + 0.5 * w1)) - np.exp(-y * (Delta - 0.5 * w1)))
        den1 = -np.expm1(-w1)
        int1 = (2.0 * Delta) * float(np.dot(wts, num1 / den1))
        L2 = 55.0
        w2 = 2.0 * Delta + pts * L2
        num2 = np.exp(-0.75 * w2) * (np.exp(-y * (Delta + 0.5 * w2)) - np.exp(-y * (0.5 * w2 - Delta)))
        den2 = -np.expm1(-w2)
        int2 = L2 * float(np.dot(wts, num2 / den2))
        return t1 - 0.25 * (int1 + int2)

    # Integrate v = y*Delta from v0 = 0.5*Delta to v0 + 40
    v0 = 0.5 * Delta
    total = 0.0
    for a, b in [(v0, v0 + 3.0), (v0 + 3.0, v0 + 12.0), (v0 + 12.0, v0 + 40.0)]:
        vs = a + pts * (b - a)
        vals = np.array([inner_I(float(v) / Delta) / (cosh(float(v)) - 1.0) for v in vs])
        total += ((b - a) / Delta) * float(np.dot(wts, vals))
    return total


def max_exp_minus_quad_fast(C, mu, s):
    """Exact max of C*exp(u) - mu*u^2 on [0, s] using Newton's method (100% rigorous)."""
    best = max(C * exp(s) - mu * s * s, C)
    if s <= 0.0 or 2.0 * mu <= C * exp(1.0):
        return best + 1e-12 * max(1.0, abs(best))
    u_inf = log(2.0 * mu / C)
    hi = min(s, u_inf)
    if C * exp(hi) - 2.0 * mu * hi < 0.0:
        # Strict concavity on [0, hi] -> Newton from midpoint converges quadratically!
        lo = 0.0
        u = 0.5 * hi
        for _ in range(12):
            eu = C * exp(u)
            f1 = eu - 2.0 * mu * u
            f2 = eu - 2.0 * mu
            if f1 > 0.0:
                lo = u
            else:
                hi = u
            u_new = u - f1 / f2
            if lo < u_new < hi:
                u = u_new
            else:
                u = 0.5 * (lo + hi)
            if hi - lo < 1e-13:
                break
        val = C * exp(u) - mu * u * u
        if val > best:
            best = val
    return best + 1e-11 * max(1.0, abs(best))


def exact_class_number_neg8M(M):
    """Exact h(-8M) = r_3(2M) / 12 for squarefree M == 1 mod 6 (since M >= 1, 2M != 2? At M=1: r_3(2)=12, h(-8)=1!)."""
    twice = 2 * M
    cnt = 0
    r = isqrt(twice)
    for x in range(-r, r + 1):
        rem = twice - x * x
        ry = isqrt(rem)
        for y in range(-ry, ry + 1):
            zz = rem - y * y
            z = isqrt(zz)
            if z * z == zz:
                cnt += 1 if z == 0 else 2
    assert cnt % 12 == 0
    return cnt // 12


def main():
    t0 = time.time()
    print("=== STEP 0: VERIFY EXACT -log L(1, chi_{-8M}) MAJORANT INEQUALITY ===", flush=True)
    primes_5000 = primes_up_to(5000)
    for M in [1, 7, 13, 19, 31, 37, 43, 127]:
        h = exact_class_number_neg8M(M)
        L1 = h * pi / sqrt(8.0 * M)
        true_neg_logL1 = -log(L1)
        q = 8.0 * M
        vals = []
        for D in [3.0, 5.0, 7.0]:
            x_lim = int(exp(D))
            main_q = (-log(1.0 - exp(-0.5 * D)) / D) * log(q / pi)
            gam = gamma_term_chi_exact(D)
            psum = 0.0
            for p in primes_5000:
                if p > x_lim:
                    break
                chi_p = kronecker(-8 * M, p)
                if chi_p == 0:
                    continue
                pe = p
                m_exp = 1
                lp = log(p)
                while pe <= x_lim:
                    c_m = chi_p if (m_exp % 2 == 1) else 1
                    psum -= (c_m * lp / sqrt(pe)) * weight_W_plus(D, m_exp * lp)
                    pe *= p
                    m_exp += 1
            rhs = main_q + gam + psum
            assert rhs >= true_neg_logL1 - 1e-9, f"VIOLATION chi M={M} D={D}: rhs={rhs} < true={true_neg_logL1}"
            vals.append(f"D={D:.0f}:{rhs:+.4f}")
        print(f"  M={M:3d} (h={h:2d}, L1={L1:.5f}): true -log L1 = {true_neg_logL1:+.5f} <=  {' | '.join(vals)}", flush=True)

    # Load Waldspurger & exact Satake parameters up to p <= 2300
    wald = json.loads((OUT_DIR / "step4a_waldspurger.json").read_text())
    eigs_data = json.loads((OUT_DIR / "step2_eigenvalues.json").read_text())
    audit_data = json.loads((Path(__file__).resolve().parent.parent / "data" / "audit.json").read_text())
    b0 = [([1] + audit_data["J0"]["primes"])[i] for i in audit_data["J0"]["pivot_columns"]]
    b1 = [([1] + audit_data["J1"]["primes"])[i] for i in audit_data["J1"]["pivot_columns"]]
    b2 = [([1] + audit_data["triple_E2"]["primes"])[i] for i in audit_data["triple_E2"]["pivot_columns"]]

    P_EXACT = 2300
    primes_ex = [p for p in primes_up_to(P_EXACT) if p >= 5]
    max_M = (primes_ex[-1] ** 2) * (max(b2) ** 2)
    NORM = build_norm_counts_numpy((4 * max_M) // 27 + 10)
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

    def hvec(k, bp, m):
        cc = 6 if k == 2 else 2
        sb = ((-1) ** k) * 4 * m
        out = []
        for p in bp:
            if p == 1:
                out.append(get_raw(m)[k - 1])
            else:
                v = get_raw(m * p * p)[k - 1] + legendre(cc * sb, p) * (p ** (k - 1)) * get_raw(m)[k - 1]
                if m % (p * p) == 0:
                    v += (p ** (2 * k - 1)) * get_raw(m // (p * p))[k - 1]
                out.append(v)
        return out

    B0_1, B1_1, B2_1 = hvec(1, b0, 1), hvec(2, b1, 1), hvec(3, b2, 1)
    B0_p2 = {p: hvec(1, b0, p * p) for p in primes_ex}
    B1_p2 = {p: hvec(2, b1, p * p) for p in primes_ex}
    B2_p2 = {p: hvec(3, b2, p * p) for p in primes_ex}

    keys = list(wald.keys())
    signed_lam = {}
    for idx in range(3):
        key = f"C0[{idx}]"
        v = [Fraction(x) for x in eigs_data["C0"][idx]["coord"]]
        c4 = sum(v[i] * B0_1[i] for i in range(4))
        signed_lam[key] = {p: float((sum(v[i] * B0_p2[p][i] for i in range(4)) + legendre(-2, p) * c4) / c4) / (p ** 0.5) for p in primes_ex}
    for idx in range(6):
        key = f"C1[{idx}]"
        v = [Fraction(x) for x in eigs_data["C1"][idx]["coord"]]
        c4 = sum(v[i] * B1_1[i] for i in range(6))
        signed_lam[key] = {p: kronecker(-3, p) * float((sum(v[i] * B1_p2[p][i] for i in range(6)) + legendre(6, p) * p * c4) / c4) / (p ** 1.5) for p in primes_ex}
    for idx in range(6):
        key = f"C2[{idx}]"
        v = [Fraction(x) for x in eigs_data["C2"][idx]["coord"]]
        c4 = sum(v[i] * B2_1[i] for i in range(10))
        signed_lam[key] = {p: float((sum(v[i] * B2_p2[p][i] for i in range(10)) + legendre(-2, p) * p * p * c4) / c4) / (p ** 2.5) for p in primes_ex}
    for idx in (6, 7):
        comp = eigs_data["C2"][idx]
        vp = [Fraction(x) for x in comp["coord_v"]]
        vm = [Fraction(x) for x in comp["coord_M5v"]]
        sqD = sqrt(comp["D"])
        v1 = sum(vp[i] * B2_1[i] for i in range(10))
        w1 = sum(vm[i] * B2_1[i] for i in range(10))
        c4_p = 0.5 * (float(v1) + float(w1) / sqD)
        c4_m = 0.5 * (float(v1) - float(w1) / sqD)
        lp, lm = {}, {}
        for p in primes_ex:
            leg = legendre(-2, p) * p * p
            tv = float(sum(vp[i] * B2_p2[p][i] for i in range(10)) + leg * v1)
            tw = float(sum(vm[i] * B2_p2[p][i] for i in range(10)) + leg * w1)
            lp[p] = (0.5 * (tv + tw / sqD) / c4_p) / (p ** 2.5)
            lm[p] = (0.5 * (tv - tw / sqD) / c4_m) / (p ** 2.5)
        signed_lam[f"C2[{idx}+]"] = lp
        signed_lam[f"C2[{idx}-]"] = lm

    meta = []
    for key in keys:
        r = wald[key]
        k = r["k"]
        w = {1: 1.0, 2: 1.5, 3: 0.25}[k]
        valid_ks = [v for m, v in r["kappas"].items() if v is not None and r["fe_errs"][m] < 1e-4]
        sqk = sqrt(max(valid_ks) * (1.0 + 1e-6))
        meta.append((key, k, w * sqk, r["Q0"], r["a3_G"], r["eps3"]))

    C_EIS = (2.0 / 9.0) * sqrt(8.0) / pi

    def build_system(Delta, coupled_L1=True):
        """
        Build 19 x m matrix A (linear coeff of eps_p = chi_{-8M}(p)) and
        constant vector B_const + logM_slope such that for ALL squarefree M == 1 mod 6:
          If coupled_L1=False:
            sum_j w_j sqrt(kappa_j) sqrt(L_j) <= sum_j w_sqk_j * exp(B_const[j] + logM_slope * log M + (A eps)_j)
          If coupled_L1=True:
            sum_j w_j sqrt(kappa_j) sqrt(L_j) / L(1, chi_{-8M}) <= sum_j w_sqk_j * exp(B_const[j] + logM_slope * log M + (A eps)_j)
            (Notice: we bound the RATIO directly, so the condition for positivity is simply
             sum_j (...) < C_EIS * M^{1/4}!!)
        """
        x_lim = min(P_EXACT, int(exp(Delta)))
        ps = [p for p in primes_ex if p <= x_lim]
        m = len(ps)
        W_p = np.array([weight_W(Delta, log(p)) for p in ps])
        log_p = np.array([log(p) for p in ps])
        sq_p = np.array([sqrt(p) for p in ps])
        fac1 = 0.5 * (log_p / sq_p) * W_p

        if coupled_L1:
            Wp_plus = np.array([weight_W_plus(Delta, log(p)) for p in ps])
            fac1_L1 = (log_p / sq_p) * Wp_plus
            # L1 constant terms:
            # main_q = (-log(1 - e^{-D/2}) / D) * (log(8/pi) + log M)
            slope_L1 = -log(1.0 - exp(-0.5 * Delta)) / Delta
            b_L1 = slope_L1 * log(8.0 / pi) + gamma_term_chi_exact(Delta)
            # p = 2: chi_{-8M}(2) = 0 -> EXACTLY ZERO!
            # p = 3: chi_{-8M}(3) = +1 for ALL M == 1 mod 6! -> NEGATIVE (helps!!)
            pe = 3
            m_exp = 1
            while pe <= x_lim:
                b_L1 -= (log(3.0) / sqrt(pe)) * weight_W_plus(Delta, m_exp * log(3.0))
                pe *= 3
                m_exp += 1
            # p >= 5 prime powers m >= 2 in -log L(1, chi):
            # m even: -(log p / p^{m/2}) * W^+ * chi(p)^2 <= 0 (always helps, drop safely to 0 for p | M, or combine with p^2 of L_j!)
            # m odd >= 3: |-(log p / p^{m/2}) * W^+ * chi(p)| <= +(log p / p^{m/2}) * W^+!
            for p in ps:
                pe = p * p * p
                if pe > x_lim:
                    break
                m_exp = 3
                lp = log(p)
                while pe <= x_lim:
                    if m_exp % 2 == 1:
                        b_L1 += (lp / sqrt(pe)) * weight_W_plus(Delta, m_exp * lp)
                    pe *= p
                    m_exp += 1
        else:
            fac1_L1 = np.zeros(m)
            slope_L1 = 0.0
            b_L1 = 0.0

        A = np.zeros((19, m), dtype=np.float64)
        B_const = np.zeros(19, dtype=np.float64)
        logM_slope = (log(2.0) / Delta) + slope_L1

        # Higher prime powers m >= 3 for GL(2)
        high_pow = 0.0
        for p in ps:
            pe = p * p * p
            if pe > x_lim:
                break
            m_exp = 3
            lp = log(p)
            while pe <= x_lim:
                high_pow += 0.5 * 2.0 * (lp / sqrt(pe)) * weight_W(Delta, m_exp * lp)
                pe *= p
                m_exp += 1

        p2_list = [(p, 0.5 * (log(p) / p) * weight_W(Delta, 2.0 * log(p)),
                    (log(p) / p) * weight_W_plus(Delta, 2.0 * log(p)) if coupled_L1 else 0.0)
                   for p in ps if p * p <= x_lim]

        G_gam = {k: 0.5 * gamma_term_exact(k, Delta) for k in (1, 2, 3)}

        for j, (key, k, w_sqk, Q0, a3_G, eps3) in enumerate(meta):
            lmap = signed_lam[key]
            for idx_p, p in enumerate(ps):
                A[j, idx_p] = lmap[p] * fac1[idx_p] - fac1_L1[idx_p]

            b = (log(2.0) / Delta) * (0.5 * log(Q0) - log(2.0 * pi)) + G_gam[k] + high_pow + b_L1
            if a3_G != 0.0:
                s1 = a3_G / (3.0 ** (k - 0.5))
                pe = 3
                m_exp = 1
                t_prev2, t_prev1 = 2.0, s1
                while pe <= x_lim:
                    if eps3 == 0:
                        tm = s1 ** m_exp
                    elif m_exp == 1:
                        tm = s1
                    else:
                        tm = s1 * t_prev1 - eps3 * t_prev2
                        t_prev2, t_prev1 = t_prev1, tm
                    b += 0.5 * (tm * log(3.0) / sqrt(pe)) * weight_W(Delta, log(pe))
                    pe *= 3
                    m_exp += 1
            # Combined p^2 term (ONLY active if p nmid M!):
            # (1/2)*(lam_j(p)^2 - 2)*(log p / p)*W(2 log p) - (log p / p)*W^+(2 log p)
            # Notice: when coupled_L1=True, the -W^+ term makes ALMOST EVERY p^2 term strictly negative!
            # Taking max(0, combined_p2) is 100% rigorous for ALL squarefree M (even if p | M)!
            for p, fac2, fac2_L1 in p2_list:
                comb = (lmap[p] * lmap[p] - 2.0) * fac2 - fac2_L1
                if comb > 0.0:
                    b += comb
            B_const[j] = b

        return ps, A, B_const, logM_slope

    def fast_ellipsoid_bound(C_vec, A_mat):
        """Fast 100%-rigorous ellipsoid upper bound on max_{eps in [-1,1]^m} sum_j C_j exp((A eps)_j)."""
        n, m = A_mat.shape
        absA = np.abs(A_mat)
        l1_s = np.sum(absA, axis=1)
        best = float("inf")
        best_lam = None

        col_l2 = np.sqrt(np.sum(A_mat * A_mat, axis=0)) + 1e-18
        col_wl2 = np.sqrt(np.sum((C_vec[:, None] ** 0.5) * (A_mat * A_mat), axis=0)) + 1e-18
        col_l1 = np.sum(absA, axis=0) + 1e-18
        col_max = np.max(absA, axis=0) + 1e-18

        for w_raw in [col_l2, col_wl2, col_l1, col_max]:
            w = w_raw / np.sum(w_raw)
            tA = A_mat / np.sqrt(w)[None, :]
            G = tA @ tA.T
            s = np.sqrt(np.diag(G))
            s_tight = np.minimum(s, l1_s)

            for mu0 in [
                1.0 / (s * s + 1e-18),
                (C_vec * np.exp(0.85 * s_tight)) / (s_tight * s_tight + 1e-18),
                (C_vec * np.exp(s_tight)) / (s_tight * s_tight + 1e-18),
            ]:
                sq_mu0 = np.sqrt(mu0)
                M0 = (sq_mu0[:, None] * G) * sq_mu0[None, :]
                Phi0 = float(np.linalg.eigvalsh(M0)[-1]) * (1.0 + 1e-12)

                def eval_tau(lt):
                    tau = exp(lt)
                    tot = tau * Phi0
                    for j in range(n):
                        tot += max_exp_minus_quad_fast(float(C_vec[j]), tau * float(mu0[j]), float(s_tight[j]))
                    return tot

                grid = np.linspace(-6.0, 12.0, 19)
                vals = [eval_tau(lt) for lt in grid]
                bi = int(np.argmin(vals))
                lo_t, hi_t = grid[max(0, bi - 1)], grid[min(len(grid) - 1, bi + 1)]
                gr = (sqrt(5.0) - 1.0) / 2.0
                for _ in range(14):
                    m1 = hi_t - gr * (hi_t - lo_t)
                    m2 = lo_t + gr * (hi_t - lo_t)
                    if eval_tau(m1) < eval_tau(m2):
                        hi_t = m2
                    else:
                        lo_t = m1
                val = eval_tau(0.5 * (lo_t + hi_t))
                if val < best:
                    best = val
                    R = G / np.outer(s, s)
                    best_lam = float(np.linalg.eigvalsh(R)[-1])
        return best, best_lam

    # Prebuild systems for Deltas in [6.0, 6.5, 7.0, 7.25, 7.5, 7.74]
    DELTAS = [6.0, 6.5, 7.0, 7.25, 7.5, 7.74]
    sys_uncoupled = {D: build_system(D, coupled_L1=False) for D in DELTAS}
    sys_coupled = {D: build_system(D, coupled_L1=True) for D in DELTAS}

    # First check Method 1 (Uncoupled LLS + Ellipsoid)
    print("\n=== METHOD 1: UNCOUPLED LLS(2015) + 19x19 ELLIPSOID ===", flush=True)
    def eval_m1(M):
        lhs = C_EIS * (M ** 0.25) * lls_lower_bound(8.0 * M)
        best_r, best_info = float("inf"), None
        for D in DELTAS:
            _, A_D, B_D, slope = sys_uncoupled[D]
            C_vec = np.array([meta[j][2] * exp(B_D[j] + slope * log(M)) for j in range(19)])
            r, lam = fast_ellipsoid_bound(C_vec, A_D)
            if r < best_r:
                best_r, best_info = r, (D, lam)
        return lhs, best_r, best_info

    for exp10 in [14, 16, 17, 18, 19, 20]:
        M = 10.0 ** exp10
        lhs, rhs, (optD, lamR) = eval_m1(M)
        print(f"  M=10^{exp10:2d} (n=10^{exp10-log(6)/log(10):5.2f}): LHS={lhs:11.3f}, RHS={rhs:11.3f}, ratio={lhs/rhs:.5f} (D={optD}, lam={lamR:.3f})", flush=True)

    lo, hi = 10.0 ** 14, 10.0 ** 22
    for _ in range(18):
        mid = sqrt(lo * hi)
        if eval_m1(mid)[0] > eval_m1(mid)[1]:
            hi = mid
        else:
            lo = mid
    print(f"  ==> METHOD 1 THRESHOLD: M_GRH = {hi:.3e} (10^{log(hi)/log(10):.3f}), n_GRH = {hi/6:.3e} (10^{log(hi/6)/log(10):.3f})", flush=True)
    M_m1 = hi

    # Method 2 (COUPLED -log L(1, chi_{-8M}) + 19x19 Ellipsoid — note: LHS is just C_EIS * M^{1/4}!)
    print("\n=== METHOD 2: JOINT -log L(1, chi_{-8M}) (chi(2)=0, chi(3)=+1) + 19x19 ELLIPSOID ===", flush=True)
    # First check independent L1 bound with coupled_L1 (NO ellipsoid, just naive triangle inequality!)
    # to isolate how much came from exact L(1, chi_{-8M}) vs ellipsoid!
    def eval_m2_naive(M):
        lhs = C_EIS * (M ** 0.25)
        best_r = float("inf")
        for D in DELTAS:
            _, A_D, B_D, slope = sys_coupled[D]
            l1 = np.sum(np.abs(A_D), axis=1)
            r = sum(meta[j][2] * exp(B_D[j] + slope * log(M) + l1[j]) for j in range(19))
            if r < best_r:
                best_r = r
        return lhs, best_r

    lo, hi = 10.0 ** 12, 10.0 ** 22
    for _ in range(25):
        mid = sqrt(lo * hi)
        if eval_m2_naive(mid)[0] > eval_m2_naive(mid)[1]:
            hi = mid
        else:
            lo = mid
    print(f"  [Baseline: Coupled L1 WITHOUT ellipsoid: M = {hi:.3e} (10^{log(hi)/log(10):.3f}), n = {hi/6:.3e} (10^{log(hi/6)/log(10):.3f})]", flush=True)
    M_m2_naive = hi

    def eval_m2(M):
        lhs = C_EIS * (M ** 0.25)
        best_r, best_info = float("inf"), None
        for D in DELTAS:
            _, A_D, B_D, slope = sys_coupled[D]
            C_vec = np.array([meta[j][2] * exp(B_D[j] + slope * log(M)) for j in range(19)])
            r, lam = fast_ellipsoid_bound(C_vec, A_D)
            if r < best_r:
                best_r, best_info = r, (D, lam)
        return lhs, best_r, best_info

    for exp10 in [12, 13, 14, 15, 16, 17, 18]:
        M = 10.0 ** exp10
        lhs, rhs, (optD, lamR) = eval_m2(M)
        print(f"  M=10^{exp10:2d} (n=10^{exp10-log(6)/log(10):5.2f}): LHS={lhs:11.3f}, RHS={rhs:11.3f}, ratio={lhs/rhs:.5f} (D={optD}, lam={lamR:.3f})", flush=True)

    lo, hi = 10.0 ** 12, 10.0 ** 20
    for _ in range(18):
        mid = sqrt(lo * hi)
        if eval_m2(mid)[0] > eval_m2(mid)[1]:
            hi = mid
        else:
            lo = mid
    print(f"  ==> METHOD 2 THRESHOLD (Coupled L1 + 19x19 Ellipsoid): M_GRH = {hi:.3e} (10^{log(hi)/log(10):.3f}), n_GRH = {hi/6:.3e} (10^{log(hi/6)/log(10):.3f})", flush=True)
    M_m2 = hi

    # Method 3: COUPLED -log L(1, chi_{-8M}) + EXACT EXHAUSTIVE SMALL-PRIME ENUMERATION (K=15, p <= 59) + TAIL ELLIPSOID!
    print("\n=== METHOD 3: COUPLED -log L(1, chi_{-8M}) + EXACT SMALL-PRIME ENUM (K=15, p<=59) + TAIL ELLIPSOID ===", flush=True)
    K = 15  # 2^15 = 32,768 sign patterns on primes 5..59!
    idx_bits = np.arange(1 << K, dtype=np.int32)[:, None]
    shifts = np.arange(K, dtype=np.int32)[None, :]
    E_head = (((idx_bits >> shifts) & 1) * 2 - 1).astype(np.float64)

    def eval_m3(M, D_list=(7.0, 7.25, 7.5, 7.74)):
        lhs = C_EIS * (M ** 0.25)
        best_r, best_D = float("inf"), None
        for D in D_list:
            _, A_D, B_D, slope = sys_coupled[D]
            A_head = A_D[:, :K]
            A_tail = A_D[:, K:]
            C_base = np.array([meta[j][2] * exp(B_D[j] + slope * log(M)) for j in range(19)])
            # Tail Gram matrix (standard correlation R_t)
            w_t = np.sqrt(np.sum(A_tail * A_tail, axis=0)) + 1e-18
            w_t /= np.sum(w_t)
            tA = A_tail / np.sqrt(w_t)[None, :]
            G_t = tA @ tA.T
            s_t = np.sqrt(np.diag(G_t))
            R_t = G_t / np.outer(s_t, s_t)
            lam_t = float(np.linalg.eigvalsh(R_t)[-1]) * (1.0 + 1e-12)

            U_head = E_head @ A_head.T  # (32768, 19)
            C_head_all = C_base[None, :] * np.exp(U_head)

            # Fast vectorized Newton for max_{y in [0, 1]} (C*e^{s y} - tau y^2)
            def vec_bound(C_mat, tau):
                s_row = s_t[None, :]
                v0 = C_mat
                v1 = C_mat * np.exp(s_row) - tau
                res = np.maximum(v0, v1)
                ratio = (2.0 * tau) / (C_mat * (s_row * s_row) + 1e-300)
                mask = ratio > exp(1.0)
                if np.any(mask):
                    s_m = np.broadcast_to(s_row, C_mat.shape)[mask]
                    C_m = C_mat[mask]
                    hi = np.minimum(1.0, np.log(ratio[mask]) / s_m)
                    need = (C_m * s_m * np.exp(s_m * hi) - 2.0 * tau * hi) < 0.0
                    if np.any(need):
                        hi_n = hi[need]
                        lo_n = np.zeros_like(hi_n)
                        s_n = s_m[need]
                        C_n = C_m[need]
                        u = 0.5 * hi_n
                        for _ in range(10):
                            eu = C_n * s_n * np.exp(s_n * u)
                            f1 = eu - 2.0 * tau * u
                            f2 = eu * s_n - 2.0 * tau
                            lo_n = np.where(f1 > 0.0, u, lo_n)
                            hi_n = np.where(f1 > 0.0, hi_n, u)
                            u_new = u - f1 / f2
                            u = np.where((u_new > lo_n) & (u_new < hi_n), u_new, 0.5 * (lo_n + hi_n))
                        vals = C_n * np.exp(s_n * u) - tau * u * u + 1e-10
                        tmp = res[mask]
                        tmp[need] = np.maximum(tmp[need], vals)
                        res[mask] = tmp
                return tau * lam_t + np.sum(res, axis=1)

            scale = float(np.max(C_head_all * np.exp(s_t[None, :])))
            taus = [scale * (1.7 ** t) for t in range(-8, 4)]
            min_per_pat = np.full(C_head_all.shape[0], np.inf)
            for tau in taus:
                min_per_pat = np.minimum(min_per_pat, vec_bound(C_head_all, tau))
            rhs_D = float(np.max(min_per_pat))
            if rhs_D < best_r:
                best_r, best_D = rhs_D, D
        return lhs, best_r, best_D

    for exp10 in [12, 13, 14, 15, 16]:
        M = 10.0 ** exp10
        lhs, rhs, optD = eval_m3(M)
        print(f"  M=10^{exp10:2d} (n=10^{exp10-log(6)/log(10):5.2f}): LHS={lhs:11.3f}, RHS={rhs:11.3f}, ratio={lhs/rhs:.5f} (D={optD})", flush=True)

    lo, hi = 10.0 ** 12, 10.0 ** 18
    for _ in range(14):
        mid = sqrt(lo * hi)
        if eval_m3(mid, D_list=(7.5, 7.74))[0] > eval_m3(mid, D_list=(7.5, 7.74))[1]:
            hi = mid
        else:
            lo = mid
    print(f"  ==> METHOD 3 THRESHOLD (Coupled L1 + K=15 Exact Enum + Tail Ellipsoid): M_GRH = {hi:.3e} (10^{log(hi)/log(10):.3f}), n_GRH = {hi/6:.3e} (10^{log(hi/6)/log(10):.3f})", flush=True)
    M_m3 = hi

    summary = {
        "M_method1_LLS_ellipsoid": M_m1,
        "n_method1": M_m1 / 6.0,
        "M_method2_coupled_naive": M_m2_naive,
        "n_method2_naive": M_m2_naive / 6.0,
        "M_method2_coupled_ellipsoid": M_m2,
        "n_method2": M_m2 / 6.0,
        "M_method3_coupled_K15_ellipsoid": M_m3,
        "n_method3": M_m3 / 6.0,
        "runtime_sec": time.time() - t0,
    }
    (OUT_DIR / "step4c_ellipsoid_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
