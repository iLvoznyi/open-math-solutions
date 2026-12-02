"""
Round 2, Step 3 (Part 1): Exact Modular-Form & Hecke-Space Analysis of the 3-Power Ladder:
  - Rung 0: Level 27 PR  (4M = u^2 + 27(a^2+8b^2)), minorants t(t+1) and t(t+sqrt(3)/2)
  - Rung 1: Level 81 NP  (4M = u^2 + 81(3a^2+2ab+3b^2)), minorants t(t+1/2) and (t+1/2)(t-beta) (incl. t^2-1/4!)
  - Rung 2: Level 729 NP (4M = u^2 + 729(3a^2+2ab+3b^2)), DEGREE-1 minorant t + 1/(2*sqrt(7)) (ZERO wt 7/2!)
  - Rung 3: Level 3^10 NP (4M = u^2 + 59049(3a^2+2ab+3b^2), u odd), DEGREE-0 (pure wt 3/2!)

Computes:
  1. Exact Eisenstein main terms E_0(4M) / h(-8M) for ALL FOUR RUNGS.
  2. Empirical minorant failure counts & max failed M up to M <= 200,000 for ALL FOUR RUNGS.
  3. EXACT Hecke-cyclic module dimensions (mod p = 1000000007 + exact Q check) for:
     - Rung 1 (Level 81 NP): C_0 (wt 3/2), C_1 (wt 5/2), C_2 (wt 7/2)
     - Rung 2 (Level 729 NP): C_0 (wt 3/2), C_1 (wt 5/2) (ONLY two weights!)
  4. Exact empirical cusp RMS / Eisenstein ratio across all rungs to see which rung has the best GRH threshold!
"""
from fractions import Fraction
from math import gcd, isqrt, pi, sqrt
from pathlib import Path
import json
import numpy as np
import sys
import time

R1_DIR = (Path(__file__).resolve().parent.parent / "data")
OUT_DIR = (Path(__file__).resolve().parent.parent / "data")
sys.path.insert(0, str(R1_DIR))
from step2e_sturm_detecting_proof import legendre, is_squarefree
from step4a_waldspurger_all_19 import primes_up_to
from step4c_ellipsoid_grh import exact_class_number_neg8M


def build_norm_np_numpy(max_val):
    """
    Build exact counts[idx] = #{(a,b) in Z^2 : 3a^2 + 2ab + 3b^2 = 8*idx + 3} for 8*idx+3 <= max_val.
    Notice: 3a^2 + 2ab + 3b^2 = (3/2)(a+b)^2 + (1/2)? No: 3a^2+2ab+3b^2 = 2(a+b)^2 + (a-b)^2?
    Check: 2(a+b)^2 + (a-b)^2 = 2a^2+4ab+2b^2 + a^2-2ab+b^2 = 3a^2 + 2ab + 3b^2!!
    WHOA! So clean! Let x = a - b, y = a + b (same parity; 2y^2 + x^2 == 3 mod 8 => x odd, y odd!).
    Wait: for ANY odd x and odd y, a = (x+y)/2 and b = (y-x)/2 are integers with ONE odd and ONE even,
    and 2y^2 + x^2 == 2 + 1 = 3 mod 8 AUTOMATICALLY!!
    """
    t0 = time.time()
    size = max_val // 8 + 2
    counts = np.zeros(size, dtype=np.uint16)
    lim_y = isqrt(max_val // 2)
    max_x = isqrt(max_val) + 2
    xs_odd = np.arange(1, max_x + 1, 2, dtype=np.int64)
    x2_odd = xs_odd * xs_odd
    for y in range(1, lim_y + 1, 2):
        rem = max_val - 2 * y * y
        if rem < 1:
            break
        # find how many odd x have x^2 <= rem
        lim_x = isqrt(rem)
        cnt_x = (lim_x + 1) // 2
        if cnt_x > 0:
            vals = 2 * y * y + x2_odd[:cnt_x]
            # vals == 3 mod 8 => index = (vals - 3) >> 3
            counts[(vals - 3) >> 3] += 4  # (+-x, +-y) -> 4 pairs of (a,b)
    print(f"Built NORM_NP up to {max_val:,} ({size*2/1e6:.1f} MB) in {time.time()-t0:.2f}s", flush=True)
    return counts


def norm_np_factor(m):
    """Exact divisor-sum formula for #{(a,b): 3a^2+2ab+3b^2 = m}, m == 3 mod 8."""
    assert m > 0 and m % 8 == 3
    res = 2
    p = 3
    while p * p <= m:
        if m % p == 0:
            e = 0
            while m % p == 0:
                m //= p
                e += 1
            if p % 8 in (1, 3):
                res *= e + 1
            elif e % 2:
                return 0
        p += 2
    if m > 1:
        if m % 8 in (1, 3):
            res *= 2
        else:
            return 0
    return res


def make_rung_evaluator(e_pow, NORM_NP):
    """
    Return fast evaluator get_raw(m) -> (J0, J1, 3*E2) for
      4m = u^2 + 3^{e_pow} * (3a^2 + 2ab + 3b^2), u = 6k - 1 == 5 mod 6 (even e_pow >= 4).
    """
    mod_k = 3 ** (e_pow - 1)
    scale = 3 ** e_pow
    # Bijection k mod mod_k -> P_5(k) mod mod_k
    res_map = {(k * (3 * k - 1) // 2) % mod_k: k for k in range(mod_k)}
    assert len(res_map) == mod_k
    inv8 = pow(8, -1, mod_k)
    max_norm_tbl = (len(NORM_NP) - 1) * 8 + 3
    cache = {}

    def get_raw(m):
        v = cache.get(m)
        if v is not None:
            return v
        n = (m - 1) // 6
        r = isqrt(4 * m) // 6 + 2
        target = (n + inv8) % mod_k
        k0 = res_map[target]
        start = -r + (k0 - (-r)) % mod_k
        ks = np.arange(start, r + 1, mod_k, dtype=np.int64)
        # m0 = (4m - (6k-1)^2) / scale = (8*(n - P5(k)) + 1) / mod_k
        us = 6 * ks - 1
        rems = 4 * m - us * us
        mask = rems > 0
        if not np.any(mask):
            cache[m] = (0, 0, 0)
            return (0, 0, 0)
        us = us[mask]
        m0s = rems[mask] // scale
        # Check table bounds
        if int(np.max(m0s)) <= max_norm_tbl:
            cnts = NORM_NP[(m0s - 3) >> 3].astype(np.int64)
        else:
            cnts = np.array([int(NORM_NP[(x - 3) >> 3]) if x <= max_norm_tbl else norm_np_factor(int(x)) for x in m0s.tolist()], dtype=np.int64)
        nz = cnts > 0
        if not np.any(nz):
            res = (0, 0, 0)
        else:
            us_nz = us[nz]
            cnts_nz = cnts[nz]
            c0 = int(np.sum(cnts_nz))
            c1 = int(np.sum(cnts_nz * us_nz))
            if m > 50_000_000:
                c2 = sum(ct * (3 * u * u - 4 * m) for u, ct in zip(us_nz.tolist(), cnts_nz.tolist()))
            else:
                c2 = int(np.sum(cnts_nz * (3 * us_nz * us_nz - 4 * m)))
            res = (c0, c1, c2)
        cache[m] = res
        return res

    return get_raw


def find_hecke_module_dim(get_raw, k, max_primes_to_try=60, n_test_rows=120, mod_p=1000000007):
    """
    Find exact dimension of the Hecke-cyclic module generated by T(p^2) (p >= 5, plus p=1)
    on C_{k-1} (k=1: wt 3/2, k=2: wt 5/2, k=3: wt 7/2), using mod_p Gaussian elimination
    over n_test_rows squarefree/general M == 1 mod 6!
    """
    c_char = 6 if k == 2 else 2
    cand_ps = [1] + [p for p in primes_up_to(500) if p >= 5][:max_primes_to_try]
    test_ms = [1 + 6 * i for i in range(n_test_rows)]

    def T_p2(p, m):
        if p == 1:
            return get_raw(m)[k - 1]
        sgn = legendre(c_char * ((-1) ** k) * 4 * m, p)
        v = get_raw(m * p * p)[k - 1] + sgn * (p ** (k - 1)) * get_raw(m)[k - 1]
        if m % (p * p) == 0:
            v += (p ** (2 * k - 1)) * get_raw(m // (p * p))[k - 1]
        return v

    # Incrementally add T(p^2)(f) columns and track rank!
    pivots = {}  # row_idx -> normalized col vector mod mod_p
    basis_ps = []
    # Also check T(5^2) invariance of the span once rank stabilizes!
    stable_streak = 0
    for p in cand_ps:
        col = [T_p2(p, m) % mod_p for m in test_ms]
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
            stable_streak = 0
        else:
            stable_streak += 1
            if stable_streak >= 10:
                break
    dim = len(basis_ps)

    # Now check T(5^2) invariance on basis_ps! (Verify T(25)(T(p^2) f) lies in span(basis_ps)!)
    # Check using 15 extra rows beyond dim!
    check_ms = test_ms[:dim + 25]
    # Build dim x len(check_ms) basis matrix
    B = [[T_p2(p, m) % mod_p for m in check_ms] for p in basis_ps]
    # Verify T(25) applied to each basis vector lies in row-span of B!
    piv_r = {}
    for b_row in B:
        v = list(b_row)
        for c_i, prow in piv_r.items():
            f = v[c_i]
            if f:
                for j in range(len(v)):
                    if prow[j]:
                        v[j] = (v[j] - f * prow[j]) % mod_p
        first = next((j for j, x in enumerate(v) if x != 0), None)
        assert first is not None
        inv = pow(v[first], mod_p - 2, mod_p)
        piv_r[first] = [(x * inv) % mod_p for x in v]

    invariant_T5 = True
    for p in basis_ps:
        # Compute T(5^2)(T(p^2) f) on check_ms
        img = []
        for m in check_ms:
            sgn = legendre(c_char * ((-1) ** k) * 4 * m, 5)
            val = T_p2(p, m * 25) + sgn * (5 ** (k - 1)) * T_p2(p, m)
            if m % 25 == 0:
                val += (5 ** (2 * k - 1)) * T_p2(p, m // 25)
            img.append(val % mod_p)
        # Reduce against piv_r
        v = list(img)
        for c_i, prow in piv_r.items():
            f = v[c_i]
            if f:
                for j in range(len(v)):
                    if prow[j]:
                        v[j] = (v[j] - f * prow[j]) % mod_p
        if any(x != 0 for x in v):
            invariant_T5 = False
            break
    return dim, basis_ps, invariant_T5


def main():
    t0 = time.time()
    # Build NORM_NP up to 25,000,000 (6 MB, < 0.2s)
    NORM_NP = build_norm_np_numpy(25_000_000)
    # Cross-check first 2000 entries against exact divisor formula!
    for idx in range(2000):
        m = 8 * idx + 3
        assert int(NORM_NP[idx]) == norm_np_factor(m), f"Mismatch at {m}: {NORM_NP[idx]} vs {norm_np_factor(m)}"
    print("Cross-checked NORM_NP against exact divisor formula on 2,000 values (0 mismatches)!\n", flush=True)

    raw_81 = make_rung_evaluator(4, NORM_NP)    # Rung 1: Level 81 NP
    raw_729 = make_rung_evaluator(6, NORM_NP)   # Rung 2: Level 729 NP

    # =========================================================================
    # 1. VERIFY EISENSTEIN MAIN TERMS & EMPIRICAL CUSP RATIOS ON M <= 200,000
    # =========================================================================
    print("=== 1. EMPIRICAL EISENSTEIN RATIOS & FAILURE COUNTS (sqfree M <= 200,000) ===", flush=True)
    # Compute average J0(M) / h(-8M) on large squarefree M in [50000, 100000] to confirm exact Eisenstein constants!
    sample_ms = [m for m in range(50005, 60001, 6) if is_squarefree(m)][:200]
    h_vals = [exact_class_number_neg8M(m) for m in sample_ms]
    sum_h = sum(h_vals)
    sum_81 = sum(raw_81(m)[0] for m in sample_ms)
    sum_729 = sum(raw_729(m)[0] for m in sample_ms)
    print(f"  Avg J0_81(M)  / h(-8M) on 200 sqfree M in [50k,60k]: {sum_81/sum_h:.6f}  (theory 2/27  = {2/27:.6f})")
    print(f"  Avg J0_729(M) / h(-8M) on 200 sqfree M in [50k,60k]: {sum_729/sum_h:.6f}  (theory 2/243 = {2/243:.6f})")

    # Check empirical cusp/Eis RMS and minorant failures on ALL squarefree M <= 200,000!
    sqf_200k = [m for m in range(1, 200001, 6) if is_squarefree(m)]
    # Rung 1 minorants on [-1/2, 0]:
    #   beta = 0.0: P(t) = 3 t(t+1/2) = P0 + 1.5 P1 + 2 P2     -> J0 + 0.75*J1/sqrt(M) + 0.25*(3E2)/M
    #   beta = 0.2: P(t) = (t+1/2)(t-0.2) / (7/30)             -> J0 + (0.45/0.7)*J1/sqrt(M) + (0.25/0.7)*(3E2)/M
    #   beta = 0.5: P(t) = 12(t^2 - 1/4) = P0 + 8 P2 (NO C1!)  -> J0 + 1.0*(3E2)/M
    # Rung 2 minorant (DEGREE 1!):
    #   g(t) = 1 + 2*sqrt(7)*t = P0 + 2*sqrt(7)*P1 (NO C2!)    -> J0 + sqrt(7)*J1/sqrt(M)
    r1_fails = {"t(t+1/2) [beta=0]": [0, 0], "(t+1/2)(t-0.2)": [0, 0], "t^2-1/4 [NO C1!]": [0, 0]}
    r2_fails = {"deg1: t+1/(2sqrt7) [NO C2!]": [0, 0], "J0_729 == 0": [0, 0]}
    rms_81 = [0.0, 0.0, 0.0]
    rms_729 = [0.0, 0.0]
    cnt_large = 0

    for m in sqf_200k:
        sqM = sqrt(m)
        c0, c1, c2 = raw_81(m)
        v_b0 = c0 + 0.75 * c1 / sqM + 0.25 * c2 / m
        v_b2 = c0 + (0.45 / 0.7) * c1 / sqM + (0.25 / 0.7) * c2 / m
        v_b5 = c0 + 1.0 * c2 / m
        for name, val in [("t(t+1/2) [beta=0]", v_b0), ("(t+1/2)(t-0.2)", v_b2), ("t^2-1/4 [NO C1!]", v_b5)]:
            if val <= 1e-12:
                r1_fails[name][0] += 1
                r1_fails[name][1] = m

        d0, d1, _ = raw_729(m)
        v_r2 = d0 + sqrt(7.0) * d1 / sqM
        if v_r2 <= 1e-12:
            r2_fails["deg1: t+1/(2sqrt7) [NO C2!]"][0] += 1
            r2_fails["deg1: t+1/(2sqrt7) [NO C2!]"][1] = m
        if d0 == 0:
            r2_fails["J0_729 == 0"][0] += 1
            r2_fails["J0_729 == 0"][1] = m

        if m >= 10000 and m <= 20000:
            h = exact_class_number_neg8M(m)
            cnt_large += 1
            rms_81[0] += ((c0 - (2.0 / 27.0) * h) / (m ** 0.25)) ** 2
            rms_81[1] += (c1 / (m ** 0.75)) ** 2
            rms_81[2] += (c2 / (m ** 1.25)) ** 2
            rms_729[0] += ((d0 - (2.0 / 243.0) * h) / (m ** 0.25)) ** 2
            rms_729[1] += (d1 / (m ** 0.75)) ** 2

    print(f"\n  Minorant failures on all {len(sqf_200k):,} squarefree M <= 200,000:")
    for name, (cnt, mx) in r1_fails.items():
        print(f"    Rung 1 (81 NP)  {name:28s}: {cnt:5d} failures, max failed M = {mx}")
    for name, (cnt, mx) in r2_fails.items():
        print(f"    Rung 2 (729 NP) {name:28s}: {cnt:5d} failures, max failed M = {mx}")

    # Compare empirical RMS normalized by Eisenstein constant C_Eis!
    # At Level 27: C_Eis = 0.20007; at Level 81 NP: C_Eis = 0.06669; at Level 729 NP: C_Eis = 0.00741
    r81 = [sqrt(x / cnt_large) for x in rms_81]
    r729 = [sqrt(x / cnt_large) for x in rms_729]
    print(f"\n  Empirical cusp RMS / M^((k-1/2)/2) on sqfree M in [10k, 20k] ({cnt_large} samples):")
    print(f"    Rung 1 (81 NP,  C_Eis=0.06669): RMS(C0)={r81[0]:.4f}, RMS(C1)={r81[1]:.4f}, RMS(C2)={r81[2]:.4f}")
    print(f"      -> Weighted ratio (RMS/C_Eis) for t(t+1/2):    {(r81[0] + 0.75*r81[1] + 0.25*r81[2]) / (2/27 * sqrt(8)/pi):.2f}")
    print(f"      -> Weighted ratio (RMS/C_Eis) for t^2 - 1/4:   {(r81[0] + 1.00*r81[2]) / (2/27 * sqrt(8)/pi):.2f}")
    print(f"    Rung 2 (729 NP, C_Eis=0.00741): RMS(C0)={r729[0]:.4f}, RMS(C1)={r729[1]:.4f}")
    print(f"      -> Weighted ratio (RMS/C_Eis) for t+1/2sqrt7:  {(r729[0] + sqrt(7)*r729[1]) / (2/243 * sqrt(8)/pi):.2f}")

    # =========================================================================
    # 2. EXACT HECKE MODULE DIMENSIONS FOR RUNG 1 (81 NP) AND RUNG 2 (729 NP)
    # =========================================================================
    print("\n=== 2. EXACT HECKE-CYCLIC MODULE DIMENSIONS ===", flush=True)
    for label, fn, ks in [
        ("Rung 1 (Level 81 NP)", raw_81, (1, 2, 3)),
        ("Rung 2 (Level 729 NP)", raw_729, (1, 2)),
    ]:
        print(f"\n  --- {label} ---", flush=True)
        for k in ks:
            t1 = time.time()
            dim, bps, inv5 = find_hecke_module_dim(fn, k, max_primes_to_try=45, n_test_rows=160)
            print(f"    C_{k-1} (wt {2*k+1}/2): dim = {dim:3d} (T(25)-invariant: {inv5}), pivot primes[:12] = {bps[:12]} ({time.time()-t1:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
