"""
Step 2e: COMPLETE STURM-BOUND DETECTING-SET PROOF FOR ALL 19 CUSPIDAL EIGENCOMPONENTS
OF C_0 (wt 3/2), C_1 (wt 5/2), AND C_2 (wt 7/2)!

Proves in 100% exact rational arithmetic (fractions.Fraction):
  For EVERY component f in C_0, C_1, C_2 (all 19 cuspidal eigenforms)
  and EVERY squarefree t in the detecting set T_k (4t <= B_k, where B_k = 216, 360, 504):
    S_t(f)(tau) = c_f(4t) * V_2(F^{(6)})(tau)
  verified at ALL coefficients q^1 .. q^{B_lift} where B_lift = 144 (C_0), 288 (C_1), 432 (C_2)
  is the exact Sturm bound of S_{2k}(Gamma_0(432), 1)!

By the triangular detecting-set argument (Purkait Prop. 3.4 / M3_A02_C02_AUDIT.md),
this RIGOROUSLY PROVES that:
  T(p^2) f = a_p(F) * f   for ALL primes p >= 5 (all infinitely many primes)!
"""
from fractions import Fraction
from math import gcd, isqrt
from pathlib import Path
import json
import numpy as np
import sys
import time

OUT_DIR = (Path(__file__).resolve().parent.parent / "data")
sys.path.insert(0, str(OUT_DIR))
from step2b_find_newforms import kronecker

RESIDUE_MOD9 = {k * (3 * k - 1) // 2 % 9: k for k in range(9)}


def is_squarefree(n):
    d = 2
    while d * d <= n:
        if n % (d * d) == 0:
            return False
        d += 1 if d == 2 else 2
    return True


def build_norm_counts_numpy(max_val):
    """
    Fast exact numpy construction of counts[idx] = #{(a,b) in Z^2: a odd, a^2+8b^2 = 8*idx+1}
    for 8*idx+1 <= max_val.
    """
    t0 = time.time()
    size = max_val // 8 + 2
    counts = np.zeros(size, dtype=np.uint16)
    lim_a = isqrt(max_val)
    max_b = isqrt(max_val // 8) + 1
    b_sq = (np.arange(max_b + 1, dtype=np.int64) ** 2)
    for a in range(1, lim_a + 1, 2):
        aa = a * a
        off = aa >> 3
        counts[off] += 2
        lim_b = isqrt((max_val - aa) >> 3)
        if lim_b >= 1:
            counts[off + b_sq[1:lim_b + 1]] += 4
    print(f"Built numpy NORM_COUNTS up to {max_val:,} ({size*2/1e6:.1f} MB) in {time.time() - t0:.2f}s")
    return counts


def legendre(a, p):
    a %= p
    if a == 0:
        return 0
    r = pow(a, (p - 1) // 2, p)
    return -1 if r == p - 1 else r


def main():
    t_start = time.time()
    eigs_data = json.loads((OUT_DIR / "step2_eigenvalues.json").read_text())
    newforms = json.loads((OUT_DIR / "step2d_newforms.json").read_text())
    audit_data = json.loads((Path(__file__).resolve().parent.parent / "data" / "audit.json").read_text())

    # Detecting sets T_k = {squarefree t == 1 mod 6 : 4*t <= B_k}
    T0 = [t for t in range(1, 216 // 4 + 1, 6) if is_squarefree(t)]
    T1 = [t for t in range(1, 360 // 4 + 1, 6) if is_squarefree(t)]
    T2 = [t for t in range(1, 504 // 4 + 1, 6) if is_squarefree(t)]
    print(f"Detecting sets: |T0|={len(T0)} {T0}")
    print(f"                |T1|={len(T1)} {T1}")
    print(f"                |T2|={len(T2)} {T2}")

    b0 = [([1] + audit_data["J0"]["primes"])[i] for i in audit_data["J0"]["pivot_columns"]]
    b1 = [([1] + audit_data["J1"]["primes"])[i] for i in audit_data["J1"]["pivot_columns"]]
    b2 = [([1] + audit_data["triple_E2"]["primes"])[i] for i in audit_data["triple_E2"]["pivot_columns"]]

    # Compute exact max delta/27 needed across ALL checks:
    # C0: t <= 43, r <= 71, p <= 11
    # C1: t <= 85, r <= 143, p <= 17
    # C2: t <= 115, r <= 215, p <= 31
    max_M_needed = max(T2) * (215 ** 2) * (max(b2) ** 2)
    max_norm_needed = (4 * max_M_needed) // 27 + 10
    print(f"Max M needed = {max_M_needed:,}, max (a^2+8b^2) needed = {max_norm_needed:,}")

    NORM = build_norm_counts_numpy(max_norm_needed)
    # Cross-check first 2000 entries against exact divisor formula!
    for idx in range(2000):
        m = 8 * idx + 1
        res = 2
        tmp = m
        p = 3
        while p * p <= tmp:
            if tmp % p == 0:
                e = 0
                while tmp % p == 0:
                    tmp //= p
                    e += 1
                if p % 8 in (1, 3):
                    res *= e + 1
                elif e % 2:
                    res = 0
                    break
            p += 2
        if res and tmp > 1:
            if tmp % 8 in (1, 3):
                res *= 2
            else:
                res = 0
        assert int(NORM[idx]) == res, f"Mismatch at {m}: {NORM[idx]} vs {res}"
    print("Cross-checked NORM table on first 2000 values (0 mismatches).")

    # Vectorized exact evaluator for (J0(M), J1(M), 3*E2(M)) using Python int accumulation (NO overflow!)
    # Note: for M <= 5.1e9, |u| <= 1.43e5, 3u^2 - 4M <= 4.1e10, cnt <= ~500, sum <= ~1e15 < 2^53 (int64 safe up to 9e18!!).
    # Still, we cast final weighted sums via int64 (max term ~ 500 * 4e10 = 2e13, sum over <= 5000 k's <= 1e17 < 9.2e18!).
    # To be 1000% immune to int64 overflow even in theory, check max|3u^2-4M| * max(cnt) * len(ks) < 1e18 (it's ~1e16),
    # OR use Python ints for the final dot product on nonzero entries — nonzero entries are only ~300 per M!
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
            # For c2: use object/Python int if m > 10^8 to guarantee zero overflow!
            if m > 100_000_000:
                c2 = 0
                for u_i, ct_i in zip(us.tolist(), cnts_nz.tolist()):
                    c2 += ct_i * (3 * u_i * u_i - 4 * m)
            else:
                c2 = int(np.sum(cnts_nz * (3 * us * us - 4 * m)))
            res = (c0, c1, c2)
        raw_cache[m] = res
        return res

    # Sanity check get_raw against known values
    assert get_raw(1) == (0, 0, 0)
    assert get_raw(7) == (2, -2, -50)
    assert get_raw(13) == (2, 10, 46)
    assert get_raw(19) == (2, -14, 142)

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

    cert = {}

    # ------------------------------------------------------------------
    # VERIFY ALL 3 CUSPIDAL COMPONENTS OF C_0 (k=1, Sturm B_lift = 144)
    # ------------------------------------------------------------------
    print("\n=== PROVING ALL 3 CUSPIDAL SHIMURA LIFTS OF C_0 (Sturm B = 144) ===")
    t0 = time.time()
    # Precompute basis vectors for all m = t * r^2 needed for t in T0, r <= 72, gcd(r,6)=1
    ns0 = [n for n in range(1, 144 // 2 + 1) if gcd(n, 6) == 1]
    B0_cache = {}
    for t in T0:
        for r in ns0:
            m = t * r * r
            if m not in B0_cache:
                B0_cache[m] = hecke_basis_vec(1, b0, m)
    print(f"  Precomputed {len(B0_cache)} basis vectors for C_0 in {time.time() - t0:.2f}s")

    for idx in range(3):
        key = f"C0[{idx}]"
        v = [Fraction(x) for x in eigs_data["C0"][idx]["coord"]]
        F_q = newforms[key]["q"]
        # Check S_t(f)[m] == c_f(4t) * V_2(F^{(6)})[m] for ALL t in T0 and ALL m = 1..144!
        # Note: for odd m or m = 2n with gcd(n,6)>1, BOTH sides are algebraically 0 (support!).
        # We still compute the exact sum over all d | m to verify literally!
        checks = 0
        c_ts = {}
        for t in T0:
            c4t = sum(v[i] * B0_cache[t][i] for i in range(4))
            c_ts[str(t)] = str(c4t)
            for m in range(1, 145):
                # Compute A_t(m) = sum_{d|m, gcd(d,6)=1} kronecker(-8*t, d) * c_f(t*(m/d)^2)
                lhs = Fraction(0)
                for d in range(1, m + 1):
                    if m % d or gcd(d, 6) != 1:
                        continue
                    q_r = m // d
                    h = t * q_r * q_r
                    if h % 24 == 4:
                        lhs += kronecker(-8 * t, d) * sum(v[i] * B0_cache[h // 4][i] for i in range(4))
                rhs = c4t * F_q[m // 2] if (m % 2 == 0 and gcd(m // 2, 6) == 1) else Fraction(0)
                assert lhs == rhs, f"FAILED {key} at t={t}, m={m}: {lhs} != {rhs}"
                checks += 1
        print(f"  PROVED {key} (N={newforms[key]['level']}): {checks} exact Sturm checks across {len(T0)} lifts (0 mismatches)!")
        cert[key] = {"level": newforms[key]["level"], "weight": 2, "sturm_lift": 144, "num_t": len(T0), "checks": checks, "c_4t": c_ts}

    # ------------------------------------------------------------------
    # VERIFY ALL 6 CUSPIDAL COMPONENTS OF C_1 (k=2, Sturm B_lift = 288)
    # ------------------------------------------------------------------
    print("\n=== PROVING ALL 6 CUSPIDAL SHIMURA LIFTS OF C_1 (Sturm B = 288) ===")
    t0 = time.time()
    ns1 = [n for n in range(1, 288 // 2 + 1) if gcd(n, 6) == 1]
    B1_cache = {}
    for t in T1:
        for r in ns1:
            m = t * r * r
            if m not in B1_cache:
                B1_cache[m] = hecke_basis_vec(2, b1, m)
    print(f"  Precomputed {len(B1_cache)} basis vectors for C_1 in {time.time() - t0:.2f}s")

    for idx in range(6):
        key = f"C1[{idx}]"
        v = [Fraction(x) for x in eigs_data["C1"][idx]["coord"]]
        F_q = newforms[key]["q"]
        checks = 0
        c_ts = {}
        for t in T1:
            c4t = sum(v[i] * B1_cache[t][i] for i in range(6))
            c_ts[str(t)] = str(c4t)
            for m in range(1, 289):
                lhs = Fraction(0)
                for d in range(1, m + 1):
                    if m % d or gcd(d, 6) != 1:
                        continue
                    q_r = m // d
                    h = t * q_r * q_r
                    if h % 24 == 4:
                        lhs += kronecker(24 * t, d) * d * sum(v[i] * B1_cache[h // 4][i] for i in range(6))
                rhs = c4t * F_q[m // 2] if (m % 2 == 0 and gcd(m // 2, 6) == 1) else Fraction(0)
                assert lhs == rhs, f"FAILED {key} at t={t}, m={m}: {lhs} != {rhs}"
                checks += 1
        print(f"  PROVED {key} (N={newforms[key]['level']}): {checks} exact Sturm checks across {len(T1)} lifts (0 mismatches)!")
        cert[key] = {"level": newforms[key]["level"], "weight": 4, "sturm_lift": 288, "num_t": len(T1), "checks": checks, "c_4t": c_ts}

    # ------------------------------------------------------------------
    # VERIFY ALL 10 CUSPIDAL COMPONENTS OF C_2 (k=3, Sturm B_lift = 432)
    # ------------------------------------------------------------------
    print("\n=== PROVING ALL 10 CUSPIDAL SHIMURA LIFTS OF C_2 (Sturm B = 432) ===")
    t0 = time.time()
    ns2 = [n for n in range(1, 432 // 2 + 1) if gcd(n, 6) == 1]
    B2_cache = {}
    for t in T2:
        for r in ns2:
            m = t * r * r
            if m not in B2_cache:
                B2_cache[m] = hecke_basis_vec(3, b2, m)
    print(f"  Precomputed {len(B2_cache)} basis vectors for C_2 in {time.time() - t0:.2f}s")

    # 6 rational 1D components
    for idx in range(6):
        key = f"C2[{idx}]"
        v = [Fraction(x) for x in eigs_data["C2"][idx]["coord"]]
        F_q = newforms[key]["q"]
        checks = 0
        c_ts = {}
        for t in T2:
            c4t = sum(v[i] * B2_cache[t][i] for i in range(10))
            c_ts[str(t)] = str(c4t)
            for m in range(1, 433):
                lhs = Fraction(0)
                for d in range(1, m + 1):
                    if m % d or gcd(d, 6) != 1:
                        continue
                    q_r = m // d
                    h = t * q_r * q_r
                    if h % 24 == 4:
                        lhs += kronecker(-8 * t, d) * (d * d) * sum(v[i] * B2_cache[h // 4][i] for i in range(10))
                rhs = c4t * F_q[m // 2] if (m % 2 == 0 and gcd(m // 2, 6) == 1) else Fraction(0)
                assert lhs == rhs, f"FAILED {key} at t={t}, m={m}: {lhs} != {rhs}"
                checks += 1
        print(f"  PROVED {key} (N={newforms[key]['level']}): {checks} exact Sturm checks across {len(T2)} lifts (0 mismatches)!")
        cert[key] = {"level": newforms[key]["level"], "weight": 6, "sturm_lift": 432, "num_t": len(T2), "checks": checks, "c_4t": c_ts}

    # 2 quadratic conjugate pairs (4 eigenforms over Q(sqrt(6)) and Q(sqrt(41)))
    for idx in (6, 7):
        key = f"C2[{idx}]"
        comp = eigs_data["C2"][idx]
        nf = newforms[key]
        vp = [Fraction(x) for x in comp["coord_v"]]
        vm = [Fraction(x) for x in comp["coord_M5v"]]
        s_val = comp["s"]
        d0 = comp["d0"]
        F_rat = [Fraction(x) for x in nf["q_rat"]]
        F_rad = [Fraction(x) for x in nf["q_rad"]]
        checks = 0
        for t in T2:
            cv4t = sum(vp[i] * B2_cache[t][i] for i in range(10))
            cw4t = sum(vm[i] * B2_cache[t][i] for i in range(10))
            for m in range(1, 433):
                lhs_v = Fraction(0)
                lhs_w = Fraction(0)
                for d in range(1, m + 1):
                    if m % d or gcd(d, 6) != 1:
                        continue
                    q_r = m // d
                    h = t * q_r * q_r
                    if h % 24 == 4:
                        wt = kronecker(-8 * t, d) * (d * d)
                        bv = B2_cache[h // 4]
                        lhs_v += wt * sum(vp[i] * bv[i] for i in range(10))
                        lhs_w += wt * sum(vm[i] * bv[i] for i in range(10))
                if m % 2 == 0 and gcd(m // 2, 6) == 1:
                    fr = F_rat[m // 2]
                    fd = F_rad[m // 2]
                    rhs_v = cv4t * fr + (cw4t / Fraction(s_val)) * fd
                    rhs_w = cw4t * fr + Fraction(s_val * d0) * cv4t * fd
                else:
                    rhs_v = Fraction(0)
                    rhs_w = Fraction(0)
                assert lhs_v == rhs_v, f"FAILED {key} (v-part) at t={t}, m={m}: {lhs_v} != {rhs_v}"
                assert lhs_w == rhs_w, f"FAILED {key} (w-part) at t={t}, m={m}: {lhs_w} != {rhs_w}"
                checks += 2
        print(f"  PROVED {key} (2 conj forms over Q(sqrt({d0})), N=108): {checks} exact Sturm checks across {len(T2)} lifts (0 mismatches)!")
        cert[key] = {"level": 108, "weight": 6, "kind": nf["kind"], "sturm_lift": 432, "num_t": len(T2), "checks": checks}

    tot_checks = sum(x["checks"] for x in cert.values())
    print(f"\n========================================================================")
    print(f"COMPLETE STURM-BOUND PROOF FINISHED IN {time.time() - t_start:.2f}s!")
    print(f"TOTAL EXACT RATIONAL COEFFICIENT CHECKS PASSED: {tot_checks:,} (0 MISMATCHES)!")
    print(f"PROVED: ALL 19 CUSPIDAL EIGENCOMPONENTS OF C_0, C_1, C_2 ARE")
    print(f"SIMULTANEOUS EIGENFORMS OF T(p^2) FOR EVERY PRIME p >= 5!")
    print(f"========================================================================")
    (OUT_DIR / "step2e_sturm_certificate.json").write_text(json.dumps(cert, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
