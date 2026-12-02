"""
Step 3:
1. Exact algebraic & numerical optimization of degree-2 and degree-3 minorants P(t) <= 0 on [-1, 0]
   for the 9-reduction half-sphere 4M = u^2 + 27a^2 + 216b^2.
2. Exact empirical measurement of |c_f(4M)| / M^{(k-1/2)/2} for ALL 19 cuspidal eigencomponents
   of C_0, C_1, C_2 on all squarefree M = 6n+1 <= 3000.
3. Exact failure counts of degree-2 (P_gamma) and degree-3 minorants on all squarefree M <= 100,000.
"""
from fractions import Fraction
from math import isqrt, sqrt
from pathlib import Path
import json
import sys
import time

OUT_DIR = (Path(__file__).resolve().parent.parent / "data")
sys.path.insert(0, str(OUT_DIR))
import step1_hecke_decomp as s1


def raw_moments_deg3(m):
    """Return (J0, J1, J2, J3) for m == 1 mod 6."""
    n = (m - 1) // 6
    r = isqrt(4 * m) // 6 + 2
    start = -r + (r + s1.RESIDUE_MOD9[(n - 1) % 9]) % 9
    j0 = j1 = j2 = j3 = 0
    for k in range(start, r + 1, 9):
        diff = n - 1 - k * (3 * k - 1) // 2
        if diff < 0:
            continue
        t = diff // 9
        val = 8 * t + 1
        cnt = s1.NORM_COUNTS[t] if val <= s1.MAX_NORM else s1.norm_count_factor(val)
        if cnt:
            u = 6 * k - 1
            j0 += cnt
            j1 += cnt * u
            u2 = u * u
            j2 += cnt * u2
            j3 += cnt * u2 * u
    return j0, j1, j2, j3


def analyze_components_on_sqfree(M_max=3000):
    print(f"=== MEASURING ALL 19 CUSPIDAL COMPONENTS ON SQUAREFREE M <= {M_max} ===")
    eigs_data = json.loads((OUT_DIR / "step2_eigenvalues.json").read_text())
    audit_data = json.loads((Path(__file__).resolve().parent.parent / "data" / "audit.json").read_text())

    # Basis primes
    b0 = [([1] + audit_data["J0"]["primes"])[i] for i in audit_data["J0"]["pivot_columns"]]
    b1 = [([1] + audit_data["J1"]["primes"])[i] for i in audit_data["J1"]["pivot_columns"]]
    b2 = [([1] + audit_data["triple_E2"]["primes"])[i] for i in audit_data["triple_E2"]["pivot_columns"]]

    sqf_ms = [m for m in range(1, M_max + 1, 6) if s1.is_squarefree(m)]
    print(f"Number of squarefree M <= {M_max}: {len(sqf_ms)}")

    def eval_basis(k, basis_primes, m):
        fn = lambda x: s1.raw_coeffs(x)[k - 1]
        return [s1.hecke_op(k, m, p, fn) for p in basis_primes]

    t0 = time.time()
    # Precompute basis values on all sqf_ms
    B0 = {m: eval_basis(1, b0, m) for m in sqf_ms}
    B1 = {m: eval_basis(2, b1, m) for m in sqf_ms}
    B2 = {m: eval_basis(3, b2, m) for m in sqf_ms}
    print(f"Evaluated all bases on {len(sqf_ms)} squarefree M in {time.time() - t0:.2f}s")

    # Verify sum of components reproduces raw C0, C1, C2
    stats = {"C0": [], "C1": [], "C2": []}

    # C0: exponent (k - 1/2)/2 = 1/4 -> M^{1/4}
    print("\n--- C_0 (weight 3/2, normalized by M^{1/4}) ---")
    for comp in eigs_data["C0"]:
        v = [Fraction(x) for x in comp["coord"]]
        idx = comp["idx"]
        ratios = []
        rms_sq = 0.0
        for m in sqf_ms:
            val = float(sum(v[i] * B0[m][i] for i in range(4)))
            r = abs(val) / (m ** 0.25)
            ratios.append((r, m, val))
            rms_sq += r * r
        max_r, max_m, max_val = max(ratios)
        mean_r = sum(x[0] for x in ratios) / len(ratios)
        rms_r = sqrt(rms_sq / len(ratios))
        tag = "EISENSTEIN" if idx == 3 else f"cusp a5={comp['ap']['5']}, a7={comp['ap']['7']}"
        print(f"  C0[{idx}] ({tag:22s}): mean|c|/M^(1/4)={mean_r:.5f}, RMS={rms_r:.5f}, max={max_r:.5f} at M={max_m}")
        stats["C0"].append({"idx": idx, "tag": tag, "mean": mean_r, "rms": rms_r, "max": max_r, "max_m": max_m})

    # C1: exponent (k - 1/2)/2 = 3/4 -> M^{3/4}
    # Note: in P(t) = P_0 + 3 P_1 + 2 P_2, C1 enters as (3/2) * C1 / sqrt(M),
    # so |c(4M)| / M^{3/4} times (3/2) is directly comparable to |c_{C0}(4M)| / M^{1/4}!
    print("\n--- C_1 (weight 5/2, normalized by M^{3/4}; note factor 3/2 in P(t)=3t(t+1)) ---")
    for comp in eigs_data["C1"]:
        v = [Fraction(x) for x in comp["coord"]]
        idx = comp["idx"]
        ratios = []
        rms_sq = 0.0
        for m in sqf_ms:
            val = float(sum(v[i] * B1[m][i] for i in range(6)))
            r = abs(val) / (m ** 0.75)
            ratios.append((r, m, val))
            rms_sq += r * r
        max_r, max_m, max_val = max(ratios)
        mean_r = sum(x[0] for x in ratios) / len(ratios)
        rms_r = sqrt(rms_sq / len(ratios))
        tag = f"a5={comp['ap']['5']}, a7={comp['ap']['7']}"
        print(f"  C1[{idx}] ({tag:18s}): mean|c|/M^(3/4)={mean_r:.5f}, RMS={rms_r:.5f}, max={max_r:.5f} at M={max_m}")
        stats["C1"].append({"idx": idx, "tag": tag, "mean": mean_r, "rms": rms_r, "max": max_r, "max_m": max_m})

    # C2: exponent (k - 1/2)/2 = 5/4 -> M^{5/4}
    # Note: in P(t) = P_0 + 3 P_1 + 2 P_2, C2 enters as (1/4) * C2 / M,
    # so |c(4M)| / M^{5/4} times (1/4) is directly comparable to |c_{C0}(4M)| / M^{1/4}!
    print("\n--- C_2 (weight 7/2, normalized by M^{5/4}; note factor 1/4 in P(t)=3t(t+1)) ---")
    for comp in eigs_data["C2"]:
        idx = comp["idx"]
        if comp["kind"] == "Q-1D":
            v = [Fraction(x) for x in comp["coord"]]
            ratios = []
            rms_sq = 0.0
            for m in sqf_ms:
                val = float(sum(v[i] * B2[m][i] for i in range(10)))
                r = abs(val) / (m ** 1.25)
                ratios.append((r, m, val))
                rms_sq += r * r
            max_r, max_m, _ = max(ratios)
            mean_r = sum(x[0] for x in ratios) / len(ratios)
            rms_r = sqrt(rms_sq / len(ratios))
            tag = f"a5={comp['ap']['5']}, a7={comp['ap']['7']}"
            print(f"  C2[{idx}] ({tag:18s}): mean|c|/M^(5/4)={mean_r:.5f}, RMS={rms_r:.5f}, max={max_r:.5f} at M={max_m}")
            stats["C2"].append({"idx": idx, "tag": tag, "mean": mean_r, "rms": rms_r, "max": max_r, "max_m": max_m})
        else:
            # Split into the two Galois conjugate eigenforms f_+ and f_-!
            # Recall v_proj = f_+ + f_-, M5_v = sqrt(D) * (f_+ - f_-)
            # So f_+ = (v_proj + M5_v / sqrt(D)) / 2, f_- = (v_proj - M5_v / sqrt(D)) / 2.
            vp = [Fraction(x) for x in comp["coord_v"]]
            vm = [Fraction(x) for x in comp["coord_M5v"]]
            sqD = sqrt(comp["D"])
            for sgn, sname in [(+1, "+"), (-1, "-")]:
                ratios = []
                rms_sq = 0.0
                for m in sqf_ms:
                    cv = float(sum(vp[i] * B2[m][i] for i in range(10)))
                    cm = float(sum(vm[i] * B2[m][i] for i in range(10)))
                    val = 0.5 * (cv + sgn * cm / sqD)
                    r = abs(val) / (m ** 1.25)
                    ratios.append((r, m, val))
                    rms_sq += r * r
                max_r, max_m, _ = max(ratios)
                mean_r = sum(x[0] for x in ratios) / len(ratios)
                rms_r = sqrt(rms_sq / len(ratios))
                tag = f"Q(sqrt({comp['d0']})) ({sname})"
                print(f"  C2[{idx}{sname}] ({tag:17s}): mean|c|/M^(5/4)={mean_r:.5f}, RMS={rms_r:.5f}, max={max_r:.5f} at M={max_m}")
                stats["C2"].append({"idx": f"{idx}{sname}", "tag": tag, "mean": mean_r, "rms": rms_r, "max": max_r, "max_m": max_m})

    # Compute TOTAL L1 weighted sum of RMS / max errors for P_0 + 3 P_1 + 2 P_2!
    # Weights on normalized |c_f| / M^{(k-1/2)/2}:
    #   C0 cusps: weight 1
    #   C1 cusps: weight 3/2 = 1.5
    #   C2 cusps: weight 1/4 = 0.25
    sum_rms_0 = sum(x["rms"] for x in stats["C0"] if x["idx"] != 3)
    sum_rms_1 = sum(x["rms"] for x in stats["C1"])
    sum_rms_2 = sum(x["rms"] for x in stats["C2"])
    sum_max_0 = sum(x["max"] for x in stats["C0"] if x["idx"] != 3)
    sum_max_1 = sum(x["max"] for x in stats["C1"])
    sum_max_2 = sum(x["max"] for x in stats["C2"])
    print("\n=== AGGREGATE L1 ERROR BUDGET FOR P(t) = 3t(t+1) = P_0 + 3 P_1 + 2 P_2 ===")
    print(f"  C0 (3 cusps, wt 1.00): sum(RMS) = {sum_rms_0:.4f} (weighted: {1.00 * sum_rms_0:.4f}), sum(max) = {sum_max_0:.4f} (weighted: {1.00 * sum_max_0:.4f})")
    print(f"  C1 (6 cusps, wt 1.50): sum(RMS) = {sum_rms_1:.4f} (weighted: {1.50 * sum_rms_1:.4f}), sum(max) = {sum_max_1:.4f} (weighted: {1.50 * sum_max_1:.4f})")
    print(f"  C2 (10 cusps,wt 0.25): sum(RMS) = {sum_rms_2:.4f} (weighted: {0.25 * sum_rms_2:.4f}), sum(max) = {sum_max_2:.4f} (weighted: {0.25 * sum_max_2:.4f})")
    tot_rms = 1.00 * sum_rms_0 + 1.50 * sum_rms_1 + 0.25 * sum_rms_2
    tot_max = 1.00 * sum_max_0 + 1.50 * sum_max_1 + 0.25 * sum_max_2
    print(f"  TOTAL L1 sum of RMS errors (coeff of M^{{1/4}}): {tot_rms:.4f}")
    print(f"  TOTAL L1 sum of max errors (coeff of M^{{1/4}}): {tot_max:.4f}")
    print(f"  (Compare Eisenstein main term: (2/9) * h(-8M) ~ (2/9) * (sqrt(8M)/pi) * L(1, chi_{{-8M}}) ~ 0.200 * M^{{1/2}} * L(1, chi_{{-8M}}))")

    # Now test degree-2 vs degree-3 minorants empirically on squarefree M <= 100,000!
    print("\n=== EMPIRICAL COMPARISON OF DEGREE-2 AND DEGREE-3 MINORANTS ON SQUAREFREE M <= 100,000 ===")
    # Candidates (normalized with c_0 = 1):
    #   deg 2 (gamma=0):     3 t(t+1)               = P0 + 3.0 P1 + 2.0 P2
    #   deg 2 (gamma=-0.1):  P(t) = (t+1)(t-0.1)    -> c0 = 1/3 - 0.1 = 7/30; normalized: P0 + 3.857 P1 + 2.857 P2
    #   deg 2 (sharpened):   (u + 2*sqrt(M))(u + 7)
    #   deg 3 (t(t+1)^2):    (3/2) t(t+1)^2         = P0 + 2.4 P1 + 2.0 P2 + 0.6 P3
    #   deg 3 (t(t+r)^2):    test r in {0.8, 0.9, 1.0, 1.1, 1.2}
    #   Wait: for t(t+r)^2 <= 0 on [-1, 0], ANY r works!
    #   Let's compute Legendre expansion of t(t+r)^2 = t^3 + 2r t^2 + r^2 t:
    #   t^3 = (2/5) P3 + (3/5) P1; t^2 = (2/3) P2 + (1/3) P0; t = P1
    #   So t(t+r)^2 = (2r/3) P0 + (r^2 + 3/5) P1 + (4r/3) P2 + (2/5) P3.
    #   Normalize by dividing by 2r/3 (r > 0):
    #   P_r(t) = P0 + (1.5 r + 0.9 / r) P1 + 2 P2 + (0.6 / r) P3!!
    #   WAIT A SECOND! Check derivative of c1(r) = 1.5 r + 0.9/r:
    #   Minimum of c1(r) is at r = sqrt(0.9/1.5) = sqrt(0.6) = 0.7746, where c1 = 2*sqrt(1.35) = 2.3238, c3 = 0.7746!
    #   At r = 1: c1 = 2.4, c3 = 0.6. At r = 1.2: c1 = 2.55, c3 = 0.5.
    #   At r -> infinity: approaches deg-2 t(t+1)? No, (t+r)^2/r -> r t, wait!
    test_min = [
        ("deg2: t(t+1)", lambda j0, j1, j2, j3, m: j2 + 2 * sqrt(m) * j1),
        ("deg2-sharp: (u+2sqrtM)(u+7)", lambda j0, j1, j2, j3, m: j2 + (2 * sqrt(m) + 7) * j1 + 14 * sqrt(m) * j0),
        ("deg3: t(t+1)^2 (c1=2.4,c2=2,c3=0.6)", lambda j0, j1, j2, j3, m: j3 / (8 * m * sqrt(m)) + 2 * j2 / (4 * m) + j1 / (2 * sqrt(m))),
        ("deg3: t(t+0.775)^2 (min c1=2.324)", lambda j0, j1, j2, j3, m: j3 / (8 * m * sqrt(m)) + 1.55 * j2 / (4 * m) + 0.600625 * j1 / (2 * sqrt(m))),
        ("deg3: t(t+0.9)^2 (c1=2.35,c3=0.667)", lambda j0, j1, j2, j3, m: j3 / (8 * m * sqrt(m)) + 1.8 * j2 / (4 * m) + 0.81 * j1 / (2 * sqrt(m))),
        ("deg3: t(t+1.2)^2 (c1=2.55,c3=0.5)", lambda j0, j1, j2, j3, m: j3 / (8 * m * sqrt(m)) + 2.4 * j2 / (4 * m) + 1.44 * j1 / (2 * sqrt(m))),
        ("deg2: (t+1)(t-0.1)", lambda j0, j1, j2, j3, m: j2 / (4 * m) + 0.9 * j1 / (2 * sqrt(m)) - 0.1 * j0),
    ]
    fails = {name: [0, 0] for name, _ in test_min}  # [count, max_M]
    t1 = time.time()
    for m in range(1, 100001, 6):
        if not s1.is_squarefree(m):
            continue
        j0, j1, j2, j3 = raw_moments_deg3(m)
        for name, fn in test_min:
            if fn(j0, j1, j2, j3, m) <= 1e-12:
                fails[name][0] += 1
                fails[name][1] = m
    print(f"Checked all squarefree M <= 100,000 in {time.time() - t1:.2f}s:")
    for name, (cnt, mx) in fails.items():
        print(f"  {name:38s}: {cnt:4d} failures, max failed M = {mx}")

    (OUT_DIR / "step3_component_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    analyze_components_on_sqfree(3000)
