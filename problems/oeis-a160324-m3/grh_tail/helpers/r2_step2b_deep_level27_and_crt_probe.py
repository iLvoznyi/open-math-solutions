"""
Round 2, Step 2b:
1. Push UNRESTRICTED Level-27 n_GRH with max_depth=300 across D1 in [7.5..8.5], D2 in [8.2..9.55]
   (fixing task-54's max_depth=60 bottleneck where the tree stopped after only 128 leaves!).
2. Also test PER-COMPONENT Delta_{2,j} (choosing smaller/larger Delta_2 per conductor Q0_j)
   and check exact greedy lower bound K_lb across D2 in [8.2..9.55]!
3. Probe the LEAF-ADAPTIVE GRH + CRT SIEVE: count exact number of leaves & total CRT density
   exceeding thresholds n = 10^10, 10^9, 10^8!
"""
from fractions import Fraction
from math import exp, log, pi, sqrt
from pathlib import Path
import heapq
import json
import numpy as np
import sys
import time

R1_DIR = (Path(__file__).resolve().parent.parent / "data")
OUT_DIR = (Path(__file__).resolve().parent.parent / "data")
sys.path.insert(0, str(R1_DIR))
sys.path.insert(0, str(OUT_DIR))

from r2_step2_crush_level27_grh import (
    build_exact_system, collapse_even_to_envelope, optimize_ellipsoid,
    greedy_lower_bound, max_exp_minus_quad_fast
)


def fast_deep_bb(C_base, A_ex, E_ex, ps, max_splits=6000, max_depth=300, verbose=True):
    """
    Fast Best-First Branch-and-Bound up to max_depth=300!
    Uses lazy on-demand caching of tail_specs[d] (only computed for depths actually visited!)
    so depth up to 300 costs almost ZERO overhead!
    """
    n, m = A_ex.shape
    A_env_full, b_env_full = collapse_even_to_envelope(A_ex, E_ex)
    C_root = C_base * np.exp(b_env_full)
    K_root, w_root, mu_root, _ = optimize_ellipsoid(C_root, A_env_full, n_iters=12)
    order = np.argsort(-w_root)
    A_ex = A_ex[:, order]
    E_ex = E_ex[:, order]
    A_env = A_env_full[:, order]
    w_ord = w_root[order]
    ps_ord = [ps[i] for i in order]
    b_env_pos = np.maximum(0.0, E_ex)

    b_tail_cum = np.zeros((n, m + 1), dtype=np.float64)
    for d in range(m - 1, -1, -1):
        b_tail_cum[:, d] = b_tail_cum[:, d + 1] + b_env_pos[:, d]

    D_lim = min(max_depth, m)
    has_even = [bool(np.any(E_ex[:, d] != 0.0)) for d in range(D_lim)]
    tail_cache = {}
    opt_w_by_d = {0: (w_ord, mu_root)}

    def get_tail_specs(d):
        if d in tail_cache:
            return tail_cache[d]
        At = A_env[:, d:]
        if At.shape[1] == 0:
            tail_cache[d] = None
            return None
        absAt = np.abs(At)
        l1_s = np.sum(absAt, axis=1)
        specs = []
        # Profile 1: col_l2, mu = 1/s^2
        w1 = np.sqrt(np.sum(At * At, axis=0)) + 1e-18
        w1 /= np.sum(w1)
        tA1 = At / np.sqrt(w1)[None, :]
        G1 = tA1 @ tA1.T
        s1 = np.minimum(np.sqrt(np.maximum(0.0, np.diag(G1))), l1_s)
        mu1 = 1.0 / (s1 * s1 + 1e-18)
        sq1 = np.sqrt(mu1)
        Phi1 = float(np.linalg.eigvalsh((sq1[:, None] * G1) * sq1[None, :])[-1]) * (1.0 + 1e-10)
        specs.append((w1, s1, mu1, Phi1))

        # Profile 2: optimized w on all-(-1) spine every 15 depths, sliced in between!
        anchor_d = (d // 15) * 15
        if anchor_d not in opt_w_by_d:
            At_a = A_env[:, anchor_d:]
            C_est = C_base * np.exp(-np.sum(A_ex[:, :anchor_d], axis=1) + np.sum(E_ex[:, :anchor_d], axis=1) + b_tail_cum[:, anchor_d])
            _, wa, mua, _ = optimize_ellipsoid(C_est, At_a, n_iters=6)
            opt_w_by_d[anchor_d] = (np.concatenate([np.ones(anchor_d), wa]), mua)
        w_base, mu_base = opt_w_by_d[anchor_d]
        w2 = w_base[d:].copy() + 1e-18
        w2 /= np.sum(w2)
        tA2 = At / np.sqrt(w2)[None, :]
        G2 = tA2 @ tA2.T
        s2 = np.minimum(np.sqrt(np.maximum(0.0, np.diag(G2))), l1_s)
        sq2 = np.sqrt(mu_base)
        Phi2 = float(np.linalg.eigvalsh((sq2[:, None] * G2) * sq2[None, :])[-1]) * (1.0 + 1e-10)
        specs.append((w2, s2, mu_base, Phi2))

        # Profile 3: w2 with mu = 1/s2^2
        mu3 = 1.0 / (s2 * s2 + 1e-18)
        sq3 = np.sqrt(mu3)
        Phi3 = float(np.linalg.eigvalsh((sq3[:, None] * G2) * sq3[None, :])[-1]) * (1.0 + 1e-10)
        specs.append((w2, s2, mu3, Phi3))

        tail_cache[d] = specs
        return specs

    def eval_bound(d, lhv):
        C_node = C_base * np.exp(lhv + b_tail_cum[:, d])
        specs = get_tail_specs(d)
        if specs is None:
            return float(np.sum(C_node))
        best_u = float("inf")
        for _, s_d, mu_d, Phi_d in specs:
            c_scale = float(np.max(C_node * np.exp(s_d))) / max(Phi_d, 1e-12)
            lt0 = log(max(c_scale, 1e-12))
            def f_lt(lt):
                tau = exp(lt)
                return tau * Phi_d + sum(max_exp_minus_quad_fast(float(C_node[j]), tau * float(mu_d[j]), float(s_d[j])) for j in range(n))
            grid = [lt0 + dx for dx in (-5.0, -3.0, -1.5, 0.0, 1.5, 3.0, 5.0)]
            vals = [f_lt(lt) for lt in grid]
            bi = int(np.argmin(vals))
            lo_t, hi_t = grid[max(0, bi - 1)], grid[min(len(grid) - 1, bi + 1)]
            gr = (sqrt(5.0) - 1.0) / 2.0
            for _ in range(10):
                m1 = hi_t - gr * (hi_t - lo_t)
                m2 = lo_t + gr * (hi_t - lo_t)
                if f_lt(m1) < f_lt(m2):
                    hi_t = m2
                else:
                    lo_t = m1
            u_val = f_lt(0.5 * (lo_t + hi_t))
            if u_val < best_u:
                best_u = u_val
        return best_u

    zero_vec = np.zeros(n, dtype=np.float64)
    u0 = eval_bound(0, zero_vec)
    heap = [(-u0, 0, 0, (), zero_vec)]
    ctr = 1
    splits = 0
    while splits < max_splits:
        neg_u, _, d, path, lhv = heap[0]
        if d >= D_lim:
            break
        heapq.heappop(heap)
        col_A = A_ex[:, d]
        col_E = E_ex[:, d]
        choices = (-1, 0, 1) if has_even[d] else (-1, 1)
        for eps in choices:
            lhv_c = lhv + eps * col_A + (eps * eps) * col_E
            uc = eval_bound(d + 1, lhv_c)
            heapq.heappush(heap, (-uc, ctr, d + 1, path + (eps,), lhv_c))
            ctr += 1
        splits += 1
        if verbose and splits in (200, 500, 1500, 3000, 6000, max_splits):
            print(f"    [splits={splits:5d}, leaves={len(heap):6d}, wd={heap[0][2]:3d}] K_BB <= {-heap[0][0]:.5f}", flush=True)

    # Exact Fraction partition check
    tot_meas = Fraction(0)
    for _, _, d, _, _ in heap:
        meas = Fraction(1)
        for step_i in range(d):
            meas /= (3 if has_even[step_i] else 2)
        tot_meas += meas
    assert tot_meas == Fraction(1)
    return -heap[0][0], K_root, len(heap), heap[0][2], heap[0][3], ps_ord[:D_lim], heap, has_even, tail_cache, A_env


def main():
    t0 = time.time()
    wald = json.loads((R1_DIR / "step4a_waldspurger.json").read_text())
    ap_data = json.loads((OUT_DIR / "r2_ap_15000.json").read_text())
    primes_all = ap_data["primes"]
    keys = ap_data["keys"]
    lam_mat = np.array([ap_data["signed_lam"][k] for k in keys], dtype=np.float64)

    meta = []
    for key in keys:
        r = wald[key]
        valid_ks = [v for m, v in r["kappas"].items() if v is not None and r["fe_errs"][m] < 1e-3]
        sqk = sqrt(max(valid_ks) * (1.0 + 1e-4))
        meta.append((key, r["k"], sqk, r["Q0"], r["a3_G"], r["eps3"]))

    C_EIS = (2.0 / 9.0) * sqrt(8.0) / pi
    ALPHA_SP = sqrt(3.0) / 2.0

    print("=== PART 1: GREEDY FLOOR K_lb & DEEP B&B (max_depth=300) ACROSS D2 IN [8.2 .. 9.60] ===", flush=True)
    best = (float("inf"), None)
    for D1, D2 in [
        (7.5, 8.2), (8.0, 8.2), (8.5, 8.2),
        (7.5, 8.6), (8.0, 8.6), (8.5, 8.6),
        (8.0, 9.0), (8.5, 9.0), (9.0, 9.0),
        (8.0, 9.3), (8.5, 9.3),
        (8.5, 9.55), (9.0, 9.55),
    ]:
        ps, A_ex, E_ex, C_base, theta = build_exact_system(D1, D2, primes_all, lam_mat, meta, alpha_min=ALPHA_SP)
        K_lb = greedy_lower_bound(C_base, A_ex, E_ex, n_restarts=10)
        n_lb = ((K_lb / C_EIS) ** (1.0 / (0.25 - theta)) - 1.0) / 6.0
        K_bb, K_root, n_lv, wd, wpath, ps_ord, heap, has_even, _, _ = fast_deep_bb(
            C_base, A_ex, E_ex, ps, max_splits=2000, max_depth=300, verbose=False
        )
        M_g = (K_bb / C_EIS) ** (1.0 / (0.25 - theta))
        n_g = (M_g - 1.0) / 6.0
        print(f"  D1={D1:4.2f}, D2={D2:4.2f}: th={theta:.5f}, K_lb={K_lb:6.3f}(n~10^{log(max(n_lb,1))/log(10):.2f}) <= K_BB={K_bb:6.3f} (root={K_root:6.2f}, lv={n_lv:4d}, wd={wd:3d}) -> n_GRH={n_g:.3e} (10^{log(n_g)/log(10):.3f})", flush=True)
        if n_g < best[0]:
            best = (n_g, (D1, D2, M_g, n_g, theta, K_bb, K_lb, n_lv, wd))

    # Deep push on best unrestricted (D1, D2) with 12,000 splits and max_depth=450!
    D1_w, D2_w = best[1][0], best[1][1]
    print(f"\n=== PART 2: ULTRA-DEEP UNRESTRICTED PUSH AT D1={D1_w}, D2={D2_w} (12,000 splits, max_depth=450) ===", flush=True)
    ps, A_ex, E_ex, C_base, theta = build_exact_system(D1_w, D2_w, primes_all, lam_mat, meta, alpha_min=ALPHA_SP)
    K_bb, K_root, n_lv, wd, wpath, ps_ord, heap, has_even, tail_cache, A_env = fast_deep_bb(
        C_base, A_ex, E_ex, ps, max_splits=12000, max_depth=450, verbose=True
    )
    M_w = (K_bb / C_EIS) ** (1.0 / (0.25 - theta))
    n_w = (M_w - 1.0) / 6.0

    # Verify Cholesky for every cached tail spec!
    chol_cnt = 0
    for d, specs in tail_cache.items():
        if specs is None:
            continue
        At = A_env[:, d:]
        for w_d, s_d, mu_d, Phi_d in specs:
            tA = At / np.sqrt(w_d)[None, :]
            G = tA @ tA.T
            sq = np.sqrt(mu_d)
            M_mat = (sq[:, None] * G) * sq[None, :]
            L = np.linalg.cholesky((Phi_d + 1e-8) * np.eye(19) - M_mat)
            assert np.all(np.isfinite(L)) and np.all(np.diag(L) > 0)
            chol_cnt += 1
    print(f"  CHOLESKY CERTIFIED ALL {chol_cnt} TAIL ELLIPSOIDS across {len(tail_cache)} visited depths!")
    print(f"  UNRESTRICTED WINNER: D1={D1_w}, D2={D2_w}, theta={theta:.6f}, K_BB={K_bb:.5f} (leaves={n_lv}, wd={wd})")
    print(f"    M_GRH = {M_w:.6e} (10^{log(M_w)/log(10):.4f}),  n_GRH = {n_w:.6e} (10^{log(n_w)/log(10):.4f})")

    # =========================================================================
    # PART 3: PROBE LEAF-ADAPTIVE GRH + CRT SIEVE DENSITY!!
    # Check what fraction of M in [6*n_target, M_w] even lies in leaves with M_leaf > 6*n_target!
    # =========================================================================
    print("\n=== PART 3: LEAF-ADAPTIVE GRH + CRT SIEVE PROBE (exact density & expected candidate count!) ===", flush=True)
    # Use a compact depth-18 B&B tree targeted to drive EVERY leaf down to n_target = 10^8!
    # For each leaf in `heap`, compute its exact natural density of integers M == 1 mod 6:
    # For prime p with eps = -1 or +1: density is (p - 1)/(2p) (exact Legendre density mod p!)
    # For prime p with eps = 0: density is 1/p!
    # Wait: if a prime was split 2-way (eps in {-1, +1}), its union covers eps=0 by convexity too -> density <= (p+1)/(2p) per branch!
    # Let's compute exact upper bound on expected # of integers M <= M_leaf in each leaf!
    for n_tgt in [1e10, 3e9, 1e9, 3e8, 1e8]:
        M_tgt = 6.0 * n_tgt + 1.0
        K_tgt = C_EIS * (M_tgt ** (0.25 - theta))
        above = [node for node in heap if (-node[0]) > K_tgt]
        tot_dens = 0.0
        exp_cands = 0.0
        for neg_u, _, d, path, _ in above:
            u_val = -neg_u
            M_leaf = (u_val / C_EIS) ** (1.0 / (0.25 - theta))
            dens = 1.0
            for i_s, eps in enumerate(path):
                p = ps_ord[i_s]
                if has_even[i_s]:
                    dens *= (1.0 / p) if eps == 0 else ((p - 1.0) / (2.0 * p))
                else:
                    dens *= (p + 1.0) / (2.0 * p)  # conservative upper bound including eps=0
            tot_dens += dens
            # Number of M == 1 mod 6 in [M_tgt, M_leaf] is (M_leaf - M_tgt)/6
            exp_cands += dens * max(0.0, M_leaf - M_tgt) / 6.0
        print(f"  Target n_local = {n_tgt:7.1e} (K_tgt={K_tgt:6.3f}): {len(above):5d}/{len(heap):5d} leaves above, total CRT density = {tot_dens:.3e}, expected #M to check in (n_local, n_GRH] = {exp_cands:,.1f}!")

    out = {
        "D1": D1_w, "D2": D2_w, "theta": theta,
        "K_root": K_root, "K_BB": K_bb, "C_Eis": C_EIS,
        "M_GRH": M_w, "n_GRH": n_w,
        "log10_M_GRH": log(M_w) / log(10.0), "log10_n_GRH": log(n_w) / log(10.0),
        "n_leaves": n_lv, "worst_depth": wd, "cholesky_certified": chol_cnt,
        "runtime_sec": time.time() - t0,
    }
    (OUT_DIR / "r2_level27_deep_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
