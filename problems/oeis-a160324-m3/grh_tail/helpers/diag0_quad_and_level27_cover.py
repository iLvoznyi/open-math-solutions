"""
Diagnostic 0:
1. Verify exact closed-form W_Delta(u) (digamma) and exact geometric-series W^+_Delta(u)
   against 64-pt, 128-pt, 256-pt smooth quadrature (confirming < 1e-15 precision everywhere!).
2. Check EXACT guaranteed bright t-interval on Level 27 (4M = u^2 + 27(a^2+8b^2), u == 5 mod 6):
   (a) Type A alone: [0, 1]
   (b) Type A + R_BC + South-Pole: PROVE [-1, -sqrt(3)/2) U [0, 1] and test if tighter!
   (c) Type A + Full O_h (with BOTH +-x!): search worst-case dark t in [-1, 0]!
"""
from fractions import Fraction
from math import cosh, exp, fsum, log, pi, sinh, sqrt
from pathlib import Path
import numpy as np
import sys

sys.path.insert(0, r"C:\zadacha\research_m3\analytic")
from step4b_grh_threshold import digamma_real, weight_W as old_W
from step4c_ellipsoid_grh import weight_W_plus as old_Wp


def W_exact_digamma(Delta, u):
    """
    EXACT closed form for W_Delta(u) = (1/Delta) * int_0^infty sinh((1-a)v)/(cosh(v)+1) dv (a = u/Delta in (0, 1)):
      IBP with d/dv(tanh(v/2) - 1) = 1/(cosh(v)+1) gives:
      W_Delta(u) = ((1-a)/Delta) * int_0^infty (e^{-av} + e^{-(2-a)v}) / (1 + e^{-v}) dv
                 = ((1-a)/(2*Delta)) * [psi((1+a)/2) - psi(a/2) + psi((3-a)/2) - psi(1 - a/2)].
    """
    a = u / Delta
    if a >= 1.0:
        return 0.0
    val = (
        digamma_real(0.5 * (1.0 + a))
        - digamma_real(0.5 * a)
        + digamma_real(0.5 * (3.0 - a))
        - digamma_real(1.0 - 0.5 * a)
    )
    return 0.5 * (1.0 - a) * val / Delta


def W_plus_exact_series(Delta, u):
    """
    EXACT rapidly convergent positive series for
      W^+_Delta(u) = (1/Delta) * int_{Delta/2}^infty sinh((1-a)v)/(cosh(v)-1) dv (a = u/Delta in (0, 1)):
      IBP with -d/dv(2/(e^v - 1)) = 1/(cosh(v)-1) gives:
      W^+_Delta(u) = 2*sinh((Delta-u)/2) / (Delta*(e^{Delta/2} - 1))
                   + ((1-a)/Delta) * sum_{n=0}^infty [ e^{-(n+a)Delta/2}/(n+a) + e^{-(n+2-a)Delta/2}/(n+2-a) ].
    """
    a = u / Delta
    if a >= 1.0:
        return 0.0
    halfD = 0.5 * Delta
    em = exp(-halfD)
    # Boundary term: 2 * sinh((Delta-u)/2) / (Delta * (e^{Delta/2} - 1))
    # = (e^{-u/2} - e^{-(Delta - u/2)}) / (Delta * (1 - e^{-Delta/2}))
    # = e^{-u/2} * (1 - e^{-(Delta - u)}) / (Delta * (1 - e^{-Delta/2}))
    bdy = exp(-0.5 * u) * (-np.expm1(-(Delta - u))) / (Delta * (-np.expm1(-halfD)))
    ea = exp(-a * halfD)
    eb = exp(-(2.0 - a) * halfD)
    s = 0.0
    pow_em = 1.0
    for n in range(1000):
        t1 = ea * pow_em / (n + a)
        t2 = eb * pow_em / (n + 2.0 - a)
        s += t1 + t2
        if t1 + t2 < 1e-18 * s:
            break
        pow_em *= em
    return bdy + ((1.0 - a) / Delta) * s


def W_quad_smooth(Delta, u, n_pts):
    """Smooth graded Gauss-Legendre quadrature on v in [0, 45/a] (uses composite GL64 for n_pts > 64 to avoid Golub-Welsch drift)."""
    n_sub = max(1, n_pts // 64)
    n_base = min(64, n_pts)
    x, w = np.polynomial.legendre.leggauss(n_base)
    p = 0.5 * (x + 1.0)
    wt = 0.5 * w
    a = u / Delta
    if a >= 1.0:
        return 0.0
    L = 45.0 / a
    edges = [0.0, 0.5, 2.0, 8.0, 25.0, L] if L > 25.0 else [0.0, 0.5, 2.0, L]
    edges = sorted(set(e for e in edges if e <= L))
    if edges[-1] < L:
        edges.append(L)
    parts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        for s_i in range(n_sub):
            a_i = lo + (hi - lo) * s_i / n_sub
            b_i = lo + (hi - lo) * (s_i + 1) / n_sub
            vs = a_i + p * (b_i - a_i)
            vals = np.exp(-a * vs) * (-np.expm1(-2.0 * (1.0 - a) * vs)) / ((1.0 + np.exp(-vs)) ** 2)
            parts.extend(((b_i - a_i) * wt * vals).tolist())
    return fsum(parts) / Delta


def W_plus_quad_smooth(Delta, u, n_pts):
    n_sub = max(1, n_pts // 64)
    n_base = min(64, n_pts)
    x, w = np.polynomial.legendre.leggauss(n_base)
    p = 0.5 * (x + 1.0)
    wt = 0.5 * w
    a = u / Delta
    if a >= 1.0:
        return 0.0
    v0 = 0.5 * Delta
    L = v0 + 45.0 / a
    edges = [v0, v0 + 1.0, v0 + 4.0, v0 + 15.0, L]
    parts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        for s_i in range(n_sub):
            a_i = lo + (hi - lo) * s_i / n_sub
            b_i = lo + (hi - lo) * (s_i + 1) / n_sub
            vs = a_i + p * (b_i - a_i)
            vals = np.exp(-a * vs) * (-np.expm1(-2.0 * (1.0 - a) * vs)) / ((-np.expm1(-vs)) ** 2)
            parts.extend(((b_i - a_i) * wt * vals).tolist())
    return fsum(parts) / Delta


def test_quadratures():
    print("=== 1. QUADRATURE DIAGNOSTIC ===")
    test_W = [3, 5, 7, 13, 101, 1009, 2293, 2297]
    print("Checking W_Delta(u) at Delta = 7.74:")
    for p in test_W:
        u = log(p)
        v_old = old_W(7.74, u)
        v_ex = W_exact_digamma(7.74, u)
        v_q64 = W_quad_smooth(7.74, u, 64)
        v_q128 = W_quad_smooth(7.74, u, 128)
        print(f"  p={p:4d} (a={u/7.74:.6f}): exact={v_ex:.15e}, |old-exact|={abs(v_old-v_ex):.2e}, |q64-ex|={abs(v_q64-v_ex):.2e}, |q64-q128|={abs(v_q64-v_q128):.2e}")

    test_Wp = [3, 5, 7, 13, 101, 1009, 1093]
    print("\nChecking W^+_Delta(u) at Delta = 7.00:")
    for p in test_Wp:
        u = log(p)
        v_old = old_Wp(7.00, u)
        v_ex = W_plus_exact_series(7.00, u)
        v_q64 = W_plus_quad_smooth(7.00, u, 64)
        v_q128 = W_plus_quad_smooth(7.00, u, 128)
        print(f"  p={p:4d} (a={u/7.00:.6f}): exact={v_ex:.15e}, |old-exact|={abs(v_old-v_ex):.2e}, |q64-ex|={abs(v_q64-v_ex):.2e}, |q64-q128|={abs(v_q64-v_q128):.2e}")


def check_Oh_bright(u, v_p, x):
    """Return True iff the sphere point (A,B,C) from (u, v_p, x) has ANY valid O_h image."""
    # A = 2x + (u+v_p)/2, B = 2x + (v_p-u)/2, C = 2x - v_p
    assert (u + v_p) % 2 == 0
    A = 2 * x + (u + v_p) // 2
    B = 2 * x + (v_p - u) // 2
    C = 2 * x - v_p
    coords = (A, B, C)
    # All 48 signed permutations of (A, B, C):
    # Target sector: S = a+b+c == 0 mod 6, U = a-b == 5 mod 6, U >= -1, V = a+b-2c == 9 mod 12, V >= -3
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            for s3 in (-1, 1):
                t0, t1, t2 = s1 * coords[0], s2 * coords[1], s3 * coords[2]
                for a, b, c in (
                    (t0, t1, t2), (t0, t2, t1),
                    (t1, t0, t2), (t1, t2, t0),
                    (t2, t0, t1), (t2, t1, t0),
                ):
                    if (a + b + c) % 6 == 0:
                        U = a - b
                        if U >= -1 and U % 6 == 5:
                            V = a + b - 2 * c
                            if V >= -3 and V % 12 == 9:
                                return True
    return False


def check_level27_cover():
    print("\n=== 2. LEVEL-27 BRIGHT INTERVAL CHECK (R_BC+SP vs FULL O_h WITH +-x) ===")
    # For Level 27: 4M = u^2 + 27(a^2 + 8b^2), a odd, u == 5 mod 6, u < -1.
    # Norm-9 reps of 9(a^2+8b^2) = v'^2 + 8x^2 (12 pairs including +-v', +-x):
    def get_vx_level27(a, b):
        pairs = [
            (3 * a, 3 * b), (-3 * a, 3 * b), (3 * a, -3 * b), (-3 * a, -3 * b),
            (a + 8 * b, a - b), (-(a + 8 * b), a - b), (a + 8 * b, -(a - b)), (-(a + 8 * b), -(a - b)),
            (a - 8 * b, a + b), (-(a - 8 * b), a + b), (a - 8 * b, -(a + b)), (-(a - 8 * b), -(a + b)),
        ]
        return list(set(pairs))

    # Scan across many (a, b) with a odd and u < -1, u == 5 mod 6!
    min_t_rbc_sp = 0.0
    max_t_rbc_sp = -1.0
    min_t_oh = 0.0
    max_t_oh = -1.0
    worst_oh_min = None
    worst_oh_max = None
    worst_rbc_min = None
    worst_rbc_max = None

    # Test wide range of (a, b) and u!
    for a in range(1, 30, 2):
        for b in range(-15, 16):
            S2 = 9 * (a * a + 8 * b * b)
            S = sqrt(S2)
            vx_list = get_vx_level27(a, b)
            vs = sorted(set(v for v, _ in vx_list))
            # Scan u < -1, u == 5 mod 6 from -1 down to -int(5*S) - 20
            u_lim = min(int(5.0 * S) + 30, 600)
            for R in range(7, u_lim, 6):  # u = -R == 5 mod 6 => R == 1 mod 6
                u = -R
                t = u / sqrt(R * R + 3.0 * S2)
                # 1. Check R_BC + South-Pole
                r_bc = (6 - u) % 8
                r_sp = (2 - u) % 8
                ok_rbc_sp = False
                for v in vs:
                    if v % 8 == r_bc and v > R:
                        ok_rbc_sp = True
                        break
                    if v % 8 == r_sp and (-R < 3 * v and v < R):
                        ok_rbc_sp = True
                        break
                if not ok_rbc_sp:
                    if t < min_t_rbc_sp:
                        min_t_rbc_sp = t
                        worst_rbc_min = (t, u, a, b)
                    if t > max_t_rbc_sp:
                        max_t_rbc_sp = t
                        worst_rbc_max = (t, u, a, b)
                # 2. Check Full O_h (only if R_BC+SP failed, since R_BC+SP is a subset of O_h!)
                if not ok_rbc_sp:
                    ok_oh = any(check_Oh_bright(u, v, x) for v, x in vx_list)
                    if not ok_oh:
                        if t < min_t_oh:
                            min_t_oh = t
                            worst_oh_min = (t, u, a, b)
                        if t > max_t_oh:
                            max_t_oh = t
                            worst_oh_max = (t, u, a, b)

    print(f"  R_BC + South-Pole dark t-range: [{min_t_rbc_sp:.6f}, {max_t_rbc_sp:.6f}]")
    print(f"    min dark t = {worst_rbc_min}  (compare -sqrt(3)/2 = {-sqrt(3)/2:.6f})")
    print(f"    max dark t = {worst_rbc_max}")
    print(f"  FULL O_h (with +-x) dark t-range: [{min_t_oh:.6f}, {max_t_oh:.6f}]")
    print(f"    min dark t = {worst_oh_min}")
    print(f"    max dark t = {worst_oh_max}")


if __name__ == "__main__":
    test_quadratures()
    check_level27_cover()
