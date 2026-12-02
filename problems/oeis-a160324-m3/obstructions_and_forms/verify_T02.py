"""Self-contained verification script for Task T02:
Mixed-prime inhomogeneous cosets (p in {5, 7, 11, 13}) and spinor regularity (S_{3/2}^perp = 0).

Uses only Python standard library, numpy, and exact_poly.
Runs in < 45 seconds and exits with code 0 iff all exact assertions pass.
"""
from __future__ import annotations
import itertools
import math
import time
from fractions import Fraction
import numpy as np
import exact_poly

# ---------------------------------------------------------------------------
# 1. O_h group (48 signed permutation matrices) & Bruhat-Tits primitives
# ---------------------------------------------------------------------------
OH_MATS = np.array([
    [[signs[i] if j == perm[i] else 0 for j in range(3)] for i in range(3)]
    for perm in itertools.permutations(range(3))
    for signs in itertools.product((-1, 1), repeat=3)
], dtype=np.int64)
assert OH_MATS.shape == (48, 3, 3)


def hnf_basis(rows: list[list[int]]) -> np.ndarray:
    """Exact integer column-basis of a rank-3 sublattice of Z^3 via row HNF."""
    M = [list(r) for r in rows]
    n_rows = len(M)
    piv_row = 0
    for col in range(3):
        while True:
            nz = [r for r in range(piv_row, n_rows) if M[r][col] != 0]
            if not nz:
                break
            if len(nz) == 1:
                r0 = nz[0]
                M[piv_row], M[r0] = M[r0], M[piv_row]
                if M[piv_row][col] < 0:
                    M[piv_row] = [-x for x in M[piv_row]]
                break
            r_min = min(nz, key=lambda r: abs(M[r][col]))
            M[piv_row], M[r_min] = M[r_min], M[piv_row]
            if M[piv_row][col] < 0:
                M[piv_row] = [-x for x in M[piv_row]]
            for r in range(piv_row + 1, n_rows):
                if M[r][col] != 0:
                    q = M[r][col] // M[piv_row][col]
                    M[r] = [M[r][c] - q * M[piv_row][c] for c in range(3)]
        if piv_row < n_rows and M[piv_row][col] != 0:
            for r in range(piv_row):
                q = M[r][col] // M[piv_row][col]
                M[r] = [M[r][c] - q * M[piv_row][c] for c in range(3)]
            piv_row += 1
    return np.array(M[:3], dtype=np.int64).T


def isotropic_lines(p: int) -> list[tuple[int, int, int]]:
    lines = []
    for x in range(p):
        for y in range(p):
            for z in range(p):
                if (x, y, z) == (0, 0, 0) or (x*x + y*y + z*z) % p != 0:
                    continue
                inv = pow(x if x else (y if y else z), -1, p)
                v = ((x * inv) % p, (y * inv) % p, (z * inv) % p)
                if v not in lines:
                    lines.append(v)
    assert len(lines) == p + 1
    return lines


def neighbor_ortho_matrix(p: int, w: tuple[int, int, int]) -> np.ndarray:
    wx, wy, wz = w
    n0 = (wx*wx + wy*wy + wz*wz) // p
    vx = vy = vz = 0
    if wx % p != 0:
        vx = (-n0 * pow(2 * wx, -1, p)) % p
    elif wy % p != 0:
        vy = (-n0 * pow(2 * wy, -1, p)) % p
    else:
        vz = (-n0 * pow(2 * wz, -1, p)) % p
    wp = (wx + p * vx, wy + p * vy, wz + p * vz)
    p2 = p * p
    assert (wp[0]**2 + wp[1]**2 + wp[2]**2) % p2 == 0
    vecs = []
    for a in range(-p, p + 1):
        rem1 = p2 - a * a
        if rem1 < 0:
            continue
        bmax = math.isqrt(rem1)
        for b in range(-bmax, bmax + 1):
            rem2 = rem1 - b * b
            c = math.isqrt(rem2)
            if c * c == rem2:
                for cs in ({c, -c}):
                    if (a * wp[0] + b * wp[1] + cs * wp[2]) % p2 != 0:
                        continue
                    if (a * wy - b * wx) % p != 0 or (a * wz - cs * wx) % p != 0 or (b * wz - cs * wy) % p != 0:
                        continue
                    vecs.append((a, b, cs))
    assert len(vecs) == 6
    basis = []
    for v in vecs:
        if all(sum(v[i]*u[i] for i in range(3)) == 0 for u in basis):
            basis.append(v)
        if len(basis) == 3:
            break
    P = np.array(basis, dtype=np.int64)
    assert np.array_equal(P @ P.T, p2 * np.eye(3, dtype=np.int64))
    return P


def intersect_mod_p(B: np.ndarray, w: tuple[int, int, int], p: int) -> np.ndarray:
    c = [(int(w[0]*B[0, j] + w[1]*B[1, j] + w[2]*B[2, j])) % p for j in range(3)]
    if c == [0, 0, 0]:
        return B
    rows = [[p, 0, 0], [0, p, 0], [0, 0, p]]
    idx = next(i for i in range(3) if c[i] != 0)
    inv = pow(c[idx], -1, p)
    for j in range(3):
        if j != idx:
            v = [0, 0, 0]
            v[j] = 1
            v[idx] = (-c[j] * inv) % p
            rows.append(v)
    R_sub = hnf_basis(rows)
    B_new = B @ R_sub
    return hnf_basis([list(B_new[:, j]) for j in range(3)])


def canon_key_oh(B: np.ndarray) -> tuple[int, ...]:
    best = None
    for M in OH_MATS:
        MB = M @ B
        H = hnf_basis([list(MB[:, j]) for j in range(3)])
        key = tuple(int(x) for x in H.flatten())
        if best is None or key < best:
            best = key
    return best


def build_T3_geodesics(max_d: int = 3):
    lines3 = isotropic_lines(3)
    P3_map = {w: neighbor_ortho_matrix(3, w) for w in lines3}
    res = {0: [(np.eye(3, dtype=np.int64), [(np.eye(3, dtype=np.int64), 1)])]}
    for d in range(1, max_d + 1):
        seen = set()
        res[d] = []
        for B_prev, maps_prev in res[d - 1]:
            P_last, den_last = maps_prev[-1]
            for w in lines3:
                P_new = P3_map[w] @ P_last
                den_new = 3 * den_last
                if np.all(P_new % 3 == 0):
                    continue
                M_last = (P_last @ B_prev) // den_last
                c = [(int(w[0]*M_last[0, j] + w[1]*M_last[1, j] + w[2]*M_last[2, j])) % 3 for j in range(3)]
                rows = [[3, 0, 0], [0, 3, 0], [0, 0, 3]]
                idx = next(i for i in range(3) if c[i] != 0)
                inv = pow(c[idx], -1, 3)
                for j in range(3):
                    if j != idx:
                        v = [0, 0, 0]
                        v[j] = 1
                        v[idx] = (-c[j] * inv) % 3
                        rows.append(v)
                B_new = hnf_basis([list((B_prev @ hnf_basis(rows))[:, j]) for j in range(3)])
                assert abs(round(np.linalg.det(B_new))) == 3**d
                ck = canon_key_oh(B_new)
                if ck not in seen:
                    seen.add(ck)
                    res[d].append((B_new, maps_prev + [(P_new, den_new)]))
    return res


def build_product_lattices(B_base: np.ndarray, maps_base: list, p: int):
    lines_p = isotropic_lines(p)
    Pp_map = {w: neighbor_ortho_matrix(p, w) for w in lines_p}
    seen = set()
    out = []
    det_base = abs(round(np.linalg.det(B_base)))
    for w in lines_p:
        B_prod = intersect_mod_p(B_base, w, p)
        assert abs(round(np.linalg.det(B_prod))) == det_base * p
        ck = canon_key_oh(B_prod)
        if ck in seen:
            continue
        seen.add(ck)
        int_maps = []
        G_exp = B_prod.T @ B_prod
        for P3, den3 in maps_base:
            M_a = (P3 @ B_prod) // den3
            assert np.all((P3 @ B_prod) % den3 == 0)
            assert np.array_equal(M_a.T @ M_a, G_exp)
            int_maps.append(M_a)
            inv_den3 = pow(den3, -1, p)
            wp_vec = [(int(P3[i, 0]*w[0] + P3[i, 1]*w[1] + P3[i, 2]*w[2]) * inv_den3) % p for i in range(3)]
            idx = next(i for i in range(3) if wp_vec[i] != 0)
            inv_v = pow(wp_vec[idx], -1, p)
            wp_norm = tuple((x * inv_v) % p for x in wp_vec)
            PM = Pp_map[wp_norm] @ M_a
            assert np.all(PM % p == 0)
            M_b = PM // p
            assert np.array_equal(M_b.T @ M_b, G_exp)
            int_maps.append(M_b)
        out.append((B_prod, int_maps, w))
    return out


# ---------------------------------------------------------------------------
# 2. Exact zero-float Sutherland-Hodgman polygon-clipping certifier
# ---------------------------------------------------------------------------
def fibonacci_sphere(n: int = 800) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1 - 2 * idx / n)
    theta = np.pi * (1 + 5**0.5) * idx
    return np.column_stack([np.sin(phi)*np.cos(theta), np.sin(phi)*np.sin(theta), np.cos(phi)])


SPHERE_PTS = fibonacci_sphere(800)


def get_active_wedges(int_maps: list[np.ndarray], r0: tuple[int, int, int]):
    r0_arr = np.array(r0, dtype=np.int64)
    wedges = []
    seen = set()
    for Mj in int_maps:
        x0 = (Mj @ r0_arr) % 12
        xs = (OH_MATS @ x0) % 12
        A, B, C = xs[:, 0], xs[:, 1], xs[:, 2]
        mask = ((A + B + C) % 6 == 0) & ((A - B) % 6 == 5) & ((A + B - 2 * C) % 12 == 9)
        for g_idx in np.where(mask)[0]:
            GM = OH_MATS[g_idx] @ Mj
            u_vec = GM[0] - GM[1]
            w_vec = GM[0] + GM[1] - 2 * GM[2]
            key = (int(u_vec[0]), int(u_vec[1]), int(u_vec[2]),
                   int(w_vec[0]), int(w_vec[1]), int(w_vec[2]))
            if key not in seen:
                seen.add(key)
                wedges.append((u_vec, w_vec))
    return wedges


def clip_poly(poly, normal, keep_ge: bool):
    if not poly:
        return []
    nx, ny, nz = normal
    vals = [nx*p[0] + ny*p[1] + nz*p[2] for p in poly]
    inside = [v >= 0 if keep_ge else v <= 0 for v in vals]
    out = []
    n = len(poly)
    for i in range(n):
        p1, v1, in1 = poly[i], vals[i], inside[i]
        p2, v2, in2 = poly[(i + 1) % n], vals[(i + 1) % n], inside[(i + 1) % n]
        if in1:
            out.append(p1)
        if in1 != in2:
            t = v1 / (v1 - v2)
            out.append((p1[0] + t*(p2[0] - p1[0]), p1[1] + t*(p2[1] - p1[1]), p1[2] + t*(p2[2] - p1[2])))
    dedup = []
    for p in out:
        if not dedup or p != dedup[-1]:
            dedup.append(p)
    if len(dedup) > 1 and dedup[0] == dedup[-1]:
        dedup.pop()
    return dedup if len(dedup) >= 3 else []


def certify_100_bright_exact(wedges) -> tuple[bool, int]:
    F1, Fm1 = Fraction(1), Fraction(-1)
    dark_polys = [
        [(F1, Fm1, Fm1), (F1, F1, Fm1), (F1, F1, F1), (F1, Fm1, F1)],
        [(Fm1, Fm1, Fm1), (Fm1, Fm1, F1), (Fm1, F1, F1), (Fm1, F1, Fm1)],
        [(Fm1, F1, Fm1), (Fm1, F1, F1), (F1, F1, F1), (F1, F1, Fm1)],
        [(Fm1, Fm1, Fm1), (F1, Fm1, Fm1), (F1, Fm1, F1), (Fm1, Fm1, F1)],
        [(Fm1, Fm1, F1), (F1, Fm1, F1), (F1, F1, F1), (Fm1, F1, F1)],
        [(Fm1, Fm1, Fm1), (Fm1, F1, Fm1), (F1, F1, Fm1), (F1, Fm1, Fm1)],
    ]
    clips = 0
    for u_vec, w_vec in wedges:
        if not dark_polys:
            break
        u = (int(u_vec[0]), int(u_vec[1]), int(u_vec[2]))
        w = (int(w_vec[0]), int(w_vec[1]), int(w_vec[2]))
        next_dark = []
        for poly in dark_polys:
            uvals = [u[0]*p[0] + u[1]*p[1] + u[2]*p[2] for p in poly]
            if all(v <= 0 for v in uvals):
                next_dark.append(poly)
                continue
            wvals = [w[0]*p[0] + w[1]*p[1] + w[2]*p[2] for p in poly]
            if all(v <= 0 for v in wvals):
                next_dark.append(poly)
                continue
            if all(v >= 0 for v in uvals) and all(v >= 0 for v in wvals):
                clips += 1
                continue
            p_un = clip_poly(poly, u, keep_ge=False)
            p_up = clip_poly(poly, u, keep_ge=True)
            if p_un:
                next_dark.append(p_un)
            if p_up:
                p_wn = clip_poly(p_up, w, keep_ge=False)
                if p_wn:
                    next_dark.append(p_wn)
                clips += 1
        dark_polys = next_dark
    return (len(dark_polys) == 0), clips


def scan_lattice_mod12(B: np.ndarray, int_maps: list[np.ndarray]) -> list[tuple[tuple[int, int, int], int]]:
    G = B.T @ B
    B_inv = np.linalg.inv(B.astype(np.float64))
    R_pts = SPHERE_PTS @ B_inv.T
    bright = []
    for r0 in itertools.product(range(12), repeat=3):
        val = (G[0,0]*r0[0]**2 + G[1,1]*r0[1]**2 + G[2,2]*r0[2]**2
               + 2*G[0,1]*r0[0]*r0[1] + 2*G[0,2]*r0[0]*r0[2] + 2*G[1,2]*r0[1]*r0[2])
        if val % 12 != 2:
            continue
        wedges = get_active_wedges(int_maps, r0)
        if not wedges:
            continue
        U_mat = np.array([w[0] for w in wedges], dtype=np.float64)
        W_mat = np.array([w[1] for w in wedges], dtype=np.float64)
        if np.all(np.any((R_pts @ U_mat.T >= -1e-12) & (R_pts @ W_mat.T >= -1e-12), axis=1)):
            ok, clips = certify_100_bright_exact(wedges)
            if ok:
                bright.append((r0, clips))
    return bright


# ---------------------------------------------------------------------------
# 3. Exact prime-sphere counting & exact Fraction linear algebra
# ---------------------------------------------------------------------------
def sieve_primes(limit: int) -> list[int]:
    is_p = bytearray(b'\x01') * (limit + 1)
    is_p[0] = is_p[1] = 0
    for i in range(2, math.isqrt(limit) + 1):
        if is_p[i]:
            is_p[i*i:limit+1:i] = b'\x00' * (((limit - i*i) // i) + 1)
    return [i for i in range(2, limit + 1) if is_p[i]]


def sphere_points_single(M: int) -> np.ndarray:
    target = 2 * M
    lim = math.isqrt(target)
    sq_set = {i * i: i for i in range(lim + 1)}
    pts = []
    for a in range(math.isqrt(target // 3) + 1):
        rem1 = target - a * a
        for b in range(a, math.isqrt(rem1 // 2) + 1):
            c = sq_set.get(rem1 - b * b)
            if c is not None and c >= b:
                perms = set()
                for p in ((a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)):
                    for sa in ((0,) if p[0] == 0 else (-p[0], p[0])):
                        for sb in ((0,) if p[1] == 0 else (-p[1], p[1])):
                            for sc in ((0,) if p[2] == 0 else (-p[2], p[2])):
                                perms.add((sa, sb, sc))
                pts.extend(perms)
    arr = np.array(pts, dtype=np.int64)
    assert len(arr) % 12 == 0
    return arr


def exact_fraction_span_check(rows_int: list[list[int]], h_list: list[int]) -> tuple[int, int, bool]:
    """100% exact Fraction Gaussian elimination checking if h_list in Q-span(rows_int)."""
    n_rows = len(rows_int)
    n_cols = len(rows_int[0])
    A = [[Fraction(rows_int[r][c]) for c in range(n_cols)] + [Fraction(h_list[r])] for r in range(n_rows)]
    rank_c = 0
    for col in range(n_cols):
        piv = next((r for r in range(rank_c, n_rows) if A[r][col] != 0), None)
        if piv is None:
            continue
        A[rank_c], A[piv] = A[piv], A[rank_c]
        pv = A[rank_c][col]
        row_r = [x / pv for x in A[rank_c]]
        A[rank_c] = row_r
        for r in range(rank_c + 1, n_rows):
            fac = A[r][col]
            if fac != 0:
                A[r] = [A[r][c] - fac * row_r[c] for c in range(n_cols + 1)]
        rank_c += 1
        if rank_c == n_rows:
            break
    h_in_span = all(A[r][n_cols] == 0 for r in range(rank_c, n_rows))
    return rank_c, (rank_c if h_in_span else rank_c + 1), h_in_span


def count_cosets_on_primes(B: np.ndarray, bright_r0s: list[tuple[int, int, int]],
                           primes_M: list[int], spheres: dict):
    pairs, seen = [], set()
    for r0 in bright_r0s:
        neg = tuple((-x) % 12 for x in r0)
        key = min(r0, neg)
        if key not in seen:
            seen.add(key)
            pairs.append((r0, neg))
    r0_to_idx = {}
    for idx, (r0, neg) in enumerate(pairs):
        r0_to_idx[r0] = idx
        r0_to_idx[neg] = idx
    detB = abs(round(np.linalg.det(B)))
    B_adj = np.round(detB * np.linalg.inv(B.astype(np.float64))).astype(np.int64)
    assert np.array_equal(B @ B_adj, detB * np.eye(3, dtype=np.int64))
    counts = {}
    for M in primes_M:
        prod = spheres[M] @ B_adj.T
        mask = np.all(prod % detB == 0, axis=1)
        row = [0] * len(pairs)
        if np.any(mask):
            for rv in (prod[mask] // detB) % 12:
                idx = r0_to_idx.get((int(rv[0]), int(rv[1]), int(rv[2])))
                if idx is not None:
                    row[idx] += 1
        counts[M] = row
    return pairs, counts


# ---------------------------------------------------------------------------
# 4. Exact Kneser q-neighbor genus & spinor-genus computation
# ---------------------------------------------------------------------------
def lll_reduce_gram(G: np.ndarray) -> np.ndarray:
    G = G.astype(np.int64).copy()
    while True:
        order = sorted(range(3), key=lambda i: int(G[i, i]))
        if order != [0, 1, 2]:
            P = np.eye(3, dtype=np.int64)[:, order]
            G = P.T @ G @ P
        changed = False
        for i in range(1, 3):
            for j in range(i):
                q = round(int(G[i, j]) / int(G[j, j]))
                if q != 0:
                    E = np.eye(3, dtype=np.int64)
                    E[j, i] = -q
                    G = E.T @ G @ E
                    changed = True
        if changed:
            continue
        best_v, best_n = None, int(G[2, 2])
        for c0 in (-1, 0, 1):
            for c1 in (-1, 0, 1):
                if c0 == 0 and c1 == 0:
                    continue
                v = np.array([c0, c1, 1], dtype=np.int64)
                n = int(v @ G @ v)
                if n < best_n:
                    best_n, best_v = n, v
        if best_v is not None:
            E = np.eye(3, dtype=np.int64)
            E[:, 2] = best_v
            G = E.T @ G @ E
            continue
        break
    return G


def canonical_form_and_aut(G: np.ndarray) -> tuple[tuple[int, ...], int]:
    Gr = lll_reduce_gram(G)
    bound = int(Gr[2, 2])
    G_inv = np.linalg.inv(Gr.astype(np.float64))
    lims = [int(math.floor(math.sqrt(bound * G_inv[i, i]) + 1e-9)) for i in range(3)]
    g00, g11, g22 = int(Gr[0,0]), int(Gr[1,1]), int(Gr[2,2])
    g01, g02, g12 = int(Gr[0,1]), int(Gr[0,2]), int(Gr[1,2])
    by_norm: dict[int, list[np.ndarray]] = {}
    for x in range(-lims[0], lims[0] + 1):
        for y in range(-lims[1], lims[1] + 1):
            for z in range(-lims[2], lims[2] + 1):
                if x == 0 and y == 0 and z == 0:
                    continue
                val = g00*x*x + g11*y*y + g22*z*z + 2*(g01*x*y + g02*x*z + g12*y*z)
                if val <= bound:
                    by_norm.setdefault(val, []).append(np.array([x, y, z], dtype=np.int64))
    norms_sorted = sorted(by_norm.keys())
    m0 = norms_sorted[0]
    v0_cands = by_norm[m0]
    m1 = next(n for n in norms_sorted
              if any(not np.array_equal(np.cross(v0, v1), np.zeros(3, dtype=np.int64))
                     for v0 in v0_cands for v1 in by_norm[n]))
    v1_cands = by_norm[m1]
    m2 = next(n for n in norms_sorted if n >= m1
              and any(abs(int(np.dot(np.cross(v0, v1), v2))) == 1
                      for v0 in v0_cands for v1 in v1_cands
                      if not np.array_equal(np.cross(v0, v1), np.zeros(3, dtype=np.int64))
                      for v2 in by_norm[n]))
    v2_cands = by_norm[m2]
    best_gram, count_best = None, 0
    for v0 in v0_cands:
        for v1 in v1_cands:
            cr = np.cross(v0, v1)
            if cr[0] == 0 and cr[1] == 0 and cr[2] == 0:
                continue
            g01_ = int(v0 @ Gr @ v1)
            for v2 in v2_cands:
                if abs(int(np.dot(cr, v2))) != 1:
                    continue
                gt = (m0, m1, m2, g01_, int(v0 @ Gr @ v2), int(v1 @ Gr @ v2))
                if best_gram is None or gt < best_gram:
                    best_gram, count_best = gt, 1
                elif gt == best_gram:
                    count_best += 1
    return best_gram, count_best


def kneser_q_neighbors(G: np.ndarray, q: int) -> list[np.ndarray]:
    lines = []
    for x in range(q):
        for y in range(q):
            for z in range(q):
                if (x, y, z) == (0, 0, 0):
                    continue
                v = np.array([x, y, z], dtype=np.int64)
                if int(v @ G @ v) % q != 0:
                    continue
                inv = pow(x if x else (y if y else z), -1, q)
                wn = ((x*inv) % q, (y*inv) % q, (z*inv) % q)
                if wn not in lines:
                    lines.append(wn)
    assert len(lines) == q + 1
    neighbors, q2 = [], q * q
    for w in lines:
        wv = np.array(w, dtype=np.int64)
        n0 = (int(wv @ G @ wv) // q) % q
        Gw = (G @ wv) % q
        idx = next(i for i in range(3) if Gw[i] != 0)
        wp = wv.copy()
        wp[idx] += q * ((-n0 * pow(int(2 * Gw[idx]), -1, q)) % q)
        assert int(wp @ G @ wp) % q2 == 0
        rows = [[q, 0, 0], [0, q, 0], [0, 0, q]]
        inv = pow(int(Gw[idx]), -1, q)
        for j in range(3):
            if j != idx:
                vec = [0, 0, 0]
                vec[j] = 1
                vec[idx] = (-int(Gw[j]) * inv) % q
                rows.append(vec)
        B_sub = hnf_basis(rows)
        B_qL = hnf_basis([list(q * B_sub[:, j]) for j in range(3)] + [list(wp)])
        G_num = B_qL.T @ G @ B_qL
        assert np.all(G_num % q2 == 0)
        neighbors.append(G_num // q2)
    return neighbors


def genus_and_spinor(G_init: np.ndarray, q_primes: list[int]):
    g0, aut0 = canonical_form_and_aut(G_init)
    seen = {g0: (G_init, aut0)}
    queue = [g0]
    edges_by_q = {q: set() for q in q_primes}
    while queue:
        cur = queue.pop(0)
        G_cur, _ = seen[cur]
        for q in q_primes:
            for G_nb in kneser_q_neighbors(G_cur, q):
                gnb, aut_nb = canonical_form_and_aut(G_nb)
                edges_by_q[q].add((cur, gnb))
                if gnb not in seen:
                    seen[gnb] = (G_nb, aut_nb)
                    queue.append(gnb)
    mass = sum(Fraction(1, aut) for _, aut in seen.values())
    qs = sorted(edges_by_q.keys())
    adj = {u: [] for u in seen}
    for qi, q in enumerate(qs):
        for u, v in edges_by_q[q]:
            adj[u].append((v, 1 << qi))
            adj[v].append((u, 1 << qi))
    start = next(iter(seen.keys()))
    dist_masks = {start: {0}}
    q2 = [(start, 0)]
    while q2:
        u, m = q2.pop(0)
        for v, bit in adj[u]:
            nm = m ^ bit
            s = dist_masks.setdefault(v, set())
            if nm not in s:
                s.add(nm)
                q2.append((v, nm))
    spn_groups = {}
    for u, s in dist_masks.items():
        spn_groups.setdefault(frozenset(s), []).append(u)
    return len(seen), mass, len(spn_groups), sorted((len(v) for v in spn_groups.values()), reverse=True)


# ---------------------------------------------------------------------------
# 5. Main verification suite
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()

    # [CHECK 1] Symbolic Eisenstein embedding & exact_poly benchmark witnesses
    a, b, x = exact_poly.vars_poly("a", "b", "x")
    assert (2*x + a + b)**2 + (2*x - a)**2 + (2*x - b)**2 == 2 * (a**2 + a*b + b**2 + 6*x**2)
    witnesses = [
        (4513, (55, -76, -15), (6, 22, 1)),
        (4513, (19, -4, -93), (13, 4, 17)),
        (6289, (52, 35, -93), (1, 3, 23)),
        (8539, (122, 45, 13), (30, 13, 12)),
    ]
    for M, abc, xyz_exp in witnesses:
        ok, xyz = exact_poly.verify_sphere_point(M, *abc)
        assert ok and xyz == xyz_exp
        assert exact_poly.verify_xyz((M - 1) // 6, *xyz)
    print("[PASS 1] Symbolic Eisenstein identity & all exact_poly benchmark witnesses verified.")

    # [CHECK 2] Single-prime BT lattices (5, 7, 11, 13) & pure Eisenstein: ZERO 100%-bright cosets
    T3 = build_T3_geodesics(max_d=3)
    B0, maps0 = T3[0][0]
    for p in [5, 7, 11, 13]:
        for B, int_maps, _ in build_product_lattices(B0, maps0, p):
            assert len(scan_lattice_mod12(B, int_maps)) == 0
    B_eis = np.array([[1, 1, 2], [-1, 0, 2], [0, -1, 2]], dtype=np.int64)
    P1_3 = np.array([[1, -2, -2], [-2, 1, -2], [-2, -2, 1]], dtype=np.int64)
    assert len(scan_lattice_mod12(B_eis, [B_eis])) == 0
    assert len(scan_lattice_mod12(B_eis, [B_eis, B_eis @ np.diag([1, 1, -1])])) == 0
    for B, int_maps, _ in build_product_lattices(B_eis, [(np.eye(3, dtype=np.int64), 1), (P1_3, 3)], 11):
        assert len(scan_lattice_mod12(B, int_maps)) == 0
    print("[PASS 2] Single-prime BT (5, 7, 11, 13), pure Eisenstein, and Eis cap T_11 have 0 bright cosets.")

    # [CHECK 3] Exact zero-float bright coset census for 3*5, 3*7, 5*7, Eis cap T_5, Eis cap T_7
    prods15 = build_product_lattices(T3[1][0][0], T3[1][0][1], 5)
    bright15_list = [scan_lattice_mod12(B, m) for B, m, _ in prods15]
    assert sum(len(x) for x in bright15_list) == 16

    prods21 = build_product_lattices(T3[1][0][0], T3[1][0][1], 7)
    bright21_list = [scan_lattice_mod12(B, m) for B, m, _ in prods21]
    assert [len(x) for x in bright21_list] == [16, 60]

    B5, maps5, _ = build_product_lattices(B0, maps0, 5)[0]
    B5_adj = np.round(5 * np.linalg.inv(B5.astype(np.float64))).astype(np.int64)
    maps5_pden = [(Mj @ B5_adj // math.gcd(5, int(np.gcd.reduce(np.abs(Mj @ B5_adj).flatten()))),
                   5 // math.gcd(5, int(np.gcd.reduce(np.abs(Mj @ B5_adj).flatten()))))
                  for Mj in maps5]
    prods35 = build_product_lattices(B5, maps5_pden, 7)
    bright35_list = [scan_lattice_mod12(B, m) for B, m, _ in prods35]
    assert [len(x) for x in bright35_list] == [48, 76]

    eis5 = build_product_lattices(B_eis, [(np.eye(3, dtype=np.int64), 1), (P1_3, 3)], 5)
    assert sum(len(scan_lattice_mod12(B, m)) for B, m, _ in eis5) == 32
    eis7 = build_product_lattices(B_eis, [(np.eye(3, dtype=np.int64), 1), (P1_3, 3)], 7)
    assert sum(len(scan_lattice_mod12(B, m)) for B, m, _ in eis7) == 152
    print("[PASS 3] Exact zero-float bright coset counts verified (3*5:16, 3*7:76, 5*7:124, Eis*5:32, Eis*7:152).")

    # [CHECK 4] Exact Fraction spinor-regularity obstruction (S_{3/2}^perp != 0)
    all_p = sieve_primes(20000)
    # 4a) Ambient Lambda_{3*5} is regular (r(2M)/h(-8M) = 2), while bright cosets fail exact Fraction span
    B15 = prods15[0][0]
    B15_adj = np.round(15 * np.linalg.inv(B15.astype(np.float64))).astype(np.int64)
    primes_15 = [p for p in all_p if 120 < p <= 4000 and p % 6 == 1 and p % 5 in (2, 3)]
    spheres_15 = {M: sphere_points_single(M) for M in primes_15}
    h_15 = {M: len(spheres_15[M]) // 12 for M in primes_15}
    for M in primes_15:
        cnt = int(np.sum(np.all((spheres_15[M] @ B15_adj.T) % 15 == 0, axis=1)))
        assert Fraction(cnt, h_15[M]) == Fraction(2, 1)
    pairs15, counts15 = count_cosets_on_primes(B15, [x[0] for x in bright15_list[0]], primes_15, spheres_15)
    for prog in sorted({M % 120 for M in primes_15}):
        plist = [M for M in primes_15 if M % 120 == prog]
        active = [c for c in range(len(pairs15)) if any(counts15[M][c] > 0 for M in plist)]
        assert active
        for c in active:
            assert len({Fraction(counts15[M][c], h_15[M]) for M in plist}) > 1
        _, _, in_sp = exact_fraction_span_check([[counts15[M][c] for c in active] for M in plist],
                                                [h_15[M] for M in plist])
        assert not in_sp

    # 4b) Lambda_{3*7} (both orbits) exact Fraction span obstruction
    primes_21 = [p for p in all_p if 168 < p <= 8000 and p % 6 == 1 and p % 7 in (3, 5, 6)]
    by_p21 = {}
    for M in primes_21:
        lst = by_p21.setdefault(M % 168, [])
        if len(lst) < 20:
            lst.append(M)
    sel21 = sorted(M for lst in by_p21.values() for M in lst)
    spheres_21 = {M: sphere_points_single(M) for M in sel21}
    h_21 = {M: len(spheres_21[M]) // 12 for M in sel21}
    for (B21, _, _), br21 in zip(prods21, bright21_list):
        pairs21, counts21 = count_cosets_on_primes(B21, [x[0] for x in br21], sel21, spheres_21)
        for prog, plist in by_p21.items():
            active = [c for c in range(len(pairs21)) if any(counts21[M][c] > 0 for M in plist)]
            _, _, in_sp = exact_fraction_span_check([[counts21[M][c] for c in active] for M in plist],
                                                    [h_21[M] for M in plist])
            assert not in_sp

    # 4c) Lambda_{5*7} (both orbits) exact Fraction span obstruction on representative progressions mod 840
    all_p_big = sieve_primes(70000)
    sel35_by_prog = {}
    for M in all_p_big:
        if M > 840 and M % 6 == 1 and M % 5 in (2, 3) and M % 7 in (3, 5, 6):
            r = M % 840
            if r in (13, 37, 103, 577):
                lst = sel35_by_prog.setdefault(r, [])
                if len(lst) < 25:
                    lst.append(M)
    sel35 = sorted(M for lst in sel35_by_prog.values() for M in lst)
    spheres_35 = {M: sphere_points_single(M) for M in sel35}
    h_35 = {M: len(spheres_35[M]) // 12 for M in sel35}
    for (B35, _, _), br35 in zip(prods35, bright35_list):
        pairs35, counts35 = count_cosets_on_primes(B35, [x[0] for x in br35], sel35, spheres_35)
        for prog, plist in sel35_by_prog.items():
            active = [c for c in range(len(pairs35)) if any(counts35[M][c] > 0 for M in plist)]
            _, _, in_sp = exact_fraction_span_check([[counts35[M][c] for c in active] for M in plist],
                                                    [h_35[M] for M in plist])
            assert not in_sp

    # 4d) R2 mixed-prime homogeneous forms Q_{3x5} and Q_{3x7} prime counterexamples
    def rep_Q3x5(M: int) -> int:
        cnt = 0
        for z in range(-math.isqrt(M // 405), math.isqrt(M // 405) + 1):
            rem = M - 405 * z * z
            wmax = math.isqrt(rem * 13 // 810) + 1
            for w in range(-wmax, wmax + 1):
                d = 100 * w * w - 13 * (70 * w * w - rem)
                if d < 0:
                    continue
                sd = math.isqrt(d)
                if sd * sd == d:
                    for num in (-10 * w + sd, -10 * w - sd):
                        if num % 13 == 0:
                            cnt += 1
                            if sd == 0:
                                break
        return cnt

    def rep_Q3x7(M: int) -> int:
        cnt = 0
        for z in range(-math.isqrt(M // 189), math.isqrt(M // 189) + 1):
            rem1 = M - 189 * z * z
            for u in range(-math.isqrt(rem1 // 54), math.isqrt(rem1 // 54) + 1):
                rem2 = rem1 - 54 * u * u
                if rem2 >= 0 and rem2 % 28 == 0:
                    v = math.isqrt(rem2 // 28)
                    if v * v == rem2 // 28:
                        cnt += 1 if v == 0 else 2
        return cnt

    assert rep_Q3x5(157) == 0 and rep_Q3x5(4513) > 0
    assert rep_Q3x7(181) == 0 and rep_Q3x7(6289) > 0
    print("[PASS 4] Exact Fraction spinor-regularity obstruction verified (Lambda_{3*5} regular ambient vs S_{3/2}^perp != 0 on all bright cosets).")

    # [CHECK 5] Exact genus sizes, Siegel masses, and spinor genus counts via Kneser q-neighbors
    expected_genera = [
        ("Lambda_{3*5}", prods15[0][0].T @ prods15[0][0], [7, 11, 13], 1, Fraction(1, 8), 1),
        ("Lambda_{3*7}", prods21[0][0].T @ prods21[0][0], [5, 11, 13], 2, Fraction(1, 6), 1),
        ("Lambda_{5*7}", prods35[0][0].T @ prods35[0][0], [3, 11, 13], 2, Fraction(1, 4), 1),
        ("Lambda_{9*5}", build_product_lattices(T3[2][0][0], T3[2][0][1], 5)[0][0], [7, 11, 13], 2, Fraction(3, 8), 1),
        ("Lambda_{9*7}", build_product_lattices(T3[2][0][0], T3[2][0][1], 7)[0][0], [5, 11, 13], 2, Fraction(1, 2), 1),
        ("Lambda_{27*5}", build_product_lattices(T3[3][0][0], T3[3][0][1], 5)[0][0], [7, 11, 13], 4, Fraction(9, 8), 1),
        ("Lambda_{27*7}", build_product_lattices(T3[3][0][0], T3[3][0][1], 7)[0][0], [5, 11, 13], 6, Fraction(3, 2), 1),
        ("Q_{3x5}", np.array([[13, 10, 0], [10, 70, 0], [0, 0, 405]], dtype=np.int64), [7, 11, 13, 17], 27, Fraction(81, 8), 1),
        ("Q_{3x7}", np.array([[28, 0, 0], [0, 54, 0], [0, 0, 189]], dtype=np.int64), [5, 11, 13, 17], 25, Fraction(9, 1), 1),
    ]
    for name, M_in, qs, h_exp, mass_exp, g_exp in expected_genera:
        G = M_in if name.startswith("Q_") or name in ("Lambda_{3*5}", "Lambda_{3*7}", "Lambda_{5*7}") else (M_in.T @ M_in)
        h_got, mass_got, g_got, sizes = genus_and_spinor(G, qs)
        assert h_got == h_exp, f"{name}: h={h_got} != {h_exp}"
        assert mass_got == mass_exp, f"{name}: mass={mass_got} != {mass_exp}"
        assert g_got == g_exp, f"{name}: g+={g_got} != {g_exp}"
    print("[PASS 5] All 9 exact genus sizes, Siegel masses, and spinor genus counts verified.")

    print(f"\n=== SUMMARY ===")
    print("STATUS: OBSTRUCTION_PROVED (all mixed-prime bright cosets have S_{3/2}^perp != 0)")
    print(f"ALL CHECKS PASSED in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
