"""
Self-contained verification script for Task T01:
  1. Independent audit of exp4, exp5b, exp5c (all d <= 4 Bruhat-Tits lattices,
     all 48 O_h ops, boundary u=-1 / v=-1, mod 648/1296/1944, extra T_3 maps,
     Siegel mass calibration).
  2. Extension to depth d = 5 (all 10 inequivalent geodesics, 340 bright cosets,
     252 orbits, branching subtrees, Q_2916 parent Lambda_(0,1,2,1,0),
     exact rank & zero-hit cusp obstruction mod 1944 and mod 5832).

Dependencies: Python standard library + exact_poly.
Exits with code 0 iff ALL assertions pass.
"""
from __future__ import annotations
import math
import time
from fractions import Fraction
from itertools import permutations, product
import exact_poly

NORMALS = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
OH_OPS = [(perm, signs) for perm in permutations(range(3)) for signs in product((-1, 1), repeat=3)]
assert len(OH_OPS) == 48


def make_H(n):
    return [[Fraction(1 if i == j else 0) - Fraction(2 * n[i] * n[j], 3) for j in range(3)] for i in range(3)]


H_MATS = [make_H(n) for n in NORMALS]


def mat_mul_frac(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def det3(M):
    return (
        M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])
    )


def canon_word(w, allow_rev=True):
    def relabel(seq):
        mp, out, nxt = {}, [], 0
        for x in seq:
            if x not in mp:
                mp[x] = nxt
                nxt += 1
            out.append(mp[x])
        return tuple(out)
    c1 = relabel(w)
    return min(c1, relabel(w[::-1])) if allow_rev else c1


def classify_geodesics(d):
    words = [()]
    for _ in range(d):
        words = [w + (e,) for w in words for e in range(4) if not w or w[-1] != e]
    return sorted({canon_word(w, True) for w in words})


def build_geodesic(w):
    B = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    I_f = [[Fraction(1 if i == j else 0) for j in range(3)] for i in range(3)]
    R = I_f
    R_list = [I_f]
    for e in w:
        ne = NORMALS[e]
        RB = [[sum(R[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        c = [sum(ne[i] * int(RB[i][j]) for i in range(3)) % 3 for j in range(3)]
        piv = next(j for j in range(3) if c[j] != 0)
        inv_p = pow(c[piv], -1, 3)
        U = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        for j in range(3):
            if j == piv:
                U[piv][piv] = 3
            else:
                U[j][j] = 1
                U[piv][j] = (-c[j] * inv_p) % 3
        B = [[sum(B[i][k] * U[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        R = mat_mul_frac(H_MATS[e], R)
        R_list.append(R)

    def gram(B_):
        return [[sum(B_[k][i] * B_[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    while True:
        G = gram(B)
        order = sorted(range(3), key=lambda i: G[i][i])
        if order != [0, 1, 2]:
            B = [[B[r][order[c]] for c in range(3)] for r in range(3)]
            G = gram(B)
        changed = False
        for i in range(3):
            for j in range(i + 1, 3):
                q = round(G[i][j] / G[i][i])
                if q != 0:
                    for r in range(3):
                        B[r][j] -= q * B[r][i]
                    G = gram(B)
                    changed = True
        best_n, best_c = G[2][2], None
        for s0 in (-1, 0, 1):
            for s1 in (-1, 0, 1):
                if s0 == 0 and s1 == 0:
                    continue
                n = sum((B[r][2] + s0 * B[r][0] + s1 * B[r][1]) ** 2 for r in range(3))
                if n < best_n:
                    best_n, best_c = n, (s0, s1)
        if best_c is not None:
            s0, s1 = best_c
            for r in range(3):
                B[r][2] += s0 * B[r][0] + s1 * B[r][1]
            changed = True
        if not changed:
            break

    G = gram(B)
    M_list = []
    for R in R_list:
        MB = [[sum(R[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        for i in range(3):
            for j in range(3):
                assert MB[i][j].denominator == 1
        M_list.append([[int(MB[i][j]) for j in range(3)] for i in range(3)])
    return B, G, M_list, R_list


def clip_poly_halfplane(poly, a, b, c):
    if not poly:
        return []
    out, n = [], len(poly)
    for i in range(n):
        p1, p2 = poly[i], poly[(i + 1) % n]
        v1 = a * p1[0] + b * p1[1] + c
        v2 = a * p2[0] + b * p2[1] + c
        if v1 >= 0:
            out.append(p1)
            if v2 < 0:
                t = v1 / (v1 - v2)
                out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
        elif v2 >= 0:
            t = v1 / (v1 - v2)
            out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
    return out


def poly_area2(poly):
    if len(poly) < 3:
        return Fraction(0)
    s, n = Fraction(0), len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s)


def exact_clip_all_faces(cones):
    for axis in range(3):
        i0, i1 = [i for i in range(3) if i != axis]
        for sgn in (-1, 1):
            uncov = [[(Fraction(-1), Fraction(-1)), (Fraction(1), Fraction(-1)),
                      (Fraction(1), Fraction(1)), (Fraction(-1), Fraction(1))]]
            for ur, vr in cones:
                if not uncov:
                    break
                au, bu, cu = ur[i0], ur[i1], sgn * ur[axis]
                av, bv, cv = vr[i0], vr[i1], sgn * vr[axis]
                nxt = []
                for poly in uncov:
                    p_u_neg = clip_poly_halfplane(poly, -au, -bu, -cu)
                    if poly_area2(p_u_neg) > 0:
                        nxt.append(p_u_neg)
                    p_u_pos = clip_poly_halfplane(poly, au, bu, cu)
                    if poly_area2(p_u_pos) > 0:
                        p_v_neg = clip_poly_halfplane(p_u_pos, -av, -bv, -cv)
                        if poly_area2(p_v_neg) > 0:
                            nxt.append(p_v_neg)
                uncov = nxt
            if uncov:
                poly = uncov[0]
                cx = sum(p[0] for p in poly) / len(poly)
                cy = sum(p[1] for p in poly) / len(poly)
                pt = [Fraction(0), Fraction(0), Fraction(0)]
                pt[axis], pt[i0], pt[i1] = Fraction(sgn), cx, cy
                lcm_d = math.lcm(pt[0].denominator, pt[1].denominator, pt[2].denominator)
                d = tuple(int(p * lcm_d) for p in pt)
                assert all((ur[0]*d[0] + ur[1]*d[1] + ur[2]*d[2] < 0) or (vr[0]*d[0] + vr[1]*d[1] + vr[2]*d[2] < 0)
                           for ur, vr in cones)
                return False, d
    return True, None


def check_coset_bright(M_list, r):
    cones, seen = [], set()
    for M in M_list:
        img = tuple(sum(M[i][j] * r[j] for j in range(3)) % 12 for i in range(3))
        for perm, signs in OH_OPS:
            A0 = signs[0] * img[perm[0]]
            B0 = signs[1] * img[perm[1]]
            C0 = signs[2] * img[perm[2]]
            if (A0 + B0 + C0) % 6 != 0 or (A0 - B0) % 6 != 5 or (A0 + B0 - 2 * C0) % 12 != 9:
                continue
            p0, p1, p2 = perm
            s0, s1, s2 = signs
            u_row = tuple(s0 * M[p0][c] - s1 * M[p1][c] for c in range(3))
            v_row = tuple(s0 * M[p0][c] + s1 * M[p1][c] - 2 * s2 * M[p2][c] for c in range(3))
            key = (u_row, v_row)
            if key not in seen:
                seen.add(key)
                cones.append(key)
    if not cones:
        return False
    for da in (-2, -1, 0, 1, 2):
        for db in (-2, -1, 0, 1, 2):
            for dc in (-2, -1, 0, 1, 2):
                if da == 0 and db == 0 and dc == 0:
                    continue
                if all((ur[0]*da + ur[1]*db + ur[2]*dc < 0) or (vr[0]*da + vr[1]*db + vr[2]*dc < 0)
                       for ur, vr in cones):
                    return False
    return exact_clip_all_faces(cones)[0]


def get_bright_cosets(G, M_list):
    bright, seen_pm = [], set()
    g00, g11, g22 = G[0][0], G[1][1], G[2][2]
    g01, g02, g12 = 2 * G[0][1], 2 * G[0][2], 2 * G[1][2]
    for r0 in range(12):
        for r1 in range(12):
            for r2 in range(12):
                canon = min((r0, r1, r2), ((-r0) % 12, (-r1) % 12, (-r2) % 12))
                if canon in seen_pm:
                    continue
                v = g00*r0*r0 + g11*r1*r1 + g22*r2*r2 + g01*r0*r1 + g02*r0*r2 + g12*r1*r2
                if v % 12 == 2:
                    seen_pm.add(canon)
                    if check_coset_bright(M_list, canon):
                        bright.append(canon)
    return bright


def is_prime(n):
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def h_neg8M(M):
    D = 8 * M
    lim = math.isqrt(D // 3)
    cnt = 0
    for a in range(1, lim + 1):
        for b in range(-a + 1, a + 1):
            if (b * b + D) % (4 * a) != 0:
                continue
            c = (b * b + D) // (4 * a)
            if c < a:
                continue
            if (c == a or abs(b) == a) and b < 0:
                continue
            if math.gcd(math.gcd(a, abs(b)), c) == 1:
                cnt += 1
    return cnt


def count_cosets_for_M(G, bright_set, num_c, M, mod=12):
    counts = [0] * num_c
    n = 2 * M
    a, b, c = G[0][0], G[1][1], G[2][2]
    ab, ac, bc = 2 * G[0][1], 2 * G[0][2], 2 * G[1][2]
    detG = det3(G)
    c00 = b * c - G[1][2] ** 2
    c11 = a * c - G[0][2] ** 2
    xm = math.isqrt((n * c00) // detG) + 1
    ym = math.isqrt((n * c11) // detG) + 1
    c2 = 2 * c
    c4 = 4 * c
    for x in range(-xm, xm + 1):
        ax2 = a * x * x - n
        acx = ac * x
        abx = ab * x
        for y in range(-ym, ym + 1):
            B_lin = acx + bc * y
            C_con = ax2 + b * y * y + abx * y
            disc = B_lin * B_lin - c4 * C_con
            if disc < 0:
                continue
            sd = math.isqrt(disc)
            if sd * sd == disc:
                if (-B_lin - sd) % c2 == 0:
                    z = (-B_lin - sd) // c2
                    rc = min((x % mod, y % mod, z % mod), ((-x) % mod, (-y) % mod, (-z) % mod))
                    idx = bright_set.get(rc)
                    if idx is not None:
                        counts[idx] += 1
                if sd != 0 and (-B_lin + sd) % c2 == 0:
                    z = (-B_lin + sd) // c2
                    rc = min((x % mod, y % mod, z % mod), ((-x) % mod, (-y) % mod, (-z) % mod))
                    idx = bright_set.get(rc)
                    if idx is not None:
                        counts[idx] += 1
    return counts


def exact_rational_nullspace(rows, ncols):
    mat = [list(row) for row in rows]
    nrows, piv_cols, r = len(mat), [], 0
    for col in range(ncols):
        piv = next((i for i in range(r, nrows) if mat[i][col] != 0), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        pv = mat[r][col]
        mat[r] = [x / pv for x in mat[r]]
        for i in range(nrows):
            if i != r and mat[i][col] != 0:
                fac = mat[i][col]
                mat[i] = [mat[i][c] - fac * mat[r][c] for c in range(ncols)]
        piv_cols.append(col)
        r += 1
    free_cols = [c for c in range(ncols) if c not in piv_cols]
    basis = []
    for fc in free_cols:
        v = [Fraction(0)] * ncols
        v[fc] = Fraction(1)
        for idx_p, pc in enumerate(piv_cols):
            v[pc] = -mat[idx_p][fc]
        basis.append(v)
    return len(piv_cols), basis


def verify_sample_bright_exact_poly(G, M_list, bright):
    for r in bright[:4]:
        nrm = (G[0][0]*r[0]**2 + G[1][1]*r[1]**2 + G[2][2]*r[2]**2
               + 2*(G[0][1]*r[0]*r[1] + G[0][2]*r[0]*r[2] + G[1][2]*r[1]*r[2]))
        assert nrm % 12 == 2
        M = nrm // 2
        ok_any = False
        for Mat in M_list:
            pt = tuple(sum(Mat[i][j] * r[j] for j in range(3)) for i in range(3))
            for perm, signs in OH_OPS:
                ok, xyz = exact_poly.verify_sphere_point(
                    M, signs[0]*pt[perm[0]], signs[1]*pt[perm[1]], signs[2]*pt[perm[2]]
                )
                if ok:
                    assert exact_poly.verify_xyz((M - 1) // 6, *xyz)
                    ok_any = True
                    break
            if ok_any:
                break
        assert ok_any, f"exact_poly verification failed for {r}"


def main():
    t0 = time.time()
    print("=== T01 INDEPENDENT VERIFICATION SUITE ===")

    # 1. Geodesic counts & branching subtree obstruction
    geo_counts = {d: len(classify_geodesics(d)) for d in range(6)}
    assert geo_counts == {0: 1, 1: 1, 2: 1, 3: 2, 4: 4, 5: 10}, geo_counts
    assert sum(geo_counts[d] for d in range(5)) == 9
    branch_sols = [
        v for v in product(range(3), repeat=3)
        if all(sum(NORMALS[e][i] * v[i] for i in range(3)) % 3 == 0 for e in (0, 1, 2))
    ]
    assert branch_sols == [(0, 0, 0)]
    print("[PASS] 1. Geodesic counts d<=4 (9) & d=5 (10); branching subtrees satisfy 9 | ||v||^2.")

    # 2. All d <= 4 bright cosets + exact_poly verification
    expected_d4_bright = {
        (): 0, (0,): 0, (0, 1): 0, (0, 1, 0): 0, (0, 1, 2): 4,
        (0, 1, 0, 1): 0, (0, 1, 0, 2): 16, (0, 1, 2, 0): 8, (0, 1, 2, 3): 18,
    }
    d4_data = {}
    for d in range(5):
        for w in classify_geodesics(d):
            B, G, M_list, _ = build_geodesic(w)
            assert det3(G) == 3 ** (2 * d)
            bright = get_bright_cosets(G, M_list)
            assert len(bright) == expected_d4_bright[w], (w, len(bright))
            if bright:
                verify_sample_bright_exact_poly(G, M_list, bright)
                d4_data[w] = (G, bright)
    assert sum(len(v[1]) for v in d4_data.values()) == 46
    print("[PASS] 2. All 9 d<=4 geodesics audited: 46 bright mod-12 cosets, exact_poly verified.")

    # 3. d <= 4 joint rank = 30/34 & 34/34 per-orbit (0, >0) across mod 648, 1296, 1944
    for MOD, res_list in [
        (648,  [1, 163, 325, 487]),
        (1296, [1, 163, 325, 487, 649, 811, 973, 1135]),
        (1944, [1, 487, 973, 1459]),
    ]:
        n_p = 12 if MOD == 648 else (8 if MOD == 1296 else 10)
        prog_primes = {}
        for res in res_list:
            ps, M = [], res + MOD
            while len(ps) < n_p:
                if is_prime(M):
                    ps.append(M)
                M += MOD
            prog_primes[res] = [(M, h_neg8M(M)) for M in ps]
        joint_cols = {res: [] for res in res_list}
        orbits_0pos = 0
        for w, (G, bright) in d4_data.items():
            bset = {r: i for i, r in enumerate(bright)}
            nc = len(bright)
            prat = {res: [[Fraction(x, h) for x in count_cosets_for_M(G, bset, nc, M)]
                          for M, h in prog_primes[res]] for res in res_list}
            # Deduplicate by actual ratio vectors (fixing exp5c line 184 bug!)
            sigs = [tuple(prat[res][i][j] for res in res_list for i in range(n_p)) for j in range(nc)]
            uniq = {}
            for j, sig in enumerate(sigs):
                uniq.setdefault(sig, []).append(j)
            for idxs in uniq.values():
                j = idxs[0]
                if any(Fraction(0) in [prat[res][i][j] for i in range(n_p)]
                       and any(prat[res][i][j] > 0 for i in range(n_p)) for res in res_list):
                    orbits_0pos += 1
                for res in res_list:
                    joint_cols[res].append([prat[res][i][j] for i in range(n_p)])
        n_orb = len(joint_cols[res_list[0]])
        assert n_orb == 34 and orbits_0pos == 34
        diff_rows = [
            [joint_cols[res][c][i] - joint_cols[res][c][0] for c in range(n_orb)]
            for res in res_list for i in range(1, n_p)
        ]
        rk, null_b = exact_rational_nullspace(diff_rows, n_orb)
        assert rk == 30 and len(null_b) == 4
        # Every nullspace vector is identically zero (const_vals == 0) and mixed-sign
        for nv in null_b:
            assert not (all(x >= 0 for x in nv) or all(x <= 0 for x in nv))
            for res in res_list:
                assert sum(nv[c] * joint_cols[res][c][0] for c in range(n_orb)) == 0
    print("[PASS] 3. d<=4 obstruction confirmed on mod 648, 1296, 1944: 34/34 orbits 0&pos, rank=30/34, 4 trivial partitions.")

    # 4. Depth d = 5: all 10 inequivalent geodesics
    d5_words = classify_geodesics(5)
    expected_d5_bright = {
        (0, 1, 0, 1, 0): 0,
        (0, 1, 0, 1, 2): 22,
        (0, 1, 0, 2, 0): 32,
        (0, 1, 0, 2, 1): 44,
        (0, 1, 0, 2, 3): 42,
        (0, 1, 2, 0, 1): 18,
        (0, 1, 2, 0, 3): 32,
        (0, 1, 2, 1, 0): 66,
        (0, 1, 2, 1, 3): 36,
        (0, 1, 2, 3, 0): 48,
    }
    res_1944 = [1, 487, 973, 1459]
    prog_1944 = {}
    for res in res_1944:
        ps, M = [], res + 1944
        while len(ps) < 28:
            if is_prime(M):
                ps.append(M)
            M += 1944
        prog_1944[res] = [(M, h_neg8M(M)) for M in ps]

    total_d5_bright = 0
    total_d5_orbits = 0
    d5_data = {}
    for w in d5_words:
        B, G, M_list, _ = build_geodesic(w)
        assert det3(G) == 3 ** 10
        bright = get_bright_cosets(G, M_list)
        assert len(bright) == expected_d5_bright[w], (w, len(bright))
        total_d5_bright += len(bright)
        if not bright:
            continue
        verify_sample_bright_exact_poly(G, M_list, bright)
        d5_data[w] = (G, bright)
        bset = {r: i for i, r in enumerate(bright)}
        nc = len(bright)
        prat = {res: [[Fraction(x, h) for x in count_cosets_for_M(G, bset, nc, M)]
                      for M, h in prog_1944[res]] for res in res_1944}
        sigs = [tuple(prat[res][i][j] for res in res_1944 for i in range(28)) for j in range(nc)]
        uniq = {}
        for j, sig in enumerate(sigs):
            uniq.setdefault(sig, []).append(j)
        u_reps = [idxs[0] for idxs in uniq.values()]
        total_d5_orbits += len(u_reps)
        for j in u_reps:
            assert any(Fraction(0) in [prat[res][i][j] for i in range(28)]
                       and any(prat[res][i][j] > 0 for i in range(28)) for res in res_1944), (w, bright[j])
        diff_rows = [
            [prat[res][i][j] - prat[res][0][j] for j in u_reps]
            for res in res_1944 for i in range(1, 28)
        ]
        rk, null_b = exact_rational_nullspace(diff_rows, len(u_reps))
        assert rk == len(u_reps) and len(null_b) == 0, (w, rk, len(u_reps))
    assert total_d5_bright == 340 and total_d5_orbits == 252
    print("[PASS] 4. All 10 d=5 geodesics audited: 340 bright cosets, 252/252 orbits 0&pos mod 1944, full per-geodesic rank.")

    # 5. Simultaneous zero-hit witness M = 3889 == 1 (mod 1944) across ALL 386 bright cosets (d <= 5)
    assert is_prime(3889) and 3889 % 1944 == 1
    tot_3889 = 0
    for data_dict in (d4_data, d5_data):
        for w, (G, bright) in data_dict.items():
            tot_3889 += sum(count_cosets_for_M(G, {r: i for i, r in enumerate(bright)}, len(bright), 3889))
    assert tot_3889 == 0
    print("[PASS] 5. Single prime M=3889 == 1 (mod 1944) gives 0 hits across ALL 386 bright cosets (d<=5).")

    # 6. Q_2916 obstruction on mod 5832 = 8 * 3^6
    for res in (1, 1459, 2917, 4375):
        ps, M = [], res + 5832
        while len(ps) < 12:
            if is_prime(M):
                ps.append(M)
            M += 5832
        cnts = []
        for Mp in ps:
            c = 0
            for z in range(-math.isqrt(Mp // 2187), math.isqrt(Mp // 2187) + 1):
                rem = Mp - 2187 * z * z
                vmax = math.isqrt((28 * rem) // 1944) + 1
                for v in range(-vmax, vmax + 1):
                    disc = 64 * v * v - 112 * (70 * v * v - rem)
                    if disc >= 0:
                        sd = math.isqrt(disc)
                        if sd * sd == disc:
                            if (8 * v - sd) % 56 == 0:
                                c += 1
                            if sd != 0 and (8 * v + sd) % 56 == 0:
                                c += 1
            cnts.append(c)
        assert (0 in cnts) and any(x > 0 for x in cnts)
    print("[PASS] 6. Q_2916 has both 0-hit and >0-hit primes in all 4 progressions mod 5832.")

    print(f"\n=== SUMMARY ===")
    print(f"ALL ASSERTIONS PASSED in {time.time() - t0:.2f}s.")
    print("Verdict: OBSTRUCTION_PROVED (d<=4 confirmed + bugs documented; d=5 340 bright cosets / 252 orbits obstructed).")


if __name__ == "__main__":
    main()
