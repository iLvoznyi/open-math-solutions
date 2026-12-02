"""
Step 1: Complete exact Hecke decomposition of C_0 (wt 3/2, dim 4),
C_1 (wt 5/2, dim 6), and C_2 (wt 7/2, dim 10) under T(25), T(49), T(121), T(169)
(and beyond), plus exact evaluation of every eigencomponent on squarefree M = 6n+1.
"""
from array import array
from fractions import Fraction
from functools import cache
from math import gcd, isqrt
from pathlib import Path
import json
import time

OUT_DIR = (Path(__file__).resolve().parent.parent / "data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Unique residue r mod 9 such that r*(3*r-1)//2 == t mod 9
RESIDUE_MOD9 = {k * (3 * k - 1) // 2 % 9: k for k in range(9)}
assert len(RESIDUE_MOD9) == 9


def legendre(a, p):
    """Exact Legendre symbol (a/p) for odd prime p."""
    a %= p
    if a == 0:
        return 0
    r = pow(a, (p - 1) // 2, p)
    return -1 if r == p - 1 else r


def is_squarefree(n):
    if n <= 0:
        return False
    d = 2
    while d * d <= n:
        if n % (d * d) == 0:
            return False
        d += 1 if d == 2 else 2
    return True


def build_norm_table(max_val):
    """
    Build table counts[k] = #{(a,b) in Z^2 : a odd, a^2 + 8*b^2 = 8*k + 1}
    for 8*k + 1 <= max_val.
    """
    size = max_val // 8 + 2
    counts = array("H", [0]) * size
    lim_a = isqrt(max_val)
    for a in range(1, lim_a + 1, 2):
        aa = a * a
        off = aa >> 3
        counts[off] += 2  # b = 0, a = +-|a|
        rem = (max_val - aa) >> 3
        lim_b = isqrt(rem)
        for b in range(1, lim_b + 1):
            counts[off + b * b] += 4  # +-a, +-b
    return counts


def norm_count_factor(m):
    """Exact divisor-sum formula for #{(a,b): a^2 + 8*b^2 = m}, m == 1 mod 8."""
    assert m > 0 and m % 8 == 1
    result = 2
    p = 3
    while p * p <= m:
        if m % p == 0:
            e = 0
            while m % p == 0:
                m //= p
                e += 1
            if p % 8 in (1, 3):
                result *= e + 1
            elif e % 2:
                return 0
        p += 2
    if m > 1:
        if m % 8 in (1, 3):
            result *= 2
        else:
            return 0
    return result


# Precompute norm table up to 3.5e6 (covers M up to ~2.36e7, enough for 121 * 13^2 * 31^2 = 19,649,567)
t0 = time.time()
MAX_NORM = 3_200_000
NORM_COUNTS = build_norm_table(MAX_NORM)
# Cross-check against factorization formula
for idx in range(0, 5000):
    m = 8 * idx + 1
    assert NORM_COUNTS[idx] == norm_count_factor(m), f"Mismatch at {m}"
print(f"Built & verified NORM_COUNTS up to {MAX_NORM} in {time.time() - t0:.2f}s")


@cache
def raw_coeffs(m):
    """Return (J0(m), J1(m), 3*E2(m)) for m == 1 mod 6."""
    assert m > 0 and m % 6 == 1
    n = (m - 1) // 6
    r = isqrt(4 * m) // 6 + 2
    start = -r + (r + RESIDUE_MOD9[(n - 1) % 9]) % 9
    c0 = c1 = c2 = 0
    for k in range(start, r + 1, 9):
        diff = n - 1 - k * (3 * k - 1) // 2
        if diff < 0:
            continue
        t = diff // 9
        val = 8 * t + 1
        if val <= MAX_NORM:
            cnt = NORM_COUNTS[t]
        else:
            cnt = norm_count_factor(val)
        if cnt:
            u = 6 * k - 1
            c0 += cnt
            c1 += cnt * u
            c2 += cnt * (3 * u * u - 4 * m)
    return c0, c1, c2


def hecke_op(k, m, p, fn):
    """
    Shimura Hecke operator T(p^2) on weight k + 1/2, character chi_8 (k=1,3) or chi_24 (k=2).
    fn(m) returns the coefficient at q^{4m}.
    """
    if p == 1:
        return fn(m)
    c = 6 if k == 2 else 2
    sgn = legendre(c * ((-1) ** k) * 4 * m, p)
    val = fn(m * p * p) + sgn * (p ** (k - 1)) * fn(m)
    if m % (p * p) == 0:
        val += (p ** (2 * k - 1)) * fn(m // (p * p))
    return val


def mat_mul(A, B):
    n = len(A)
    m = len(B[0])
    r = len(B)
    return [[sum(A[i][t] * B[t][j] for t in range(r)) for j in range(m)] for i in range(n)]


def mat_vec(A, v):
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]


def solve_linear(A, B):
    """Solve A X = B exactly over Q."""
    n = len(A)
    m = len(B[0])
    rows = [list(map(Fraction, A[i])) + list(map(Fraction, B[i])) for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if rows[r][col] != 0), None)
        if piv is None:
            raise ValueError("Singular matrix")
        rows[col], rows[piv] = rows[piv], rows[col]
        inv = Fraction(1, 1) / rows[col][col]
        rows[col] = [x * inv for x in rows[col]]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                f = rows[r][col]
                rows[r] = [u - f * v for u, v in zip(rows[r], rows[col])]
    return [row[n:] for row in rows]


def nullspace(A):
    """Exact basis of nullspace {v : A v = 0} over Q."""
    m = len(A)
    n = len(A[0])
    M = [list(map(Fraction, row)) for row in A]
    piv_cols = []
    r = 0
    for c in range(n):
        piv = next((i for i in range(r, m) if M[i][c] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = Fraction(1, 1) / M[r][c]
        M[r] = [x * inv for x in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [u - f * v for u, v in zip(M[i], M[r])]
        piv_cols.append(c)
        r += 1
    free_cols = [c for c in range(n) if c not in piv_cols]
    basis = []
    for fc in free_cols:
        v = [Fraction(0)] * n
        v[fc] = Fraction(1)
        for row_idx, pc in enumerate(piv_cols):
            v[pc] = -M[row_idx][fc]
        basis.append(v)
    return basis


def charpoly(A):
    """Faddeev-LeVerrier exact characteristic polynomial det(xI - A) as list [c_n, ..., c_0]."""
    n = len(A)
    B = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    out = [Fraction(1)]
    for k in range(1, n + 1):
        B = mat_mul(A, B)
        c = -sum(B[i][i] for i in range(n)) / Fraction(k)
        out.append(c)
        for i in range(n):
            B[i][i] += c
    assert all(x == 0 for row in B for x in row)
    return out


def poly_eval_mat(coeffs, M):
    """Evaluate polynomial c_0 x^d + ... + c_d at matrix M."""
    n = len(M)
    res = [[Fraction(0)] * n for _ in range(n)]
    for c in coeffs:
        res = mat_mul(res, M)
        for i in range(n):
            res[i][i] += c
    return res


def mat_sub_scalar(M, lam):
    n = len(M)
    return [[M[i][j] - (lam if i == j else 0) for j in range(n)] for i in range(n)]


def analyze_module(k, name, basis_primes, pivot_ms, sturm_qmax, test_primes):
    print("=" * 80)
    print(f"ANALYZING {name} (weight {k}+1/2, dim={len(basis_primes)}, Sturm bound q^{sturm_qmax})")
    print("=" * 80)

    def raw(m):
        return raw_coeffs(m)[k - 1]

    @cache
    def basis_val(idx, m):
        return hecke_op(k, m, basis_primes[idx], raw)

    def row_vec(m):
        return [Fraction(basis_val(i, m)) for i in range(len(basis_primes))]

    # Verify basis pivot matrix is nonsingular
    P_mat = [row_vec(m) for m in pivot_ms]
    # Compute matrices for test_primes and verify on ALL M <= sturm_qmax // 4
    sturm_ms = list(range(1, sturm_qmax // 4 + 1, 6))
    print(f"Sturm test indices M (total {len(sturm_ms)}): {sturm_ms}")

    matrices = {}
    for p in test_primes:
        t1 = time.time()
        def img_row(m):
            return [Fraction(hecke_op(k, m, p, lambda t, i=i: basis_val(i, t))) for i in range(len(basis_primes))]

        rhs = [img_row(m) for m in pivot_ms]
        # Notice: in hecke.py, row(m) * mat == images(m), so mat acts on columns:
        # Wait: let's check convention!
        # If row(m) @ M = img_row(m), then column j of M expresses T(p^2) b_j in basis (b_0, ..., b_{d-1})!
        # Wait: (row(m) @ M)_j = sum_i b_i(m) M_{i,j} = (T(p^2) b_j)(m), YES!
        # So for a form g = sum_i v_i b_i, T(p^2) g = sum_j v_j (T(p^2) b_j) = sum_{i,j} M_{i,j} v_j b_i = sum_i (M v)_i b_i!
        M_p = solve_linear(P_mat, rhs)
        # Verify on ALL Sturm indices!
        for m in sturm_ms:
            lhs_m = mat_mul([row_vec(m)], M_p)[0]
            rhs_m = img_row(m)
            if lhs_m != rhs_m:
                raise AssertionError(f"INVARIANCE FAILED for {name}, T({p}^2) at M={m}: {lhs_m} != {rhs_m}")
        matrices[p] = M_p
        print(f"  T({p}^2): INVARIANT & STURM-VERIFIED on all {len(sturm_ms)} indices in {time.time()-t1:.2f}s")

    # Verify all pairwise commutations
    for i, p1 in enumerate(test_primes):
        for p2 in test_primes[i + 1:]:
            assert mat_mul(matrices[p1], matrices[p2]) == mat_mul(matrices[p2], matrices[p1]), f"Non-commuting {p1}, {p2}"
    print(f"  All {len(test_primes)} Hecke matrices pairwise commute!")

    # Characteristic polynomials
    for p in test_primes:
        cp = charpoly(matrices[p])
        print(f"  charpoly T({p}^2): {[str(x) for x in cp]}")

    return matrices, basis_val, sturm_ms


def decompose_C0(matrices, basis_val):
    print("\n--- EXACT DECOMPOSITION OF C_0 (dim 4) ---")
    M5, M7, M11, M13 = matrices[5], matrices[7], matrices[11], matrices[13]
    # Check charpoly of M7: x^4 - 8x^3 - 21x^2 + 148x + 160
    # Let's test rational roots of M7!
    cp7 = charpoly(M7)
    roots7 = []
    for cand in range(-20, 21):
        val = sum(cp7[i] * (cand ** (4 - i)) for i in range(5))
        if val == 0:
            roots7.append(cand)
    print("  Rational eigenvalues of T(49) on C_0:", roots7)

    # Check if all 4 roots of T(49) are distinct!
    assert len(roots7) == 4, f"Expected 4 rational roots of T(49), got {roots7}"
    # Build exact Lagrange spectral projectors from T(49) applied to e_0 = C_0!
    e0 = [Fraction(int(i == 0)) for i in range(4)]
    comps = []
    sum_v = [Fraction(0)] * 4
    for lam7 in roots7:
        v = list(e0)
        for other in roots7:
            if other == lam7:
                continue
            w = mat_vec(M7, v)
            v = [(w[i] - other * v[i]) / Fraction(lam7 - other) for i in range(4)]
        sum_v = [sum_v[i] + v[i] for i in range(4)]
        # Verify simultaneous eigenvector for ALL test primes!
        eigs = {}
        for p, Mp in matrices.items():
            Mv = mat_vec(Mp, v)
            nz = next(i for i in range(4) if v[i] != 0)
            lam_p = Mv[nz] / v[nz]
            assert all(Mv[i] == lam_p * v[i] for i in range(4)), f"Not eigenvector for {p}"
            eigs[p] = lam_p
        comps.append((v, eigs))
    assert sum_v == e0, "Projectors do not sum to e0!"

    # Evaluate coefficients on M <= 300
    ms = list(range(1, 301, 6))
    sqfree_ms = [m for m in ms if is_squarefree(m)]
    nonsqfree_ms = [m for m in ms if not is_squarefree(m)]
    for idx, (v, eigs) in enumerate(comps):
        def c_of(m, v=v):
            return sum(v[i] * basis_val(i, m) for i in range(4))

        vals_sqf = [(m, c_of(m)) for m in sqfree_ms]
        vals_nsqf = [(m, c_of(m)) for m in nonsqfree_ms]
        nz_sqf = [(m, str(val)) for m, val in vals_sqf if val != 0]
        nz_sqf_gt1 = [(m, str(val)) for m, val in vals_sqf if m > 1 and val != 0]
        nz_nsqf = [(m, str(val)) for m, val in vals_nsqf if val != 0]
        print(f"\n  Component C0[{idx}]: eigs = { {p: str(e) for p, e in eigs.items()} }")
        print(f"    coord vector = {[str(x) for x in v]}")
        print(f"    nonzero on squarefree M <= 300: {len(nz_sqf)} / {len(sqfree_ms)}; on sqfree M > 1: {len(nz_sqf_gt1)}")
        print(f"    first few sqfree (M, c(4M)): {[(m, str(val)) for m, val in vals_sqf[:12]]}")
        print(f"    first few non-sqfree (M, c(4M)): {nz_nsqf[:10]}")
    return comps


def decompose_C1(matrices, basis_val):
    print("\n--- EXACT DECOMPOSITION OF C_1 (dim 6) ---")
    M5 = matrices[5]
    roots5 = [0, 18, 6, -9, -12, -18]
    e0 = [Fraction(int(i == 0)) for i in range(6)]
    comps = []
    sum_v = [Fraction(0)] * 6
    for lam5 in roots5:
        v = list(e0)
        for other in roots5:
            if other == lam5:
                continue
            w = mat_vec(M5, v)
            v = [(w[i] - other * v[i]) / Fraction(lam5 - other) for i in range(6)]
        sum_v = [sum_v[i] + v[i] for i in range(6)]
        eigs = {}
        for p, Mp in matrices.items():
            Mv = mat_vec(Mp, v)
            nz = next(i for i in range(6) if v[i] != 0)
            lam_p = Mv[nz] / v[nz]
            assert all(Mv[i] == lam_p * v[i] for i in range(6)), f"Not eigenvector for {p}"
            eigs[p] = lam_p
        comps.append((v, eigs))
    assert sum_v == e0

    ms = list(range(1, 301, 6))
    sqfree_ms = [m for m in ms if is_squarefree(m)]
    nonsqfree_ms = [m for m in ms if not is_squarefree(m)]
    for idx, (v, eigs) in enumerate(comps):
        def c_of(m, v=v):
            return sum(v[i] * basis_val(i, m) for i in range(6))

        vals_sqf = [(m, c_of(m)) for m in sqfree_ms]
        nz_sqf = [(m, str(val)) for m, val in vals_sqf if val != 0]
        nz_sqf_gt1 = [(m, str(val)) for m, val in vals_sqf if m > 1 and val != 0]
        nz_nsqf = [(m, str(c_of(m))) for m in nonsqfree_ms if c_of(m) != 0]
        print(f"\n  Component C1[{idx}]: eigs = { {p: str(e) for p, e in eigs.items()} }")
        print(f"    coord vector = {[str(x) for x in v]}")
        print(f"    nonzero on squarefree M <= 300: {len(nz_sqf)} / {len(sqfree_ms)}; on sqfree M > 1: {len(nz_sqf_gt1)}")
        print(f"    first few sqfree (M, c(4M)): {[(m, str(val)) for m, val in vals_sqf[:12]]}")
        print(f"    first few non-sqfree (M, c(4M)): {nz_nsqf[:6]}")
    return comps


def decompose_C2(matrices, basis_val):
    print("\n--- EXACT DECOMPOSITION OF C_2 (dim 10) ---")
    M5 = matrices[5]
    # Irreducible factors of charpoly(T(25)) over Q:
    # linear: X, X-96, X-54, X-33, X-24, X+66
    # quadratic: X^2 - 7776 (roots +-36*sqrt(6)), X^2 - 3321 (roots +-9*sqrt(41))
    lin_roots = [0, 96, 54, 33, 24, -66]
    quad_D = [7776, 3321]
    e0 = [Fraction(int(i == 0)) for i in range(10)]

    # Build Q-rational projectors onto each 1D linear eigenspace and each 2D quadratic Q-isotypic block
    # Using polynomial interpolation / Chinese Remainder Theorem for M5
    def apply_linear_factor(v, root):
        w = mat_vec(M5, v)
        return [w[i] - root * v[i] for i in range(10)]

    def apply_quad_factor(v, D):
        w = mat_vec(M5, mat_vec(M5, v))
        return [w[i] - D * v[i] for i in range(10)]

    comps = []
    sum_v = [Fraction(0)] * 10

    # 1. Six rational 1D components
    for lam5 in lin_roots:
        v = list(e0)
        denom = Fraction(1)
        for other in lin_roots:
            if other == lam5:
                continue
            v = apply_linear_factor(v, other)
            denom *= Fraction(lam5 - other)
        for D in quad_D:
            v = apply_quad_factor(v, D)
            denom *= Fraction(lam5 * lam5 - D)
        v = [x / denom for x in v]
        sum_v = [sum_v[i] + v[i] for i in range(10)]
        eigs = {}
        for p, Mp in matrices.items():
            Mv = mat_vec(Mp, v)
            nz = next(i for i in range(10) if v[i] != 0)
            lam_p = Mv[nz] / v[nz]
            assert all(Mv[i] == lam_p * v[i] for i in range(10))
            eigs[p] = lam_p
        comps.append(("Q-1D", lam5, v, eigs))

    # 2. Two quadratic 2D blocks: X^2 - D = 0
    # On V_D, M5^2 = D*I, so any polynomial in M5 reduces to a + b*M5!
    # To invert Q(M5) = a + b*M5 where Q(x) = prod_{other factors}(x), use (a - b*M5)/(a^2 - D*b^2).
    for D in quad_D:
        # Compute Q(x) mod (x^2 - D)
        a, b = Fraction(1), Fraction(0)  # represents a + b*x
        v = list(e0)
        for r in lin_roots:
            v = apply_linear_factor(v, r)
            # multiply (a + b x) by (x - r) mod (x^2 - D):
            # (a + b x)(x - r) = (b D - a r) + (a - b r) x
            a, b = b * D - a * r, a - b * r
        for D2 in quad_D:
            if D2 == D:
                continue
            v = apply_quad_factor(v, D2)
            # multiply by (D - D2)
            a, b = a * (D - D2), b * (D - D2)
        # Now invert (a + b*M5) on this subspace: (a - b*M5) / (a^2 - D*b^2)
        norm = a * a - D * b * b
        Mv = mat_vec(M5, v)
        v_proj = [(a * v[i] - b * Mv[i]) / norm for i in range(10)]
        # Verify M5^2 v_proj = D * v_proj
        M5_v = mat_vec(M5, v_proj)
        M5_2_v = mat_vec(M5, M5_v)
        assert all(M5_2_v[i] == D * v_proj[i] for i in range(10))
        sum_v = [sum_v[i] + v_proj[i] for i in range(10)]

        # Find eigenvalues of EVERY M_p on this 2D block as (alpha_p + beta_p * sqrt(D)):
        # Because M_p commutes with M5 and M5 is cyclic on the 2D block {v_proj, M5 v_proj},
        # M_p v_proj = alpha_p * v_proj + beta_p * (M5 v_proj)!
        eigs_quad = {}
        # Pick 2 independent rows of [v_proj, M5_v]
        idx_pair = None
        for i in range(10):
            for j in range(i + 1, 10):
                det = v_proj[i] * M5_v[j] - v_proj[j] * M5_v[i]
                if det != 0:
                    idx_pair = (i, j, det)
                    break
            if idx_pair:
                break
        i0, j0, det = idx_pair
        for p, Mp in matrices.items():
            w = mat_vec(Mp, v_proj)
            alpha = (w[i0] * M5_v[j0] - w[j0] * M5_v[i0]) / det
            beta = (v_proj[i0] * w[j0] - v_proj[j0] * w[i0]) / det
            # Verify on ALL 10 coordinates!
            assert all(w[t] == alpha * v_proj[t] + beta * M5_v[t] for t in range(10))
            eigs_quad[p] = (alpha, beta)  # eigenvalue is alpha +- beta * sqrt(D)
        comps.append(("Quad-2D", D, (v_proj, M5_v), eigs_quad))

    assert sum_v == e0, "C2 projectors do not sum to e0!"

    ms = list(range(1, 301, 6))
    sqfree_ms = [m for m in ms if is_squarefree(m)]
    nonsqfree_ms = [m for m in ms if not is_squarefree(m)]
    for idx, item in enumerate(comps):
        kind = item[0]
        if kind == "Q-1D":
            _, lam5, v, eigs = item
            def c_of(m, v=v):
                return sum(v[i] * basis_val(i, m) for i in range(10))
            vals_sqf = [(m, c_of(m)) for m in sqfree_ms]
            nz_sqf = [(m, str(val)) for m, val in vals_sqf if val != 0]
            nz_sqf_gt1 = [(m, str(val)) for m, val in vals_sqf if m > 1 and val != 0]
            print(f"\n  Component C2[{idx}] (Q-1D): eigs = { {p: str(e) for p, e in eigs.items()} }")
            print(f"    nonzero on squarefree M <= 300: {len(nz_sqf)} / {len(sqfree_ms)}; on sqfree M > 1: {len(nz_sqf_gt1)}")
            print(f"    first few sqfree (M, c(4M)): {[(m, str(val)) for m, val in vals_sqf[:10]]}")
        else:
            _, D, (v_proj, M5_v), eigs_quad = item
            # Split D = s^2 * d0
            s = 1
            d0 = D
            for f in range(2, isqrt(D) + 1):
                while d0 % (f * f) == 0:
                    d0 //= f * f
                    s *= f
            # Eigenform f_+ = (v_proj + (1/sqrt(D)) M5_v) / 2 has eigenvalue alpha + (beta*s)*sqrt(d0)
            # And v_proj = f_+ + f_-.
            # Coefficient of f_+ at 4M is (c_v(4M) + (c_Mv(4M)/s) / sqrt(d0)) / 2!
            def c_v(m, v=v_proj):
                return sum(v[i] * basis_val(i, m) for i in range(10))
            def c_Mv(m, v=M5_v):
                return sum(v[i] * basis_val(i, m) for i in range(10))

            eig_str = {}
            for p, (a, b) in eigs_quad.items():
                eig_str[p] = f"({a}) + ({b * s})*sqrt({d0})"
            vals_sqf = [(m, c_v(m), c_Mv(m)) for m in sqfree_ms]
            nz_both = [(m, a, b) for m, a, b in vals_sqf if a != 0 or b != 0]
            nz_sum = [(m, a) for m, a, b in vals_sqf if a != 0]
            print(f"\n  Component C2[{idx}] (Quad-2D, Q(sqrt({d0})), D={D}={s}^2*{d0}):")
            print(f"    eigs of f_+: {eig_str}")
            print(f"    nonzero (either f_+ or f_-) on sqfree M <= 300: {len(nz_both)} / {len(sqfree_ms)}; nonzero f_++f_-: {len(nz_sum)}")
            print(f"    first few sqfree (M, c(f_++f_-), c(M5(f_++f_-))): {[(m, str(a), str(b)) for m, a, b in vals_sqf[:10]]}")
    return comps


def main():
    audit_data = json.loads((Path(__file__).resolve().parent.parent / "data" / "audit.json").read_text())
    test_primes = [5, 7, 11, 13]

    # C_0
    s0 = audit_data["J0"]
    b0 = [([1] + s0["primes"])[i] for i in s0["pivot_columns"]]
    p0 = [m for m, _ in s0["independent_rows"]]
    M_C0, bv0, _ = analyze_module(1, "C_0", b0, p0, 216, test_primes)
    comps0 = decompose_C0(M_C0, bv0)

    # C_1
    s1 = audit_data["J1"]
    b1 = [([1] + s1["primes"])[i] for i in s1["pivot_columns"]]
    p1 = [m for m, _ in s1["independent_rows"]]
    M_C1, bv1, _ = analyze_module(2, "C_1", b1, p1, 360, test_primes)
    comps1 = decompose_C1(M_C1, bv1)

    # C_2
    s2 = audit_data["triple_E2"]
    b2 = [([1] + s2["primes"])[i] for i in s2["pivot_columns"]]
    p2 = [m for m, _ in s2["independent_rows"]]
    M_C2, bv2, _ = analyze_module(3, "C_2", b2, p2, 504, test_primes)
    comps2 = decompose_C2(M_C2, bv2)


if __name__ == "__main__":
    main()
