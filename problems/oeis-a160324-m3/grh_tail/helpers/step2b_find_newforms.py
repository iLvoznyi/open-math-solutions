"""
Step 2b: Construct explicit weight-2, weight-4, weight-6 cusp forms on Gamma_0(N) (N | 432)
via:
  1. Elliptic curves over Q (for weight 2)
  2. CM Hecke Grossencharacters of Q(sqrt(-3)) (for CM forms in wt 2, 4, 6)
  3. Newman-Ligozat eta-quotients on Gamma_0(N) and their Hecke decompositions
  4. Products of Eisenstein series / theta series / lower-weight forms + quadratic twists
Match ALL 19 cuspidal eigencomponents of C_0, C_1, C_2!
"""
from fractions import Fraction
from math import gcd, isqrt
from pathlib import Path
import json
import time

OUT_DIR = (Path(__file__).resolve().parent.parent / "data")
EIGS = json.loads((OUT_DIR / "step2_eigenvalues.json").read_text())
TEST_PRIMES = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]


def legendre(a, p):
    a %= p
    if a == 0:
        return 0
    r = pow(a, (p - 1) // 2, p)
    return -1 if r == p - 1 else r


def kronecker(D, n):
    """Exact Kronecker symbol (D/n) for discriminant D and n >= 1."""
    if n == 0:
        return 1 if abs(D) == 1 else 0
    res = 1
    while n % 2 == 0:
        n //= 2
        if D % 2 == 0:
            return 0
        r = D % 8
        if r in (3, 5):
            res = -res
    # Now n is odd
    d = 3
    while d * d <= n:
        if n % d == 0:
            e = 0
            while n % d == 0:
                n //= d
                e += 1
            leg = legendre(D, d)
            if leg == 0:
                return 0
            if e % 2 == 1:
                res *= leg
        d += 2
    if n > 1:
        leg = legendre(D, n)
        if leg == 0:
            return 0
        res *= leg
    return res


def eta_quotient(spec, bound):
    """
    Exact q-expansion of prod_d eta(d*tau)^{r_d} up to q^bound (inclusive).
    spec: dict {d: r_d}.
    """
    num_shift = sum(d * r for d, r in spec.items())
    if num_shift % 24 != 0:
        return None
    shift = num_shift // 24
    if shift < 0:
        return None
    logs = [0] * (bound + 1)
    for d, r in spec.items():
        if r == 0:
            continue
        for u in range(d, bound + 1, d):
            for h in range(u, bound + 1, u):
                logs[h] -= r * u
    values = [1]
    for i in range(1, bound - shift + 1):
        s = sum(logs[j] * values[i - j] for j in range(1, i + 1))
        assert s % i == 0
        values.append(s // i)
    return [0] * shift + values


def is_valid_cuspidal_eta(spec, N, weight):
    """
    Newman-Ligozat theorem check for prod_{d|N} eta(d*tau)^{r_d} in S_weight(Gamma_0(N), 1).
    Returns True iff weight matches, trivial character, modular on Gamma_0(N), and strictly positive order at ALL cusps.
    """
    if sum(spec.values()) != 2 * weight:
        return False
    if sum(d * r for d, r in spec.items()) % 24 != 0:
        return False
    if sum((N // d) * r for d, r in spec.items()) % 24 != 0:
        return False
    # Trivial character: prod d^{r_d} is a rational square -> even exponent for each prime dividing N (2 and 3)
    for p in (2, 3):
        exp = 0
        for d, r in spec.items():
            t = d
            v = 0
            while t % p == 0:
                t //= p
                v += 1
            exp += v * r
        if exp % 2 != 0:
            return False
    # Positive order at ALL cusps 1/c for c | N
    divs = [c for c in range(1, N + 1) if N % c == 0]
    for c in divs:
        # ord_{1/c} = (N / (24 * gcd(c^2, N))) * sum_{d|N} (gcd(d, c)^2 / d) * r_d > 0
        val = Fraction(0)
        for d, r in spec.items():
            g = gcd(d, c)
            val += Fraction(g * g, d) * r
        if val <= 0:
            return False
    return True


def is_valid_holomorphic_eta(spec, N, weight):
    """Same as above but >= 0 at all cusps (holomorphic modular form in M_weight(Gamma_0(N), 1))."""
    if sum(spec.values()) != 2 * weight:
        return False
    if sum(d * r for d, r in spec.items()) % 24 != 0:
        return False
    if sum((N // d) * r for d, r in spec.items()) % 24 != 0:
        return False
    for p in (2, 3):
        exp = 0
        for d, r in spec.items():
            t = d
            v = 0
            while t % p == 0:
                t //= p
                v += 1
            exp += v * r
        if exp % 2 != 0:
            return False
    divs = [c for c in range(1, N + 1) if N % c == 0]
    for c in divs:
        val = Fraction(0)
        for d, r in spec.items():
            g = gcd(d, c)
            val += Fraction(g * g, d) * r
        if val < 0:
            return False
    return True


# ---------------------------------------------------------------------------
# PART 1: Weight 2 elliptic curves y^2 + a1 xy + a3 y = x^3 + a2 x^2 + a4 x + a6
# ---------------------------------------------------------------------------
def ec_ap(a1, a2, a3, a4, a6, p):
    """Exact a_p for elliptic curve over F_p (for p >= 5)."""
    # Complete square: (2y + a1 x + a3)^2 = 4x^3 + (a1^2 + 4 a2) x^2 + (2 a1 a3 + 4 a4) x + (a3^2 + 4 a6)
    b2 = (a1 * a1 + 4 * a2) % p
    b4 = (2 * a4 + a1 * a3) % p
    b6 = (a3 * a3 + 4 * a6) % p
    s = 0
    for x in range(p):
        rhs = (4 * x * x * x + b2 * x * x + 2 * b4 * x + b6) % p
        s += legendre(rhs, p)
    return -s


def find_weight2_curves():
    print("=== PART 1: IDENTIFYING WEIGHT 2 NEWFORMS (C_0) ===")
    targets = {f"C0[{i}]": EIGS["C0"][i]["ap"] for i in range(3)}
    # Check standard Cremona curves of conductor dividing 432:
    # 24a: [0, -1, 0, -4, 4]
    # 27a: [0, 0, 1, 0, -7]
    # 36a: [0, 0, 0, 0, 1]
    # 48a: [0, 1, 0, -4, -4]
    # 54a: [1, -1, 1, 1, -1]  (let's also search small Weierstrass coefficients!)
    # 54b: [1, -1, 1, -14, 29]
    candidates = [
        ("24a1", (0, -1, 0, -4, 4)),
        ("27a1", (0, 0, 1, 0, -7)),
        ("36a1 (y^2=x^3+1)", (0, 0, 0, 0, 1)),
        ("48a1", (0, 1, 0, -4, -4)),
        ("54a1", (1, -1, 1, 1, -1)),
        ("54b1", (1, -1, 1, -14, 29)),
        ("72a1", (0, 0, 0, 6, -7)),
        ("108a1 (y^2=x^3+4)", (0, 0, 0, 0, 4)),
        ("108a1_m4 (y^2=x^3-4)", (0, 0, 0, 0, -4)),
        ("108_2 (y^2=x^3+2)", (0, 0, 0, 0, 2)),
        ("108_m2 (y^2=x^3-2)", (0, 0, 0, 0, -2)),
        ("108_3 (y^2=x^3+3)", (0, 0, 0, 0, 3)),
        ("108_m3 (y^2=x^3-3)", (0, 0, 0, 0, -3)),
        ("108_12 (y^2=x^3+12)", (0, 0, 0, 0, 12)),
        ("108_m12 (y^2=x^3-12)", (0, 0, 0, 0, -12)),
        ("108_16 (y^2=x^3+16)", (0, 0, 0, 0, 16)),
        ("108_m16 (y^2=x^3-16)", (0, 0, 0, 0, -16)),
    ]
    # Also search ALL y^2 + a1 xy + a3 y = x^3 + a2 x^2 + a4 x + a6 whose discriminant is +- 2^a 3^b!
    for a1 in (0, 1):
        for a3 in (0, 1):
            for a2 in (-1, 0, 1):
                for a4 in range(-25, 26):
                    for a6 in range(-35, 36):
                        b2 = a1 * a1 + 4 * a2
                        b4 = 2 * a4 + a1 * a3
                        b6 = a3 * a3 + 4 * a6
                        b8 = a1 * a1 * a6 + 4 * a2 * a6 - a1 * a3 * a4 + a2 * a3 * a3 - a4 * a4
                        Delta = -b2 * b2 * b8 - 8 * b4 ** 3 - 27 * b6 * b6 + 9 * b2 * b4 * b6
                        if Delta == 0:
                            continue
                        t = abs(Delta)
                        while t % 2 == 0:
                            t //= 2
                        while t % 3 == 0:
                            t //= 3
                        if t != 1:
                            continue
                        # Quick check on p=5, 7
                        ap5 = ec_ap(a1, a2, a3, a4, a6, 5)
                        ap7 = ec_ap(a1, a2, a3, a4, a6, 7)
                        for name, tap in targets.items():
                            if ap5 == tap["5"] and ap7 == tap["7"]:
                                full = {str(p): ec_ap(a1, a2, a3, a4, a6, p) for p in TEST_PRIMES}
                                if full == tap:
                                    print(f"  MATCH {name}: E = {(a1,a2,a3,a4,a6)}, Delta = {Delta}")
                                    break
    # Also check twists of matched curves by chi_D for D | 24
    for cname, coeffs in candidates:
        aps = {str(p): ec_ap(*coeffs, p) for p in TEST_PRIMES}
        for D in (1, -3, -4, 8, -8, 12, -24, 24):
            taps = {str(p): kronecker(D, p) * aps[str(p)] for p in TEST_PRIMES}
            for name, tap in targets.items():
                if taps == tap:
                    print(f"  EXPLICIT MATCH {name}: {cname} twist chi_{D}")


# ---------------------------------------------------------------------------
# PART 2: CM forms by Q(sqrt(-3)) for weights 2, 4, 6
# ---------------------------------------------------------------------------
def find_cm_forms():
    print("\n=== PART 2: CM GROSSENCHARACTER FORMS FOR Q(sqrt(-3)) ===")
    # In Z[omega] (omega = (-1+sqrt(-3))/2), for p = 1 mod 3, p = pi * pi_bar.
    # For weight k (k=2,4,6), a_p = Tr(chi(pi) * pi^{k-1}), where chi is a ray class character
    # of conductor dividing 2^a * 3^b (say 6 or 12 or 18) such that chi(u) * u^{k-1} = 1 for all units u in Z[omega]^*.
    # Units are +-1, +-omega, +-omega^2 (order 6).
    # For even k: (-1)^{k-1} = -1, so chi(-1) = -1!
    # For k = 2 (k-1=1): chi(omega) = omega^{-1} = omega^2.
    # For k = 4 (k-1=3): omega^3 = 1, so chi(omega) = 1, chi(-1) = -1!
    #   WAIT: if chi(omega) = 1 and chi(-1) = -1, then for any prime pi, chi(pi) can take values in 6th roots of unity
    #   on ray classes! Wait: at conductor (3), (Z[omega]/(3))^* has order 6 = {+-1, +-omega, +-omega^2} -> no nontrivial kernel!
    #   At conductor (6) or (9) or (3*sqrt(-3)), ray class characters can take values in {+-1, +-omega, +-omega^2}!
    # Let's check directly for p = 7, 13, 19, 31, 37, 43: express a_p as u * pi^{k-1} + conj for u in 6th roots of unity!
    # Represent x + y*omega (omega^2 + omega + 1 = 0): norm = x^2 - xy + y^2, trace = 2x - y.
    def mul(z1, z2):
        a, b = z1
        c, d = z2
        return (a * c - b * d, a * d + b * c - b * d)

    def pow_z(z, e):
        r = (1, 0)
        for _ in range(e):
            r = mul(r, z)
        return r

    def tr(z):
        return 2 * z[0] - z[1]

    def norm(z):
        return z[0] * z[0] - z[0] * z[1] + z[1] * z[1]

    units = [(1, 0), (-1, 0), (0, 1), (0, -1), (-1, -1), (1, 1)]  # 1, -1, w, -w, w^2, -w^2
    unit_names = ["1", "-1", "w", "-w", "w^2", "-w^2"]

    # Primary generator pi = x + y*w for each p = 1 mod 3: normalize by pi == 1 mod 3 (Wait: for Z[w],
    # every prime p = 1 mod 3 has a unique associate == 2 mod 3 or == 1 mod 3? Since (-1) is a unit,
    # up to +-1 there are 3 associates mod 3: actually for pi not div by 3, norm(pi) = 1 mod 3,
    # Wait: (Z[w]/(3))^* has 6 elements = the 6 units! So EVERY coprime-to-3 element has a UNIQUE associate == 1 mod 3!!
    def primary_pi(p):
        for x in range(-isqrt(2 * p) - 2, isqrt(2 * p) + 3):
            for y in range(-isqrt(2 * p) - 2, isqrt(2 * p) + 3):
                if norm((x, y)) == p and (x - 1) % 3 == 0 and y % 3 == 0:
                    return (x, y)
        raise RuntimeError(p)

    split_primes = [p for p in TEST_PRIMES if p % 3 == 1]
    pis = {p: primary_pi(p) for p in split_primes}
    print("  Primary pi == 1 mod 3:", pis)

    for label, weight, tap in [
        ("C0[0]", 2, EIGS["C0"][0]["ap"]),
        ("C0[2]", 2, EIGS["C0"][2]["ap"]),
        ("C1[0]", 4, EIGS["C1"][0]["ap"]),
        ("C2[0]", 6, EIGS["C2"][0]["ap"]),
    ]:
        print(f"\n  {label} (wt {weight}):")
        for p in split_primes:
            pi = pis[p]
            pk = pow_z(pi, weight - 1)
            matches = []
            for u, un in zip(units, unit_names):
                if tr(mul(u, pk)) == tap[str(p)]:
                    matches.append((un, pi))
                # Also try pi_bar = (x-y, -y)
                pib = (pi[0] - pi[1], -pi[1])
                pkb = pow_z(pib, weight - 1)
                if tr(mul(u, pkb)) == tap[str(p)]:
                    matches.append((un + "_bar", pib))
            print(f"    p={p:2d}, pi={pi}, mod 9={(pi[0]%9, pi[1]%9)}, mod 2={(pi[0]%2, pi[1]%2)}, a_p={tap[str(p)]:6d} -> {[m[0] for m in matches]}")


# ---------------------------------------------------------------------------
# PART 3: Systematic Hecke-eigenform finder on S_k(Gamma_0(N)) via eta-quotients
# & products of weight-2 Eisenstein / theta forms for small N | 432!
# ---------------------------------------------------------------------------
def eisenstein_2_diff(d, bound):
    """E_2(tau) - d E_2(d tau) = (d-1)/24 + sum_{n>=1} (sigma_1(n) - d sigma_1(n/d)) q^n (times 24)."""
    # Return integer coefficients of 24*(E_2(tau) - d E_2(d tau)) / gcd? Just return Exact Fractions!
    # Wait: E_2(tau) = 1 - 24 sum sigma_1(n) q^n, so (d E_2(d tau) - E_2(tau)) / 24 = (d-1)/24 + sum (sigma_1(n) - d sigma_1(n/d)) q^n
    # Better: use E_2^{(d)} = (d - 1) + 24 * sum_{n>=1} (sigma_1(n) - d * sigma_1(n/d)) q^n (all integers!).
    sig1 = [0] * (bound + 1)
    for k in range(1, bound + 1):
        for m in range(k, bound + 1, k):
            sig1[m] += k
    out = [d - 1]
    for n in range(1, bound + 1):
        val = sig1[n] - (d * sig1[n // d] if n % d == 0 else 0)
        out.append(24 * val)
    return out


def poly_mul(a, b, bound):
    out = [0] * (bound + 1)
    for i, x in enumerate(a):
        if x == 0:
            continue
        lim = min(len(b), bound + 1 - i)
        for j in range(lim):
            if b[j]:
                out[i + j] += x * b[j]
    return out


def hecke_Tp_integral(f, p, weight, N, max_n):
    """Apply T_p (p nmid N) to q-expansion f (list of ints/Fractions) of weight k on Gamma_0(N)."""
    assert gcd(p, N) == 1
    out = [0] * (max_n + 1)
    pk1 = p ** (weight - 1)
    for n in range(1, max_n + 1):
        val = f[n * p] if n * p < len(f) else 0
        if n % p == 0:
            val += pk1 * f[n // p]
        out[n] = val
    return out


def find_eta_quotients_space(N, weight, bound, max_exp=12):
    """
    Search a rich family of cuspidal eta-quotients on Gamma_0(N) of given weight,
    and also return their linear span dimension.
    """
    divs = [d for d in range(1, N + 1) if N % d == 0]
    # To keep search fast, we can do structured generation or test eta-quotients with small exponents!
    # Better: for weight 2, 4, 6 on Gamma_0(N), let's first test single-form newforms and small-level spaces!
    pass


def test_known_eta_and_products():
    print("\n=== PART 3: TESTING EXPLICIT ETA-QUOTIENTS & PRODUCTS FOR WEIGHTS 2, 4, 6 ===")
    B = 60
    # Weight 4:
    # Level 6: eta(1)^2 eta(2)^2 eta(3)^2 eta(6)^2
    F6_4 = eta_quotient({1: 2, 2: 2, 3: 2, 6: 2}, B)
    # Level 8: eta(2)^4 eta(4)^4
    F8_4 = eta_quotient({2: 4, 4: 4}, B)
    # Level 9: eta(3)^8
    F9_4 = eta_quotient({3: 8}, B)
    # Level 12: eta_A + 3 eta_B
    eA = eta_quotient({4: 6, 6: 4, 12: -2}, B)
    eB = eta_quotient({2: 4, 4: -2, 12: 6}, B)
    F12_4 = [a + 3 * b for a, b in zip(eA, eB)]

    for name, f in [("6.4.a.a", F6_4), ("8.4.a.a", F8_4), ("9.4.a.a", F9_4), ("12.4.a.a", F12_4)]:
        for D in (1, -3, -4, 8, -8, 12, -24, 24):
            taps = {str(p): kronecker(D, p) * f[p] for p in TEST_PRIMES}
            for i in range(6):
                if taps == EIGS["C1"][i]["ap"]:
                    print(f"  EXACT MATCH C1[{i}]: {name} twist chi_{D}")

    # Weight 6:
    # Level 3: eta(1)^6 eta(3)^6
    F3_6 = eta_quotient({1: 6, 3: 6}, B)
    # Level 4: eta(2)^12
    F4_6 = eta_quotient({2: 12}, B)
    # Level 6: eta(1)^6 eta(3)^6 is old; what is 6.6.a.a?
    # Let's check products of weight 2 Eisenstein series times F6_4, F3_6, F4_6, etc., OR eta-quotients of wt 6!
    # On level 6, dim S_6(6) = 3! Old forms are F3_6(q) and F3_6(q^2). Find one more cuspidal form on Gamma_0(6)!
    # Wait: E2^{(2)} * F6_4? No, E2^{(2)} has wt 2, F6_4 has wt 4 -> product is in S_6(Gamma_0(6))!!
    E2_2 = eisenstein_2_diff(2, B)
    E2_3 = eisenstein_2_diff(3, B)
    # Wait: in S_6(6), F6_4 * E2_2 is in S_6(6) (since E2_2 in M_2(2), F6_4 in S_4(6))!
    P1 = poly_mul(F6_4, E2_2, B)
    P2 = poly_mul(F6_4, E2_3, B)
    F3_6_2 = [F3_6[n // 2] if n % 2 == 0 else 0 for n in range(B + 1)]
    # Find the unique newform in S_6(6) by taking linear combination orthogonal to F3_6, F3_6_2 under T_5!
    # Actually just inspect P1, F3_6, F3_6_2!
    # F3_6 has a_5 = 6. Let's check T_5 on span(F3_6, F3_6_2, P1):
    # Better: compute a_1, a_2, a_3, a_5 of P1 and P2!
    for name, f in [("3.6.a.a", F3_6), ("4.6.a.a", F4_6)]:
        for D in (1, -3, -4, 8, -8, 12, -24, 24):
            taps = {str(p): kronecker(D, p) * f[p] for p in TEST_PRIMES}
            for i in range(6):
                if taps == EIGS["C2"][i]["ap"]:
                    print(f"  EXACT MATCH C2[{i}]: {name} twist chi_{D}")

    # Let's extract the newform 6.6.a.a from S_6(6) = span(F3_6, F3_6(2tau), F6_4 * E2_2)!
    # Compute T_5 on F6_4 * E2_2 up to q^10 (need B >= 55 -> we have B=60!):
    # Actually we need B = 53*5 = 265 if we want T_5 up to 53, OR just find the linear combination!
    B2 = 300
    F3_6 = eta_quotient({1: 6, 3: 6}, B2)
    F3_6_2 = [F3_6[n // 2] if n % 2 == 0 else 0 for n in range(B2 + 1)]
    F6_4 = eta_quotient({1: 2, 2: 2, 3: 2, 6: 2}, B2)
    E2_2 = eisenstein_2_diff(2, B2)
    P1 = poly_mul(F6_4, E2_2, B2)
    # Apply T_5 - 6 to P1 -> annihilates F3_6 and F3_6_2, leaving a scalar multiple of 6.6.a.a!!
    T5_P1 = hecke_Tp_integral(P1, 5, 6, 6, 55)
    diff = [T5_P1[n] - 6 * P1[n] for n in range(56)]
    c1 = diff[1]
    assert c1 != 0
    F6_6 = [Fraction(x, c1) for x in diff]
    assert all(x.denominator == 1 for x in F6_6)
    F6_6 = [int(x) for x in F6_6]
    print("  Constructed 6.6.a.a: a_p =", {p: F6_6[p] for p in TEST_PRIMES})
    for D in (1, -3, -4, 8, -8, 12, -24, 24):
        taps = {str(p): kronecker(D, p) * F6_6[p] for p in TEST_PRIMES}
        for i in range(6):
            if taps == EIGS["C2"][i]["ap"]:
                print(f"  EXACT MATCH C2[{i}]: 6.6.a.a twist chi_{D}")

    # Also construct 8.6.a.a (dim S_6(8)=3, old from 4 has dim 2: F4_6(tau), F4_6(2tau)):
    F4_6 = eta_quotient({2: 12}, B2)
    F8_4 = eta_quotient({2: 4, 4: 4}, B2)
    P8 = poly_mul(F8_4, E2_2, B2)
    # F4_6 has a_5 = 54. Apply T_5 - 54!
    T5_P8 = hecke_Tp_integral(P8, 5, 6, 8, 55)
    diff8 = [T5_P8[n] - 54 * P8[n] for n in range(56)]
    if diff8[1] != 0:
        F8_6 = [int(Fraction(x, diff8[1])) for x in diff8]
        print("  Constructed 8.6.a.a: a_p =", {p: F8_6[p] for p in TEST_PRIMES})
        for D in (1, -3, -4, 8, -8, 12, -24, 24):
            taps = {str(p): kronecker(D, p) * F8_6[p] for p in TEST_PRIMES}
            for i in range(6):
                if taps == EIGS["C2"][i]["ap"]:
                    print(f"  EXACT MATCH C2[{i}]: 8.6.a.a twist chi_{D}")

    # Also construct 9.6.a.a (dim S_6(9)=3, old from 3 has dim 2: F3_6(tau), F3_6(3tau)):
    F9_4 = eta_quotient({3: 8}, B2)
    E2_3 = eisenstein_2_diff(3, B2)
    P9 = poly_mul(F9_4, E2_3, B2)
    T5_P9 = hecke_Tp_integral(P9, 5, 6, 9, 55)
    diff9 = [T5_P9[n] - 6 * P9[n] for n in range(56)]
    if diff9[1] != 0:
        F9_6 = [int(Fraction(x, diff9[1])) for x in diff9]
        print("  Constructed 9.6.a.a: a_p =", {p: F9_6[p] for p in TEST_PRIMES})
        for D in (1, -3, -4, 8, -8, 12, -24, 24):
            taps = {str(p): kronecker(D, p) * F9_6[p] for p in TEST_PRIMES}
            for i in range(6):
                if taps == EIGS["C2"][i]["ap"]:
                    print(f"  EXACT MATCH C2[{i}]: 9.6.a.a twist chi_{D}")


if __name__ == "__main__":
    find_weight2_curves()
    find_cm_forms()
    test_known_eta_and_products()
