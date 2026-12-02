#!/usr/bin/env python3
r"""Comprehensive final verification script for the assembled OEIS A160324 (m = 3) paper.

Verifies:
1. LaTeX environment balance (\begin{...} / \end{...}) and brace balance in paper.tex.
2. Absence of TODO/TBD/FIXME/??? placeholders, duplicate \label, unresolved \ref/\eqref,
   unresolved \cite keys vs references.bib, and raw non-ASCII Cyrillic in paper.tex.
3. Exact consistency of all key numbers in paper.tex and paper.md against
   r2_final_grh_certificate.json (or embedded canonical certificate dictionary).
4. Errata & mathematical consistency guards (88531 = 223*397, 469 = 7*67,
   39.37% vs 70.80% vs 25%, New-5 det 88200 / 840^2, Sun2017 arXiv fix, status tags).
5. Independent exact arithmetic checks (South-Pole mod-24 1,152 cases, Q_2916 matrices &
   determinant, T3xT7, New-4/New-5 determinants, Program.cs parameters, Barrier 6 algebra).
"""
from __future__ import annotations

import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent

CANONICAL_CERT = {
    "Delta1": 8.2,
    "x1": 3640,
    "Delta2": 8.5,
    "x2": 4914,
    "theta": 0.08358471963044102,
    "margin_1_4_minus_theta": 0.166415280369559,
    "K_root": 18.77313852334656,
    "K_BB": 16.520785649187864,
    "K_final": 16.526090004623697,
    "C_Eis": 0.2000702924793569,
    "M_GRH": 330597682406.5624,
    "n_GRH": 55099613734.2604,
    "n_leaves": 15306,
    "cholesky_certified_ellipsoids": 213,
}


def load_certificate() -> dict:
    for cand in [
        HERE / "r2_final_grh_certificate.json",
        HERE.parent / "work" / "P03" / "r2_final_grh_certificate.json",
        Path.cwd() / "r2_final_grh_certificate.json",
    ]:
        if cand.is_file():
            cert = json.loads(cand.read_text(encoding="utf-8"))
            for k, v in CANONICAL_CERT.items():
                assert cert[k] == v, f"Certificate mismatch for {k}: {cert[k]} != {v}"
            return cert
    return dict(CANONICAL_CERT)


def strip_latex_comments(tex: str) -> str:
    out = []
    for line in tex.splitlines():
        buf = []
        escaped = False
        for ch in line:
            if ch == "%" and not escaped:
                break
            escaped = (ch == "\\") and not escaped
            buf.append(ch)
        out.append("".join(buf))
    return "\n".join(out)


def check_latex_structure(tex: str, bib: str) -> tuple[int, int, int]:
    clean = strip_latex_comments(tex)

    # 1. Environment balance (\begin{...} / \end{...})
    stack: list[tuple[str, int]] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", clean):
        kind, env = m.group(1), m.group(2)
        line_no = clean.count("\n", 0, m.start()) + 1
        if kind == "begin":
            stack.append((env, line_no))
        else:
            assert stack, f"Unmatched \\end{{{env}}} at line {line_no}"
            top_env, top_line = stack.pop()
            assert top_env == env, (
                f"Mismatched environment: \\begin{{{top_env}}} (line {top_line}) "
                f"closed by \\end{{{env}}} (line {line_no})"
            )
    assert not stack, f"Unclosed LaTeX environments: {stack}"

    # 2. Brace balance (ignoring escaped \{ and \})
    depth = 0
    i = 0
    n = len(clean)
    while i < n:
        if clean[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if clean[i] == "{":
            depth += 1
        elif clean[i] == "}":
            depth -= 1
            assert depth >= 0, f"Negative brace depth near offset {i}"
        i += 1
    assert depth == 0, f"Unbalanced braces in paper.tex: final depth={depth}"

    # 3. No placeholders or raw Cyrillic in paper.tex
    for bad in ["TODO", "FIXME", "TBD", "???", "[?]"]:
        assert bad not in clean, f"Forbidden placeholder {bad!r} found in paper.tex"
    assert not re.search(r"[\u0400-\u04FF]", clean), "Raw Cyrillic found in paper.tex"

    # 4. Labels & refs
    labels = re.findall(r"\\label\{([^}]+)\}", clean)
    assert len(labels) == len(set(labels)), "Duplicate \\label found in paper.tex"
    label_set = set(labels)
    refs = re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean)
    missing_refs = [r for r in refs if r not in label_set]
    assert not missing_refs, f"Unresolved \\ref/\\eqref in paper.tex: {missing_refs}"

    # 5. Citations vs references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    assert len(bib_keys) >= 24, f"Too few entries in references.bib: {len(bib_keys)}"
    cited_keys: set[str] = set()
    for grp in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", clean):
        for k in grp.split(","):
            cited_keys.add(k.strip())
    missing_cites = sorted(cited_keys - bib_keys)
    assert not missing_cites, f"Unresolved \\cite keys in paper.tex: {missing_cites}"
    uncited_keys = sorted(bib_keys - cited_keys)
    assert not uncited_keys, f"Uncited keys in references.bib: {uncited_keys}"

    # 6. Check amsart abstract before \maketitle
    assert clean.index("\\begin{abstract}") < clean.index("\\maketitle"), (
        "In amsart, abstract must precede \\maketitle"
    )
    return len(labels), len(refs), len(bib_keys)


def check_numbers_and_errata(cert: dict, tex: str, md: str, bib: str) -> None:
    # Verify certificate mathematical consistency
    C_Eis = (2 / 9) * math.sqrt(8) / math.pi
    assert abs(C_Eis - cert["C_Eis"]) < 1e-15
    M_calc = (cert["K_final"] / cert["C_Eis"]) ** (1.0 / cert["margin_1_4_minus_theta"])
    assert abs(M_calc - cert["M_GRH"]) < 1.0
    assert abs(M_calc / 6.0 - cert["n_GRH"]) < 1.0

    # Key certificate & paper figures must appear in BOTH paper.tex and paper.md
    required_both = [
        "5.5100 \\times 10^{10}",
        "5.499343 \\times 10^{10}",
        "1.066 \\times 10^{11}",
        "1.2 \\times 10^{11}",
        "15.993",
        "15\\,306",
        "213",
        "0.2000702924793569",
        "16.526090",
        "16.520786",
        "18.773139",
        "16.490377",
        "15.4500",
        "330\\,597\\,682\\,406.56",
        "55\\,099\\,613\\,734.26",
        "346\\,410",
        "173\\,834\\,818",
        "2\\,716\\,173",
        "38\\,881",
        "88\\,531 = 223 \\cdot 397",
        "469 = 7 \\cdot 67",
        "39.37\\%",
        "70.80\\%",
        "25\\%",
        "4\\,251\\,528",
        "34\\,992",
        "88\\,200",
        "840^2",
        "22\\,050",
        "420^2",
        "3\\,889",
        "2\\,400",
        "1\\,848",
        "[PROVED CONDITIONALLY ON GRH]",
        "[PROVED UNCONDITIONALLY]",
    ]
    for snippet in required_both:
        assert snippet in tex, f"Missing in paper.tex: {snippet}"
        assert snippet in md, f"Missing in paper.md: {snippet}"

    # Forbidden regressions
    for name, txt in [("paper.tex", tex), ("paper.md", md)]:
        low = txt.lower()
        assert "prime $m = 88" not in low, f"88531 called prime in {name}"
        assert "7, 79, 211, 469" not in txt, f"469 grouped with primes in {name}"
        assert "occupying approximately $39.37" not in low, f"Old 39.37% sphere error in {name}"
        assert "covers approximately $39.37" not in low, f"Old 39.37% sphere error in {name}"
        assert "roughly $39.37" not in low, f"Old 39.37% sphere error in {name}"
        assert "det = 840" not in low and "\\det = 840" not in txt, f"Old New-5 det=840 bug in {name}"
        assert "todo" not in low and "???" not in txt, f"Placeholder in {name}"

    # BibTeX regression guard: erroneous arXiv:1504.01608 removed from Sun2017
    assert "1504.01608" not in bib, "Erroneous arXiv:1504.01608 still in references.bib"
    assert "BlomerHarcos2008" in bib, "BlomerHarcos2008 missing from references.bib"
    assert "31--46" in bib, "ChanOh2013 pages missing from references.bib"


def check_exact_math() -> None:
    # 1. Composite factorizations
    assert 88531 == 223 * 397
    assert 469 == 7 * 67
    assert 11155 == 5 * 23 * 97

    # 2. South-Pole exhaustive mod-24 check (1,152 triples)
    count = 0
    for u in range(24):
        if u % 6 != 5:
            continue
        for a in range(24):
            if a % 2 == 0:
                continue
            for b in range(24):
                count += 1
                R = (-u) % 24
                cands = [3 * a, -3 * a, a + 8 * b, -(a + 8 * b)]
                matches = [vp for vp in cands if vp % 8 == (2 - u) % 8]
                assert len(matches) == 1
                vp = matches[0]
                assert ((R + 3 * vp) // 2) % 6 == 5
                assert ((R - vp) // 2) % 4 == 3
    assert count == 1152

    # 3. Finite verifier parameters
    N, D = 120_000_000_000, 250
    A = math.isqrt(N)
    assert A == 346410 and A * A <= N < (A + 1) ** 2
    R = max(min((A + 1) ** 2 - 1, N) - (A - D) ** 2, (A * A - 1) - (A - 1 - D) ** 2)
    assert R == 173834818 and (R >> 6) + 4 == 2716173

    # 4. Determinants & ratios
    assert 28 * 70 * 2187 - (-4) * (-4) * 2187 == 4251528
    assert 28 * 54 * 189 == 285768
    assert 5 * 70 * 252 == 88200 and 8 * 88200 == 840**2
    assert 13 * (27 * 68 - 11 * 11) - (68 - 33) + 3 * (11 - 81) == 22050
    assert 8 * 22050 == 420**2
    assert Fraction(472392, 34992) == Fraction(27, 2)  # 13.5x
    assert abs((math.acos(1 / math.sqrt(6)) - math.pi / 3) / (math.pi / 12) - 0.39367716) < 1e-6

    # 5. Barrier 6 rotation z = (17 - 56*sqrt(-2))/81 solves 81*z^2 - 34*z + 81 = 0
    assert 17**2 - 2 * 56**2 - 34 * 17 + 81**2 == 0
    assert -2 * 17 * 56 + 34 * 56 == 0


def main() -> int:
    tex = (HERE / "paper.tex").read_text(encoding="utf-8")
    md = (HERE / "paper.md").read_text(encoding="utf-8")
    bib = (HERE / "references.bib").read_text(encoding="utf-8")
    cert = load_certificate()

    n_labels, n_refs, n_bib = check_latex_structure(tex, bib)
    check_numbers_and_errata(cert, tex, md, bib)
    check_exact_math()

    print("=== SUMMARY: check_final_paper.py ===")
    print("Status: ALL CHECKS PASSED")
    print(f"LaTeX structure & balance : PASSED ({n_labels} labels, {n_refs} refs, {n_bib} bib entries)")
    print("Certificate & errata sync : PASSED (paper.tex, paper.md, references.bib)")
    print("Exact math & witnesses    : PASSED (South-Pole 1152 mod-24, dets, Barrier 6, C# sieve)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
