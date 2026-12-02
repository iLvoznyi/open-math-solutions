# OpenMath Solutions

[![DOI](https://zenodo.org/badge/github/1481387417.svg)](https://doi.org/10.5281/zenodo.24763613)

A curated, reproducible mathematical research repository by **[@iLvoznyi](https://github.com/iLvoznyi)** collecting formally verified and computationally audited solutions, conditional proofs, and unconditional obstruction theorems for open problems in number theory and mathematics.

- **Latest release archived on Zenodo:** [`10.5281/zenodo.24763614`](https://doi.org/10.5281/zenodo.24763614) ([Zenodo record](https://zenodo.org/records/24763614)) · Concept DOI: [`10.5281/zenodo.24763613`](https://doi.org/10.5281/zenodo.24763613)

Every entry in problems/ is self-contained and ships with:
- a publication-grade manuscript (paper.pdf, paper.tex, paper.md),
- exact zero-float verification scripts (erify_all.py) with zero external dependencies beyond Python 3 + NumPy, and
- strict separation between [PROVED UNCONDITIONALLY], [PROVED CONDITIONALLY], and [VERIFIED COMPUTATIONALLY].

---

## Problem Index

| Problem | Status | Summary | Verification |
|---|---|---|---|
| **[OEIS A160324 ( = 3$)](problems/oeis-a160324-m3/)** | **Proved under GRH** + Complete Unconditional Obstructions | Complete GRH resolution of Zhi-Wei Sun's Conjecture 1.1 ( = x^2 + P_5(y) + P_6(z)$) via the Level-27 South-Pole theorem ({\\mathrm{GRH}} = 5.51 \\times 10^{10}$) and exhaustive local verification ( \\le n \\le 1.2 \\times 10^{11}$ in 15.99 s), plus new unconditional forms ({2916}$, $\\mathcal{T}_3 \\times \\mathcal{T}_7$, $\\mathcal{T}_5 \\times \\mathcal{T}_7$) and 10 audited obstruction theorems. | [paper.pdf](problems/oeis-a160324-m3/paper/paper.pdf) · [erify_all.py](problems/oeis-a160324-m3/verify_all.py) |

---

## Quick Verification

`ash
cd problems/oeis-a160324-m3
python verify_all.py
`

## License
- Code and verification scripts: MIT License ([LICENSE](LICENSE)).
- Manuscripts (paper/): CC BY 4.0.
