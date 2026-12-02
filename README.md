# OpenMath Solutions

[![DOI](https://zenodo.org/badge/github/1481387417.svg)](https://doi.org/10.5281/zenodo.24763613)

A curated, reproducible mathematical research repository by **[@iLvoznyi](https://github.com/iLvoznyi)** collecting formally verified and computationally audited proofs, conditional resolutions, and unconditional obstruction theorems for open problems in number theory and mathematics.

- **Latest release archived on Zenodo:** [`10.5281/zenodo.24763614`](https://doi.org/10.5281/zenodo.24763614) ([Zenodo record](https://zenodo.org/records/24763614)) · Concept DOI: [`10.5281/zenodo.24763613`](https://doi.org/10.5281/zenodo.24763613)
- **Direct PDF (Release `a160324-m3-v1.0.0`):** [OEIS_A160324_m3_GRH_and_Obstructions.pdf](https://github.com/iLvoznyi/open-math-solutions/releases/download/a160324-m3-v1.0.0/OEIS_A160324_m3_GRH_and_Obstructions.pdf)

Every entry under `problems/` is self-contained and ships with:
- a publication-grade manuscript (`paper.pdf`, `paper.tex`, `paper.md`),
- exact zero-float verification scripts (`verify_all.py`) requiring only Python 3 and NumPy, and
- strict separation between `[PROVED UNCONDITIONALLY]`, `[PROVED CONDITIONALLY]`, and `[VERIFIED COMPUTATIONALLY]`.

---

## Problem Index

| Problem | Status | Summary | Verification |
|---|---|---|---|
| **[OEIS A160324 ($m = 3$)](problems/oeis-a160324-m3/)** | **Proved under GRH** + Complete Unconditional Obstructions | Complete GRH resolution of Zhi-Wei Sun's Conjecture 1.1 ($n = x^2 + P_5(y) + P_6(z)$) via the unconditional Level-27 `South-Pole` theorem ($n_{\mathrm{GRH}} = 5.51 \times 10^{10}$) and exhaustive local verification ($0 \le n \le 1.2 \times 10^{11}$ in 15.99 s), plus new unconditional forms ($Q_{2916}$, $\mathcal{T}_3 \times \mathcal{T}_7$, $\mathcal{T}_5 \times \mathcal{T}_7$) and 10 audited obstruction theorems. | [`paper.pdf`](problems/oeis-a160324-m3/paper/paper.pdf) · [`paper.md`](problems/oeis-a160324-m3/paper/paper.md) · [`verify_all.py`](problems/oeis-a160324-m3/verify_all.py) |

---

## Quick Verification

```bash
cd problems/oeis-a160324-m3
python verify_all.py
```

For the deep end-to-end audit (re-certifying all 15,306 GRH branch-and-bound leaves and the x64 C# prefix verifier):

```bash
python verify_all.py --full
```

## License
- Code and verification scripts: MIT License ([`LICENSE`](LICENSE)).
- Manuscripts (`paper/`): CC BY 4.0.
