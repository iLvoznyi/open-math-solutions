# OEIS A160324 ($m = 3$): GRH Resolution & Unconditional Obstruction Landscape

[![DOI](https://zenodo.org/badge/github/1481387417.svg)](https://doi.org/10.5281/zenodo.24763614)

Reproducible mathematical verification repository for the open **$m = 3$** branch of **Zhi-Wei Sun's Conjecture 1.1** ([OEIS A160324](https://oeis.org/A160324) / `OeisA160324.conjecture2.R1.H1.R1.H1`):

$$\forall n \in \mathbb{N},\ \exists x, y, z \in \mathbb{N} \quad \text{such that} \quad n = x^2 + P_5(y) + P_6(z),$$

where $P_5(y) = \frac{3y^2 - y}{2}$ and $P_6(z) = 2z^2 - z$.

---

## Manuscript & Referee Report

- **Author:** [@iLvoznyi](https://github.com/iLvoznyi)
- **Compiled PDF:** [`paper/paper.pdf`](paper/paper.pdf)
- **Full LaTeX manuscript (arXiv `math.NT` / `amsart`):** [`paper/paper.tex`](paper/paper.tex) + [`paper/references.bib`](paper/references.bib)
- **GitHub-readable Markdown version:** [`paper/paper.md`](paper/paper.md)
- **Independent referee & consistency report:** [`paper/REFEREE_REPORT.md`](paper/REFEREE_REPORT.md)
- **Automated manuscript verifier:** [`paper/check_final_paper.py`](paper/check_final_paper.py) (also invoked by `verify_all.py`)

---

## Executive Summary of Verified Results

### 1. Complete Resolution under GRH (`[PROVED CONDITIONALLY ON GRH]`)
Combining three independently audited components proves the conjecture for **all $n \in \mathbb{N}$ assuming GRH**:
- **Non-squarefree $M = 6n + 1$:** proved unconditionally (prior archive / Open Math Agents reduction).
- **Analytic GRH Tail ($n > 5.5100 \times 10^{10}$):** proved via our new unconditional **Level-27 `South-Pole` lift** on $4M = u^2 + 27(a^2+8b^2)$ with optimal degree-2 minorant $3t(t + \frac{\sqrt{3}}{2})$, exact 4-digamma explicit formula (`W_exact` / `W_plus_exact`), exact Hecke eigenvalues $a_F(p)$ up to $p \le 15\,000$ for all 19 Level-27 newforms, and two independent GRH engines:
  - **Engine A** (pure $19\times 19$ coupled ellipsoid, 0 branching): $n_{\mathrm{GRH}} = 1.066 \times 10^{11}$;
  - **Engine B** (monotone branch-and-bound, 15,306 leaves, exact rational measure $= 1$): **$n_{\mathrm{GRH}} = 5.5100 \times 10^{10}$** (independently re-certified to $5.4993 \times 10^{10}$).
- **Finite Prefix ($0 \le n \le 1.2 \times 10^{11}$):** verified exhaustively in **15.99 s** on a desktop CPU (AMD Ryzen 5 5600) by [`prefix_verifier/Program.cs`](prefix_verifier/Program.cs) compiled with `/checked+`, with independent symbolic, boundary, and false-predicate (`6670 == 6670`, 0 FP / 0 FN) audits (`unresolved = 0`).

### 2. New Unconditional Constructive Results (`[PROVED UNCONDITIONALLY]`)
- **Level-27 `South-Pole` lift:** extends the bright slice on $4M = u^2 + 27(a^2+8b^2)$ to $t \in [-1, -\frac{\sqrt{3}}{2}) \cup [0, 1]$ without introducing new modular forms.
- **Minimal universal full-sphere Degree-0 ternary form ($Q_{2916}$):** $M = 28u^2 - 8uv + 70v^2 + 2187z^2$ (243 exact rational clips, zero spherical harmonics).
- **Compact $d = 3$ bright coset (32 clips):** $2M = 5r_1^2 + 11r_2^2 + 17r_3^2 + 2r_1r_2 - 4r_1r_3 + 10r_2r_3$, $(r_1,r_2,r_3) \equiv \pm(4,1,11) \pmod{(12,6,12)}$.
- **Pure diagonal product forms:** $\mathcal{T}_3 \times \mathcal{T}_7$ ($M = 28v^2 + 54u^2 + 189z^2$, $42.9\%$ of all $M$) and $\mathcal{T}_5 \times \mathcal{T}_7$ ($M = 5w_1^2 + 70w_2^2 + 252w_3^2$, Degree 0).
- **Zero-Cone Super-Family $K(p_0)$:** unconditionally covers **20/20** composite residue pairs $\bmod 24$.

### 3. Complete Landscape of Unconditional Obstructions (`[PROVED UNCONDITIONALLY]`)
Why no elementary, regular-form, coset, sieve, geometric, or adaptive-descent shortcut bypasses the **Landau–Siegel zero / effective subconvexity wall**:
- **Regular-Form Obstruction:** every universal homogeneous full-sphere subform in $S(2M)$ has $d \ge 5$, index $\ge 2\,916$, Gram $\det \ge 4\,251\,528$, excluding all **913** primitive regular ternary forms of Jagy–Kaplansky–Schiemann (1997).
- **Universal Inhomogeneous Spinor-Genus Obstruction (`T01`–`T03`):**
  - For **every** level $N \ge 1$, the only nonnegative $N$-periodic function $0 \le \Phi \le \mathbf{1}_{O_h\text{-bright}}$ on $\{\|v\|^2 \equiv 2 \pmod{12}\}$ is $\Phi \equiv 0$;
  - For **every** universal bright coset $v_0 + \Lambda$ at **any** level $N \ge 1$, its spinor genus $\operatorname{spn}(v_0 + \Lambda)$ contains a strictly dark coset (spinor class number $\ge 2$ always);
  - All 386 bright 3-adic cosets ($d \le 5$) and all 6,048 mixed-prime cosets ($p \in \{5,7,11,13\}$) fail to lie in $\mathcal{E}_{3/2} \oplus U_{3/2}$ (e.g., $M = 3889 \equiv 1 \pmod{1944}$ gives 0 hits across all 386 cosets $d \le 5$).
- **Multi-Form L1-LP Obstruction (`T04`):** pure `Level-27` is the strict $L_1$-optimum even under signed weights; 55 primes $\le 50\,000$ fail all 5 universal minorants simultaneously.
- **Universal 2D-Slice Sign-Barrier (`T05` + `T09`):** in *every* rational 2D-slice of $S(2M^*)$ (including Shifted 3-Reduction and $p^2$-reductions), $\chi_{-8M^*}(p) = -1$ enters the bad-prime density with sign $-\frac{1}{2}$, killing good primes and doubling bad primes ($\kappa: 1/2 \to 1$, Selberg parity barrier), blocking both half-dimensional sieves and Deuring–Heilbronn / Friedlander–Iwaniec shortcuts for $M^*$.
- **Adaptive $p_1(M)$, Nonlinear Lift & Dark-Sphere Geometric Obstructions (`T06`–`T08`, `T10`):** only $1 + (-2M/p_1) = 2$ integral neighbors exist on $\mathcal{T}_{p_1}$; $m \ge 4$ relies on $m - 3 \ge 1$ free center parameters (0 at $m = 3$); $|S(2 \cdot 45307) \cap D| = 2400 > 1848 = |S(2 \cdot 45691)|$ rules out pure Euclidean pigeonhole bounds without equidistribution.

---

## Quick Reproduction (Zero External Dependencies Beyond Python 3.10+ & NumPy)

```bash
# Fast full verification suite (~60s): exact_poly + all 10 obstruction/form suites T01..T10
python verify_all.py

# Deep audit (~3-5 min): also re-certifies all 15,306 GRH B&B leaves & C# prefix verifier (Windows)
python verify_all.py --full
```

To run the $0 \le n \le 1.2 \times 10^{11}$ prefix scan directly on Windows x64:
```powershell
cd prefix_verifier
C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe /optimize+ /checked+ /unsafe /platform:x64 /out:verify_prefix.exe Program.cs
.\verify_prefix.exe 120000000000
```

---

## Attribution & Relationship to Prior Work
This work builds on the problem statement in [`google-deepmind/formal-conjectures`](https://github.com/google-deepmind/formal-conjectures) and the open community efforts at [`lefttosolve2/open-math-agents`](https://github.com/lefttosolve2/open-math-agents) (`OeisA160324.conjecture2.R1.H1.R1.H1`), explicitly relying on the prior unconditional proof of the non-squarefree case $p^2 \mid (6n+1)$ and the Lean 4 resolutions of $m \ge 4$.
