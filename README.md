<p align="center">
  <img src="assets/headers/hero.svg" alt="ml-resolvent-fpinn-bounds — Sharp Mittag–Leffler Resolvent Inequalities and Certified Error Bounds for fPINNs" width="100%"/>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0284C7?style=for-the-badge" alt="MIT License"/></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-10B981?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/Precision-mpmath%20%2B%20float64-F59E0B?style=for-the-badge" alt="Interval Precision"/>
  <a href="https://github.com/Khuddush89/ml-resolvent-fpinn-bounds/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Khuddush89/ml-resolvent-fpinn-bounds/ci.yml?branch=main&label=tests&style=for-the-badge" alt="Tests"/></a>
</p>

**`ml-resolvent-fpinn-bounds`** provides exact special-function evaluators, optimal-recovery Lipschitz enclosures, rigorous `mpmath.iv` interval-arithmetic certificates, and fractional physics-informed neural network (fPINN) validation benchmarks accompanying the paper:

> **Mahammad Khuddush**, *Sharp Mittag–Leffler resolvent inequalities, an optimal $\zeta$-constant for the L1 scheme, and certified error bounds for fractional physics-informed neural networks* (2026).

<p align="center">
  <img src="assets/headers/divider.svg" width="100%" alt=""/>
</p>

<p align="center">
  <img src="assets/headers/sec_theorems.svg" alt="01 — Sharp Inequalities and Best Constants" width="100%"/>
</p>

Let $0 < \alpha < 1$ and $K_\lambda(x) = x^{\alpha-1} E_{\alpha,\alpha}(\lambda x^\alpha)$ denote the resolvent kernel of the Caputo operator $\mathrm{D}^\alpha - \lambda$, with primitives $P_\lambda(x) = \int_0^x K_\lambda(s)\,\mathrm{d}s$ and $Q_\lambda(x) = \int_0^x P_\lambda(s)\,\mathrm{d}s$. Every estimate implemented in this library attains—or asymptotically attains—its exact constant:

| Result | Sharp Inequality | Optimal Constant | Extremal |
| :--- | :--- | :--- | :--- |
| **Rational $P_{-\mu}$ Bounds** | $\underline{P}(t) \le P_{-\mu}(t) \le \overline{P}(t) < \mu^{-1}$ | $\max \frac{\overline{P}}{\underline{P}} = 2 - \frac{\sin(\pi\alpha)}{\pi\alpha}$ | $\mu t^\alpha = \Gamma(1+\alpha) - \Gamma(1-\alpha)^{-1}$ |
| **Pointwise $L^\infty$ Bound** | $\|e(t) - e_0 E_\alpha(\lambda t^\alpha)\| \le P_\lambda(t)\|r\|_{L^\infty(0,t)}$ | $C = P_\lambda(t)$ | $r \equiv \text{const}$ |
| **Mixed $L^p$–Pointwise** | $\|e(t) - e_0 E_\alpha(\lambda t^\alpha)\| \le \|K_\lambda\|_{L^{p'}(0,t)}\|r\|_{L^p(0,t)}$ | Finite **iff** $p > 1/\alpha$ | $r(s) = K_\lambda(t-s)^{p'-1}$ |
| **Exact Finite-Sample Range** | $e(t) \in e_0 E_\alpha(\lambda t^\alpha) + [J_t(L),\, J_t(U)]$ | Minimax radius $R_n \sim \frac{MTP_\lambda(T)}{4n}$ | Lipschitz cones $L, U$ |
| **Optimal 3rd Node ($\lambda=0$)** | $\min_{x\in(0,1)} R(\{0,x,1\})$ | $x_\alpha = \frac{B_\alpha - 1}{B_\alpha - 1/2},\ B_\alpha = (2-2^{-\alpha})^{1/\alpha}$ | Zero data |
| **Sharp L1 Truncation** | $\|\tau_n(v)\| \le c_n h^{2-\alpha}\|v''\|_\infty < c^*_\alpha h^{2-\alpha}\|v''\|_\infty$ | $c^*_\alpha = -\frac{\zeta(\alpha-1)}{\Gamma(2-\alpha)}$ | Quadratics $v(t)=t^2$ |
| **One-Sided Nonlinear** | $\|e(t)\| \le \|e_0\|E_\alpha(-\mu t^\alpha) + (K_{-\mu}*\|r\|)(t)$ | One-sided $\mu$ (uniform in $T$ if $\mu > 0$) | Linear dissipative $F$ |
| **Space–Time Diffusion** | $\|e(t)\|_H \le E_\alpha(-\mu_1 t^\alpha)\|e_0\|_H + K_{-\mu_1}*\|r\|_H$ | First eigenvalue $\mu_1$ (and split $\mu_m$) | First eigenmode $\varphi_1$ |

<p align="center">
  <img src="assets/headers/sec_animations.svg" alt="02 — Motion Studies and Animated Visualizations" width="100%"/>
</p>

All animations below are rendered directly from the verified solvers in `src/ml_resolvent/` and the archived benchmark data in `data/`. Lossless H.264 `.mp4` companions are stored alongside each `.gif` in [`assets/animations/`](assets/animations/).

### Mittag–Leffler Resolvent & Simon Rational Bounds
Sweeping the fractional order $\alpha \in [0.22, 0.92]$ shows $E_\alpha(-x)$ gliding inside Simon's sharp rational bracket $[\ell_\alpha(x), u_\alpha(x)]$ while the peak of $\overline{P}(t)/\underline{P}(t)$ traces the exact analytical locus $2 - \sin(\pi\alpha)/(\pi\alpha)$ across $t \in [10^{-6}, 10^3]$.

<p align="center">
  <img src="assets/animations/ml_simon_sweep.gif" alt="Animation of E_alpha(-x) inside Simon rational envelope and P_{-1} bracket ratio" width="96%"/>
</p>

### Optimal-Recovery Lipschitz Cones & Sign Certification
Refining the validation mesh ($n = 4 \to 128$) on the fixed-feature network ($\alpha = 0.5, \lambda = 0.5$) tightens the upper and lower Lipschitz cones $[L(s), U(s)]$ around the signed residual $r(s)$ and collapses the interval-arithmetic terminal enclosure $[J_1(L), J_1(U)]$ below zero—rigorously certifying $e(1) < 0$ while the unsigned baseline $[-B_\infty, B_\infty]$ remains an order of magnitude wider.

<p align="center">
  <img src="assets/animations/optimal_recovery_cones.gif" alt="Animation of Lipschitz cones tightening and terminal error sign certification" width="96%"/>
</p>

### Sharp L1 Truncation Constant $c_n \uparrow -\zeta(\alpha-1)/\Gamma(2-\alpha)$
Quadratics $v(t) = t^2$ attain equality in the step-dependent bound $|\tau_n| \le c_n h^{2-\alpha}\|v''\|_\infty$ at every step $n$. As $n$ grows, $c_n$ rises monotonically toward the Riemann-zeta asymptote $c^*_\alpha = -\zeta(\alpha-1)/\Gamma(2-\alpha)$, computed without cancellation via the Hurwitz zeta identity.

<p align="center">
  <img src="assets/animations/l1_zeta_convergence.gif" alt="Animation of L1 piecewise-linear defect and monotone convergence of c_n to c*_alpha" width="96%"/>
</p>

### Dissipative Nonlinear & Space–Time fPINN Error Certification
On the dissipative cubic benchmark P4 ($\mathrm{D}^\alpha u = -u - u^3 + f$, $\mu = 1$), the one-sided comparison bound tracks $|e(t)|$ closely while the classical Ye–Gao–Ding Grönwall bound diverges through $E_\alpha(Lt^\alpha)$ (reaching $1.17 \times 10^{92} \cdot |e(1)|$ at $\alpha = 0.3$). On space–time fractional diffusion, spectral splitting ($\mu_2 = 2^\beta$) sharpens the $L^2(0,\pi)$ bound to efficiency index $\eta_{\rm split} \in [1.08, 2.07]$.

<p align="center">
  <img src="assets/animations/fpinn_certification.gif" alt="Animation of fPINN error bounds on dissipative P4 and space-time fractional diffusion" width="96%"/>
</p>

<p align="center">
  <img src="assets/headers/sec_experiments.svg" alt="03 — Benchmarks, Interval Certificates and Diffusion" width="100%"/>
</p>

Figures rendered by `scripts/generate_animations.py`:

| Special-Function Envelopes | Optimal L1 $\zeta$-Constant |
| :---: | :---: |
| <img src="assets/figures/ml_bounds.png" width="100%" alt="Simon rational bounds and P_{-1} bracket ratio"/> | <img src="assets/figures/l1_sharp.png" width="100%" alt="Sharp L1 constant c_n and c*_alpha"/> |

| Optimal-Recovery Radius & $L^p$ Threshold | Rigorous Interval-Arithmetic Certificate |
| :---: | :---: |
| <img src="assets/figures/radius_lp.png" width="100%" alt="Optimal-recovery radius and Lp threshold"/> | <img src="assets/figures/interval_certificate.png" width="100%" alt="Interval-arithmetic terminal error certificates"/> |

| Scalar fPINN Suite (P1–P5, $\alpha=0.5$) | Space–Time Fractional Diffusion |
| :---: | :---: |
| <img src="assets/figures/fpinn_scalar.png" width="100%" alt="Scalar fPINN benchmarks P1 to P5"/> | <img src="assets/figures/fpinn_spacetime.png" width="100%" alt="Space-time fractional diffusion L2 bounds"/> |

### Summary of Benchmark Results

- **Computer-assisted sign certification (E4, 35-digit `mpmath.iv`):** At $n = 128$ validation cells, the outward-rounded terminal enclosures certify $e(1) < 0$ for all three tested orders ($\alpha \in \{0.25, 0.5, 0.75\}$); at $\alpha = 0.5$, $e(1) = -0.931 \times 10^{-4} \in [-1.551, -0.342] \times 10^{-4}$ compared with $B_\infty = 13.118 \times 10^{-4}$.
- **Scalar fPINNs (E5, 20 main runs + 10 mesh-refinement runs):** The convolution estimate $\mathcal{B}_{\rm conv}$ covered the reference error at all $4001$ validation nodes in all $30$ runs, with median terminal efficiency $\eta_1 = 1.71$ and median $\eta_\infty = 1.66$. On the nonsmooth solution $u = E_\alpha(-t^\alpha)$ (P3), convolution beats the sup-norm bound by factors of $161\times$–$607\times$.
- **Space–time diffusion (E6, 4 $(\alpha, \beta)$ pairs):** Splitting the spectrum at $m = 2$ ($\mu_2 = 2^\beta$) yields $\eta_{\rm split} \in [1.08, 2.07]$ across all tested pairs.

<p align="center">
  <img src="assets/headers/sec_usage.svg" alt="04 — Quickstart, Python API and Reproducibility" width="100%"/>
</p>

### Installation

```bash
git clone https://github.com/Khuddush89/ml-resolvent-fpinn-bounds.git
cd ml-resolvent-fpinn-bounds
python -m pip install -e ".[dev]"          # library + tests
python -m pip install -e ".[dev,fpinn]"    # + CPU PyTorch for the fPINN experiments E5-E6
python -m pip install -e ".[media]"        # optional: animation tooling
```

Python 3.10 or newer is required. All experiments run on a CPU.

### Quick example

```python
import numpy as np
from ml_resolvent import (
    l1_cn,
    l1_sharp_constant,
    optimal_interior_node,
    optimal_recovery_enclosure,
    FixedFeatureCertifier,
)

# 1. Step-dependent and asymptotic L1 constants (cancellation-free, via the Hurwitz zeta function)
alpha = 0.5
print(f"c_1000 = {l1_cn(alpha, 1000):.6f},  c*_alpha = {l1_sharp_constant(alpha):.6f}")

# 2. Optimal third validation node for lambda = 0
print(f"x_0.5 = {optimal_interior_node(alpha):.6f}")

# 3. Exact finite-sample range for the residual samples (0, 1/4, 0) on [0, 1]
lo, hi = optimal_recovery_enclosure(
    alpha=0.5,
    lam=0.0,
    nodes=np.array([0.0, 0.5, 1.0]),
    values=np.array([0.0, 0.25, 0.0]),
    slopes=np.array([1.0, 1.0]),
)
print(f"exact range of e(1): [{lo:.6f}, {hi:.6f}]")      # [0.013734, 0.195297]

# 4. Interval-arithmetic certificate for the fixed-feature network (experiment E4)
certifier = FixedFeatureCertifier(lam=0.5, dps=35)
weights = certifier.fit_weights(alpha=0.5)
cert = certifier.certify(alpha=0.5, weights=weights, cells=128)
print(f"e(1) in [{cert.lower:.4e}, {cert.upper:.4e}], sign certified: {cert.sign_certified}")
```

### Tests

```bash
pytest -v                                   # unit tests of the ml_resolvent package
(cd experiments && python check_mlf.py)     # reference checks of the experiment module
```

### Reproducing the paper

`experiments/` contains the exact scripts that produced every number, table and figure of the paper. A full run takes about three to four minutes on a laptop CPU:

```bash
bash experiments/run_all.sh
```

Outputs are written to `results/` (CSV, JSON, logs and table sources) and `figures/` (vector PDF); both directories are generated and therefore not tracked.

| Experiment | Content | Script | Main outputs |
| :--- | :--- | :--- | :--- |
| E1 | Simon bounds, rational bounds for $P_{-\mu}$, random positivity/monotonicity tests | `exp_inequalities.py` | `tab_ml_bounds`, `figures/ml_bounds.pdf` |
| E2 | Constants $c_n$, $c^*_\alpha$ and L1 truncation errors | `exp_inequalities.py` | `tab_l1`, `l1_convergence.csv`, `figures/l1_sharp.pdf` |
| E3 | Optimal-recovery radius, optimal node, $L^p$ threshold | `exp_inequalities.py` | `tab_radius`, `tab_node`, `tab_lp` |
| E4 | Interval-arithmetic certificate of $e(1)$ for the fixed-feature network | `exp_interval_certificate.py` | `certificates.csv`, `weights.csv`, `tab_interval` |
| E5 | 20 scalar fPINNs (P1–P5, $\alpha\in\{0.3,0.5,0.7,0.9\}$) and 10 refinement runs | `exp_fpinn_scalar.py`, `fpinn_core.py` | `fpinn_scalar.json`, `tab_scalar_linear`, `tab_scalar_nonlinear`, `tab_conv`, `figures/fpinn_series.pdf` |
| E6 | Space–time fractional diffusion, Hilbert-space bound | `exp_fpinn_spacetime.py` | `fpinn_spacetime.json`, `tab_spacetime`, `figures/fpinn_spacetime.pdf` |

`make_report.py` turns the JSON/CSV outputs of E4–E6 into tables and figures. To rebuild them from the archived training outputs without retraining:

```bash
mkdir -p results && cp data/*.json data/*.csv results/
cd experiments && python make_report.py
```

Training runs in double precision with fixed seeds and two CPU threads (`OMP_NUM_THREADS=2`); the last digits of the neural-network results can differ across BLAS libraries and thread settings.

**What is rigorous.** E4 is a computer-assisted proof (outward-rounded interval arithmetic, 35 digits). In E5–E6 the inequalities are applied rigorously, but $\sup|v''|$ and the residual between validation nodes are obtained by dense sampling (three-node running maximum), not enclosed.

### Repository structure

```text
ml-resolvent-fpinn-bounds/
├── src/ml_resolvent/        # library: special functions, optimal recovery, interval certificates
├── tests/                   # unit tests (pytest)
├── experiments/             # scripts for experiments E1–E6 and run_all.sh
├── data/                    # archived training outputs and certificates
├── scripts/                 # rendering of README animations, figures and headers
├── assets/                  # README figures, animations and headers
├── .github/workflows/ci.yml # continuous integration
├── CITATION.cff
├── pyproject.toml
└── LICENSE
```

### Citation

If you use this code, please cite the accompanying paper (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@unpublished{khuddush2026mittag,
  author = {Khuddush, Mahammad},
  title  = {Sharp {Mittag--Leffler} resolvent inequalities, an optimal $\zeta$-constant for the {L1} scheme, and certified error bounds for fractional physics-informed neural networks},
  note   = {Submitted to Journal of Inequalities and Special Functions},
  year   = {2026}
}
```

### License

MIT, see [`LICENSE`](LICENSE).
