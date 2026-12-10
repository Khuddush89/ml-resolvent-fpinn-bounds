"""Experiments E1-E3 of the paper: numerical verification of the special-function
inequalities (Mittag-Leffler bounds, kernel monotonicity, sharp L1 constant,
optimal-recovery radius, L^p threshold, optimal node)."""
import csv, math
import numpy as np
import mpmath as mp
from scipy.special import gamma, gammaln
from scipy.optimize import minimize_scalar
from mlf import *
from common import *

rng = np.random.default_rng(2026)
log = []

# ---------------- E1a: Simon two-sided bound and derived bounds for P ---------
alphas = [0.25, 0.5, 0.75, 0.9]
xs = np.logspace(-3, 2.5, 120)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
rows = []
for a in alphas:
    Ev = ml_neg_laplace(a, xs)
    lo = 1 / (1 + gamma(1 - a) * xs); up = 1 / (1 + xs / gamma(1 + a))
    assert np.all(lo <= Ev * (1 + 1e-12)) and np.all(Ev <= up * (1 + 1e-12))
    axs[0].semilogx(xs, (Ev - lo) / (up - lo), label=fr"$\alpha={a}$")
    # P_{-mu}(t) bounds at mu=1 (ratio of upper/lower to true)
    t = np.logspace(-6, 3, 240)
    y_star = gamma(1 + a) - 1.0 / gamma(1 - a)
    t_star = y_star ** (1.0 / a)
    t = np.sort(np.unique(np.append(t, t_star)))
    x = t ** a
    Pt = (1 - ml_neg_laplace(a, x))
    Plo = t ** a / (gamma(1 + a) + t ** a)
    Pup = np.minimum(t ** a / gamma(1 + a), gamma(1 - a) * t ** a / (1 + gamma(1 - a) * t ** a))
    assert np.all(Plo <= Pt * (1 + 1e-10)) and np.all(Pt <= Pup * (1 + 1e-10))
    line, = axs[1].semilogx(t, Pup / Plo, label=fr"$\alpha={a}$")
    max_pr = 2.0 - math.sin(a * math.pi) / (a * math.pi)
    axs[1].plot(t_star, max_pr, "o", ms=3.5, color=line.get_color())
    rows.append([a, f"{np.max(up/Ev):.4f}", f"{np.max(Ev/lo):.4f}", f"{np.max(Pup/Pt):.4f}",
                 f"{np.max(Pt/Plo):.4f}", f"{a*math.pi/math.sin(a*math.pi):.4f}", f"{max_pr:.4f}"])
axs[0].set(xlabel="$x$", ylabel=r"$\frac{E_\alpha(-x)-\ell_\alpha(x)}{u_\alpha(x)-\ell_\alpha(x)}$",
           title="(a) position of $E_\\alpha(-x)$ inside the bracket")
axs[1].set(xlabel="$t$", ylabel="upper / lower", title=r"(b) bracket ratio for $P_{-1}(t)$")
axs[0].legend(frameon=False); axs[1].legend(frameon=False)
fig.savefig(FIG / "ml_bounds.pdf")
write_table("tab_ml_bounds", [r"$\alpha$", r"$\max\frac{u_\alpha}{E_\alpha}$", r"$\max\frac{E_\alpha}{\ell_\alpha}$",
            r"$\max\frac{\overline P}{P_{-1}}$", r"$\max\frac{P_{-1}}{\underline P}$", r"$\frac{\pi\alpha}{\sin\pi\alpha}$",
            r"$2-\frac{\sin\pi\alpha}{\pi\alpha}$"],
            rows, r"Numerical check of Lemma~\ref{lem:simon} and Theorem~\ref{thm:Pbounds} on $x\in[10^{-3},10^{2.5}]$, $t\in[10^{-6},10^3]$ ($\mu=1$). Column~6 bounds the first two ratios by \eqref{eq:simon}; column~7 is the sharp bound \eqref{eq:Pratio} for $\overline P/\underline P$ (attained at the markers in \cref{fig:ml}(b)).",
            "tab:mlbounds")

# ---------------- E1b: random tests of positivity / monotonicity -------------
viol = dict(pos=0, mono=0, superadd=0, simon=0)
ntest = 2000
for _ in range(ntest):
    a = rng.uniform(0.1, 0.95); x = rng.uniform(0.01, 1.0)
    l1, l2 = np.sort(rng.uniform(-1, 1, 2))
    k1, k2 = K(a, l1, x), K(a, l2, x)
    viol["pos"] += int(k1 <= 0)
    viol["mono"] += int(k1 > k2 * (1 + 1e-12))
    viol["mono"] += int(P(a, l1, x) > P(a, l2, x) * (1 + 1e-12)) + int(Q(a, l1, x) > Q(a, l2, x) * (1 + 1e-12))
    u, v = rng.uniform(0, 5, 2)
    viol["superadd"] += int(gammaln(1 + u) + gammaln(1 + v) > gammaln(1 + u + v) + 1e-12)
for _ in range(1000):
    a = rng.uniform(0.05, 0.95); xx = rng.uniform(0, 100)
    e = ml_neg_laplace(a, xx)[0]
    viol["simon"] += int(not (1/(1+gamma(1-a)*xx) <= e*(1+1e-12) and e <= (1/(1+xx/gamma(1+a)))*(1+1e-12)))
# resolvent identity K_l - K_n = (l-n) K_l * K_n at t=1 (quadrature)
from scipy.integrate import quad
res_err = []
for _ in range(20):
    a = rng.uniform(0.3, 0.95); l, n = rng.uniform(-1, 1, 2)
    f = lambda s: float(ml(a, a, l*(1-s)**a) * ml(a, a, n*s**a))
    val = quad(f, 0, 1, weight="alg", wvar=(a-1, a-1), epsabs=1e-12, epsrel=1e-12, limit=400)[0]
    res_err.append(abs(K(a, l, 1.0) - K(a, n, 1.0) - (l - n) * val))
assert not any(viol.values()) and max(res_err)<1e-8
log.append(f"E1b random tests ({ntest} draws): violations {viol}; resolvent identity max err {max(res_err):.2e}")

# ---------------- E2: sharp L1 constant ---------------------------------------
rows = []; conv_rows = []
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
for a in [0.1, 0.3, 0.5, 0.7, 0.9]:
    ns = np.unique(np.logspace(0, 4, 40).astype(int))
    axs[0].semilogx(ns, [l1_cn(a, n) / l1_sharp_constant(a) for n in ns], label=fr"$\alpha={a}$")
cstar = {a: l1_sharp_constant(a) for a in [0.3, 0.5, 0.7, 0.9]}
tests = {r"$t^2$": (lambda t: t**2, lambda a, t: caputo_power(a, 2, t), 2.0),
         r"$t^3$": (lambda t: t**3, lambda a, t: caputo_power(a, 3, t), 6.0),
         r"$e^{t}$": (np.exp, lambda a, t: t**(1-a)*ml(1.0, 2-a, t), math.e),
         r"$\sin 3t$": (lambda t: np.sin(3*t), lambda a, t: 3*t**(1-a)*ml(2.0, 2-a, -9*t**2), 9.0)}
for a in [0.3, 0.5, 0.7, 0.9]:
    row = [a, f"{cstar[a]:.6f}"]
    for name, (fn, cap, M2) in tests.items():
        worst = 0
        for N in [16, 64, 256, 1024]:
            h = 1 / N; t = np.arange(N + 1) * h
            err = np.abs(l1_caputo(a, h, fn(t))[1:] - cap(a, t[1:]))
            ratio = err.max() / (M2 * h ** (2 - a))
            assert ratio <= cstar[a] * (1 + 1e-9), (a, name, N, ratio)
            worst = max(worst, ratio)
            conv_rows.append([a, name, N, err.max(), ratio, cstar[a]])
        row.append(f"{worst/cstar[a]:.4f}")
    rows.append(row)
for name in tests:
    sel = [r for r in conv_rows if r[1] == name and r[0] == 0.5]
orders = {}
for a, mk in zip([0.3, 0.5, 0.7, 0.9], "osd^"):
    Ns = 2 ** np.arange(3, 13); errs = []
    for N in Ns:
        h = 1 / N; t = np.arange(N + 1) * h
        errs.append(np.max(np.abs(l1_caputo(a, h, np.sin(3*t))[1:] - 3*t[1:]**(1-a)*ml(2.0, 2-a, -9*t[1:]**2))))
    errs = np.array(errs)
    axs[1].loglog(1/Ns, errs, marker=mk, ms=3, label=fr"$\alpha={a}$")
    axs[1].loglog(1/Ns, cstar[a]*9*(1/Ns)**(2-a), "k:", lw=0.7)
    slope = np.polyfit(np.log(1/Ns[-5:]), np.log(errs[-5:]), 1)[0]
    orders[a] = slope
    log.append(f"E2 sin3t alpha={a}: observed order {slope:.3f} (theory {2-a})")
axs[0].set(xlabel="$n$", ylabel=r"$c_n/c^*_\alpha$", title=r"(a) $c_n\uparrow c^*_\alpha=-\zeta(\alpha-1)/\Gamma(2-\alpha)$")
axs[1].set(xlabel="$h$", ylabel=r"$\max_n|\tau_n|$", title=r"(b) L1 error for $\sin 3t$ vs. bound (dotted)")
axs[0].legend(frameon=False); axs[1].legend(frameon=False)
fig.savefig(FIG / "l1_sharp.pdf")
with open(RES / "l1_convergence.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["alpha", "test", "N", "max_err", "ratio_to_h^(2-a)M2", "cstar"]); w.writerows(conv_rows)
worst_by_alpha = {r[0]: r[3:] for r in rows}  # ratios for t^3, e^t, sin 3t
l1_rows = []
for a in [0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999]:
    row = [a] + [f"{l1_cn(a, n):.6f}" for n in (1, 10, 1000)] + [f"{l1_sharp_constant(a):.6f}"]
    if a in worst_by_alpha:
        row += list(worst_by_alpha[a]) + [f"{orders[a]:.3f}"]
    else:
        row += ["--"] * 4
    l1_rows.append(row)
    log.append(f"E2 alpha={a}: c_1={l1_cn(a, 1):.6f} c_10={l1_cn(a, 10):.6f} c_1000={l1_cn(a, 1000):.6f} c*={l1_sharp_constant(a):.6f}")
write_table("tab_l1", [r"$\alpha$", "$c_1$", "$c_{10}$", "$c_{1000}$", r"$c^*_\alpha$", "$t^3$", "$e^t$", r"$\sin3t$", r"order"], l1_rows,
            r"Sharp L1 constants of \cref{thm:L1}. Columns 2--5: $c_n$ and $c^*_\alpha$; note $c^*_\alpha\to\frac1{12}$ ($\alpha\to0$), $c^*_\alpha\to\frac12$ ($\alpha\to1$) and $c_n\to0$ for fixed $n$ as $\alpha\to0$. Columns 6--8: $\max_{N}\max_n|\tau_n|/(c^*_\alpha h^{2-\alpha}\|v''\|_\infty)$, $N\in\{16,64,256,1024\}$. Last column: observed order for $\sin3t$ (theory $2-\alpha$).",
            "tab:l1")

# ---------------- E3a: zero-data radius asymptotics ---------------------------
def radius_uniform(a, lam, n, T=1.0, M=1.0):
    t = np.linspace(0, T, n + 1); m = (t[:-1] + t[1:]) / 2
    return M * np.sum(Q(a, lam, T - t[:-1]) - 2 * Q(a, lam, T - m) + Q(a, lam, T - t[1:]))
rad = {}
fig, ax = plt.subplots(figsize=(3.6, 2.7), layout="constrained")
from matplotlib.lines import Line2D
for a, ls in zip([0.3, 0.5, 0.7, 0.9], ["-", "--", "-.", ":"]):
    for lam, c in zip([-1.0, 0.0, 0.5], ["C0", "C1", "C2"]):
        ns = 2 ** np.arange(1, 12)
        rat = np.array([radius_uniform(a, lam, n) * n / (P(a, lam, 1.0) / 4) for n in ns])
        if lam <= 0: assert np.all(rat <= 1 + 1e-10)
        assert np.all(rat <= 2 + 1e-10)
        ax.semilogx(ns, rat, ls=ls, color=c, label=(fr"$\lambda={lam}$" if a == 0.3 else None))
        rad[(a, lam)] = rat
ax.axhline(1, color="0.5", lw=0.6)
ax.set(xlabel="$n$", ylabel=r"$4nR_n/(M T P_\lambda(T))$", title="zero-data radius, uniform meshes")
leg1 = ax.legend(frameon=False, loc="lower right", fontsize=7)
ax.add_artist(leg1)
style_handles = [Line2D([0], [0], color="0.25", ls=ls, label=fr"$\alpha={a}$")
                 for a, ls in zip([0.3, 0.5, 0.7, 0.9], ["-", "--", "-.", ":"])]
ax.legend(handles=style_handles, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.44), fontsize=6.8)
fig.savefig(FIG / "radius.pdf")
rows = [[a] + [f"{rad[(a, lam)][k]:.4f}" for lam in (-1.0, 0.0, 0.5) for k in (1, 4, 10)]
        for a in [0.3, 0.5, 0.7, 0.9]]
group = (r" & \multicolumn{3}{c}{$\lambda=-1$} & \multicolumn{3}{c}{$\lambda=0$} & \multicolumn{3}{c}{$\lambda=\frac12$}\\"
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}")
write_table("tab_radius", [group + r"$\alpha$"] + [f"$n={n}$" for _ in range(3) for n in (4, 32, 2048)], rows,
            r"Normalised optimal-recovery radius $4nR_n/(MTP_\lambda(T))$, $T=M=1$, uniform meshes. \Cref{thm:radius} predicts $\le1$ for $\lambda\le0$ and the limit $1$ for every $\lambda$.",
            "tab:radius")
# random nonuniform meshes: R <= (1/4) sum M_j h_j int_cell K  (lam<=0) and <= max(M h) P/2
bad = 0
for _ in range(400):
    a = rng.uniform(0.15, 0.95); lam = rng.uniform(-1, 0.8); n = rng.integers(2, 30)
    t = np.sort(np.concatenate([[0, 1], rng.uniform(0, 1, n - 1)])); Mj = rng.uniform(0.1, 3, n)
    m = (t[:-1] + t[1:]) / 2; h = np.diff(t)
    R = np.sum(Mj * (Q(a, lam, 1 - t[:-1]) - 2 * Q(a, lam, 1 - m) + Q(a, lam, 1 - t[1:])))
    cellK = P(a, lam, 1 - t[:-1]) - P(a, lam, 1 - t[1:])
    if lam <= 0: bad += int(R > 0.25 * np.sum(Mj * h * cellK) * (1 + 1e-10))
    bad += int(R > 0.5 * np.max(Mj * h) * P(a, lam, 1.0) * (1 + 1e-10))
assert bad == 0
log.append(f"E3 random nonuniform meshes: violations {bad}/400")

# ---------------- E3b: optimal interior node (lambda=0) ----------------------
rows = []
for a in [0.25, 0.5, 0.75, 0.9]:
    p = 1 + a
    R = lambda x: (1 + 2*(1-x)**p - 2*(1-x/2)**p - 2*((1-x)/2)**p) / gamma(2 + a)
    B = (2 - 2**-a)**(1/a); xa = (B - 1) / (B - 0.5)
    xm = minimize_scalar(R, bounds=(0, 1), method="bounded", options={"xatol": 1e-12}).x
    assert abs(xm - xa) < 1e-6
    rows.append([a, f"{xa:.6f}", f"{R(0.5):.6f}", f"{R(xa):.6f}", f"{100*(1-R(xa)/R(0.5)):.2f}"])
write_table("tab_node", [r"$\alpha$", r"$x_\alpha$", "$R(1/2)$", r"$R(x_\alpha)$", r"gain (\%)"], rows,
            r"Optimal third validation node for $\lambda=0$, $M=T=1$ (Theorem~\ref{thm:node}); $x_\alpha$ was confirmed by numerical minimisation.", "tab:node")

# ---------------- E3c: L^p threshold (Proposition) ---------------------------
fig, ax = plt.subplots(figsize=(3.6, 2.7), layout="constrained")
rows = []
for a, c in zip([0.3, 0.5, 0.7], ["C0", "C1", "C2"]):
    for p, ls in zip([2, 4], ["-", "--"]):
        q = p / (p - 1)
        caps = np.logspace(0, 8, 30); vals = []
        for cap in caps:
            # r(s) = min(K_0(1-s), c)^{q-1}: truncated Hoelder extremal (exact integrals)
            x0 = min((cap * gamma(a)) ** (1/(a-1)), 1.0)   # K_0(x) >= c  iff  x <= x0
            def A(e):  # int_{x0}^1 K_0(x)^e dx
                k = e*(a-1) + 1
                return gamma(a)**-e * ((1 - x0**k)/k if abs(k) > 1e-12 else -math.log(x0))
            num = cap**(q-1) * x0**a / gamma(a+1) + A(q)
            nrm = (cap**q * x0 + A(q)) ** (1/p)
            vals.append(num / nrm)
        vals = np.array(vals)
        ax.loglog(caps, vals, ls=ls, color=c, label=fr"$\alpha={a},\,p={p}$")
        rows.append([a, p, "yes" if p > 1/a else "no", fmt(vals[-1], 3),
                     f"{kernel_Lq_norm0(a, 1.0, q):.4f}" if p > 1/a else r"$\infty$"])
ax.set(xlabel="truncation level", ylabel=r"$|e(1)|/\|r\|_{L^p}$", title=r"$L^p$-residual vs. pointwise error ($\lambda=0$)")
ax.legend(frameon=False, ncol=1)
fig.savefig(FIG / "lp_threshold.pdf")
write_table("tab_lp", [r"$\alpha$", "$p$", r"$p>1/\alpha$", "ratio at level $10^8$", r"$\|K_0\|_{L^{p'}(0,1)}$"], rows,
            r"Proposition~\ref{prop:threshold}: truncated H\"older extremals $r=\min\{K_0(1-\cdot),c\}^{p'-1}$. The ratio $|e(1)|/\|r\|_{L^p}$ saturates at $\|K_0\|_{L^{p'}}$ iff $p>1/\alpha$ and diverges otherwise.",
            "tab:lp")

(RES / "log_inequalities.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
