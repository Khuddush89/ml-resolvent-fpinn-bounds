"""Build all LaTeX tables and figures for the fPINN experiments from the JSON/CSV results."""
import json, csv, math
import numpy as np
from decimal import Decimal as Dm, ROUND_FLOOR, ROUND_CEILING
from common import *

def sci(x, d=2):
    if x is None or (isinstance(x, float) and (math.isnan(x))): return "--"
    if x == 0: return "$0$"
    m, e = f"{x:.{d}e}".split("e")
    return f"${m}\\mathrm{{e}}{{{int(e)}}}$"

S = json.load(open(RES / "fpinn_scalar.json"))
res, conv, desc = S["results"], S["conv"], S["desc"]
summary = []

# ---- linear problems ----
rows = []
for name in ["P1", "P2", "P3"]:
    for o in [o for o in res if o["problem"] == name]:
        eT = abs(o["err_T"])
        rows.append([name if o["alpha"] == 0.3 else "", o["alpha"], sci(o["max_r"]), sci(o["max_err"]), sci(eT),
                     sci(o["Bconv_T"]), f"{o['Bconv_T']/eT:.2f}", f"{o['max_Bconv']/o['max_err']:.2f}",
                     sci(o["Bsup_T"]), sci(o["Bhold4_T"]), sci(o["Bygd_T"]),
                     sci(o["signed_maxdev"] / o["max_err"], 1)])
    rows.append("mid")
rows = rows[:-1]
write_table("tab_scalar_linear",
            ["", r"$\alpha$", r"$\max|\tilde r|$", r"$\|e\|_\infty$", r"$|e(1)|$", r"$\mathcal B_{\rm conv}(1)$",
             r"$\eta_1$", r"$\eta_\infty$", r"$\mathcal B_{\rm sup}(1)$", r"$\mathcal B_{\rm H,4}(1)$", r"$B_{\rm YGD}(1)$", r"$\delta_{\rm sgn}$"],
            rows, r"Linear test problems (P1--P3). $\mathcal B_{\rm conv}=K_\lambda*\bar\rho$ (\cref{thm:linear}(iii)), $\mathcal B_{\rm sup}=P_\lambda\|\bar\rho\|_\infty$, $\mathcal B_{\rm H,4}$ = the explicit kernel bound of \cref{thm:Lq} with $p=4$ and a trapezoidal residual norm, $B_{\rm YGD}$ = \eqref{eq:ygd} with $L=|\lambda|$. Efficiency indices $\eta_1=\mathcal B_{\rm conv}(1)/|e(1)|$, $\eta_\infty=\max_t\mathcal B_{\rm conv}/\|e\|_\infty$. $\delta_{\rm sgn}=\max_t|K_\lambda*r_h-e|/\|e\|_\infty$ is the relative accuracy of the signed identity \cref{thm:linear}(i) evaluated from the sampled residual by \eqref{eq:eval}. The sampled inequality $|e(t)|\le\mathcal B_{\rm conv}(t)$ held at all $4001$ validation nodes in every run.",
            "tab:linear", align="clrrrrrrrrrr")
rows = []
for name in ["P4", "P5"]:
    for o in [o for o in res if o["problem"] == name]:
        eT = abs(o["err_T"])
        rows.append([name if o["alpha"] == 0.3 else "", o["alpha"], f"{o['L']:.2f}", sci(o["max_err"]), sci(eT),
                     sci(o["Bconv_T"]), f"{o['Bconv_T']/eT:.2f}", f"{o['max_Bconv']/o['max_err']:.2f}",
                     sci(o["Bsup_T"]), sci(o["Bygd_T"]), sci(o["Bygd_T"]/eT, 1)])
    rows.append("mid")
rows = rows[:-1]
write_table("tab_scalar_nonlinear",
            ["", r"$\alpha$", "$L$", r"$\|e\|_\infty$", r"$|e(1)|$", r"$\mathcal B_{\rm conv}(1)$", r"$\eta_1$", r"$\eta_\infty$",
             r"$\mathcal B_{\rm sup}(1)$", r"$B_{\rm YGD}(1)$", r"$B_{\rm YGD}/|e(1)|$"],
            rows, r"Nonlinear problems. P4 ($\mu=1$, dissipative, sampled local Lipschitz estimate $L=1+3\max(|u|,|v|)^2$) and P5 ($\mu=-L=-1$). $\mathcal B_{\rm conv}=|e_0|E_\alpha(-\mu t^\alpha)+K_{-\mu}*\bar\rho$ (\cref{thm:onesided}); $B_{\rm YGD}$ from \eqref{eq:ygd}. The estimate covered the reference error at all validation nodes.",
            "tab:nonlinear", align="clrrrrrrrrr")
eta1 = [o["Bconv_T"] / abs(o["err_T"]) for o in res]
etaI = [o["max_Bconv"] / o["max_err"] for o in res]
summary.append(f"scalar runs: {len(res)} (+{len(conv)} convergence runs); all hold: {all(o['holds'] for o in res+conv)}")
summary.append(f"eta_1 range {min(eta1):.3f}-{max(eta1):.3f}, median {np.median(eta1):.3f}; eta_inf range {min(etaI):.3f}-{max(etaI):.3f}, median {np.median(etaI):.3f}")
ygd = [o["Bygd_T"] / abs(o["err_T"]) for o in res]
summary.append(f"YGD/|e(T)| range {min(ygd):.3e}-{max(ygd):.3e}")
for o in res:
    if o["problem"] in ("P1", "P2", "P3"):
        summary.append(f"signed {o['problem']} a={o['alpha']}: |J(r)-e| max {o['signed_maxdev']:.2e}, max|e| {o['max_err']:.2e}, rel {o['signed_maxdev']/o['max_err']:.2e}")
    summary.append(f"{o['problem']} a={o['alpha']}: loss {o['loss']:.2e} M2 {o['M2']:.2f} tau {o['tau']:.2e} Bsup/Bconv(T) {o['Bsup_T']/o['Bconv_T']:.2f} viol_nodal {o['viol_nodal']:.2e}")

# ---- convergence table/figure ----
rows = []
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
for a, ax in zip((0.5, 0.9), axs):
    cs = [o for o in conv if o["alpha"] == a]
    h = np.array([1 / o["ntr"] for o in cs]); err = np.array([o["max_err"] for o in cs]); B = np.array([o["max_Bconv"] for o in cs])
    ax.loglog(h, err, "o-", ms=3, label=r"$\|e\|_\infty$")
    ax.loglog(h, B, "s--", ms=3, label=r"$\max_t\mathcal{B}_{\mathrm{conv}}$")
    ax.loglog(h, err[0] * (h / h[0]) ** (2 - a), "k:", lw=0.8, label=fr"slope $2-\alpha={2-a:.1f}$")
    ax.set(xlabel="training step $h$", title=fr"P1, $\alpha={a}$"); ax.legend(frameon=False)
    se = np.polyfit(np.log(h), np.log(err), 1)[0]; sb = np.polyfit(np.log(h), np.log(B), 1)[0]
    summary.append(f"conv a={a}: fitted order err {se:.3f}, bound {sb:.3f}")
    for o, hh in zip(cs, h):
        rows.append([a, o["ntr"], sci(o["max_r"]), sci(o["max_err"]), sci(o["max_Bconv"]), f"{o['max_Bconv']/o['max_err']:.2f}"])
    rows.append(["", "", "", fr"order {se:.2f}", fr"order {sb:.2f}", ""]); rows.append("mid")
rows = rows[:-1]
fig.savefig(FIG / "fpinn_convergence.pdf")
write_table("tab_conv", [r"$\alpha$", "$N_{\\rm tr}$", r"$\max|\tilde r|$", r"$\|e\|_\infty$", r"$\max_t\mathcal B_{\rm conv}$", r"$\eta_\infty$"], rows,
            r"P1: refinement of the L1 training grid ($h=1/N_{\rm tr}$). Fitted orders are least-squares slopes in $\log h$.", "tab:conv")

# ---- time series figure (alpha = 0.5) ----
fig, axs = plt.subplots(2, 3, figsize=(7.6, 4.6), layout="constrained")
axs = axs.ravel()
for ax, name in zip(axs, ["P1", "P2", "P3", "P4", "P5"]):
    o = [o for o in res if o["problem"] == name and o["alpha"] == 0.5][0]; s = o["series"]
    t = np.array(s["t"])
    ax.semilogy(t[1:], np.abs(s["e"])[1:], "k-", label="$|e(t)|$")
    ax.semilogy(t[1:], np.array(s["Bconv"])[1:], "C0--", label=r"$\mathcal{B}_{\mathrm{conv}}$")
    ax.semilogy(t[1:], np.array(s["Bsup"])[1:], "C1-.", label=r"$\mathcal{B}_{\mathrm{sup}}$")
    if name in ("P1", "P2", "P5"):
        ax.semilogy(t[1:], np.array(s["Bygd"])[1:], "C3:", label=r"$B_{\mathrm{YGD}}$")
    ax.set_title(name + ": " + desc[name].replace(r"\frac12", r"\frac{1}{2}"), fontsize=8); ax.set_xlabel("$t$")
h_, l_ = axs[0].get_legend_handles_labels()
axs[5].axis("off"); axs[5].legend(h_, l_, frameon=False, loc="center", fontsize=9)
fig.savefig(FIG / "fpinn_series.pdf")

# ---- space-time ----
ST = json.load(open(RES / "fpinn_spacetime.json"))
rows = []
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.4), layout="constrained")
for o, ax in zip(ST, axs.ravel()):
    eT = o["err_T"]
    rows.append([o["alpha"], o["beta"], sci(o["loss"]), sci(o["max_rnorm"]), sci(eT), sci(o["Bsplit_T"]), sci(o["Bmu1_T"]),
                 sci(o["Bsup_T"]), sci(o["Bmu0_T"]), f"{o['Bsplit_T']/eT:.2f}", f"{o['Bmu1_T']/eT:.2f}", sci(o["interp_defect"], 1)])
    s = o["series"]; t = np.array(s["t"])
    ax.semilogy(t[1:], np.array(s["e"])[1:], "k-", label=r"$\|e(t)\|$")
    ax.semilogy(t[1:], np.array(s["Bsplit"])[1:], "C2-", label="split (8.2)")
    ax.semilogy(t[1:], np.array(s["Bmu1"])[1:], "C0--", label=r"$\mu_1=1$ (8.1)")
    ax.semilogy(t[1:], np.array(s["Bmu0"])[1:], "C3:", label=r"$\mu=0$")
    ax.set(title=fr"$\alpha={o['alpha']},\ \beta={o['beta']}$", xlabel="$t$")
    summary.append(f"spacetime a={o['alpha']} b={o['beta']}: holds {o['holds']} split {o['holds_split']} e0 {o.get('e0', float('nan')):.1e} eta_split {o['Bsplit_T']/eT:.3f} eta_mu1 {o['Bmu1_T']/eT:.3f} eta_mu0 {o['Bmu0_T']/eT:.3f} train {o['train_s']:.1f}s")
axs[0, 0].legend(frameon=False, fontsize=7.5)
fig.savefig(FIG / "fpinn_spacetime.pdf")
write_table("tab_spacetime", [r"$\alpha$", r"$\beta$", "loss", r"$\max\|r\|$", r"$\|e(1)\|$", r"\eqref{eq:split}", r"\eqref{eq:spectral}",
                              r"$P_{-1}\sup\|r\|$", r"$\mu=0$", r"$\eta_{\rm split}$", r"$\eta_{\mu_1}$", "defect"], rows,
            r"Space--time fractional diffusion (\cref{ex:fraclap}), $u=(1+t^2)\sin x+\frac12t^3\sin3x$. Sample-based estimates for the sine interpolant at $t=1$ in $L^2(0,\pi)$; split bound with $m=2$, $\mu_2=2^\beta$. `defect' $=\max_x|v(x,1)-v_I(x,1)|$ on 2001 spatial test points between the raw network and its sine interpolant. The convolution and split estimates covered the reference errors at all $2001$ time nodes.",
            "tab:spacetime", align="ccrrrrrrrrrr")

# ---- interval certificate table (E4) ----
def scaled(text, mode):
    return (Dm(text) * 10000).quantize(Dm('.001'), rounding=mode)
rows = []
with open(RES / "certificates.csv") as f:
    for row in csv.DictReader(f):
        if int(row["cells"]) not in (32, 64, 128): continue
        rows.append([row["alpha"], row["cells"],
                     f"${scaled(row['lower'], ROUND_FLOOR)}$",
                     f"${scaled(row['upper'], ROUND_CEILING)}$",
                     f"${float(row['terminal_error'])*1e4:.3f}$",
                     f"${scaled(row['uniform_abs_bound'], ROUND_CEILING)}$"])
write_table("tab_interval", [r"$\alpha$", "cells", "lower", "upper", "$e(1)$", r"$B_\infty$"], rows,
            r"Rigorous interval-arithmetic enclosures of $e(1)$ for the fixed-feature network \eqref{eq:fnet} ($\lambda=\frac12$), in units of $10^{-4}$, rounded outward. $B_\infty$ is the unsigned bound \eqref{eq:baseline}.",
            "tab:interval", align="crrrrr")
(RES / "summary_fpinn.txt").write_text("\n".join(summary) + "\n")
print("\n".join(summary))
