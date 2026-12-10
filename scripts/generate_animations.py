"""Render high-resolution mathematical animations (GIF + MP4) and showcase figures
directly from verified ml_resolvent computations and fPINN benchmark data."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from scipy.special import gamma
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ml_resolvent import (
    ml_neg_spectral,
    simon_bounds,
    P_rational_bounds,
    P_ratio_bound,
    P,
    Q,
    l1_cn,
    l1_sharp_constant,
    lipschitz_cones,
    optimal_recovery_enclosure,
    zero_data_radius,
    kernel_Lq_norm0,
    FixedFeatureCertifier,
)

ANIM_DIR = ROOT / "assets" / "animations"
FIG_DIR = ROOT / "assets" / "figures"
DATA_DIR = ROOT / "data"
ANIM_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Dark scientific palette for motion animations
BG = "#0A101E"
PANEL = "#10192D"
GRID = "#1E2D4A"
TEXT = "#E2E8F0"
MUTED = "#94A3B8"
CYAN = "#38BDF8"
EMERALD = "#10B981"
AMBER = "#F59E0B"
CORAL = "#F43F5E"
LAVENDER = "#A78BFA"


def apply_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": "#2A3C5E",
            "axes.labelcolor": TEXT,
            "axes.titlecolor": "#F8FAFC",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "grid.alpha": 0.65,
            "grid.linewidth": 0.7,
            "text.color": TEXT,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans"],
            "mathtext.fontset": "stixsans",
            "axes.unicode_minus": False,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "legend.fontsize": 8.5,
        }
    )


def apply_light_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFCFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": "#0F172A",
            "axes.titlecolor": "#0F172A",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "grid.color": "#E2E8F0",
            "grid.alpha": 0.9,
            "grid.linewidth": 0.7,
            "text.color": "#0F172A",
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Liberation Serif"],
            "mathtext.fontset": "cm",
            "axes.unicode_minus": False,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "legend.fontsize": 8.2,
            "lines.linewidth": 1.6,
        }
    )


def encode_media(frame_dir: Path, name: str, fps: int = 20) -> None:
    """Encode PNG frames into high-quality palette-optimized GIF and H.264 MP4."""
    mp4_path = ANIM_DIR / f"{name}.mp4"
    gif_path = ANIM_DIR / f"{name}.gif"
    palette_path = frame_dir / "palette.png"

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frame_dir / "frame_%04d.png"),
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(mp4_path),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frame_dir / "frame_%04d.png"),
            "-vf",
            f"fps={fps},scale=960:-1:flags=lanczos,palettegen=max_colors=192:stats_mode=diff",
            str(palette_path),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frame_dir / "frame_%04d.png"),
            "-i",
            str(palette_path),
            "-lavfi",
            f"fps={fps},scale=960:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
            str(gif_path),
        ],
        check=True,
    )
    print(f"Saved {gif_path.name} ({gif_path.stat().st_size // 1024} KB) and {mp4_path.name} ({mp4_path.stat().st_size // 1024} KB)")


def anim_1_ml_simon_sweep() -> None:
    """Animation 1: E_alpha(-x) inside Simon's rational envelope + sharp P_{-1} bracket ratio."""
    apply_dark_style()
    xs = np.logspace(-2.5, 2.2, 85)
    ts = np.logspace(-6, 3, 180)

    # Smooth cosine-eased ping-pong sweep of alpha in [0.22, 0.92]
    n_half = 32
    s = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_half)))
    alphas_fwd = 0.22 + 0.70 * s
    alphas = np.concatenate([alphas_fwd, alphas_fwd[-2:0:-1]])

    # Precompute unique forward curves so the animation is super fast and smooth
    cache = {}
    for a in alphas_fwd:
        key = round(float(a), 6)
        ev = ml_neg_spectral(a, xs, dps=22)
        lo, hi = simon_bounds(a, xs)
        y_star = gamma(1.0 + a) - 1.0 / gamma(1.0 - a)
        t_star = y_star ** (1.0 / a)
        t_ext = np.sort(np.unique(np.append(ts, t_star)))
        plo, phi = P_rational_bounds(a, 1.0, t_ext)
        cache[key] = (ev, lo, hi, t_ext, phi / plo, t_star, P_ratio_bound(a))

    # Trace curve of peaks across all alpha
    peak_t = [cache[round(float(a), 6)][5] for a in alphas_fwd]
    peak_r = [cache[round(float(a), 6)][6] for a in alphas_fwd]

    with tempfile.TemporaryDirectory() as tmp:
        fdir = Path(tmp)
        for i, a in enumerate(alphas):
            ev, lo, hi, t_ext, ratio, t_star, max_r = cache[round(float(a), 6)]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), dpi=120)
            fig.subplots_adjust(left=0.075, right=0.97, top=0.75, bottom=0.13, wspace=0.24)

            fig.suptitle(
                r"Mittag–Leffler Resolvent & Simon Rational Bounds  |  Sweeping Order $\alpha$",
                fontsize=12.5,
                fontweight="bold",
                color="#F8FAFC",
                y=0.968,
            )
            fig.text(
                0.5,
                0.868,
                rf"$\alpha = {a:.3f}$    •    $\frac{{\pi\alpha}}{{\sin\pi\alpha}} = {math.pi*a/math.sin(math.pi*a):.4f}$    •    Sharp Peak $2 - \frac{{\sin\pi\alpha}}{{\pi\alpha}} = {max_r:.4f}$",
                ha="center",
                fontsize=9.0,
                color=CYAN,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F223D", edgecolor="#1E3A5F", lw=1.0),
            )

            # Left panel: E_alpha(-x) inside Simon envelope
            ax1.fill_between(xs, lo, hi, color=CYAN, alpha=0.16, label="Simon bracket")
            ax1.semilogx(xs, hi, "--", color=AMBER, lw=1.7, label=r"$u_\alpha(x) = (1 + x/\Gamma(1+\alpha))^{-1}$")
            ax1.semilogx(xs, lo, "--", color=EMERALD, lw=1.7, label=r"$\ell_\alpha(x) = (1 + \Gamma(1-\alpha)x)^{-1}$")
            ax1.semilogx(xs, ev, color=CYAN, lw=2.6, label=r"$E_\alpha(-x)$ (exact)")
            ax1.set(xlim=(xs[0], xs[-1]), ylim=(-0.03, 1.06), xlabel=r"$x$", ylabel="value", title=r"(a) Exact $E_\alpha(-x)$ inside rational envelope")
            ax1.grid(True, which="major")
            ax1.legend(loc="lower left", frameon=True, facecolor="#0B1324", edgecolor="#1E2D4A", fontsize=7.8)

            # Right panel: Bracket ratio for P_{-1}(t)
            ax2.semilogx(peak_t, peak_r, ":", color=MUTED, lw=1.3, label=r"peak locus $2-\frac{\sin\pi\alpha}{\pi\alpha}$")
            ax2.fill_between(t_ext, 1.0, ratio, color=EMERALD, alpha=0.15)
            ax2.semilogx(t_ext, ratio, color=EMERALD, lw=2.4, label=r"$\overline{P}(t)/\underline{P}(t)$ ($\mu=1$)")
            ax2.axhline(max_r, color=AMBER, ls="--", lw=1.1, alpha=0.75)
            ax2.scatter([t_star], [max_r], color=CORAL, s=62, zorder=6, edgecolor="#F8FAFC", lw=1.2)
            ax2.annotate(
                rf"peak = {max_r:.3f}",
                xy=(t_star, max_r),
                xytext=(min(t_star * 8.0, 25.0), min(max_r + 0.05, 1.93)),
                color="#FDE68A",
                fontsize=8.5,
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.1),
            )
            ax2.set(xlim=(1e-6, 1e3), ylim=(0.97, 2.02), xlabel=r"$t$", ylabel=r"$\overline{P}(t)/\underline{P}(t)$", title=r"(b) Error-constant ratio for $P_{-1}(t)$")
            ax2.grid(True, which="major")
            ax2.legend(loc="upper left", frameon=True, facecolor="#0B1324", edgecolor="#1E2D4A", fontsize=7.8)

            fig.savefig(fdir / f"frame_{i:04d}.png", dpi=120)
            plt.close(fig)
        encode_media(fdir, "ml_simon_sweep", fps=18)


def anim_2_optimal_recovery_cones() -> None:
    """Animation 2: Lipschitz cones U, L tightening and terminal error sign certification (E4)."""
    apply_dark_style()
    certifier = FixedFeatureCertifier(lam=0.5, dps=35)
    alpha = 0.5
    weights = certifier.fit_weights(alpha)
    t_dense = np.linspace(0.0, 1.0, 600)
    r_dense = certifier.residual_profile(t_dense, alpha, weights)
    dr_dense = np.abs(np.gradient(r_dense, t_dense))

    cell_levels = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    results = []
    for n in cell_levels:
        nodes = np.linspace(0.0, 1.0, n + 1)
        vals = certifier.residual_profile(nodes, alpha, weights)
        # Cellwise slope bound from dense derivative + small safety margin
        slopes = np.array(
            [
                float(np.max(dr_dense[(t_dense >= nodes[j]) & (t_dense <= nodes[j + 1])])) * 1.02
                for j in range(n)
            ]
        )
        lo_c, hi_c = lipschitz_cones(nodes, vals, slopes, t_dense)
        cert = certifier.certify(alpha, weights, cells=n)
        results.append((n, nodes, vals, lo_c, hi_c, cert))

    # Build smooth frame timeline with holds at each refinement stage
    timeline = []
    for idx in range(len(results)):
        hold = 7 if idx < len(results) - 1 else 18
        timeline.extend([idx] * hold)

    with tempfile.TemporaryDirectory() as tmp:
        fdir = Path(tmp)
        for fi, idx in enumerate(timeline):
            n, nodes, vals, lo_c, hi_c, cert = results[idx]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), dpi=120, gridspec_kw={"width_ratios": [1.28, 1.0]})
            fig.subplots_adjust(left=0.08, right=0.97, top=0.75, bottom=0.13, wspace=0.28)

            signed_ok = cert.sign_certified
            status_txt = "SIGN CERTIFIED: e(1) < 0" if signed_ok else "Enclosing e(1) — refining mesh..."
            status_col = EMERALD if signed_ok else AMBER

            fig.suptitle(
                r"Optimal-Recovery Lipschitz Cones & Certified Error Enclosure ($\alpha = 0.5, \lambda = 0.5$)",
                fontsize=12.0,
                fontweight="bold",
                color="#F8FAFC",
                y=0.968,
            )
            fig.text(
                0.5,
                0.870,
                f"Validation Cells: n = {n:3d}    •    Width: {(cert.width)*1e4:.3f} × 10⁻⁴    •    {status_txt}",
                ha="center",
                fontsize=9.1,
                fontweight="bold",
                color=status_col,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F223D", edgecolor=status_col, lw=1.1),
            )

            # Left panel: residual + tightening Lipschitz cones
            ax1.axhline(0.0, color="#475569", lw=0.9, ls="--")
            ax1.fill_between(t_dense, lo_c * 1e4, hi_c * 1e4, color=CYAN, alpha=0.22, label=r"feasible band $[L(s), U(s)]$")
            ax1.plot(t_dense, hi_c * 1e4, color=AMBER, lw=1.35, alpha=0.9, label=r"upper cone $U(s)$")
            ax1.plot(t_dense, lo_c * 1e4, color=EMERALD, lw=1.35, alpha=0.9, label=r"lower cone $L(s)$")
            ax1.plot(t_dense, r_dense * 1e4, color="#F8FAFC", lw=2.0, label=r"exact residual $r(s)$")
            if n <= 32:
                ax1.scatter(nodes, vals * 1e4, color=CYAN, s=18, zorder=5)
            ax1.set(
                xlim=(0.0, 1.0),
                ylim=(-10.0, 13.8),
                xlabel=r"time $s$",
                ylabel=r"residual ($\times 10^{-4}$)",
                title=r"(a) Lipschitz cones tightening around $r(s)$",
            )
            ax1.grid(True)
            ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="#0B1324", edgecolor="#1E2D4A", fontsize=7.3)

            # Right panel: certified interval [J_1(L), J_1(U)] vs unsigned B_inf across refinements
            ns_so_far = [results[k][0] for k in range(idx + 1)]
            lows = [results[k][5].lower * 1e4 for k in range(idx + 1)]
            highs = [results[k][5].upper * 1e4 for k in range(idx + 1)]
            binf = [results[k][5].uniform_abs_bound * 1e4 for k in range(idx + 1)]
            etrue = cert.terminal_error * 1e4

            ax2.axhline(0.0, color=CORAL, lw=1.2, ls="--", alpha=0.85, label="zero line")
            ax2.axhline(etrue, color="#F8FAFC", lw=1.4, ls=":", label=rf"true $e(1) = {etrue:.3f}\times 10^{{-4}}$")
            ax2.fill_between(ns_so_far, [-b for b in binf], binf, color=CORAL, alpha=0.10, label=r"unsigned $[-B_\infty, B_\infty]$")
            ax2.fill_between(ns_so_far, lows, highs, color=EMERALD if signed_ok else CYAN, alpha=0.35, label=r"certified $[J_1(L), J_1(U)]$")
            ax2.plot(ns_so_far, lows, "o-", color=EMERALD if signed_ok else CYAN, ms=3.5, lw=1.6)
            ax2.plot(ns_so_far, highs, "o-", color=EMERALD if signed_ok else CYAN, ms=3.5, lw=1.6)
            ax2.set_xscale("log", base=2)
            ax2.set(
                xlim=(3.5, 160),
                ylim=(-22, 22),
                xticks=[4, 8, 16, 32, 64, 128],
                xticklabels=["4", "8", "16", "32", "64", "128"],
                xlabel="validation cells $n$",
                ylabel=r"terminal error ($\times 10^{-4}$)",
                title=r"(b) Certified enclosure of $e(1)$",
            )
            ax2.grid(True)
            ax2.legend(loc="upper right", frameon=True, facecolor="#0B1324", edgecolor="#1E2D4A", fontsize=7.4)

            fig.savefig(fdir / f"frame_{fi:04d}.png", dpi=120)
            plt.close(fig)
        encode_media(fdir, "optimal_recovery_cones", fps=14)


def anim_3_l1_zeta_convergence() -> None:
    """Animation 3: Piecewise-linear quadratic interpolation error & c_n -> c*_alpha = -zeta(alpha-1)/Gamma(2-alpha)."""
    apply_dark_style()
    alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
    colors = [CYAN, EMERALD, AMBER, CORAL, LAVENDER]
    cstars = {a: l1_sharp_constant(a) for a in alphas}

    ns_grid = np.unique(np.round(np.logspace(0, 3.3, 48)).astype(int))
    cn_curves = {a: np.array([l1_cn(a, int(n)) for n in ns_grid]) for a in alphas}

    t_fine = np.linspace(0.0, 1.0, 500)
    v_fine = t_fine ** 2

    n_frames = len(ns_grid) + 12
    with tempfile.TemporaryDirectory() as tmp:
        fdir = Path(tmp)
        for fi in range(n_frames):
            k = min(fi, len(ns_grid) - 1)
            n_curr = int(ns_grid[k])
            # Map n_curr smoothly into visual mesh size N_vis in [2..16] for left panel
            n_vis = max(2, min(16, int(round(2 + 14 * (k / max(len(ns_grid) - 1, 1))))))
            nodes = np.linspace(0.0, 1.0, n_vis + 1)
            pi_v = np.interp(t_fine, nodes, nodes ** 2)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), dpi=120)
            fig.subplots_adjust(left=0.075, right=0.97, top=0.75, bottom=0.13, wspace=0.25)

            fig.suptitle(
                r"Sharp L1 Caputo Constant: $c_n \uparrow c^*_\alpha = -\zeta(\alpha - 1)/\Gamma(2 - \alpha)$",
                fontsize=12.2,
                fontweight="bold",
                color="#F8FAFC",
                y=0.968,
            )
            fig.text(
                0.5,
                0.870,
                rf"Step $n = {n_curr}$    •    $\alpha = 0.5$: $c_n = {cn_curves[0.5][k]:.5f}$ vs $c^*_{{0.5}} = {cstars[0.5]:.5f}$ ({100*cn_curves[0.5][k]/cstars[0.5]:.1f}% of limit)",
                ha="center",
                fontsize=9.0,
                color=AMBER,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F223D", edgecolor="#1E3A5F", lw=1.0),
            )

            # Left panel: v(t) = t^2 and Pi_h v with highlighted error bubbles
            ax1.fill_between(t_fine, v_fine, pi_v, color=AMBER, alpha=0.32, label=r"positive cell defect $\Pi_h v - v$")
            ax1.plot(t_fine, v_fine, color=CYAN, lw=2.3, label=r"extremal $v(t) = t^2$")
            ax1.plot(t_fine, pi_v, "--", color=AMBER, lw=1.7, label=rf"interpolant $\Pi_h v$ ($N={n_vis}$)")
            ax1.scatter(nodes, nodes ** 2, color="#F8FAFC", s=18, zorder=5)
            ax1.set(xlim=(0.0, 1.0), ylim=(-0.03, 1.06), xlabel=r"$t$", ylabel=r"$v(t)$", title=r"(a) Exact quadratic extremal ($v'' \equiv 2$)")
            ax1.grid(True)
            ax1.legend(loc="upper left", frameon=True, facecolor="#0B1324", edgecolor="#1E2D4A", fontsize=7.8)

            # Right panel: c_n climbing toward c*_alpha
            for a, col in zip(alphas, colors):
                ax2.axhline(cstars[a], color=col, ls=":", lw=1.0, alpha=0.55)
                ax2.semilogx(ns_grid[: k + 1], cn_curves[a][: k + 1], color=col, lw=2.2, label=rf"$\alpha={a}$ ($c^*={cstars[a]:.3f}$)")
                ax2.scatter([n_curr], [cn_curves[a][k]], color=col, s=34, edgecolor="#F8FAFC", lw=0.8, zorder=5)

            ax2.set(
                xlim=(1, 2500),
                ylim=(0.0, 0.59),
                xlabel=r"step index $n$",
                ylabel=r"sharp constant $c_n$",
                title=r"(b) Monotone convergence $c_n \uparrow c^*_\alpha$",
            )
            ax2.grid(True)
            ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="#0B1324", edgecolor="#1E2D4A", fontsize=7.1)

            fig.savefig(fdir / f"frame_{fi:04d}.png", dpi=120)
            plt.close(fig)
        encode_media(fdir, "l1_zeta_convergence", fps=16)


def anim_4_fpinn_certification() -> None:
    """Animation 4: Live fPINN error certification on nonlinear dissipative P4 & space-time diffusion."""
    apply_dark_style()
    scalar = json.load(open(DATA_DIR / "fpinn_scalar.json"))["results"]
    st_data = json.load(open(DATA_DIR / "fpinn_spacetime.json"))

    p4 = [o for o in scalar if o["problem"] == "P4" and o["alpha"] == 0.5][0]["series"]
    st = [o for o in st_data if o["alpha"] == 0.5 and o["beta"] == 1.5][0]["series"]

    t4 = np.array(p4["t"])[1:]
    e4 = np.abs(np.array(p4["e"])[1:])
    bc4 = np.array(p4["Bconv"])[1:]
    bs4 = np.array(p4["Bsup"])[1:]
    ygd4 = np.array(p4["Bygd"])[1:]

    tst = np.array(st["t"])[1:]
    est = np.array(st["e"])[1:]
    bsplit = np.array(st["Bsplit"])[1:]
    bmu1 = np.array(st["Bmu1"])[1:]
    bmu0 = np.array(st["Bmu0"])[1:]

    n_steps = 44
    idxs4 = np.linspace(3, len(t4) - 1, n_steps).astype(int)
    idxst = np.linspace(3, len(tst) - 1, n_steps).astype(int)

    timeline = list(range(n_steps)) + [n_steps - 1] * 14
    with tempfile.TemporaryDirectory() as tmp:
        fdir = Path(tmp)
        for fi, k in enumerate(timeline):
            i4 = idxs4[k]
            ist = idxst[k]
            t_now = t4[i4]
            eta_p4 = bc4[i4] / max(e4[i4], 1e-16)
            eta_st = bsplit[ist] / max(est[ist], 1e-16)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), dpi=120)
            fig.subplots_adjust(left=0.08, right=0.97, top=0.75, bottom=0.13, wspace=0.25)

            fig.suptitle(
                r"fPINN Error Trajectories: One-Sided Dissipative & Spectral Split Bounds",
                fontsize=12.0,
                fontweight="bold",
                color="#F8FAFC",
                y=0.968,
            )
            fig.text(
                0.5,
                0.870,
                rf"$t = {t_now:.2f}$    •    P4 Efficiency $\eta(t) = {eta_p4:.2f}$ (vs $B_{{\rm YGD}}/|e| \approx {ygd4[i4]/max(e4[i4],1e-16):.1e}$)    •    Space–Time Split $\eta_{{\rm split}}(t) = {eta_st:.2f}$",
                ha="center",
                fontsize=8.7,
                color=EMERALD,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F223D", edgecolor="#1E3A5F", lw=1.0),
            )

            # Left panel: Dissipative cubic P4
            ax1.semilogy(t4[: i4 + 1], ygd4[: i4 + 1], ":", color=CORAL, lw=2.0, label=r"$B_{\rm YGD}$ (classical Grönwall)")
            ax1.semilogy(t4[: i4 + 1], bs4[: i4 + 1], "-.", color=AMBER, lw=1.7, label=r"$\mathcal{B}_{\rm sup}$")
            ax1.semilogy(t4[: i4 + 1], bc4[: i4 + 1], "--", color=CYAN, lw=2.2, label=r"$\mathcal{B}_{\rm conv}$ (one-sided $\mu=1$)")
            ax1.semilogy(t4[: i4 + 1], e4[: i4 + 1], color="#F8FAFC", lw=2.1, label=r"true error $|e(t)|$")
            ax1.scatter([t4[i4]], [e4[i4]], color="#F8FAFC", s=26, zorder=6)
            ax1.scatter([t4[i4]], [bc4[i4]], color=CYAN, s=26, zorder=6)
            ax1.set(
                xlim=(0.0, 1.03),
                ylim=(2e-6, 1e6),
                xlabel=r"time $t$",
                ylabel="error / bound",
                title=r"(a) Dissipative cubic P4 ($\alpha=0.5, \mu=1$)",
            )
            ax1.grid(True)
            ax1.legend(loc="upper left", frameon=True, facecolor="#0B1324", edgecolor="#1E2D4A", fontsize=7.4)

            # Right panel: Space-time fractional diffusion
            ax2.semilogy(tst[: ist + 1], bmu0[: ist + 1], ":", color=CORAL, lw=1.8, label=r"$\mu = 0$ (no dissipation)")
            ax2.semilogy(tst[: ist + 1], bmu1[: ist + 1], "--", color=CYAN, lw=1.8, label=r"$\mu_1 = 1$ (spectral)")
            ax2.semilogy(tst[: ist + 1], bsplit[: ist + 1], "-", color=EMERALD, lw=2.2, label=r"split spectrum ($\mu_2 = 2^\beta$)")
            ax2.semilogy(tst[: ist + 1], est[: ist + 1], color="#F8FAFC", lw=2.1, label=r"true $\|e(t)\|_{L^2(0,\pi)}$")
            ax2.scatter([tst[ist]], [est[ist]], color="#F8FAFC", s=26, zorder=6)
            ax2.scatter([tst[ist]], [bsplit[ist]], color=EMERALD, s=26, zorder=6)
            ax2.set(
                xlim=(0.0, 1.03),
                ylim=(8e-5, 6e-3),
                xlabel=r"time $t$",
                ylabel=r"$L^2(0,\pi)$ error / bound",
                title=r"(b) Space–time diffusion ($\alpha=0.5, \beta=1.5$)",
            )
            ax2.grid(True)
            ax2.legend(loc="lower right", frameon=True, facecolor="#0B1324", edgecolor="#1E2D4A", fontsize=7.4)

            fig.savefig(fdir / f"frame_{fi:04d}.png", dpi=120)
            plt.close(fig)
        encode_media(fdir, "fpinn_certification", fps=16)


def generate_showcase_figures() -> None:
    """Render 6 crisp 240-DPI publication figures for README gallery and docs."""
    apply_light_pub_style()
    pal = ["#0284C7", "#D97706", "#059669", "#E11D48", "#7C3AED"]

    # 1. Mittag-Leffler & P_{-1} bracket ratio
    alphas = [0.25, 0.5, 0.75, 0.9]
    xs = np.logspace(-3, 2.5, 110)
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    for a, col in zip(alphas, pal):
        ev = ml_neg_spectral(a, xs, dps=24)
        lo, hi = simon_bounds(a, xs)
        axs[0].semilogx(xs, (ev - lo) / (hi - lo), color=col, label=rf"$\alpha={a}$")
        t_star = (gamma(1 + a) - 1.0 / gamma(1 - a)) ** (1.0 / a)
        t = np.sort(np.unique(np.append(np.logspace(-6, 3, 200), t_star)))
        plo, phi = P_rational_bounds(a, 1.0, t)
        axs[1].semilogx(t, phi / plo, color=col, label=rf"$\alpha={a}$")
        axs[1].plot(t_star, P_ratio_bound(a), "o", ms=5, color=col, mec="white", mew=0.8)
    axs[0].set(xlabel=r"$x$", ylabel=r"$(E_\alpha(-x)-\ell_\alpha)/(u_\alpha-\ell_\alpha)$", title=r"(a) Position of $E_\alpha(-x)$ in Simon's bracket")
    axs[1].set(xlabel=r"$t$", ylabel=r"$\overline{P}(t)/\underline{P}(t)$", title=r"(b) Bracket ratio for $P_{-1}(t)$ & exact peaks")
    for ax in axs:
        ax.grid(True, alpha=0.5)
        ax.legend(frameon=False)
    fig.savefig(FIG_DIR / "ml_bounds.png", dpi=240)
    plt.close(fig)

    # 2. L1 sharp constant convergence
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    ns = np.unique(np.logspace(0, 4, 45).astype(int))
    for a, col in zip([0.1, 0.3, 0.5, 0.7, 0.9], pal):
        cstar = l1_sharp_constant(a)
        axs[0].semilogx(ns, [l1_cn(a, int(n)) / cstar for n in ns], color=col, label=rf"$\alpha={a}$")
    axs[0].axhline(1.0, color="#64748B", ls="--", lw=0.9)
    axs[0].set(xlabel=r"$n$", ylabel=r"$c_n / c^*_\alpha$", title=r"(a) Convergence $c_n \uparrow c^*_\alpha = -\zeta(\alpha-1)/\Gamma(2-\alpha)$")
    a_grid = np.linspace(0.02, 0.99, 120)
    c_curve = [l1_sharp_constant(float(a)) for a in a_grid]
    axs[1].plot(a_grid, c_curve, color="#0284C7", lw=2.2, label=r"$c^*_\alpha = -\zeta(\alpha-1)/\Gamma(2-\alpha)$")
    axs[1].scatter([0.0, 1.0], [1 / 12, 0.5], color="#E11D48", s=38, zorder=5)
    axs[1].annotate(r"$\alpha \to 0^+: 1/12$", xy=(0.0, 1 / 12), xytext=(0.14, 0.08), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#475569"))
    axs[1].annotate(r"$\alpha \to 1^-: 1/2$", xy=(1.0, 0.5), xytext=(0.66, 0.45), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#475569"))
    axs[1].set(xlabel=r"fractional order $\alpha$", ylabel=r"$c^*_\alpha$", title=r"(b) Exact optimal constant across $\alpha \in (0, 1)$")
    for ax in axs:
        ax.grid(True, alpha=0.5)
        ax.legend(frameon=False)
    fig.savefig(FIG_DIR / "l1_sharp.png", dpi=240)
    plt.close(fig)

    # 3. Optimal-recovery radius & Lp threshold
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    ns_r = 2 ** np.arange(1, 12)
    for a, ls in zip([0.3, 0.5, 0.7, 0.9], ["-", "--", "-.", ":"]):
        for lam, col in zip([-1.0, 0.0, 0.5], ["#0284C7", "#D97706", "#059669"]):
            rat = [zero_data_radius(a, lam, np.linspace(0, 1, n + 1), 1.0) * n / (float(P(a, lam, 1.0)) / 4.0) for n in ns_r]
            axs[0].semilogx(ns_r, rat, ls=ls, color=col, label=(rf"$\lambda={lam:g}$" if a == 0.3 else None))
    axs[0].axhline(1.0, color="#64748B", lw=0.8)
    leg1 = axs[0].legend(frameon=False, loc="lower right")
    axs[0].add_artist(leg1)
    handles = [Line2D([0], [0], color="#334155", ls=ls, label=rf"$\alpha={a}$") for a, ls in zip([0.3, 0.5, 0.7, 0.9], ["-", "--", "-.", ":"])]
    axs[0].legend(handles=handles, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.46))
    axs[0].set(xlabel=r"$n$", ylabel=r"$4nR_n / (MTP_\lambda(T))$", title="(a) Zero-data optimal-recovery radius")
    axs[0].grid(True, alpha=0.5)

    caps = np.logspace(0, 8, 30)
    for a, col in zip([0.3, 0.5, 0.7], ["#0284C7", "#D97706", "#059669"]):
        for p, ls in zip([2, 4], ["-", "--"]):
            q = p / (p - 1.0)
            vals = []
            for cap in caps:
                x0 = min((cap * gamma(a)) ** (1.0 / (a - 1.0)), 1.0)
                def A_int(e):
                    k = e * (a - 1.0) + 1.0
                    return gamma(a) ** (-e) * ((1.0 - x0 ** k) / k if abs(k) > 1e-12 else -math.log(x0))
                num = cap ** (q - 1.0) * x0 ** a / gamma(a + 1.0) + A_int(q)
                nrm = (cap ** q * x0 + A_int(q)) ** (1.0 / p)
                vals.append(num / nrm)
            axs[1].loglog(caps, vals, ls=ls, color=col, label=rf"$\alpha={a},\,p={p}$")
    axs[1].set(xlabel="truncation level $c$", ylabel=r"$|e(1)| / \|r\|_{L^p}$", title=r"(b) $L^p$ threshold ($p > 1/\alpha$)")
    axs[1].grid(True, alpha=0.5)
    axs[1].legend(frameon=False)
    fig.savefig(FIG_DIR / "radius_lp.png", dpi=240)
    plt.close(fig)

    # 4. Scalar fPINN benchmark (P1-P5, alpha = 0.5)
    S = json.load(open(DATA_DIR / "fpinn_scalar.json"))
    res, desc = S["results"], S["desc"]
    fig, axs = plt.subplots(2, 3, figsize=(10.0, 5.4), layout="constrained")
    for ax, name in zip(axs.ravel(), ["P1", "P2", "P3", "P4", "P5"]):
        o = [x for x in res if x["problem"] == name and x["alpha"] == 0.5][0]
        s = o["series"]
        t = np.array(s["t"])[1:]
        ax.semilogy(t, np.abs(s["e"])[1:], "k-", lw=1.7, label=r"$|e(t)|$")
        ax.semilogy(t, np.array(s["Bconv"])[1:], "--", color="#0284C7", lw=1.7, label=r"$\mathcal{B}_{\rm conv}$")
        ax.semilogy(t, np.array(s["Bsup"])[1:], "-.", color="#D97706", lw=1.5, label=r"$\mathcal{B}_{\rm sup}$")
        if name in ("P1", "P2", "P5"):
            ax.semilogy(t, np.array(s["Bygd"])[1:], ":", color="#E11D48", lw=1.5, label=r"$B_{\rm YGD}$")
        ax.set_title(name + ": " + desc[name].replace(r"\frac12", r"\frac{1}{2}"), fontsize=8.8)
        ax.set_xlabel(r"$t$")
        ax.grid(True, alpha=0.45)
    h, l = axs[0, 0].get_legend_handles_labels()
    axs[1, 2].axis("off")
    axs[1, 2].legend(h, l, frameon=False, loc="center", fontsize=10.5)
    fig.savefig(FIG_DIR / "fpinn_scalar.png", dpi=240)
    plt.close(fig)

    # 5. Space-time fractional diffusion (2x2)
    ST = json.load(open(DATA_DIR / "fpinn_spacetime.json"))
    fig, axs = plt.subplots(2, 2, figsize=(9.2, 5.6), layout="constrained")
    for o, ax in zip(ST, axs.ravel()):
        s = o["series"]
        t = np.array(s["t"])[1:]
        ax.semilogy(t, np.array(s["e"])[1:], "k-", lw=1.8, label=r"$\|e(t)\|_{L^2}$")
        ax.semilogy(t, np.array(s["Bsplit"])[1:], "-", color="#059669", lw=1.8, label="split spectrum")
        ax.semilogy(t, np.array(s["Bmu1"])[1:], "--", color="#0284C7", lw=1.6, label=r"$\mu_1 = 1$")
        ax.semilogy(t, np.array(s["Bmu0"])[1:], ":", color="#E11D48", lw=1.6, label=r"$\mu = 0$")
        ax.set(title=rf"$\alpha = {o['alpha']},\ \beta = {o['beta']}$", xlabel=r"$t$", ylabel=r"$L^2(0,\pi)$ norm")
        ax.grid(True, alpha=0.45)
    axs[0, 0].legend(frameon=False, fontsize=8.5)
    fig.savefig(FIG_DIR / "fpinn_spacetime.png", dpi=240)
    plt.close(fig)

    # 6. Interval-arithmetic certificate overview
    certifier = FixedFeatureCertifier(lam=0.5, dps=35)
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    t_dense = np.linspace(0.0, 1.0, 600)
    counts = (8, 16, 32, 64, 128)
    for a, col in zip((0.25, 0.5, 0.75), ["#0284C7", "#D97706", "#059669"]):
        w = certifier.fit_weights(a)
        axs[0].plot(t_dense, certifier.residual_profile(t_dense, a, w) * 1e4, color=col, label=rf"$\alpha={a}$")
        widths = [certifier.certify(a, w, n).width * 1e4 for n in counts]
        axs[1].loglog(counts, widths, "o-", color=col, ms=4.5, label=rf"$\alpha={a}$")
    axs[0].axhline(0.0, color="#64748B", lw=0.8)
    axs[0].set(xlabel="time $t$", ylabel=r"signed residual ($\times 10^{-4}$)", title="(a) Fixed-feature fPINN residual profiles")
    axs[1].set(xlabel="validation cells $n$", ylabel=r"interval width ($\times 10^{-4}$)", xticks=counts, xticklabels=list(map(str, counts)), title=r"(b) Certified enclosure width $\mathcal{O}(n^{-1})$")
    for ax in axs:
        ax.grid(True, alpha=0.5)
        ax.legend(frameon=False)
    fig.savefig(FIG_DIR / "interval_certificate.png", dpi=240)
    plt.close(fig)
    print(f"Generated 6 high-DPI showcase figures in {FIG_DIR}")


def main() -> None:
    anim_1_ml_simon_sweep()
    anim_2_optimal_recovery_cones()
    anim_3_l1_zeta_convergence()
    anim_4_fpinn_certification()
    generate_showcase_figures()


if __name__ == "__main__":
    main()
