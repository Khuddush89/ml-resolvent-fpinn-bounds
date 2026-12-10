"""Generate animated SVG hero banner, motion section headers, and wave divider for GitHub README."""

from __future__ import annotations

import html
from pathlib import Path
import numpy as np
from scipy.special import gamma
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ml_resolvent import ml_neg_spectral, simon_bounds

OUT = ROOT / "assets" / "headers"
OUT.mkdir(parents=True, exist_ok=True)


def _polyline(xs: np.ndarray, ys: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> str:
    px = x0 + (xs - xs.min()) / (xs.max() - xs.min()) * (x1 - x0)
    py = y1 - (ys - 0.0) / 1.05 * (y1 - y0)
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(px, py))


def build_hero_svg() -> str:
    # Compute real Mittag-Leffler & Simon envelope curves for the right-side animated backdrop
    lx = np.linspace(-1.6, 1.8, 90)
    xs = 10.0 ** lx
    ev = ml_neg_spectral(0.5, xs)
    lo, hi = simon_bounds(0.5, xs)

    x0, x1, y0, y1 = 700.0, 1155.0, 52.0, 260.0
    pts_ev = _polyline(lx, ev, x0, x1, y0, y1)
    pts_hi = _polyline(lx, hi, x0, x1, y0, y1)
    pts_lo = _polyline(lx, lo, x0, x1, y0, y1)
    # Shaded polygon between upper and lower Simon bounds
    px = x0 + (lx - lx.min()) / (lx.max() - lx.min()) * (x1 - x0)
    py_hi = y1 - hi / 1.05 * (y1 - y0)
    py_lo = y1 - lo / 1.05 * (y1 - y0)
    poly_env = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(px, py_hi)) + " " + " ".join(
        f"{x:.1f},{y:.1f}" for x, y in zip(px[::-1], py_lo[::-1])
    )

    # Also compute a second curve for alpha = 0.75
    ev2 = ml_neg_spectral(0.75, xs)
    pts_ev2 = _polyline(lx, ev2, x0, x1, y0, y1)

    grid_lines = []
    for gx in range(0, 1201, 48):
        grid_lines.append(f'<line x1="{gx}" y1="0" x2="{gx}" y2="320" stroke="#38BDF8" stroke-opacity="0.045" stroke-width="1"/>')
    for gy in range(0, 321, 40):
        grid_lines.append(f'<line x1="0" y1="{gy}" x2="1200" y2="{gy}" stroke="#38BDF8" stroke-opacity="0.045" stroke-width="1"/>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 320" width="1200" height="320" role="img" aria-label="ml-resolvent-fpinn-bounds hero banner">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#070D19"/>
      <stop offset="55%" stop-color="#0E1A30"/>
      <stop offset="100%" stop-color="#11223E"/>
    </linearGradient>
    <linearGradient id="accentBar" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="50%" stop-color="#10B981"/>
      <stop offset="100%" stop-color="#F59E0B"/>
    </linearGradient>
    <linearGradient id="envFill" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="#10B981" stop-opacity="0.06"/>
    </linearGradient>
    <radialGradient id="glowCyan" cx="76%" cy="46%" r="36%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#38BDF8" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glowAmber" cx="20%" cy="22%" r="38%">
      <stop offset="0%" stop-color="#F59E0B" stop-opacity="0.11"/>
      <stop offset="100%" stop-color="#F59E0B" stop-opacity="0"/>
    </radialGradient>
    <filter id="softGlow" x="-20%" y="-20%" width="140%" height="140%">
      <feGaussianBlur stdDeviation="3.2" result="blur"/>
      <feMerge>
        <feMergeNode in="blur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
    <clipPath id="cardClip">
      <rect x="0" y="0" width="1200" height="320" rx="18"/>
    </clipPath>
    <style>
      .title {{ font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; font-weight: 800; fill: #F8FAFC; letter-spacing: -0.6px; }}
      .sub {{ font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif; font-weight: 400; fill: #94A3B8; }}
      .tag {{ font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace; font-size: 12.5px; font-weight: 600; fill: #E2E8F0; }}
      .mathlabel {{ font-family: 'SFMono-Regular', Consolas, Menlo, monospace; font-size: 11px; fill: #7DD3FC; opacity: 0.85; }}
      .flow-line {{ stroke-dasharray: 12 8; animation: dashFlow 3.4s linear infinite; }}
      .pulse-curve {{ animation: breathe 4.6s ease-in-out infinite; }}
      .scan-bar {{ animation: slideAccent 5.2s ease-in-out infinite; }}
      .dot-orb {{ animation: pulseOrb 2.8s ease-in-out infinite; }}
      .fade-in {{ animation: fadeSlide 1.1s ease-out both; }}
      @keyframes dashFlow {{
        from {{ stroke-dashoffset: 40; }}
        to {{ stroke-dashoffset: 0; }}
      }}
      @keyframes breathe {{
        0%, 100% {{ opacity: 0.92; }}
        50% {{ opacity: 0.48; }}
      }}
      @keyframes slideAccent {{
        0%, 100% {{ transform: translateX(0px); opacity: 0.95; }}
        50% {{ transform: translateX(46px); opacity: 0.72; }}
      }}
      @keyframes pulseOrb {{
        0%, 100% {{ r: 4.5; opacity: 1; }}
        50% {{ r: 7.2; opacity: 0.55; }}
      }}
      @keyframes fadeSlide {{
        from {{ opacity: 0; transform: translateY(8px); }}
        to {{ opacity: 1; transform: translateY(0); }}
      }}
    </style>
  </defs>

  <g clip-path="url(#cardClip)">
    <rect width="1200" height="320" fill="url(#bgGrad)"/>
    <rect width="1200" height="320" fill="url(#glowCyan)"/>
    <rect width="1200" height="320" fill="url(#glowAmber)"/>
    {"".join(grid_lines)}

    <!-- Top accent bar -->
    <rect x="0" y="0" width="1200" height="4" fill="url(#accentBar)"/>

    <!-- Right-side real mathematical plot panel -->
    <rect x="682" y="34" width="488" height="252" rx="14" fill="#08101F" fill-opacity="0.72" stroke="#1E3A5F" stroke-width="1.2"/>
    <line x1="700" y1="260" x2="1155" y2="260" stroke="#334155" stroke-width="1"/>
    <line x1="700" y1="52" x2="700" y2="260" stroke="#334155" stroke-width="1"/>

    <!-- Shaded Simon rational envelope -->
    <polygon points="{poly_env}" fill="url(#envFill)"/>
    <polyline points="{pts_hi}" fill="none" stroke="#F59E0B" stroke-width="1.8" class="flow-line" opacity="0.88"/>
    <polyline points="{pts_lo}" fill="none" stroke="#10B981" stroke-width="1.8" class="flow-line" opacity="0.88"/>
    <polyline points="{pts_ev2}" fill="none" stroke="#A78BFA" stroke-width="1.8" opacity="0.55" class="pulse-curve"/>
    <polyline points="{pts_ev}" fill="none" stroke="#38BDF8" stroke-width="3.0" filter="url(#softGlow)"/>

    <!-- Animated glowing focus node on curve -->
    <circle cx="912" cy="145" r="5" fill="#38BDF8" class="dot-orb" filter="url(#softGlow)"/>
    <circle cx="912" cy="145" r="2.5" fill="#F8FAFC"/>

    <!-- Math labels in visual panel -->
    <text x="714" y="64" class="mathlabel">u_α(x) = 1 / (1 + x / Γ(1+α))</text>
    <text x="955" y="136" class="mathlabel" style="fill:#F8FAFC;">E_α(−x)</text>
    <text x="714" y="248" class="mathlabel" style="fill:#6EE7B7;">ℓ_α(x) = 1 / (1 + Γ(1−α) x)</text>
    <text x="1032" y="275" class="mathlabel" style="fill:#94A3B8;font-size:10px;">log₁₀(x) ∈ [−1.6, 1.8]</text>

    <!-- Left-side hero title & metadata -->
    <g class="fade-in">
      <rect x="46" y="42" width="246" height="26" rx="13" fill="#0F2544" stroke="#38BDF8" stroke-opacity="0.45" stroke-width="1"/>
      <circle cx="62" cy="55" r="4" fill="#10B981"/>
      <text x="74" y="59" class="tag" style="fill:#7DD3FC;font-size:11.5px;">FRACTIONAL ANALYSIS · fPINNs</text>

      <text x="46" y="116" class="title" font-size="40">ml-resolvent-fpinn-bounds</text>

      <rect x="46" y="132" width="160" height="3.5" rx="2" fill="url(#accentBar)" class="scan-bar"/>

      <text x="46" y="166" class="sub" font-size="16.5">Sharp Mittag–Leffler resolvent inequalities, optimal ζ-constants</text>
      <text x="46" y="190" class="sub" font-size="16.5">for the L1 scheme, and certified error bounds for fractional PINNs.</text>

      <!-- Pill badges -->
      <g transform="translate(46, 222)">
        <rect x="0" y="0" width="128" height="30" rx="8" fill="#10203A" stroke="#38BDF8" stroke-opacity="0.45"/>
        <text x="14" y="19.5" class="tag" style="fill:#7DD3FC;">K_λ(x) &gt; 0</text>

        <rect x="140" y="0" width="212" height="30" rx="8" fill="#10203A" stroke="#10B981" stroke-opacity="0.45"/>
        <text x="154" y="19.5" class="tag" style="fill:#6EE7B7;">c*_α = −ζ(α−1)/Γ(2−α)</text>

        <rect x="364" y="0" width="112" height="30" rx="8" fill="#10203A" stroke="#F59E0B" stroke-opacity="0.45"/>
        <text x="378" y="19.5" class="tag" style="fill:#FCD34D;">p &gt; 1/α</text>

        <rect x="488" y="0" width="126" height="30" rx="8" fill="#10203A" stroke="#A78BFA" stroke-opacity="0.45"/>
        <text x="502" y="19.5" class="tag" style="fill:#DDD6FE;">mpmath.iv</text>
      </g>

      <text x="46" y="282" class="sub" font-size="12.5" style="fill:#64748B;">Mahammad Khuddush · Python 3.10+ · MIT License · Reproducible Research Suite</text>
    </g>
  </g>
</svg>
"""


def build_section_header(index: str, title: str, subtitle: str, accent: str, accent2: str) -> str:
    title_esc = html.escape(title, quote=True)
    subtitle_esc = html.escape(subtitle, quote=True)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 66" width="960" height="66" role="img" aria-label="{title_esc}">
  <defs>
    <linearGradient id="bg_{index}" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0B1324"/>
      <stop offset="70%" stop-color="#111F38"/>
      <stop offset="100%" stop-color="#0B1324"/>
    </linearGradient>
    <linearGradient id="line_{index}" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="{accent}"/>
      <stop offset="55%" stop-color="{accent2}"/>
      <stop offset="100%" stop-color="{accent}" stop-opacity="0"/>
    </linearGradient>
    <style>
      .idx {{ font-family: 'SFMono-Regular', Consolas, Menlo, monospace; font-size: 13px; font-weight: 700; fill: {accent}; }}
      .ttl {{ font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Arial, sans-serif; font-size: 19px; font-weight: 700; fill: #F8FAFC; }}
      .sbt {{ font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Arial, sans-serif; font-size: 12px; fill: #94A3B8; }}
      .beam {{ animation: sweep_{index} 4.2s ease-in-out infinite; }}
      .wave {{ stroke-dasharray: 8 5; animation: waveMove_{index} 2.6s linear infinite; }}
      @keyframes sweep_{index} {{
        0%, 100% {{ transform: translateX(0px); opacity: 0.9; }}
        50% {{ transform: translateX(28px); opacity: 0.45; }}
      }}
      @keyframes waveMove_{index} {{
        from {{ stroke-dashoffset: 26; }}
        to {{ stroke-dashoffset: 0; }}
      }}
    </style>
  </defs>
  <rect x="1" y="1" width="958" height="64" rx="12" fill="url(#bg_{index})" stroke="#1E293B" stroke-width="1.2"/>
  <rect x="1" y="12" width="4" height="42" rx="2" fill="{accent}"/>
  <rect x="18" y="17" width="38" height="32" rx="8" fill="{accent}" fill-opacity="0.14" stroke="{accent}" stroke-opacity="0.45"/>
  <text x="37" y="37.5" text-anchor="middle" class="idx">{index}</text>
  <text x="72" y="33" class="ttl">{title_esc}</text>
  <text x="72" y="51" class="sbt">{subtitle_esc}</text>
  <rect x="72" y="59" width="320" height="2.5" rx="1.2" fill="url(#line_{index})" class="beam"/>
  <path d="M 780 34 Q 805 16, 830 34 T 880 34 T 930 34" fill="none" stroke="{accent}" stroke-width="2" class="wave" opacity="0.72"/>
  <circle cx="930" cy="34" r="3.2" fill="{accent2}"/>
</svg>
"""


def build_divider() -> str:
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 18" width="960" height="18" role="presentation">
  <defs>
    <linearGradient id="divGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0"/>
      <stop offset="25%" stop-color="#38BDF8" stop-opacity="0.65"/>
      <stop offset="50%" stop-color="#10B981" stop-opacity="0.85"/>
      <stop offset="75%" stop-color="#F59E0B" stop-opacity="0.65"/>
      <stop offset="100%" stop-color="#F59E0B" stop-opacity="0"/>
    </linearGradient>
    <style>
      .flow { stroke-dasharray: 18 10; animation: divFlow 3.5s linear infinite; }
      @keyframes divFlow { from { stroke-dashoffset: 56; } to { stroke-dashoffset: 0; } }
    </style>
  </defs>
  <path d="M 20 9 Q 120 2, 220 9 T 420 9 T 620 9 T 820 9 T 940 9" fill="none" stroke="url(#divGrad)" stroke-width="2" class="flow"/>
</svg>
"""


def main() -> None:
    (OUT / "hero.svg").write_text(build_hero_svg(), encoding="utf-8")
    sections = [
        ("sec_theorems.svg", "01", "Sharp Inequalities & Best Constants", "Mittag–Leffler resolvents, Lp threshold p > 1/α, L1 ζ-constants, and one-sided comparison", "#38BDF8", "#10B981"),
        ("sec_animations.svg", "02", "Motion Studies & Animated Visualizations", "Real-data animations of rational envelopes, Lipschitz cones, L1 ζ-limits, and fPINN bounds", "#10B981", "#F59E0B"),
        ("sec_experiments.svg", "03", "Benchmarks, Interval Certificates & Diffusion", "Computer-assisted sign certification, scalar fPINNs (P1–P5), and space–time spectral bounds", "#F59E0B", "#F43F5E"),
        ("sec_usage.svg", "04", "Quickstart, Python API & Reproducibility", "Modular package installation, unit tests, and full benchmark pipeline", "#A78BFA", "#38BDF8"),
    ]
    for fname, idx, title, sub, c1, c2 in sections:
        (OUT / fname).write_text(build_section_header(idx, title, sub, c1, c2), encoding="utf-8")
    (OUT / "divider.svg").write_text(build_divider(), encoding="utf-8")
    print(f"Generated {len(sections) + 2} animated SVG headers in {OUT}")


if __name__ == "__main__":
    main()
