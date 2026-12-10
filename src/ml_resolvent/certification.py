"""Rigorous interval-arithmetic error certification for fixed-feature fractional networks."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from scipy.special import gamma
from mpmath import iv


@dataclass(frozen=True)
class CertificateResult:
    """Outward-rounded terminal error enclosure and unsigned baseline bound."""

    alpha: float
    cells: int
    lower: float
    upper: float
    terminal_error: float
    uniform_abs_bound: float

    @property
    def width(self) -> float:
        return self.upper - self.lower

    @property
    def sign_certified(self) -> bool:
        return self.upper < 0.0 or self.lower > 0.0


class FixedFeatureCertifier:
    """Computer-assisted interval-arithmetic certifier for the linear problem D^alpha u = (1/2) u + f."""

    def __init__(self, lam: float = 0.5, dps: int = 35):
        self.lam = lam
        self.dps = dps
        self.knots = np.arange(4) / 4.0
        self.degrees = (2, 3, 3, 3, 3)
        self.shifts = (0.0, *self.knots)

    def _action(self, k: int, z: np.ndarray, alpha: float) -> np.ndarray:
        return gamma(k + 1) / gamma(k + 1 - alpha) * (z ** (k - alpha)) - self.lam * (z ** k)

    def fit_weights(self, alpha: float) -> list[str]:
        """Train the fixed-feature basis by linear least squares at 32 cell midpoints."""
        t = (np.arange(32) + 0.5) / 32.0
        design = np.column_stack(
            [self._action(k, np.maximum(t - b, 0.0), alpha) for k, b in zip(self.degrees, self.shifts)]
        )
        forcing = self._action(2, t, alpha) + self._action(4, t, alpha)
        weights = np.linalg.lstsq(design, forcing, rcond=None)[0]
        return [f"{v:.10f}" for v in weights]

    def residual_profile(self, t: np.ndarray, alpha: float, weights: list[str]) -> np.ndarray:
        """Evaluate the exact analytical signed residual on a floating-point grid."""
        terms = self._terms(weights)
        return sum(
            float(v.mid) * self._action(k, np.maximum(t - b, 0.0), alpha) for v, k, b in terms
        )

    def _terms(self, weights: list[str]):
        iv.dps = self.dps
        I = iv.mpf
        return [
            (I(weights[0]) - 1, 2, 0),
            *[(I(w), 3, b) for w, b in zip(weights[1:], self.knots)],
            (I(-1), 4, 0),
        ]

    @staticmethod
    @lru_cache(maxsize=None)
    def _multiplier(k: int, alpha: float, dps: int):
        iv.dps = dps
        return iv.gamma(k + 1) / iv.gamma(k + 1 - iv.mpf(alpha))

    def _residual_iv(self, x, coeff, alpha: float, derivative: bool = False):
        I = iv.mpf
        total = I(0)
        for w, k, b in coeff:
            z = x - b
            z = I([max(I(0), z.a), max(I(0), z.b)])
            p = k - I(alpha)
            mult = self._multiplier(k, alpha, self.dps)
            if derivative:
                total += w * (mult * p * z ** (p - 1) - self.lam * k * z ** (k - 1))
            else:
                total += w * (mult * z ** p - self.lam * z ** k)
        return total

    @staticmethod
    @lru_cache(maxsize=None)
    def _series(alpha: float, d: int, lam: float, dps: int):
        iv.dps = dps
        I = iv.mpf
        return [I(lam) ** k / iv.gamma(1 + d + (k + 1) * I(alpha)) for k in range(44)]

    def _primitive_iv(self, x, alpha: float, d: int):
        I = iv.mpf
        if x.b == 0:
            return I(0)
        coeff = self._series(alpha, d, self.lam, self.dps)
        y = x ** I(alpha)
        acc = I(0)
        for c in reversed(coeff[:40]):
            acc = acc * y + c
        tail = I([0, (sum(coeff[40:]) * I(16) / 15).b])
        return x ** (I(alpha) + d) * (acc + tail)

    @staticmethod
    def _round_outward(x, side: int, scale: int = 10**10) -> float:
        end = float(x.a if side < 0 else x.b)
        if side < 0:
            return (math.floor(np.nextafter(end, -np.inf) * scale) - 1) / scale
        return (math.ceil(np.nextafter(end, np.inf) * scale) + 1) / scale

    def certify(self, alpha: float, weights: list[str], cells: int) -> CertificateResult:
        """Compute a mathematically verified interval-arithmetic enclosure of e(1)."""
        iv.dps = self.dps
        I = iv.mpf
        coeff = self._terms(weights)
        grid = [I(j) / cells for j in range(cells + 1)]
        vals = [self._residual_iv(t, coeff, alpha) for t in grid]
        q_vals = [self._primitive_iv(1 - t, alpha, 1) for t in grid]
        mass = self._primitive_iv(I(1), alpha, 0)

        lower = vals[0] * mass
        upper = vals[0] * mass
        cap = I(0)
        for j in range(cells):
            left, right = grid[j], grid[j + 1]
            y, z = vals[j], vals[j + 1]
            pieces = [
                I([(left + I(k) / (8 * cells)).a, (left + I(k + 1) / (8 * cells)).b])
                for k in range(8)
            ]
            slope = max(abs(self._residual_iv(piece, coeff, alpha, derivative=True)).b for piece in pieces) + I("1e-14")
            cell_cap = (max(abs(y).b, abs(z).b) + slope / (2 * cells)).b
            cap = max(cap, cell_cap)
            up = (left + right + (z - y) / slope) / 2
            down = (left + right - (z - y) / slope) / 2
            assert up.a >= left.b and up.b <= right.a and down.a >= left.b and down.b <= right.a
            upper += slope * (q_vals[j] - 2 * self._primitive_iv(1 - up, alpha, 1) + q_vals[j + 1])
            lower -= slope * (q_vals[j] - 2 * self._primitive_iv(1 - down, alpha, 1) + q_vals[j + 1])

        error = sum(v * I(1 - b) ** k for v, k, b in coeff)
        assert lower.b <= error.a and error.b <= upper.a
        return CertificateResult(
            alpha=alpha,
            cells=cells,
            lower=self._round_outward(lower, -1),
            upper=self._round_outward(upper, 1),
            terminal_error=float(error.mid),
            uniform_abs_bound=self._round_outward(cap * mass, 1),
        )
