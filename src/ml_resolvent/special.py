"""Special functions for Caputo resolvents and sharp L1 truncation bounds.

Implements:
- Two-parameter Mittag–Leffler functions E_{alpha, beta}(z) with adaptive-precision
  and log-sum-exp stabilization for large |z|.
- Spectral (Laplace) integral representation of E_alpha(-x) for x >= 0.
- Resolvent kernel K_lambda(x) and its first two primitives P_lambda(x), Q_lambda(x).
- Simon two-sided rational bounds and optimal rational bounds for P_{-mu}(t).
- L1 Caputo discretization and cancellation-free sharp constants c_n, c*_alpha.
"""

from __future__ import annotations

import math
from functools import lru_cache
import numpy as np
import mpmath as mp
from scipy.special import gamma, gammaln


@lru_cache(maxsize=None)
def _series_coeffs(alpha: float, beta: float, kmax: int) -> np.ndarray:
    return np.array([float(mp.rgamma(alpha * k + beta)) for k in range(kmax)])


def ml(alpha: float, beta: float, z: np.ndarray | float) -> np.ndarray:
    """Evaluate E_{alpha, beta}(z) for real array or scalar z."""
    z_arr = np.asarray(z, dtype=float)
    R = float(np.max(np.abs(z_arr))) if z_arr.size else 0.0

    if R ** (1.0 / alpha) > 9.0 and np.min(z_arr) < 0.0:
        return ml_mp(alpha, beta, z_arr)

    if R ** (1.0 / alpha) > 9.0:
        out = np.full_like(z_arr, 1.0 / gamma(beta), dtype=float)
        pos = z_arr > 0.0
        log_z = np.log(z_arr[pos])
        log_sum = np.full_like(log_z, -gammaln(beta))
        for k in range(1, 20001):
            log_term = k * log_z - gammaln(alpha * k + beta)
            log_sum = np.logaddexp(log_sum, log_term)
            log_ratio = np.log(R) + gammaln(alpha * k + beta) - gammaln(alpha * (k + 1) + beta)
            if log_ratio < -np.log(2.0) and np.all(log_term < log_sum - 40.0):
                out[pos] = np.exp(log_sum)
                return out
        raise RuntimeError("Positive Mittag–Leffler series did not converge.")

    kmax = 40
    lR = math.log(max(R, 1e-300))
    while True:
        c = _series_coeffs(alpha, beta, kmax)
        tail = [math.log(c[k]) + k * lR if c[k] > 0.0 else -1e9 for k in (kmax - 2, kmax - 1)]
        if max(tail) < math.log(1e-19):
            break
        kmax *= 2
        if kmax > 20000:
            raise RuntimeError("Mittag–Leffler series did not converge.")

    out = np.zeros_like(z_arr, dtype=float)
    for ck in c[::-1]:
        out = out * z_arr + ck
    return out


def ml_mp(alpha: float, beta: float, z: np.ndarray | float, dps: int | None = None) -> np.ndarray:
    """Adaptive high-precision evaluation of E_{alpha, beta}(z) via mpmath."""
    z_arr = np.asarray(z, dtype=float)
    out = np.empty_like(z_arr, dtype=float)
    for idx, zi in np.ndenumerate(z_arr):
        x = abs(float(zi))
        digits = dps or int(30 + (x ** (1.0 / alpha)) / 2.2)
        with mp.workdps(digits):
            a, b, zz = mp.mpf(str(alpha)), mp.mpf(str(beta)), mp.mpf(float(zi))
            total = mp.mpf(0)
            k = 0
            while True:
                term = zz ** k * mp.rgamma(a * k + b)
                total += term
                if (
                    k > 5
                    and abs(term) < mp.mpf(10) ** (-(digits - 5)) * max(1, abs(total))
                    and k * a > 2 * x ** (1.0 / alpha) + 10
                ):
                    break
                k += 1
            out[idx] = float(total)
    return out


def ml_neg_spectral(alpha: float, x: np.ndarray | float, dps: int = 30) -> np.ndarray:
    """Evaluate E_alpha(-x) for x >= 0 via its positive spectral integral representation."""
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.empty_like(x_arr, dtype=float)
    with mp.workdps(dps):
        a = mp.mpf(str(alpha))
        cos_pa = mp.cos(mp.pi * a)
        pref = mp.sin(mp.pi * a) / (mp.pi * a)
        for i, xi in enumerate(x_arr):
            if xi == 0.0:
                out[i] = 1.0
                continue
            X = mp.mpf(float(xi))
            integrand = lambda y: mp.exp(-(y ** (1 / a))) * X / (y * y + 2 * X * y * cos_pa + X * X)
            pts = sorted(
                set(
                    [
                        mp.mpf(0),
                        min(X, mp.mpf(1)) / 4,
                        min(X, mp.mpf(1)),
                        mp.mpf(1),
                        mp.mpf(2),
                        mp.mpf(4),
                        mp.inf,
                    ]
                )
            )
            out[i] = float(pref * mp.quad(integrand, pts))
    return out


def K(alpha: float, lam: float, x: np.ndarray | float) -> np.ndarray:
    """Resolvent kernel K_lambda(x) = x^{alpha-1} E_{alpha, alpha}(lambda x^alpha)."""
    x_arr = np.asarray(x, dtype=float)
    return x_arr ** (alpha - 1.0) * ml(alpha, alpha, lam * x_arr ** alpha)


def P(alpha: float, lam: float, x: np.ndarray | float) -> np.ndarray:
    """First primitive P_lambda(x) = int_0^x K_lambda(s) ds."""
    x_arr = np.asarray(x, dtype=float)
    xa = np.abs(x_arr) ** alpha
    return np.where(x_arr > 0.0, xa * ml(alpha, alpha + 1.0, lam * xa), 0.0)


def Q(alpha: float, lam: float, x: np.ndarray | float) -> np.ndarray:
    """Second primitive Q_lambda(x) = int_0^x P_lambda(s) ds."""
    x_arr = np.asarray(x, dtype=float)
    xa = np.abs(x_arr) ** alpha
    return np.where(x_arr > 0.0, np.abs(x_arr) ** (alpha + 1.0) * ml(alpha, alpha + 2.0, lam * xa), 0.0)


def E(alpha: float, lam: float, t: np.ndarray | float) -> np.ndarray:
    """Homogeneous solution E_alpha(lambda t^alpha)."""
    t_arr = np.asarray(t, dtype=float)
    return ml(alpha, 1.0, lam * t_arr ** alpha)


def simon_bounds(alpha: float, x: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Simon's sharp rational envelope (l_alpha(x), u_alpha(x)) for E_alpha(-x)."""
    x_arr = np.asarray(x, dtype=float)
    lower = 1.0 / (1.0 + gamma(1.0 - alpha) * x_arr)
    upper = 1.0 / (1.0 + x_arr / gamma(1.0 + alpha))
    return lower, upper


def P_rational_bounds(alpha: float, mu: float, t: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided explicit rational bounds (P_lower(t), P_upper(t)) for P_{-mu}(t)."""
    t_arr = np.asarray(t, dtype=float)
    ta = t_arr ** alpha
    p_lo = ta / (gamma(1.0 + alpha) + mu * ta)
    p_hi = np.minimum(
        ta / gamma(1.0 + alpha),
        gamma(1.0 - alpha) * ta / (1.0 + gamma(1.0 - alpha) * mu * ta),
    )
    return p_lo, p_hi


def P_ratio_bound(alpha: float) -> float:
    """Sharp worst-case ratio 2 - sin(pi * alpha) / (pi * alpha) for P_upper / P_lower."""
    return 2.0 - math.sin(math.pi * alpha) / (math.pi * alpha)


def l1_weights(alpha: float, n_steps: int) -> np.ndarray:
    """Standard L1 convolution weights b_j = (j+1)^{1-alpha} - j^{1-alpha}."""
    j = np.arange(n_steps, dtype=float)
    return (j + 1.0) ** (1.0 - alpha) - j ** (1.0 - alpha)


def l1_caputo(alpha: float, h: float, v: np.ndarray) -> np.ndarray:
    """L1 approximation of D^alpha v on a uniform grid t_n = n*h (entry 0 is NaN)."""
    v_arr = np.asarray(v, dtype=float)
    n_steps = len(v_arr) - 1
    b = l1_weights(alpha, n_steps)
    dv = np.diff(v_arr)
    out = np.full(n_steps + 1, np.nan)
    out[1:] = np.convolve(dv, b)[:n_steps] * (h ** (-alpha)) / gamma(2.0 - alpha)
    return out


def l1_sharp_constant(alpha: float) -> float:
    """Optimal uniform L1 constant c*_alpha = -zeta(alpha - 1) / Gamma(2 - alpha)."""
    return float(-mp.zeta(mp.mpf(str(alpha)) - 1) / mp.gamma(2 - mp.mpf(str(alpha))))


def l1_cn(alpha: float, n: int) -> float:
    """Step-dependent sharp L1 constant c_n, evaluated without cancellation via Hurwitz zeta."""
    with mp.workdps(50):
        a = mp.mpf(str(alpha))
        nn = mp.mpf(int(n))
        s = mp.zeta(a - 1) - mp.zeta(a - 1, nn)
        omega = (2 * nn ** (2 - a) / (2 - a) - nn ** (1 - a) - 2 * s) / (a * (1 - a))
        return float(a * omega / (2 * mp.gamma(1 - a)))


def caputo_power(alpha: float, k: int, t: np.ndarray | float) -> np.ndarray:
    """Exact Caputo derivative D^alpha(t^k) for integer k >= 0."""
    t_arr = np.asarray(t, dtype=float)
    if k == 0:
        return np.zeros_like(t_arr)
    return gamma(k + 1.0) / gamma(k + 1.0 - alpha) * (t_arr ** (k - alpha))


def kernel_Lq_norm0(alpha: float, t: float, q: float) -> float:
    """Exact L^q(0, t) norm of the Riesz kernel K_0(x) = x^{alpha-1} / Gamma(alpha) for q(1-alpha) < 1."""
    if q * (1.0 - alpha) >= 1.0:
        return math.inf
    return (t ** (alpha - 1.0 + 1.0 / q)) / (gamma(alpha) * (1.0 + q * (alpha - 1.0)) ** (1.0 / q))
