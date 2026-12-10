"""Special functions used throughout: Mittag-Leffler functions, the resolvent
kernel K_lambda, its primitives P_lambda, Q_lambda, the L1 Caputo operator and
exact product integration of piecewise-linear data against K_lambda.

All routines are double precision unless stated otherwise.  For arguments with
large negative modulus the series is evaluated in mpmath (adaptive precision) or
through the Laplace (spectral) representation of E_alpha(-x)."""
import math
from functools import lru_cache
import numpy as np
import mpmath as mp
from scipy.special import gamma, gammaln


@lru_cache(None)
def _coeffs(alpha, beta, kmax):
    return np.array([float(mp.rgamma(alpha * k + beta)) for k in range(kmax)])


def ml(alpha, beta, z):
    """Two-parameter Mittag-Leffler function E_{alpha,beta}(z), real z (array)."""
    z = np.asarray(z, dtype=float)
    R = float(np.max(np.abs(z))) if z.size else 0.0
    if R ** (1.0 / alpha) > 9.0 and np.min(z) < 0:   # cancellation: use mpmath
        return ml_mp(alpha, beta, z)
    if R ** (1.0 / alpha) > 9.0:
        # Scale positive terms in log space. Reciprocal gamma alone can
        # underflow hundreds of terms before the series reaches its peak.
        out = np.full_like(z, 1.0 / gamma(beta))
        positive = z > 0
        log_z = np.log(z[positive])
        log_sum = np.full_like(log_z, -gammaln(beta))
        for k in range(1, 20001):
            log_term = k * log_z - gammaln(alpha*k + beta)
            log_sum = np.logaddexp(log_sum, log_term)
            # Successive term ratios decrease by log-convexity of gamma.
            log_ratio = np.log(R) + gammaln(alpha*k+beta) - gammaln(alpha*(k+1)+beta)
            if log_ratio < -np.log(2) and np.all(log_term < log_sum - 40):
                out[positive] = np.exp(log_sum)
                return out
        raise RuntimeError("positive Mittag-Leffler series failed to converge")
    kmax = 40
    lR = math.log(max(R, 1e-300))
    while True:
        c = _coeffs(alpha, beta, kmax)
        tail = [math.log(c[k]) + k * lR if c[k] > 0 else -1e9 for k in (kmax - 2, kmax - 1)]
        if max(tail) < math.log(1e-19):
            break
        kmax *= 2
        if kmax > 20000:
            raise RuntimeError("series did not converge")
    out = np.zeros_like(z)
    for ck in c[::-1]:
        out = out * z + ck
    return out


def ml_mp(alpha, beta, z, dps=None):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    for i, zi in np.ndenumerate(z):
        x = abs(zi)
        d = dps or int(30 + (x ** (1 / alpha)) / 2.2)
        with mp.workdps(d):
            a, b, zz = mp.mpf(alpha), mp.mpf(beta), mp.mpf(zi)
            s, k = mp.mpf(0), 0
            while True:
                t = zz ** k * mp.rgamma(a * k + b)
                s += t
                if k > 5 and abs(t) < mp.mpf(10) ** (-(d - 5)) * max(1, abs(s)) and \
                   k * a > 2 * x ** (1 / alpha) + 10:
                    break
                k += 1
            out[i] = float(s)
    return out


def ml_neg_laplace(alpha, x, dps=30):
    """E_alpha(-x), x >= 0, 0<alpha<1, from the spectral representation
    E_alpha(-x) = sin(pi a)/(pi a) * int_0^inf exp(-y^{1/a}) x /(y^2 + 2 x y cos(pi a) + x^2) dy,
    obtained from E_alpha(-t^alpha)=int_0^inf e^{-rt} K_alpha(r) dr by r = y^{1/alpha}/t."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.empty_like(x)
    with mp.workdps(dps):
        a = mp.mpf(alpha); c = mp.cos(mp.pi * a); pref = mp.sin(mp.pi * a) / (mp.pi * a)
        for i, xi in enumerate(x):
            if xi == 0:
                out[i] = 1.0; continue
            X = mp.mpf(xi)
            f = lambda y: mp.exp(-y ** (1 / a)) * X / (y * y + 2 * X * y * c + X * X)
            pts = sorted(set([mp.mpf(0), min(X, mp.mpf(1)) / 4, min(X, mp.mpf(1)), mp.mpf(1),
                              mp.mpf(2), mp.mpf(4), mp.inf]))
            out[i] = float(pref * mp.quad(f, pts))
    return out


# ---- resolvent kernel and primitives --------------------------------------
def K(alpha, lam, x):
    x = np.asarray(x, dtype=float)
    return x ** (alpha - 1) * ml(alpha, alpha, lam * x ** alpha)


def P(alpha, lam, x):
    x = np.asarray(x, dtype=float)
    return np.where(x > 0, np.abs(x) ** alpha * ml(alpha, alpha + 1, lam * np.abs(x) ** alpha), 0.0)


def Q(alpha, lam, x):
    x = np.asarray(x, dtype=float)
    return np.where(x > 0, np.abs(x) ** (alpha + 1) * ml(alpha, alpha + 2, lam * np.abs(x) ** alpha), 0.0)


def E(alpha, lam, t):
    t = np.asarray(t, dtype=float)
    return ml(alpha, 1.0, lam * t ** alpha)


# ---- product integration on a uniform grid --------------------------------
def conv_pl_uniform(alpha, lam, h, g):
    """J_{t_n}(Pi g) = int_0^{t_n} K(t_n-s) (Pi g)(s) ds for n=0..N, where Pi g is the
    piecewise-linear interpolant of samples g_0..g_N on t_n = n h.  Exact formula:
    J_n = g_0 P(t_n) + sum_{i<n} d_i [Q((n-i)h) - Q((n-i-1)h)],  d_i = (g_{i+1}-g_i)/h."""
    g = np.asarray(g, dtype=float)
    N = len(g) - 1
    m = np.arange(N + 1) * h
    Qm = Q(alpha, lam, m)
    W = np.diff(Qm)                      # W[m-1] = Q(mh)-Q((m-1)h), m=1..N
    d = np.diff(g) / h
    J = g[0] * P(alpha, lam, m)
    J[1:] += np.convolve(d, W)[:N]
    return J


# ---- L1 scheme -------------------------------------------------------------
def l1_weights(alpha, N):
    j = np.arange(N, dtype=float)
    return (j + 1) ** (1 - alpha) - j ** (1 - alpha)


def l1_caputo(alpha, h, v):
    """L1 approximation of the Caputo derivative at t_1..t_N (returns length N+1, entry 0 = nan)."""
    v = np.asarray(v, dtype=float)
    N = len(v) - 1
    b = l1_weights(alpha, N)
    dv = np.diff(v)
    out = np.full(N + 1, np.nan)
    out[1:] = np.convolve(dv, b)[:N] * h ** (-alpha) / gamma(2 - alpha)
    return out


def l1_sharp_constant(alpha):
    """c*_alpha = -zeta(alpha-1)/Gamma(2-alpha)  (Theorem on the L1 scheme)."""
    return float(-mp.zeta(alpha - 1) / mp.gamma(2 - alpha))


def l1_cn(alpha, n):
    """Finite-n sharp constant c_n = alpha*Omega_n/(2 Gamma(1-alpha)), computed without
    cancellation via sum_{k=1}^{n-1} k^{1-alpha} = zeta(alpha-1) - zeta(alpha-1, n)."""
    with mp.workdps(50):
        a = mp.mpf(str(alpha))
        nn = mp.mpf(int(n))
        s = mp.zeta(a - 1) - mp.zeta(a - 1, nn)
        Om = (2 * nn ** (2 - a) / (2 - a) - nn ** (1 - a) - 2 * s) / (a * (1 - a))
        return float(a * Om / (2 * mp.gamma(1 - a)))


# ---- Caputo derivatives of test functions ----------------------------------
def caputo_power(alpha, k, t):
    t = np.asarray(t, dtype=float)
    if k == 0:
        return np.zeros_like(t)
    return gamma(k + 1) / gamma(k + 1 - alpha) * t ** (k - alpha)


def kernel_Lq_norm0(alpha, t, q):
    """||K_0||_{L^q(0,t)} for the Riesz kernel x^{alpha-1}/Gamma(alpha), q(1-alpha)<1."""
    return t ** (alpha - 1 + 1 / q) / (gamma(alpha) * (1 + q * (alpha - 1)) ** (1 / q))
