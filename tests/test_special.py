"""Unit tests for Mittag–Leffler functions, resolvent kernels, Simon bounds, and L1 constants."""

import math
import numpy as np
from scipy.special import erfcx
from ml_resolvent import (
    ml,
    ml_mp,
    ml_neg_spectral,
    K,
    P,
    Q,
    E,
    simon_bounds,
    P_rational_bounds,
    P_ratio_bound,
    l1_caputo,
    l1_cn,
    l1_sharp_constant,
    caputo_power,
    kernel_Lq_norm0,
)


def test_mittag_leffler_half_erfcx():
    x = np.linspace(0.0, 3.0, 31)
    assert np.max(np.abs(ml(0.5, 1.0, -x) - erfcx(x))) < 1e-12
    assert np.max(np.abs(ml_neg_spectral(0.5, x) - erfcx(x))) < 1e-15


def test_large_positive_argument():
    z = 4.954732462444574
    assert abs(float(ml(0.3, 1.0, z)) / float(ml_mp(0.3, 1.0, z)) - 1.0) < 1e-12


def test_primitives_and_identities():
    t = 0.37
    eps = 1e-6
    for alpha in (0.3, 0.5, 0.9):
        for lam in (-1.0, 0.0, 0.5):
            dP = (P(alpha, lam, t + eps) - P(alpha, lam, t - eps)) / (2 * eps)
            dQ = (Q(alpha, lam, t + eps) - Q(alpha, lam, t - eps)) / (2 * eps)
            assert abs(dP - K(alpha, lam, t)) < 1e-9
            assert abs(dQ - P(alpha, lam, t)) < 1e-9
            assert abs(lam * P(alpha, lam, t) - (E(alpha, lam, t) - 1.0)) < 1e-13


def test_simon_and_P_rational_bounds():
    xs = np.logspace(-3, 2, 40)
    ts = np.logspace(-6, 3, 80)
    for alpha in (0.25, 0.5, 0.75, 0.9):
        ev = ml_neg_spectral(alpha, xs)
        lo, hi = simon_bounds(alpha, xs)
        assert np.all(lo <= ev * (1.0 + 1e-12))
        assert np.all(ev <= hi * (1.0 + 1e-12))

        pt = 1.0 - ml_neg_spectral(alpha, ts ** alpha)
        plo, phi = P_rational_bounds(alpha, 1.0, ts)
        assert np.all(plo <= pt * (1.0 + 1e-10))
        assert np.all(pt <= phi * (1.0 + 1e-10))
        assert np.max(phi / plo) <= P_ratio_bound(alpha) * (1.0 + 1e-12)


def test_l1_sharp_constants_and_high_n():
    for alpha in (0.1, 0.3, 0.5, 0.7, 0.9):
        c_star = l1_sharp_constant(alpha)
        c_prev = 0.0
        for n in (1, 10, 100, 1000, 10000):
            cn = l1_cn(alpha, n)
            assert c_prev < cn < c_star
            c_prev = cn

    for alpha in (0.3, 0.5, 0.7, 0.9):
        h = 1.0 / 200
        t = np.arange(201) * h
        err = np.abs(l1_caputo(alpha, h, t ** 2)[1:] - caputo_power(alpha, 2, t[1:]))
        assert abs(err.max() / (2.0 * h ** (2.0 - alpha)) - l1_cn(alpha, 200)) < 1e-9


def test_kernel_Lq_threshold():
    assert math.isfinite(kernel_Lq_norm0(0.7, 1.0, 2.0))
    assert math.isinf(kernel_Lq_norm0(0.5, 1.0, 2.0))
    assert math.isinf(kernel_Lq_norm0(0.3, 1.0, 2.0))
