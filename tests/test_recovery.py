"""Unit tests for product integration, optimal recovery, and interval certification."""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from ml_resolvent import (
    ml,
    P,
    conv_pl_uniform,
    optimal_recovery_enclosure,
    zero_data_radius,
    optimal_interior_node,
    FixedFeatureCertifier,
)


def test_product_integration_matches_quadrature():
    alpha, lam = 0.4, -1.0
    h = 1.0 / 50
    t = np.arange(51) * h
    g = np.cos(3.0 * t)
    conv = conv_pl_uniform(alpha, lam, h, g)
    gi = lambda s: np.interp(s, t, g)
    ref = quad(
        lambda y: ml(alpha, alpha, lam * y) * gi(1.0 - y ** (1.0 / alpha)) / alpha,
        0.0,
        1.0,
        points=sorted((1.0 - t[1:-1]) ** alpha),
        limit=400,
        epsabs=1e-12,
    )[0]
    assert abs(conv[-1] - ref) < 1e-11


def test_three_sample_example():
    nodes = np.array([0.0, 0.5, 1.0])
    values = np.array([0.0, 0.25, 0.0])
    slopes = np.array([1.0, 1.0])
    lo, hi = optimal_recovery_enclosure(0.5, 0.0, nodes, values, slopes)
    assert abs(lo - 0.013734) < 1e-5
    assert abs(hi - 0.195297) < 1e-5
    assert lo > 0.0


def test_optimal_interior_node():
    for alpha in (0.25, 0.5, 0.75, 0.9):
        xa = optimal_interior_node(alpha)
        assert 0.5 < xa < 1.0
        res = minimize_scalar(
            lambda x: zero_data_radius(alpha, 0.0, np.array([0.0, x, 1.0]), 1.0),
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1e-12},
        )
        assert abs(res.x - xa) < 1e-6


def test_radius_uniform_bound():
    for alpha in (0.3, 0.5, 0.7):
        nodes = np.linspace(0.0, 1.0, 65)
        rad = zero_data_radius(alpha, -1.0, nodes, 1.0)
        assert rad <= 0.25 * (1.0 / 64) * float(P(alpha, -1.0, 1.0)) * (1.0 + 1e-10)


def test_interval_certification_sign_and_non_dyadic_grid():
    certifier = FixedFeatureCertifier(lam=0.5, dps=35)
    weights = certifier.fit_weights(0.5)
    # Test both dyadic (128) and non-dyadic (30) grids to verify interval soundness
    cert_128 = certifier.certify(0.5, weights, cells=128)
    assert cert_128.lower < cert_128.terminal_error < cert_128.upper < 0.0
    assert cert_128.sign_certified
    assert abs(cert_128.terminal_error) <= cert_128.uniform_abs_bound

    cert_30 = certifier.certify(0.5, weights, cells=30)
    assert cert_30.lower <= cert_30.terminal_error <= cert_30.upper
    assert abs(cert_30.terminal_error) <= cert_30.uniform_abs_bound
