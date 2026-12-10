"""Exact product integration, Lipschitz cones, and optimal-recovery error enclosures."""

from __future__ import annotations

import numpy as np
from .special import P, Q


def conv_pl_uniform(alpha: float, lam: float, h: float, g: np.ndarray) -> np.ndarray:
    """Exact convolution (K_lambda * Pi_h g)(t_n) for piecewise-linear interpolant Pi_h g on t_n = n*h."""
    g_arr = np.asarray(g, dtype=float)
    n_steps = len(g_arr) - 1
    grid = np.arange(n_steps + 1) * h
    q_vals = Q(alpha, lam, grid)
    weights = np.diff(q_vals)
    slopes = np.diff(g_arr) / h
    result = g_arr[0] * P(alpha, lam, grid)
    result[1:] += np.convolve(slopes, weights)[:n_steps]
    return result


def lipschitz_cones(
    nodes: np.ndarray,
    values: np.ndarray,
    slopes: np.ndarray,
    eval_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the optimal lower and upper Lipschitz cones L(s), U(s) on eval_points."""
    nodes = np.asarray(nodes, dtype=float)
    values = np.asarray(values, dtype=float)
    slopes = np.asarray(slopes, dtype=float)
    s = np.asarray(eval_points, dtype=float)

    lower = np.empty_like(s)
    upper = np.empty_like(s)
    idx = np.clip(np.searchsorted(nodes, s, side="right") - 1, 0, len(nodes) - 2)
    t_left = nodes[idx]
    t_right = nodes[idx + 1]
    y_left = values[idx]
    y_right = values[idx + 1]
    m = slopes[idx]

    upper = np.minimum(y_left + m * (s - t_left), y_right + m * (t_right - s))
    lower = np.maximum(y_left - m * (s - t_left), y_right - m * (t_right - s))
    return lower, upper


def optimal_recovery_enclosure(
    alpha: float,
    lam: float,
    nodes: np.ndarray,
    values: np.ndarray,
    slopes: np.ndarray,
) -> tuple[float, float]:
    """Compute exact terminal optimal-recovery range [J_T(L), J_T(U)] from feasible samples."""
    nodes = np.asarray(nodes, dtype=float)
    values = np.asarray(values, dtype=float)
    slopes = np.asarray(slopes, dtype=float)
    T = float(nodes[-1])
    q_nodes = Q(alpha, lam, T - nodes)
    mass = float(P(alpha, lam, T))

    lower = float(values[0]) * mass
    upper = float(values[0]) * mass
    for j in range(len(nodes) - 1):
        t0, t1 = nodes[j], nodes[j + 1]
        y0, y1 = values[j], values[j + 1]
        m = slopes[j]
        if m <= 0.0:
            slope = (y1 - y0) / (t1 - t0)
            contrib = slope * (q_nodes[j] - q_nodes[j + 1])
            lower += contrib
            upper += contrib
            continue
        c_up = 0.5 * (t0 + t1 + (y1 - y0) / m)
        c_dn = 0.5 * (t0 + t1 - (y1 - y0) / m)
        c_up = float(np.clip(c_up, t0, t1))
        c_dn = float(np.clip(c_dn, t0, t1))
        upper += m * (q_nodes[j] - 2.0 * float(Q(alpha, lam, T - c_up)) + q_nodes[j + 1])
        lower -= m * (q_nodes[j] - 2.0 * float(Q(alpha, lam, T - c_dn)) + q_nodes[j + 1])
    return lower, upper


def zero_data_radius(alpha: float, lam: float, nodes: np.ndarray, slopes: np.ndarray | float = 1.0) -> float:
    """Exact optimal-recovery radius R for zero data on an arbitrary mesh."""
    nodes = np.asarray(nodes, dtype=float)
    T = float(nodes[-1])
    mids = 0.5 * (nodes[:-1] + nodes[1:])
    slopes_arr = np.broadcast_to(np.asarray(slopes, dtype=float), len(nodes) - 1)
    return float(
        np.sum(slopes_arr * (Q(alpha, lam, T - nodes[:-1]) - 2.0 * Q(alpha, lam, T - mids) + Q(alpha, lam, T - nodes[1:])))
    )


def optimal_interior_node(alpha: float) -> float:
    """Exact optimal third validation node x_alpha in (1/2, 1) for lambda = 0, T = 1."""
    B = (2.0 - 2.0 ** (-alpha)) ** (1.0 / alpha)
    return (B - 1.0) / (B - 0.5)
