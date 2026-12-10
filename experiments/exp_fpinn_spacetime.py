"""Experiment E6: space-time fractional diffusion
      D_t^alpha u + (-Delta)^{beta/2} u = f  on (0,pi) x (0,1],  u = 0 at x=0,pi,
with spectral fractional Laplacian, solved by an fPINN (L1 in time, sine-spectral in
space) and evaluated with the Hilbert-space inequality of Theorem (spectral)."""
import json, time, math
import numpy as np
import torch
from scipy.special import gamma
from mlf import *
from fpinn_core import *
from common import *

T = 1.0


def exact(a, b):
    # u = (1+t^2) sin x + 0.5 t^3 sin 3x
    c = {1: lambda t: 1 + t**2, 3: lambda t: 0.5 * t**3}
    Dc = {1: lambda t: caputo_power(a, 2, t), 3: lambda t: 0.5 * caputo_power(a, 3, t)}
    fh = {k: (lambda t, k=k: Dc[k](t) + k**b * c[k](t)) for k in c}
    return c, fh


def sine_matrix(Nx):
    x = np.arange(1, Nx) * np.pi / Nx
    k = np.arange(1, Nx)
    S = (2.0 / Nx) * np.sin(np.outer(k, x))       # coefficients = S @ values
    return x, k, S


def run(a, b, Nx=32, Nt=40, NF=2000, Nc=64, seed=0):
    torch.manual_seed(seed)
    net = MLP(2, 32, 3, 1)
    c, fh = exact(a, b)
    u0 = lambda x: np.sin(x)
    def vfun(X, Tt):   # X,Tt torch (...,1)
        inp = torch.cat([X / np.pi * 2 - 1, Tt * 2 - 1], dim=-1)
        return torch.sin(X) + Tt * X * (np.pi - X) / np.pi**2 * net(inp)
    # ---- training on (Nx-1) x (Nt+1) grid
    x, k, S = sine_matrix(Nx)
    t = np.linspace(0, T, Nt + 1)
    XX, TT = np.meshgrid(x, t)                         # (Nt+1, Nx-1)
    Xt = torch.tensor(XX[..., None]); Tt = torch.tensor(TT[..., None])
    A = l1_matrix(a, Nt, T / Nt)
    St = torch.tensor(S); lamk = torch.tensor(k.astype(float) ** b)
    F = np.zeros((Nt, Nx - 1))
    for kk, fk in fh.items():
        F += fk(t[1:])[:, None] * np.sin(kk * x)[None, :]
    Ft = torch.tensor(F)
    def loss():
        V = vfun(Xt, Tt)[..., 0]                       # (Nt+1, Nx-1)
        DV = A @ V                                     # (Nt, Nx-1)
        AV = (V[1:] @ St.T * lamk) @ torch.tensor(np.sin(np.outer(k, x)))  # spectral frac. Laplacian
        R = DV + AV - Ft
        return torch.mean(R ** 2)
    t0 = time.time(); Lf = train(None, list(net.parameters()), loss, adam_steps=3000, lbfgs_steps=300)
    ttrain = time.time() - t0
    # ---- validation: sine interpolant on Nc points, fine time grid
    xc, kc, Sc = sine_matrix(Nc)
    tf = np.linspace(0, T, NF + 1); hf = T / NF
    XX, TT = np.meshgrid(xc, tf)
    Xt = torch.tensor(XX[..., None]); Tt = torch.tensor(TT[..., None]).requires_grad_(True)
    V = vfun(Xt, Tt)[..., 0]
    Vt = torch.autograd.grad(V.sum(), Tt, create_graph=True)[0][..., 0]
    Vtt = torch.autograd.grad(Vt.sum(), Tt)[0][..., 0]
    C = V.detach().numpy() @ Sc.T                      # (NF+1, Nc-1) sine coefficients c_k(t)
    C2 = Vtt.numpy() @ Sc.T
    cst = l1_sharp_constant(a)
    tau = cst * hf ** (2 - a) * np.max(np.abs(C2), axis=0)       # per mode
    lam = kc.astype(float) ** b
    Rk = np.empty_like(C); Ek = np.empty_like(C)
    for j, kk in enumerate(kc):
        Dk = l1_caputo(a, hf, C[:, j])
        fk = fh[kk](tf) if kk in fh else 0 * tf
        uk = c[kk](tf) if kk in c else 0 * tf
        Rk[1:, j] = Dk[1:] + lam[j] * C[1:, j] - fk[1:]
        Rk[0, j] = lam[j] * C[0, j] - (fk[0] if np.isscalar(fk) else fk[0])
        Ek[:, j] = C[:, j] - uk
    w = math.pi / 2
    rnorm = np.sqrt(w * np.sum((np.abs(Rk) + tau) ** 2, axis=1))
    rnorm[0] = np.sqrt(w * np.sum(Rk[0] ** 2))
    rn = rnorm.copy(); rn[:-1] = np.maximum(rn[:-1], rnorm[1:]); rn[1:] = np.maximum(rn[1:], rnorm[:-1])
    enorm = np.sqrt(w * np.sum(Ek ** 2, axis=1))
    e0 = enorm[0]                                                 # ||e(0)|| (round-off level)
    E1 = E(a, -1.0, tf)
    B_mu1 = E1 * e0 + conv_pl_uniform(a, -1.0, hf, rn)             # Theorem (spectral), mu_1 = 1
    B_mu0 = e0 + conv_pl_uniform(a, 0.0, hf, rn)                   # dissipation ignored (mu = 0)
    B_sup = E1 * e0 + P(a, -1.0, tf) * np.maximum.accumulate(rn)
    # split bound: mode 1 with mu_1, remaining modes with mu_2 = 2^beta
    r1 = np.sqrt(w) * (np.abs(Rk[:, 0]) + tau[0]); r1[0] = np.sqrt(w) * abs(Rk[0, 0])
    rr = np.sqrt(w * np.sum((np.abs(Rk[:, 1:]) + tau[1:]) ** 2, axis=1)); rr[0] = np.sqrt(w * np.sum(Rk[0, 1:] ** 2))
    def runmax(z):
        y = z.copy(); y[:-1] = np.maximum(y[:-1], z[1:]); y[1:] = np.maximum(y[1:], z[:-1]); return y
    e01 = np.sqrt(w) * abs(Ek[0, 0]); e02 = np.sqrt(w * np.sum(Ek[0, 1:] ** 2))
    B_split = np.sqrt((E1 * e01 + conv_pl_uniform(a, -1.0, hf, runmax(r1))) ** 2 +
                      (E(a, -(2.0 ** b), tf) * e02 + conv_pl_uniform(a, -(2.0 ** b), hf, runmax(rr))) ** 2)
    # interpolation defect of the raw network in x at t=1 (dense evaluation)
    xd = torch.linspace(0, np.pi, 2001)[:, None]
    vd = vfun(xd, torch.ones_like(xd)).detach().numpy()[:, 0]
    vI = np.sin(np.outer(xd.numpy()[:, 0], kc)) @ C[-1]
    out = dict(alpha=a, beta=b, loss=Lf, train_s=ttrain, tau_max=float(tau.max()),
               max_rnorm=float(rnorm.max()), err_T=float(enorm[-1]), max_err=float(enorm.max()),
               Bmu1_T=float(B_mu1[-1]), Bmu0_T=float(B_mu0[-1]), Bsup_T=float(B_sup[-1]), Bsplit_T=float(B_split[-1]),
               holds=bool(np.all(enorm <= B_mu1 * (1 + 1e-9) + 1e-15)), e0=float(e0),
               holds_split=bool(np.all(enorm <= B_split * (1 + 1e-9) + 1e-15)),
               interp_defect=float(np.max(np.abs(vd - vI))),
               series=dict(t=tf[::10].tolist(), e=enorm[::10].tolist(), Bmu1=B_mu1[::10].tolist(),
                           Bmu0=B_mu0[::10].tolist(), Bsup=B_sup[::10].tolist(), Bsplit=B_split[::10].tolist(),
                           r=rnorm[::10].tolist()))
    return out


if __name__ == "__main__":
    res = []
    for a, b in [(0.3, 1.2), (0.5, 1.5), (0.7, 1.0), (0.9, 1.8)]:
        o = run(a, b)
        print({k: v for k, v in o.items() if k != "series"}, flush=True)
        res.append(o)
    json.dump(res, open(RES / "fpinn_spacetime.json", "w"))
