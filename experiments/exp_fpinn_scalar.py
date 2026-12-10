"""Experiment E5: fPINNs for scalar Caputo problems (linear, singular, nonlinear) and
sample-based a posteriori validation by the inequalities of Sections 4-6."""
import csv, math, time, json, sys
import numpy as np
import torch
from scipy.special import gamma
from mlf import *
from fpinn_core import *
from common import *

T = 1.0
NTR = 50          # training (L1) grid
NF = 4000         # validation grid


def sinD(a, w, t):   # Caputo derivative of sin(w t)
    return w * t ** (1 - a) * ml(2.0, 2 - a, -(w * t) ** 2)


def cosD(a, w, t):   # Caputo derivative of cos(w t)
    return -(w ** 2) * t ** (2 - a) * ml(2.0, 3 - a, -(w * t) ** 2)


def problems(a):
    """name -> dict(u, Du, F (torch/numpy on (t,v,f)), u0, mu (one-sided const), L (Lipschitz),
    lam (linear coefficient or None))"""
    P = {}
    # P1: D u = -u + f, u = 1 + t^2 + 0.5 sin(2 pi t)
    u = lambda t: 1 + t**2 + 0.5*np.sin(2*np.pi*t)
    Du = lambda t: caputo_power(a, 2, t) + 0.5*sinD(a, 2*np.pi, t)
    P["P1"] = dict(u=u, f=lambda t, u=u, Du=Du: Du(t) + u(t), F=lambda v, f: -v + f, u0=1.0, mu=1.0, L=1.0, lam=-1.0,
                   desc=r"$-u+f$, $u=1+t^2+\frac12\sin 2\pi t$")
    u2 = lambda t: np.cos(np.pi*t) + t**3
    Du2 = lambda t: cosD(a, np.pi, t) + caputo_power(a, 3, t)
    P["P2"] = dict(u=u2, f=lambda t, u=u2, Du=Du2: Du(t) - 0.5*u(t), F=lambda v, f: 0.5*v + f, u0=1.0, mu=-0.5, L=0.5, lam=0.5,
                   desc=r"$\frac12u+f$, $u=\cos\pi t+t^3$")
    u3 = lambda t: ml(a, 1.0, -t**a)
    P["P3"] = dict(u=u3, f=lambda t: 0*t, F=lambda v, f: -v + f, u0=1.0, mu=1.0, L=1.0, lam=-1.0,
                   desc=r"$-u$, $u=E_\alpha(-t^\alpha)$")
    u4 = lambda t: 1 + t**2 - t**3
    Du4 = lambda t: caputo_power(a, 2, t) - caputo_power(a, 3, t)
    P["P4"] = dict(u=u4, f=lambda t, u=u4, Du=Du4: Du(t) + u(t) + u(t)**3, F=lambda v, f: -v - v**3 + f, u0=1.0,
                   mu=1.0, L=None, lam=None, desc=r"$-u-u^3+f$, $u=1+t^2-t^3$")
    u5 = lambda t: t**2 + 0.5*t**3
    Du5 = lambda t: caputo_power(a, 2, t) + 0.5*caputo_power(a, 3, t)
    P["P5"] = dict(u=u5, f=lambda t, u=u5, Du=Du5: Du(t) - np.sin(u(t)), F=lambda v, f: (torch.sin(v) if torch.is_tensor(v) else np.sin(v)) + f,
                   u0=0.0, mu=-1.0, L=1.0, lam=None, desc=r"$\sin u+f$, $u=t^2+\frac12t^3$")
    return P


def run(a, name, pr, ntr=NTR, seed=0, keep_series=False):
    torch.manual_seed(seed); np.random.seed(seed)
    net = MLP(1, 32, 2, 1)
    h = T / ntr
    t_tr = torch.linspace(0, T, ntr + 1)[:, None]
    A = l1_matrix(a, ntr, h)
    f_tr = torch.tensor(pr["f"](t_tr.numpy()[1:, 0]))
    vfun = lambda t: pr["u0"] + t * net(t)
    def loss():
        v = vfun(t_tr)[:, 0]
        r = A @ v - pr["F"](v[1:], f_tr)
        return torch.mean(r ** 2)
    t0 = time.time()
    Lfinal = train(None, list(net.parameters()), loss)
    ttrain = time.time() - t0
    # ---- validation on a fine grid ----
    hf = T / NF
    tf = torch.linspace(0, T, NF + 1)[:, None].requires_grad_(True)
    v = vfun(tf)
    dv = torch.autograd.grad(v.sum(), tf, create_graph=True)[0]
    d2v = torch.autograd.grad(dv.sum(), tf)[0]
    tn = tf.detach().numpy()[:, 0]; vn = v.detach().numpy()[:, 0]
    M2 = float(np.max(np.abs(d2v.numpy())))
    tau = l1_sharp_constant(a) * hf ** (2 - a) * M2          # Theorem L1 (uniform constant)
    fn = pr["f"](tn); fn = np.where(np.isfinite(fn), fn, 0.0)
    Dv = l1_caputo(a, hf, vn)
    rt = np.empty_like(tn); rt[1:] = Dv[1:] - pr["F"](vn[1:], fn[1:])
    rt[0] = -pr["F"](np.array([pr["u0"]]), np.array([fn[0]]))[0]   # D^a v(0)=0 for v in C^1
    rho_nodal = np.abs(rt) + tau; rho_nodal[0] = abs(rt[0])
    # cellwise majorant: 3-point running maximum of the nodal values (exact majorant of the
    # piecewise-linear interpolant whenever |r| is monotone on each pair of adjacent cells)
    rho = rho_nodal.copy()
    rho[:-1] = np.maximum(rho[:-1], rho_nodal[1:]); rho[1:] = np.maximum(rho[1:], rho_nodal[:-1])
    e = vn - pr["u"](tn)
    mu = pr["mu"]
    lamK = -mu
    Pt = P(a, lamK, tn)
    B_sup = Pt * np.maximum.accumulate(rho)
    B_conv = conv_pl_uniform(a, lamK, hf, rho)
    out = dict(alpha=a, problem=name, ntr=ntr, loss=Lfinal, train_s=ttrain, M2=M2, tau=tau,
               max_r=float(np.max(np.abs(rt))), err_T=float(e[-1]), max_err=float(np.max(np.abs(e))),
               Bsup_T=float(B_sup[-1]), Bconv_T=float(B_conv[-1]),
               max_Bsup=float(np.max(B_sup)), max_Bconv=float(np.max(B_conv)),
               holds=bool(np.all(np.abs(e) <= B_conv * (1 + 1e-9) + 1e-15)),
               holds_sup=bool(np.all(np.abs(e) <= B_sup * (1 + 1e-9) + 1e-15)),
               viol=float(np.max(np.abs(e) - B_conv)), viol_t=float(tn[np.argmax(np.abs(e) - B_conv)]))
    B_conv_nodal = conv_pl_uniform(a, lamK, hf, rho_nodal)
    out["viol_nodal"] = float(np.max(np.abs(e) - B_conv_nodal)); out["viol_nodal_t"] = float(tn[np.argmax(np.abs(e) - B_conv_nodal)])
    # Gronwall/Ye-Gao-Ding-type bound with Lipschitz constant L
    if pr["L"] is None:     # P4: local Lipschitz constant on the range of u and v
        U = max(np.max(np.abs(vn)), np.max(np.abs(pr["u"](tn))))
        Lc = 1 + 3 * U ** 2
    else:
        Lc = pr["L"]
    out["L"] = Lc
    B_ygd = (np.maximum.accumulate(rho) * tn ** a / gamma(1 + a)) * E(a, Lc, tn)
    out["Bygd_T"] = float(B_ygd[-1]); out["max_Bygd"] = float(np.max(B_ygd))
    # signed estimate for linear problems: e(t) ~ J_t(r) (exact identity for continuous r)
    if pr["lam"] is not None:
        S = conv_pl_uniform(a, pr["lam"], hf, rt)
        out["signed_T"] = float(S[-1]); out["signed_maxdev"] = float(np.max(np.abs(S - e)))
    else:
        out["signed_T"] = float("nan"); out["signed_maxdev"] = float("nan")
    # Hoelder bounds (p=2 if alpha>1/2, p=4)
    for p in (2, 4):
        q = p / (p - 1)
        if p * a > 1:
            nr = (np.trapezoid(rho ** p, tn)) ** (1 / p)
            kq = kernel_Lq_norm0(a, T, q)
            if lamK > 0:
                kq *= gamma(a) * float(ml(a, a, lamK * T ** a))
            out[f"Bhold{p}_T"] = float(kq * nr)
        else:
            out[f"Bhold{p}_T"] = float("nan")
    if keep_series:
        out["series"] = dict(t=tn[::10].tolist(), e=e[::10].tolist(), Bsup=B_sup[::10].tolist(),
                             Bconv=B_conv[::10].tolist(), r=rt[::10].tolist(), Bygd=B_ygd[::10].tolist())
    return out


if __name__ == "__main__":
    alphas = [0.3, 0.5, 0.7, 0.9]
    results = []
    for a in alphas:
        pr = problems(a)
        for name in pr:
            o = run(a, name, pr[name], keep_series=(a == 0.5))
            print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in o.items() if k != "series"}, flush=True)
            results.append(o)
    # convergence in the training grid (P1, alpha=0.5 and 0.9)
    conv = []
    for a in (0.5, 0.9):
        pr = problems(a)["P1"]
        for ntr in (10, 20, 40, 80, 160):
            o = run(a, "P1", pr, ntr=ntr)
            print("conv", a, ntr, o["max_err"], o["max_Bconv"], flush=True)
            conv.append(o)
    json.dump(dict(results=results, conv=conv, desc={k: v["desc"] for k, v in problems(0.5).items()}),
              open(RES / "fpinn_scalar.json", "w"))
