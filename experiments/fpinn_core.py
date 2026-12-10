"""Minimal fPINN machinery (PyTorch, float64, CPU)."""
import numpy as np
import torch
from scipy.special import gamma
from mlf import l1_weights
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)


class MLP(torch.nn.Module):
    def __init__(self, din=1, width=32, depth=2, dout=1):
        super().__init__()
        layers, d = [], din
        for _ in range(depth):
            layers += [torch.nn.Linear(d, width), torch.nn.Tanh()]; d = width
        layers += [torch.nn.Linear(d, dout)]
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def l1_matrix(alpha, N, h):
    """(N x (N+1)) matrix A with (A v)_n = L1 approximation of D^alpha v at t_n, n=1..N."""
    b = l1_weights(alpha, N)
    A = np.zeros((N, N + 1))
    for n in range(1, N + 1):
        k = np.arange(n)
        w = b[n - k - 1]
        A[n - 1, k + 1] += w
        A[n - 1, k] -= w
    return torch.tensor(A * h ** (-alpha) / gamma(2 - alpha))


def train(model_fn, params, loss_fn, adam_steps=4000, lr=2e-3, lbfgs_steps=400, seed=0):
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, adam_steps // 3), gamma=0.3)
    for it in range(adam_steps):
        opt.zero_grad(); L = loss_fn(); L.backward(); opt.step(); sched.step()
    opt2 = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs_steps, history_size=50,
                             tolerance_grad=1e-14, tolerance_change=1e-16, line_search_fn="strong_wolfe")
    def closure():
        opt2.zero_grad(); L = loss_fn(); L.backward(); return L
    opt2.step(closure)
    return float(loss_fn().detach())
