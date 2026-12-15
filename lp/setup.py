"""
Linear programs in standard form

    min c^T x   s.t.  A x = b,  x >= 0,

written as the monotone inclusion 0 in A(x, y) for the saddle point problem
min_{x >= 0} max_y  c^T x - y^T (A x - b).

Everything is in the maximal monotone part A: there is no cocoercive part,
C = 0, so beta = 0 in Algorithm 1 of Sadeghi, Banert, Giselsson. The
resolvent in the metric

    M = gamma * [[ I/tau , A^T     ],
                 [ A     , I/sigma ]],     tau * sigma * ||A||^2 < 1,

is one PDHG step (as in PDLP):

    x+ = max(x - tau (c - A^T y), 0)
    y+ = y + sigma (b - A (2 x+ - x))

Instances are batched: a variable is a list [x, y] of tensors of shape
(batch, n_var) and (batch, n_con), and every norm or inner product is taken
per instance (shape (batch,)). The matrix A is shared by the batch.
"""

import numpy as np
import torch
from scipy.optimize import linprog


# ============================================================
# Optimal transport instances
# ============================================================

def transport_matrix(m, n, device=None):
    """Constraint matrix of the m x n transport problem; variable x_ij has
    index i * n + j. Rows 0..m-1: sum_j x_ij = a_i, rows m..m+n-1: sum_i x_ij = b_j."""
    A = torch.zeros(m + n, m * n, device=device)
    for i in range(m):
        A[i, i * n:(i + 1) * n] = 1.0
    for j in range(n):
        A[m + j, j::n] = 1.0
    return A


def sample_transport(batch, m, n, generator, device=None):
    """
    Random transport problems: m sources and n sinks uniform in the unit
    square, cost = Euclidean distance, masses uniform in [0.5, 1.5] normalised
    to a total mass of 1 on both sides (so every instance is feasible and
    bounded). Returns (c, b) of shapes (batch, m n) and (batch, m + n).
    """
    src = torch.rand(batch, m, 1, 2, generator=generator)
    dst = torch.rand(batch, 1, n, 2, generator=generator)
    c = (src - dst).norm(dim=-1).reshape(batch, m * n)
    a = 0.5 + torch.rand(batch, m, generator=generator)
    d = 0.5 + torch.rand(batch, n, generator=generator)
    b = torch.cat([a / a.sum(1, keepdim=True), d / d.sum(1, keepdim=True)], dim=1)
    return c.to(device), b.to(device)


def optimal_values(A, c, b):
    """Optimal objective of every transport instance (HiGHS). The last
    constraint is redundant (equal total masses) and left out, so that the
    rounding of the masses in float32 cannot make the LP infeasible."""
    A_np = A.cpu().double().numpy()[:-1]
    values = []
    for ci, bi in zip(c.cpu().double().numpy(), b.cpu().double().numpy()[:, :-1]):
        res = linprog(ci, A_eq=A_np, b_eq=bi, bounds=(0, None), method="highs")
        assert res.status == 0, res.message
        values.append(res.fun)
    return torch.tensor(values, dtype=c.dtype, device=c.device)


# ============================================================
# Parameters of Algorithm 1 (as in tomo/, with beta_bar = 0)
# ============================================================

class Params:

    def __init__(self, lam0=0.9, gamma0=1.0, zeta=0.9, lam_exponent=0.0,
                 primal_weight=1.0, step_safety=0.95):
        self.lam0 = lam0
        self.lam_exponent = lam_exponent    # lam_n = lam0 * (1 + n)^e; e = 0: constant, iterates converge (Thm 3 (viii))
        self.beta_bar = 0.0                 # C = 0
        self.gamma0 = gamma0                # only scales M: no effect on the iterates
        self.zeta = zeta                    # fraction of the budget the deviations may use
        # tau = s / (w ||A||), sigma = s w / ||A||  (w: primal weight of PDLP)
        self.primal_weight = primal_weight
        self.step_safety = step_safety

    def lam(self, n):
        return self.lam0 * (1 + n) ** self.lam_exponent

    def mu(self, n):
        return self.lam(n) ** 2 / self.lam0 - self.lam(n)

    def alpha(self, n):
        return (self.lam(n) - self.lam0) / self.lam(n)

    def _scaled(self, c, n):
        return c / self.lam0 * self.lam(n) ** 2

    def theta(self, n):
        return self._scaled(4 - self.gamma0 * self.beta_bar - 2 * self.lam0, n)

    def theta_hat(self, n):
        return self._scaled(2 - self.lam0 * self.gamma0 * self.beta_bar, n)

    def theta_bar(self, n):
        return self._scaled(1 - self.lam0, n)

    def step_sizes(self, A):
        norm_A = torch.linalg.matrix_norm(A, ord=2).item()
        tau = self.step_safety / (self.primal_weight * norm_A)
        sigma = self.step_safety * self.primal_weight / norm_A
        return tau, sigma


# ============================================================
# Functions of the iteration
# ============================================================

def build_algo_functions(A, c, b, params):
    """Resolvent, safeguard budget, metric and error measures for the batch (c, b)."""
    tau, sigma = params.step_sizes(A)
    gamma = params.gamma0

    def Ax(x):
        return x @ A.T

    def ATy(y):
        return y @ A

    def dot(a, b_):
        return sum((ai * bi).sum(-1) for ai, bi in zip(a, b_))

    def resolvent(z):
        zx, zy = z
        dx = torch.relu(zx - tau * (c - ATy(zy)))
        dy = zy + sigma * (b - Ax(2 * dx - zx))
        return [dx, dy]

    def M_inner(a, b_):
        cross = (Ax(a[0]) * b_[1]).sum(-1) + (Ax(b_[0]) * a[1]).sum(-1)
        return gamma * ((a[0] * b_[0]).sum(-1) / tau + (a[1] * b_[1]).sum(-1) / sigma + cross)

    def M_norm_sq(a):
        return M_inner(a, a)

    def compute_delta(d, x, d_prev, z, z_prev, v, n):
        """Safeguarding budget l_n, eq. (4) of Sadeghi et al. with beta = 0
        (the u deviation and the terms in C vanish)."""
        mu, a = params.mu(n), params.alpha(n)
        cv = 2 * params.theta_bar(n) / params.theta(n)
        core = [d[i] - x[i] + a * (x[i] - d_prev[i]) - cv * v[i] for i in range(2)]
        diff_z = [((z[i] - d[i]) - (z_prev[i] - d_prev[i])) / gamma for i in range(2)]
        diff_d = [d[i] - d_prev[i] for i in range(2)]
        delta = (params.theta(n) / 2 * M_norm_sq(core)
                 + 2 * mu * gamma * M_inner(diff_z, diff_d))
        return torch.clamp(delta, min=0.0)

    def kkt_residual_norm(z):
        """|| (x - max(x - (c - A^T y), 0), A x - b) ||, zero exactly at a solution."""
        x, y = z
        r1 = x - torch.relu(x - (c - ATy(y)))
        r2 = Ax(x) - b
        return torch.sqrt((r1 ** 2).sum(-1) + (r2 ** 2).sum(-1))

    def lp_metrics(z):
        """The usual LP termination measures (per instance)."""
        x, y = z
        return dict(
            primal_infeasibility=(Ax(x) - b).norm(dim=-1),
            dual_infeasibility=torch.relu(ATy(y) - c).norm(dim=-1),
            gap=((c * x).sum(-1) - (b * y).sum(-1)).abs(),
            objective=(c * x).sum(-1),
        )

    return dict(RA=resolvent, compute_delta=compute_delta, M_inner=M_inner,
                M_norm_sq=M_norm_sq, kkt_residual_norm=kkt_residual_norm,
                lp_metrics=lp_metrics, c=c, b=b, A=A)
