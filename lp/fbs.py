"""
Algorithm 1 of Sadeghi, Banert, Giselsson (2024) for linear programs, batched.

Same scheme as tomo/algorithm/fbs_step.py with C = 0 (see setup.py). Then the
point y_n of the paper only enters through C(y_n), so it and the deviation
u_n have no effect and are left out: only the deviation v_n remains.

Every variable is a list [x, y] (primal, dual) of tensors (batch, size).
The state carried between iterations is (x, d_prev, z_prev, v, v_prev), where
d is the resolvent output (p in the paper).
"""

import torch


def zero_state(shapes, device):
    def zeros():
        return [torch.zeros(s, device=device) for s in shapes]
    return tuple(zeros() for _ in range(5))


def one_step(x, d_prev, z_prev, v, n, params, RA):
    """One iteration of the algorithm (steps 5-8)."""
    a = params.alpha(n)
    lam = params.lam(n)
    z = [x[i] + a * (d_prev[i] - x[i]) + a * (z_prev[i] - d_prev[i]) + v[i] for i in range(2)]
    d = RA(z)
    x_new = [x[i] + lam * (d[i] - z[i]) + a * lam * (z_prev[i] - d_prev[i]) for i in range(2)]
    return x_new, d, z


def safeguard(v_raw, delta, n, params, M_norm_sq, alpha):
    """
    Rescale the raw direction v_raw (per instance) into a deviation for
    iteration n + 1 that satisfies the safeguarding condition (3) with u = 0:

        (lam + mu) * theta_hat/theta * ||v||_M^2 <= zeta * delta

    As in tomo/: the direction is normalised, shrunk by r / sqrt(r^2 + 1)
    (r: root mean square of the raw output) and scaled to a fraction alpha^2
    of the budget.
    """
    sq = sum(b.pow(2).sum(-1) for b in v_raw)
    size = sum(b.shape[-1] for b in v_raw)
    norm = torch.sqrt(sq + 1e-12)
    shrink = norm / torch.sqrt(sq + size)
    v_dir = [b / norm[:, None] for b in v_raw]

    c_v = (params.lam(n + 1) + params.mu(n + 1)) * params.theta_hat(n + 1) / params.theta(n + 1)
    Q = c_v * M_norm_sq(v_dir)
    ratio = params.zeta * delta / Q.clamp(min=1e-12)
    positive = ratio > 0
    root = torch.where(positive, torch.sqrt(torch.where(positive, ratio, torch.ones_like(ratio))),
                       torch.zeros_like(ratio))
    scale = (alpha * shrink * root)[:, None]
    return [scale * b for b in v_dir]


def fbs_iteration(n, state, functions, params, direction, alpha, use_safeguard):
    """One iteration + choice of the next deviation.

    direction : None (zero deviations) or a function (x, d, z, v_prev) -> v_raw
    """
    x, d_prev, z_prev, v, v_prev = state
    x_new, d, z = one_step(x, d_prev, z_prev, v, n, params, functions["RA"])

    if direction is None:
        v_next = v
    else:
        v_raw = direction(x_new, d, z, v)
        if use_safeguard:
            delta = functions["compute_delta"](d, x, d_prev, z, z_prev, v, n)
            v_next = safeguard(v_raw, delta, n, params, functions["M_norm_sq"], alpha)
        else:
            v_next = [alpha * b for b in v_raw]

    return (x_new, d, z, v_next, v)


def unroll(functions, params, shapes, T, device, direction=None, alpha=0.99,
           use_safeguard=True, keep_history=False, restart=None, read_out="d"):
    """
    Run T iterations from 0.

    read_out : "d" reads the resolvent output d_n, "x" the iterate x_n (as in tomo/)
    restart  : with deviations, number of learned iterations N. After them the
               deviations stop and the algorithm restarts from the read-out
               without deviations (the classical scheme, which keeps it convergent).

    Returns (kkt, z_hist): KKT residual (batch,) of the read-out at every
    iteration, and the read-out [x, y] at every iteration if keep_history, else
    only the last one.
    """
    state = zero_state(shapes, device)
    kkt, z_hist = [], []
    n0 = 0
    k = 1 if read_out == "d" else 0     # position of the read-out in the state
    for n in range(T):
        if n == restart and direction is not None:
            d = state[k]
            zeros = [torch.zeros_like(b) for b in d]
            state, direction, n0 = (d, d, d, zeros, zeros), None, n
        state = fbs_iteration(n - n0, state, functions, params, direction, alpha, use_safeguard)
        d = state[k]
        kkt.append(functions["kkt_residual_norm"](d))
        if keep_history or n == T - 1:
            z_hist.append(d)
    return kkt, z_hist


def run_pdhg(functions, shapes, T, device):
    """Plain PDHG (Chambolle-Pock with the same steps): d_{n+1} = RA(d_n)."""
    d = [torch.zeros(s, device=device) for s in shapes]
    kkt, z_hist = [], []
    for _ in range(T):
        d = functions["RA"](d)
        kkt.append(functions["kkt_residual_norm"](d))
        z_hist.append(d)
    return kkt, z_hist
