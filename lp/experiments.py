"""Helpers of the figure notebook (as tomo/utils/experiments.py)."""

import os
import time

import numpy as np
import torch

from fbs import unroll
from setup import Params, build_algo_functions, optimal_values, sample_transport, transport_matrix
from train import UnrolledFBS


def build_test_instances(m, n, n_test=512, primal_weight=3.0, seed=2, device="cpu"):
    """The test LPs (never seen in training): a dict with everything the runs
    below need, and their optimal values p* (HiGHS)."""
    params = Params(primal_weight=primal_weight)
    A = transport_matrix(m, n, device)
    c, b = sample_transport(n_test, m, n, torch.Generator().manual_seed(seed), device)
    return dict(params=params, A=A, c=c, b=b, size=(m, n), device=device,
                functions=build_algo_functions(A, c, b, params),
                shapes=[c.shape, b.shape], pstar=optimal_values(A, c, b))


def load_model(ckpt_path, inst):
    """Trained model and its checkpoint (which holds the loss history). The
    model keeps the safeguard and read-out options it was trained with."""
    ckpt = torch.load(ckpt_path, map_location=inst["device"])
    model = UnrolledFBS(inst["params"], T=ckpt["T"], use_safeguard=ckpt["use_safeguard"],
                        read_out=ckpt.get("read_out", "d")).to(inst["device"])
    model.load_state_dict(ckpt["model"])
    if ckpt["primal_weight"] != inst["params"].primal_weight:
        print(f"WARNING: {ckpt_path} was trained with primal weight {ckpt['primal_weight']}, "
              f"but the test LPs use {inst['params'].primal_weight}.")
    return model.eval(), ckpt


def random_direction(seed=0):
    """Random directions (control experiment)."""
    generator = torch.Generator().manual_seed(seed)

    def direction(x, d, z, v):
        return [torch.randn(b.shape, generator=generator).to(b.device) for b in x]

    return direction


def _run(inst, functions, shapes, T, direction, restart, read_out, keep_history):
    alpha, restart_at, use_safeguard, model_read_out = 0.99, None, True, "d"
    if isinstance(direction, UnrolledFBS):
        model = direction
        restart_at = model.T if restart else None
        use_safeguard, model_read_out, alpha = model.use_safeguard, model.read_out, model.alpha
        direction = lambda x, d, z, v: model.gnn(functions, x, d, z, v)
    return unroll(functions, inst["params"], shapes, T, inst["device"], direction=direction,
                  alpha=alpha, use_safeguard=use_safeguard, keep_history=keep_history,
                  restart=restart_at, read_out=read_out or model_read_out)


def run_fbs(inst, T, direction=None, restart=True, read_out=None, n_timing=20):
    """
    Run T iterations of the scheme on all the test LPs.

    direction : None (zero deviations), a trained UnrolledFBS model, or a
                function such as random_direction()
    restart   : with a trained model, stop the deviations after its T
                iterations and restart the classical scheme from the read-out.
                False keeps the deviations at every iteration.
    read_out  : "d" or "x"; None = as the model was trained ("d" otherwise)

    Returns a dict with arrays (n_test, T) "kkt" (KKT residual) and "rel"
    (relative objective error |c^T x_n - p*| / |p*|) of the read-out, and
    "ms_per_iter", measured on the first LP alone (separate short run).
    """
    with torch.no_grad():
        kkt, z_hist = _run(inst, inst["functions"], inst["shapes"], T, direction, restart,
                           read_out, keep_history=True)
        objective = inst["functions"]["lp_metrics"]
        rel = [((objective(z)["objective"] - inst["pstar"]).abs() / inst["pstar"].abs())
               for z in z_hist]

        c, b = inst["c"][:1], inst["b"][:1]
        functions = build_algo_functions(inst["A"], c, b, inst["params"])
        n_timing = min(T, n_timing)
        _run(inst, functions, [c.shape, b.shape], 1, direction, restart, read_out,
             keep_history=False)        # warm-up (builds the graph of a single LP)
        start = time.perf_counter()
        _run(inst, functions, [c.shape, b.shape], n_timing, direction, restart, read_out,
             keep_history=False)
        ms_per_iter = 1000 * (time.perf_counter() - start) / n_timing

    return dict(kkt=torch.stack(kkt, 1).cpu().numpy(), rel=torch.stack(rel, 1).cpu().numpy(),
                ms_per_iter=ms_per_iter)


def time_table(results, name="time_comparison"):
    """
    Time per iteration (first test LP) and mean KKT residual after 10
    iterations. results : {method: result of run_fbs}. Written as LaTeX to
    plots/<name>.tex.
    """
    import pandas as pd

    rows = [{"Method": method,
             "Time / iteration (ms)": f"{r['ms_per_iter']:.2f}",
             "KKT after 10 it": f"{r['kkt'][:, 9].mean():.3g}"}
            for method, r in results.items()]
    table = pd.DataFrame(rows).set_index("Method")
    os.makedirs("plots", exist_ok=True)
    with open(os.path.join("plots", f"{name}.tex"), "w") as file:
        file.write(table.to_latex(escape=True))
    return table
