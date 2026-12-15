"""Comparison on test transport problems (never seen in training):
precision after N iterations, at the training size and on larger LPs.

    python evaluate.py
"""

import os
import time

import matplotlib.pyplot as plt
import torch

from fbs import run_pdhg, unroll
from main import ALPHA, M, N, PRIMAL_WEIGHT, T
from setup import Params, build_algo_functions, optimal_values, sample_transport, transport_matrix
from train import UnrolledFBS

N_TEST = 512
N_ITER = 500
CHECKPOINTS = (10, 20, 50, 100, 200, 500)
SIZES = [(M, N), (20, 20), (30, 30)]


def load(path, params):
    ckpt = torch.load(path, map_location="cpu")
    model = UnrolledFBS(params, T=ckpt["T"], alpha=ALPHA, use_safeguard=ckpt["use_safeguard"])
    model.load_state_dict(ckpt["model"])
    return model.eval()


def run_all(models, m, n, params):
    A = transport_matrix(m, n)
    c, b = sample_transport(N_TEST, m, n, torch.Generator().manual_seed(2))
    pstar = optimal_values(A, c, b)
    functions = build_algo_functions(A, c, b, params)
    shapes = [c.shape, b.shape]
    generator = torch.Generator().manual_seed(3)

    def random_direction(x, d, z, v):
        return [torch.randn(t.shape, generator=generator) for t in x]

    runs = {
        "PDHG": lambda: run_pdhg(functions, shapes, N_ITER, "cpu"),
        "Zero deviation": lambda: unroll(functions, params, shapes, N_ITER, "cpu",
                                         keep_history=True),
        "Random (safeguarded)": lambda: unroll(functions, params, shapes, N_ITER, "cpu",
                                               direction=random_direction, alpha=ALPHA,
                                               keep_history=True, restart=T),
    }
    for name, model in models.items():
        runs[name] = lambda model=model: model(functions, shapes, T=N_ITER, keep_history=True)

    results = {}
    with torch.no_grad():
        for name, run in runs.items():
            start = time.perf_counter()
            kkt, z_hist = run()
            seconds = (time.perf_counter() - start) / N_ITER
            rel = [(functions["lp_metrics"](z)["objective"] - pstar).abs() / pstar.abs()
                   for z in z_hist]
            results[name] = dict(kkt=torch.stack(kkt), rel=torch.stack(rel), ms=1e3 * seconds)
    return results


def iterations_to_match(curve, target):
    """First iteration at which the median curve is <= target (None if never)."""
    below = (curve <= target).nonzero()
    return int(below[0]) + 1 if len(below) else None


def report(results, m, n, file):
    def line(text=""):
        print(text)
        file.write(text + "\n")

    line(f"\n=== {m} x {n} transport ({m * n} variables, {m + n} constraints), "
         f"{N_TEST} test instances, medians ===")
    header = "".join(f"{f'N={k}':>20}" for k in CHECKPOINTS)
    line(f"{'':22}{header}{'ms/it':>8}")
    line(f"{'':22}" + "".join(f"{'KKT / rel.obj':>20}" for _ in CHECKPOINTS))
    for name, r in results.items():
        kkt, rel = r["kkt"].median(1).values, r["rel"].median(1).values
        cells = "".join(f"{f'{kkt[k - 1]:.1e} / {rel[k - 1]:.1e}':>20}" for k in CHECKPOINTS)
        line(f"{name:22}{cells}{r['ms']:8.2f}")

    pdhg = results["PDHG"]["kkt"].median(1).values
    for name, r in results.items():
        if name.startswith("Learned"):
            kkt = r["kkt"].median(1).values
            matches = [iterations_to_match(pdhg, kkt[k - 1]) for k in CHECKPOINTS]
            text = ", ".join(f"N={k}: {'>' + str(N_ITER) if j is None else j}"
                             for k, j in zip(CHECKPOINTS, matches))
            line(f"PDHG iterations needed to reach the median KKT of {name}: {text}")
            wins = (r["kkt"] < results["Zero deviation"]["kkt"]).float().mean(1)
            line(f"  fraction of instances where {name} beats zero deviation: "
                 + ", ".join(f"N={k}: {wins[k - 1]:.0%}" for k in CHECKPOINTS))


def plot(results, m, n):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, r in results.items():
        for ax, key in zip(axes, ("kkt", "rel")):
            q = torch.quantile(r[key], torch.tensor([0.25, 0.5, 0.75], dtype=r[key].dtype), dim=1)
            it = range(1, len(q[1]) + 1)
            ax.loglog(it, q[1], label=name)
            ax.fill_between(it, q[0], q[2], alpha=0.15)
    for ax, label in zip(axes, ("KKT residual", "relative objective error")):
        ax.axvline(T, color="gray", lw=0.8, ls=":")
        ax.set_xlabel("iteration")
        ax.set_ylabel(label)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend()
    fig.suptitle(f"{m} x {n} optimal transport, median and quartiles over {N_TEST} test LPs")
    fig.tight_layout()
    fig.savefig(f"plots/convergence_{m}x{n}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(6)
    os.makedirs("plots", exist_ok=True)
    params = Params(primal_weight=PRIMAL_WEIGHT)
    models = {"Learned (safeguard)": load(f"model_{M}x{N}_T{T}_chen.pt", params)}

    with open("results.txt", "w") as file:
        for m, n in SIZES:
            results = run_all(models, m, n, params)
            report(results, m, n, file)
            plot(results, m, n)
