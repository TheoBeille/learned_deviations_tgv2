# Learned deviations for forward–backward splitting

A forward–backward splitting with history and deviations (Sadeghi, Banert and
Giselsson, 2024, Algorithm 1) solves a monotone inclusion `0 ∈ A(x) + C(x)`.
A small network chooses the deviations at every iteration, and a safeguard
rescales them so that the convergence guarantee is kept whatever the network
outputs. The scheme is unrolled for `T = 10` iterations and trained end-to-end
on the quantity it is meant to decrease (no ground-truth solution needed).
After the `T` learned iterations, the scheme restarts without deviations.

Two use cases share the same scheme:

| folder | problem | network |
|---|---|---|
| `tomo/` | TGV² reconstruction of CT slices (Mayo dataset) | dilated CNN |
| `lp/`   | optimal transport linear programs | graph neural network (Chen et al., 2023) |

The relaxation is constant in both (`λₙ = λ₀(1+n)^e` with `e = 0`).

## Install

```bash
pip install -r requirements.txt
conda install -c astra-toolbox astra-toolbox   # GPU ray transform (tomo/)
```

`lp/` also needs `torch_geometric` and `scipy` (both are in `requirements.txt`; HiGHS gives the optimal values).

## `tomo/` — TGV² tomography

```
min_{u,w}  ½‖K u − y‖²  +  α₁‖∇u − w‖₁  +  α₂‖E w‖₁
```

with `x = (u, w, p, q)`, `A` the skew coupling plus the normal cones of the
dual constraints, and `C x = (Kᵀ(K u − y), 0, 0, 0)`.

```
Algo_setuptorch.py          problem setup: operators (ODL), data, Params,
                            resolvent, safeguard budget, KKT residual, objective
algorithm/fbs_step.py       one iteration, safeguard, unrolled loop
algorithm/unrolled_model.py UnrolledFBS: the unrolled loop with the network
algorithm/run.py            evaluation runs: zero / random / learned deviations
models/deviation_net.py     DeviationNet: the CNN that predicts the deviations
training/train.py           training loop (AdamW, cosine schedule)
data/mayo_dataset.py        Mayo CT slices: DICOM -> .npy cache -> instances
mayo_download.py            download the Mayo dataset
utils/                      PSNR, figures, PDHG, helpers of the notebook
main.py                     training (writes the checkpoint model_<size>[_nosafe][_x].pt)
paper.ipynb                 figures and tables of the paper (written to plots/)
```

```bash
cd tomo
python mayo_download.py          # download 5 patients
python data/mayo_dataset.py      # build the .npy cache
python main.py                   # training (options at the top of main.py)
# then run paper.ipynb
```

- **Resolvent.** `(M + γA)⁻¹` is explicit thanks to the preconditioning metric
  `M = γ [[I/τ, −Bᵀ], [−B, I/σ]]`, with `B(u,w) = (∇u − w, E w)` and
  `τσ‖B‖² = 0.95²`: one PDHG-like step, no inner loop.
- **Primal step.** `τ = 1.75` by default (`Params(primal_step=...)`), the step
  for which the baseline is the best after 10 iterations. A larger `τ` leaves
  less room to the deviations (the budget is proportional to `4 − γβ̄ − 2λ₀`).
- **γ and β̄.** γ only enters through the product `γβ̄`; `β̄` is the
  cocoercivity constant `β` of `C` in the metric `M` (power iteration).
- **Safeguard.** Budget and deviation norms are measured in the M-norm. The
  network output is normalised and rescaled to use at most a fraction `α²ζ` of
  the budget; a small output gives a small deviation.
- **Loss.** `log F(u_T, w_T)`, the TGV² objective at the resolvent output `d_T`
  (`READ_OUT = "x"` in `main.py` reads the iterate `x_T` instead).
- **Memory.** Each unrolled iteration is wrapped in `torch.utils.checkpoint`.

## `lp/` — linear programs

```
min cᵀx   s.t.  B x = b,  x ≥ 0
```

with the point `(x, ν)` (primal, dual), `C = 0` and the preconditioned
resolvent `d_x = max(z_x − τ(c − Bᵀ z_ν), 0)`,
`d_ν = z_ν + σ(b − B(2 d_x − z_x))`. The instances are random transport
problems (sources and sinks in the unit square, Euclidean cost); every
training step draws a new batch.

```
setup.py         transport instances, Params, resolvent, safeguard budget, KKT residual
fbs.py           iteration, safeguard and unrolled loop (same scheme as tomo/, C = 0)
gnn_chen.py      DeviationGNN: bipartite graph (constraints / variables)
train.py         UnrolledFBS and training loop
main.py          training: `python main.py [nosafe] [x] [<size>]`
experiments.py   helpers of the notebook (test instances, runs, tables)
figures.py       plotting helpers
paper.ipynb      figures and tables of the paper (written to plots/)
```

```bash
cd lp
python main.py          # 10 x 10 transport, safeguarded, read-out d
python main.py nosafe   # without the safeguard
python main.py x        # read-out x
# then run paper.ipynb
```
