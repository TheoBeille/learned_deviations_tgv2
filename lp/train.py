import torch
import torch.nn as nn
from tqdm import tqdm

from fbs import unroll
from gnn_chen import DeviationGNN
from setup import build_algo_functions, sample_transport


class UnrolledFBS(nn.Module):
    """Algorithm 1 unrolled for T iterations, deviations predicted by the GNN.
    Outside training the deviations stop after T iterations and the classical
    scheme restarts from d_T (as in tomo/)."""

    def __init__(self, params, T=10, alpha=0.99, use_safeguard=True, read_out="d"):
        super().__init__()
        self.params, self.T, self.alpha, self.use_safeguard = params, T, alpha, use_safeguard
        self.read_out = read_out      # loss and restart on d_T ("d") or x_T ("x")
        self.gnn = DeviationGNN()      # Chen et al. 2023, see gnn_chen.py

    def forward(self, functions, shapes, T=None, keep_history=False):
        def direction(x, d, z, v):
            return self.gnn(functions, x, d, z, v)
        device = next(self.parameters()).device
        return unroll(functions, self.params, shapes, T or self.T, device,
                      direction=direction, alpha=self.alpha,
                      use_safeguard=self.use_safeguard, keep_history=keep_history,
                      restart=None if self.training else self.T, read_out=self.read_out)


def loss(model, A, c, b):
    """Mean over the batch of log KKT residual at the read-out of iteration T."""
    functions = build_algo_functions(A, c, b, model.params)
    kkt, _ = model(functions, [c.shape, b.shape])
    return torch.log(kkt[-1]).mean()


def train(model, A, m, n, val, n_steps=3000, batch=64, lr=1e-3, eval_every=100,
          seed=0, ckpt_path=None, grad_clip=1.0):
    """
    Every step draws a new batch of transport problems (no fixed training
    set). The weights with the lowest validation loss are kept and saved.
    val : (c, b) of the fixed validation instances
    """
    device = A.device
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_steps, eta_min=1e-5)
    best, best_weights, history = float("inf"), None, []

    bar = tqdm(range(1, n_steps + 1), desc="Training")
    for step in bar:
        model.train()
        c, b = sample_transport(batch, m, n, generator, device)
        value = loss(model, A, c, b)
        optimizer.zero_grad()
        value.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if torch.isfinite(grad_norm):
            optimizer.step()
        scheduler.step()

        if step % eval_every == 0:
            model.eval()
            with torch.no_grad():
                val_loss = loss(model, A, *val).item()
            history.append((step, value.item(), val_loss))
            if val_loss < best:
                best = val_loss
                best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if ckpt_path is not None:
                    torch.save({"model": best_weights, "T": model.T,
                                "use_safeguard": model.use_safeguard, "read_out": model.read_out,
                                "primal_weight": model.params.primal_weight,
                                "history": history}, ckpt_path)
            bar.set_postfix(train=f"{value.item():.3f}", val=f"{val_loss:.3f}", best=f"{best:.3f}")

    model.load_state_dict(best_weights)
    return model, history
