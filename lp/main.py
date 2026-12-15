"""Training of the learned deviations on optimal transport LPs.

    python main.py              # 10 x 10, safeguarded, read-out d
    python main.py nosafe       # without the safeguard
    python main.py x            # read-out x (loss and restart on x_T)
    python main.py 30           # 30 x 30 transport (any size)
"""

import sys

import torch

from setup import Params, sample_transport, transport_matrix
from train import UnrolledFBS, train

# --- configuration -----------------------------------------------------------
args = sys.argv[1:]
M = N = next((int(a) for a in args if a.isdigit()), 10)   # sources x sinks
T = 10                      # learned iterations, then restart without deviations
ALPHA = 0.99                # fraction of the safeguard budget (on the norm)
PRIMAL_WEIGHT = 3.0         # tau = 0.95 / (w ||A||), sigma = 0.95 w / ||A||
N_STEPS = 12000
BATCH = 64 if M * N <= 100 else 16    # 30 x 30 with 64 LPs does not fit in 2 GB of GPU memory
LR = 1e-3
N_VAL = 256
SEED = 0
USE_SAFEGUARD = "nosafe" not in args
READ_OUT = "x" if "x" in args else "d"
RUN_NAME = f"{M}x{N}" + ("" if USE_SAFEGUARD else "_nosafe") + ("" if READ_OUT == "d" else "_x")
CKPT_PATH = f"model_{RUN_NAME}.pt"

if __name__ == "__main__":
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    A = transport_matrix(M, N, device)
    val = sample_transport(N_VAL, M, N, torch.Generator().manual_seed(1), device)

    params = Params(primal_weight=PRIMAL_WEIGHT)
    model = UnrolledFBS(params, T=T, alpha=ALPHA, use_safeguard=USE_SAFEGUARD,
                        read_out=READ_OUT).to(device)
    train(model, A, M, N, val, n_steps=N_STEPS, batch=BATCH, lr=LR, seed=SEED,
          ckpt_path=CKPT_PATH)
    print(f"Saved {CKPT_PATH}")
