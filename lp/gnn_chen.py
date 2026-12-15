"""
GNN of Chen et al., "On Representing Linear Programs by Graph Neural
Networks" (ICLR 2023), eqs. (2.1)-(2.3) and the vertex output (2.5), written
with PyTorch Geometric.

The LP is a bipartite graph: one node per constraint i, one node per
variable j, an edge (i, j) of weight A_ij wherever A_ij != 0. One layer is

    h_i^V <- g_l^V( h_i^V, sum_j A_ij f_l^W(h_j^W) )
    h_j^W <- g_l^W( h_j^W, sum_i A_ij f_l^V(h_i^V) )

(both from the previous layer), with MLPs f and g. We take g in residual
form, g(h, a) = h + g'(h, a): still a continuous function of (h, a), so the
representation results of Chen et al. apply, but without it the gradient
through 4 layers x T unrolled iterations vanishes and the network does not
train. The graph of a batch is
the disjoint union of the graphs of its LPs (as torch_geometric.data.Batch).

Node features: Chen et al. use (c_j, l_j, u_j) and (b_i, constraint type).
For transport l = 0, u = +inf and every constraint is an equality, so only
c and b remain. To predict the deviation, every node also gets the state of
the algorithm on its block (x, d, z, d - z, previous deviation v).
"""

import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing


def mlp(n_in, hidden):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(),
                         nn.Linear(hidden, hidden))


class ChenLayer(MessagePassing):
    """h_dst <- g(h_dst, sum_{src} A_e f(h_src)) on a bipartite graph."""

    def __init__(self, hidden):
        super().__init__(aggr="add")
        self.f = mlp(hidden, hidden)
        self.g = mlp(2 * hidden, hidden)

    def forward(self, h_src, h_dst, edge_index, edge_weight):
        aggregated = self.propagate(edge_index, x=(self.f(h_src), h_dst),
                                    edge_weight=edge_weight, size=(h_src.size(0), h_dst.size(0)))
        return self.g(torch.cat([h_dst, aggregated], dim=-1))

    def message(self, x_j, edge_weight):
        return edge_weight[:, None] * x_j


def batch_graph(A, batch):
    """Edges (variable -> constraint) of `batch` copies of the LP graph of A,
    with the node numbering of the flattened (batch * size) tensors."""
    con, var = A.nonzero(as_tuple=True)
    m, n = A.shape
    offsets = torch.arange(batch, device=A.device)[:, None]
    edge_index = torch.stack([(var + n * offsets).reshape(-1), (con + m * offsets).reshape(-1)])
    return edge_index, A[con, var].repeat(batch)


class DeviationGNN(nn.Module):

    def __init__(self, hidden=64, n_layers=4):
        super().__init__()
        n_in = 6
        self.embed_var = mlp(n_in, hidden)      # f_in^W
        self.embed_con = mlp(n_in, hidden)      # f_in^V
        self.con_layers = nn.ModuleList(ChenLayer(hidden) for _ in range(n_layers))
        self.var_layers = nn.ModuleList(ChenLayer(hidden) for _ in range(n_layers))
        self.out_var = nn.Linear(hidden, 1)     # f_out^W
        self.out_con = nn.Linear(hidden, 1)
        # The first deviations are zero: training starts from the classical scheme. With a
        # random output layer, a model trained without the safeguard pushes z_x below 0, the
        # ReLU of the resolvent zeroes d_x for every LP and its gradient vanishes.
        for out in (self.out_var, self.out_con):
            nn.init.zeros_(out.weight)
            nn.init.zeros_(out.bias)
        self._graph = None

    def _edges(self, A, batch):
        key = (A.data_ptr(), A.shape, batch)
        if self._graph is None or self._graph[0] != key:
            self._graph = (key, *batch_graph(A, batch))
        return self._graph[1:]

    @staticmethod
    def _features(data, x, d, z, v):
        """(batch * nodes, 6), each channel divided by its root mean square
        over the nodes of the instance."""
        f = torch.stack([data, x, d, z, d - z, v], dim=-1)
        f = f / torch.sqrt(f.pow(2).mean(1, keepdim=True) + 1e-12)
        return f.reshape(-1, f.shape[-1])

    def forward(self, functions, x, d, z, v):
        batch, n_var = x[0].shape
        edge_index, weight = self._edges(functions["A"], batch)
        to_var = edge_index.flip(0)

        h_var = self.embed_var(self._features(functions["c"], x[0], d[0], z[0], v[0]))
        h_con = self.embed_con(self._features(functions["b"], x[1], d[1], z[1], v[1]))
        for con_layer, var_layer in zip(self.con_layers, self.var_layers):
            h_con, h_var = (h_con + con_layer(h_var, h_con, edge_index, weight),
                            h_var + var_layer(h_con, h_var, to_var, weight))
        return [self.out_var(h_var).reshape(batch, n_var),
                self.out_con(h_con).reshape(batch, -1)]
