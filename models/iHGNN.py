"""
Distortion-Aware iHGNN (fixed curvature c = 1):
  1. iHGNN: multi-order aggregation (k=1,2) in Euclidean space
  2. Δ(x) = |d_H(exp(x_raw), exp(μ_N_raw)) - d_E(x_raw, μ_N_raw)| / (d_E(x_raw, μ_N_raw) + ε)
     - Computed on RAW input features (before iHGNN) for true geometric distortion
     - MKGCL-inspired relative distortion: scale-invariant, symmetric deviation
  3. Hyperbolic branch: expmap0 -> Möbius neighbour aggregation -> logmap0
  4. Inter-component attention fusion (C upgrade):
     - e_E = a_E · [h_euc; Δ·1],  e_H = a_H · [h_hyp_tan; Δ·1]
     - β = softmax([e_E, e_H]),  h_fused = β_E·h_euc + β_H·h_hyp_tan
  5. InfoNCE contrastive loss in hyperbolic space
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, degree
from models.HyperbolicUtils import (
    expmap0, logmap0, hyp_distance, clamp_ball, mobius_agg
)


class DistortionAwareiHGNN(nn.Module):
    def __init__(self, hidden_dim, dropout=0.3):
        super().__init__()
        self.hidden_dim = hidden_dim

        # iHGNN: k=1 and k=2 projections
        self.W1    = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W2    = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_out = nn.Linear(hidden_dim * 2, hidden_dim, bias=True)

        # Hyperbolic branch projection (tangent space linear before expmap)
        self.W_hyp = nn.Linear(hidden_dim, hidden_dim, bias=True)

        # Inter-component attention vectors (C: Δ-informed fusion)
        # Input to each: [h_component (d) || Δ (1)] → scalar score
        self.a_E = nn.Linear(hidden_dim + 1, 1, bias=False)
        self.a_H = nn.Linear(hidden_dim + 1, 1, bias=False)

        self.act     = nn.PReLU()
        self.dropout = nn.Dropout(dropout)
        self.norm    = nn.LayerNorm(hidden_dim)

        self._init_weights()

    def _init_weights(self):
        for m in [self.W1, self.W2, self.W_out, self.W_hyp]:
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
        nn.init.xavier_uniform_(self.a_E.weight)
        nn.init.xavier_uniform_(self.a_H.weight)

    def _normalize_adj(self, edge_index, num_nodes):
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        row, col = edge_index
        deg = degree(col, num_nodes, dtype=torch.float)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0.0
        edge_weight = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        return edge_index, edge_weight

    def _spmm(self, edge_index, edge_weight, x, num_nodes):
        row, col = edge_index
        out = torch.zeros_like(x)
        out.scatter_add_(0, col.unsqueeze(-1).expand_as(x[row]),
                         x[row] * edge_weight.unsqueeze(-1))
        return out

    def _compute_distortion(self, x_raw, edge_index, num_nodes):
        """
        MKGCL-inspired relative distortion (c=1):
          μ_i^E = mean of x_raw over neighbours
          Δ_i = |d_H(exp(x_i), exp(μ_i)) - d_E(x_i, μ_i)| / (d_E(x_i, μ_i) + ε)

        Uses RAW features (before iHGNN) so aggregation doesn't bias Δ.
        Returns Δ ∈ [0, ∞), shape [N].
        """
        row, col = edge_index
        deg  = degree(col, num_nodes, dtype=torch.float).clamp(min=1.0)

        # Euclidean neighbour mean
        mu_N = torch.zeros_like(x_raw)
        mu_N.scatter_add_(0, col.unsqueeze(-1).expand_as(x_raw[row]), x_raw[row])
        mu_N = mu_N / deg.unsqueeze(-1)

        d_E  = (x_raw - mu_N).norm(dim=-1).clamp(min=EPS)   # [N]

        # Hyperbolic distances on raw features (c=1)
        x_h   = expmap0(x_raw)
        mu_h  = expmap0(mu_N)
        d_H   = hyp_distance(x_h, mu_h).clamp(min=EPS)       # [N]

        return (d_H - d_E).abs() / d_E                        # [N], relative deviation

    def forward(self, x, edge_index):
        """
        Args:
            x          : [N, d] node features (Euclidean, post-NodeFeatureEmbedding)
            edge_index : [2, E]
        Returns:
            h_fused    : [N, d]
            contrastive_loss : scalar
        """
        N = x.size(0)

        # --- Distortion on raw x (before any aggregation) ---
        delta = self._compute_distortion(x, edge_index, N)    # [N]

        # --- iHGNN Euclidean aggregation (k=1,2) ---
        norm_ei, ew = self._normalize_adj(edge_index, N)
        Ax   = self._spmm(norm_ei, ew, x, N)
        h1   = self.act(self.W1(Ax))
        AAx  = self._spmm(norm_ei, ew, Ax, N)
        h2   = self.act(self.W2(AAx))
        h_euc = self.act(self.W_out(torch.cat([h1, h2], dim=-1)))
        h_euc = self.dropout(h_euc)
        h_euc = self.norm(h_euc)

        # --- Hyperbolic branch: project -> expmap -> Möbius agg -> logmap ---
        row, col = edge_index
        h_proj     = self.W_hyp(h_euc)                        # tangent space linear
        h_ball     = expmap0(h_proj)                          # map to ball
        h_ball     = mobius_agg(h_ball, row, col, N)          # hyperbolic neighbour agg
        h_hyp_tan  = logmap0(h_ball)                          # back to tangent space

        # --- C: Inter-component attention fusion (Δ-informed) ---
        delta_col = delta.unsqueeze(-1)                        # [N, 1]
        e_E = self.a_E(torch.cat([h_euc,      delta_col], dim=-1))  # [N, 1]
        e_H = self.a_H(torch.cat([h_hyp_tan,  delta_col], dim=-1))  # [N, 1]
        beta = torch.softmax(torch.cat([e_E, e_H], dim=-1), dim=-1)  # [N, 2]
        h_fused = beta[:, 0:1] * h_euc + beta[:, 1:2] * h_hyp_tan   # [N, d]

        # --- Contrastive loss ---
        cl = self._contrastive_loss(h_fused, edge_index, N)

        return h_fused, cl

    def _contrastive_loss(self, h, edge_index, N, temperature=0.1, max_nodes=512):
        """InfoNCE using hyperbolic distance (c=1), log-space stable."""
        row, col = edge_index
        if row.numel() == 0:
            return h.new_zeros(1).squeeze()

        if N > max_nodes:
            perm = torch.randperm(N, device=h.device)[:max_nodes]
            mask = torch.zeros(N, dtype=torch.bool, device=h.device)
            mask[perm] = True
            em   = mask[row] & mask[col]
            row, col = row[em], col[em]
            if row.numel() == 0:
                return h.new_zeros(1).squeeze()
            h_sub = h[perm]
            g2l   = torch.zeros(N, dtype=torch.long, device=h.device)
            g2l[perm] = torch.arange(len(perm), device=h.device)
            r, c_ = g2l[row], g2l[col]
        else:
            h_sub = h
            r, c_ = row, col

        h_ball   = expmap0(h_sub)
        M        = h_ball.size(0)
        h_anchor = h_ball[r]
        h_pos_v  = h_ball[c_]

        d_pos = hyp_distance(h_anchor, h_pos_v)

        E     = h_anchor.size(0)
        chunk = 64
        d_neg_rows = []
        for i in range(0, E, chunk):
            anc     = h_anchor[i:i+chunk].unsqueeze(1).expand(-1, M, -1)
            neg     = h_ball.unsqueeze(0).expand(anc.size(0), -1, -1)
            d_chunk = hyp_distance(
                anc.reshape(-1, h_ball.size(-1)),
                neg.reshape(-1, h_ball.size(-1))
            ).reshape(-1, M)
            d_neg_rows.append(d_chunk)
        d_neg = torch.cat(d_neg_rows, dim=0)

        loss = d_pos / temperature + torch.logsumexp(-d_neg / temperature, dim=-1)
        return loss.mean()


EPS = 1e-6
