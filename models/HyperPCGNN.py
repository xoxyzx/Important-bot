"""
Hyperbolic Prototype Contrastive GNN (HyperPCGNN).

Architecture:
  1. Node feature encoder → flat hidden_dim
  2. expmap0 → Lorentz H^d_K  (single learnable curvature K)
  3. L-layer Lorentz HGCN with tangent_mean aggregation
  4. Prototype-based classifier:
       logit_c = -d_L(z_i, P_c)   (closer to prototype → higher logit)
       P_0=human, P_1=bot  ∈ H^d_K  (learnable)
  5. Augmentation CL (original vs DropEdge view, same encoder, NT-Xent)

Key advantages over MLC-GNN:
  - No view splitting → full edge set, denser neighbourhoods
  - CL stays non-trivial (stochastic DropEdge per forward pass)
  - Prototype distance provides gradient signal to curvature K
  - Fewer parameters, less overfitting
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.LorentzUtils import (
    expmap0,
    logmap0,
    lorentz_distance,
    lorentz_project,
)

EPS = 1e-6


def _softplus_inv(x: float) -> float:
    return math.log(math.expm1(x))


# ---------------------------------------------------------------------------
# Lorentz tangent-mean aggregation layer
# ---------------------------------------------------------------------------

class LorentzTangentMeanLayer(nn.Module):
    """
    Lorentz HGCN layer.  Mirrors the Poincaré-ball tangent_mean_agg baseline
    but operates on the Lorentz hyperboloid with a shared K.

    When num_relations > 1, uses RGCN-style basis decomposition so each
    edge type gets its own linear transform (shared via num_bases bases).
    """

    def __init__(self, dim: int, dropout: float = 0.1,
                 num_relations: int = 1, num_bases: int = 4):
        super().__init__()
        self.linear       = nn.Linear(dim, dim)
        self.drop         = nn.Dropout(dropout)
        self.num_relations = num_relations

        if num_relations > 1:
            nb = min(num_bases, num_relations)
            # basis matrices: [B, d, d], relation coefficients: [R, B]
            self.basis = nn.Parameter(torch.empty(nb, dim, dim))
            self.att   = nn.Parameter(torch.empty(num_relations, nb))
            nn.init.xavier_uniform_(self.basis.view(nb, -1))
            nn.init.ones_(self.att)

    def _relation_weights(self):
        """Compute per-relation weight matrices [R, d, d]."""
        B, d, _ = self.basis.shape
        return (self.att @ self.basis.view(B, d * d)).view(
            self.num_relations, d, d)

    def forward(
        self,
        x: torch.Tensor,                 # [N, d+1] on H^d_K
        edge_index: torch.Tensor,         # [2, E]
        K: torch.Tensor,                  # scalar
        num_nodes: int,
        edge_type: torch.Tensor | None = None,  # [E] relation ids
    ) -> torch.Tensor:
        d = x.size(-1) - 1
        v = logmap0(x, K)                                           # [N, d]

        agg = torch.zeros(num_nodes, d, device=x.device, dtype=x.dtype)
        cnt = torch.zeros(num_nodes,    device=x.device, dtype=x.dtype)

        if self.num_relations > 1 and edge_type is not None:
            # ---- relational (RGCN-basis) aggregation ----
            # Per-relation for-loop: avoids [E, d, d] bmm tensor (OOM risk)
            W   = self._relation_weights()                          # [R, d, d]
            src, dst = edge_index[0], edge_index[1]
            for r in range(self.num_relations):
                mask_r = (edge_type == r)
                if not mask_r.any():
                    continue
                src_r = src[mask_r]
                dst_r = dst[mask_r]
                msg_r = v[src_r] @ W[r].t()                        # [E_r, d]
                agg.scatter_add_(0, dst_r.unsqueeze(-1).expand(-1, d), msg_r)
                cnt.scatter_add_(0, dst_r, torch.ones(dst_r.size(0), device=x.device, dtype=x.dtype))
            # self-loop with identity
            agg = agg + v
            cnt = cnt + 1.0
        else:
            # ---- standard uniform aggregation + self-loops ----
            loop    = torch.arange(num_nodes, device=x.device)
            src_all = torch.cat([edge_index[0], loop])
            dst_all = torch.cat([edge_index[1], loop])
            agg.scatter_add_(0, dst_all.unsqueeze(-1).expand(-1, d), v[src_all])
            cnt.scatter_add_(0, dst_all, torch.ones_like(dst_all, dtype=x.dtype))

        h = lorentz_project(expmap0(agg / cnt.unsqueeze(-1).clamp(min=1.0), K), K)

        # linear transform in tangent space + GELU
        v_h = self.drop(F.gelu(self.linear(logmap0(h, K))))        # [N, d]

        # residual in tangent space: 0.5*(v_in + v_h)
        v_out = 0.5 * (logmap0(x, K) + v_h)
        return lorentz_project(expmap0(v_out, K), K)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class HyperPCGNN(nn.Module):
    """Hyperbolic Prototype Contrastive GNN.

    Two encoder modes:
      - Split mode (Twibot): des_dim/tweet_dim/num_dim/cat_dim > 0, feat_dim=0
      - Unified mode (MGTAB): feat_dim > 0, other dims ignored
    """

    def __init__(
        self,
        des_dim: int = 0,
        tweet_dim: int = 0,
        num_dim: int = 0,
        cat_dim: int = 0,
        hidden_dim: int = 128,
        num_layers: int = 2,
        K_init: float = 1.0,
        dropout: float = 0.1,
        proj_dim: int = 64,
        feat_dim: int = 0,          # >0 → unified encoder (MGTAB)
        num_relations: int = 1,     # >1 → RGCN relational aggregation
        num_bases: int = 4,         # bases for RGCN basis decomposition
    ):
        super().__init__()
        self.hidden_dim  = hidden_dim
        self.unified     = feat_dim > 0

        if self.unified:
            self.feat_proj = nn.Sequential(
                nn.Linear(feat_dim, hidden_dim), nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            # ---- node feature encoder ----
            quarter = max(hidden_dim // 4, 16)
            rem     = hidden_dim - quarter * 3
            self.des_proj   = nn.Sequential(nn.Linear(des_dim,   quarter), nn.GELU())
            self.tweet_proj = nn.Sequential(nn.Linear(tweet_dim, quarter), nn.GELU())
            self.num_proj   = nn.Sequential(nn.Linear(num_dim,   quarter), nn.GELU())
            self.cat_proj   = nn.Sequential(nn.Linear(cat_dim,   rem),     nn.GELU())
            self.user_fuse  = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )

        self.num_relations = num_relations

        # ---- single learnable curvature ----
        self.log_K = nn.Parameter(torch.tensor(_softplus_inv(K_init)))

        # ---- Lorentz HGCN layers (tangent_mean, optionally relational) ----
        self.layers = nn.ModuleList([
            LorentzTangentMeanLayer(hidden_dim, dropout,
                                    num_relations=num_relations,
                                    num_bases=num_bases)
            for _ in range(num_layers)
        ])

        # ---- class prototypes  [2, hidden_dim] (spatial / tangent component) ----
        # Two prototypes are initialized in slightly different directions so CE
        # has gradient to push them apart from the start.
        self.proto_raw = nn.Parameter(torch.empty(2, hidden_dim))
        nn.init.normal_(self.proto_raw, mean=0.0, std=0.02)

        # ---- CL projector ----
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )

    # ------------------------------------------------------------------
    @property
    def K(self) -> torch.Tensor:
        return F.softplus(self.log_K).clamp(min=EPS)

    def get_prototypes(self) -> torch.Tensor:
        """Returns [2, d+1] prototype points on H^d_K."""
        K = self.K
        return lorentz_project(expmap0(self.proto_raw, K), K)

    def _encode_flat(self, des_x, tweet_x, num_x, cat_x, feat_x=None) -> torch.Tensor:
        if self.unified:
            return self.feat_proj(feat_x)
        return self.user_fuse(torch.cat([
            self.des_proj(des_x), self.tweet_proj(tweet_x),
            self.num_proj(num_x), self.cat_proj(cat_x),
        ], dim=-1))

    def encode(
        self,
        des_x, tweet_x, num_x, cat_x,
        edge_index: torch.Tensor,
        num_nodes: int,
        feat_x=None,
        edge_type=None,
    ) -> torch.Tensor:
        """Encode all N nodes; returns [N, d+1] on H^d_K."""
        K = self.K
        x = self._encode_flat(des_x, tweet_x, num_x, cat_x, feat_x)   # [N, d]
        h = lorentz_project(expmap0(x, K), K)                          # [N, d+1]
        for layer in self.layers:
            h = layer(h, edge_index, K, num_nodes, edge_type)
        return h

    def forward(
        self,
        des_x, tweet_x, num_x, cat_x,
        edge_index: torch.Tensor,
        output_size: int,
        feat_x=None,
        edge_type=None,
    ):
        """
        Returns (logits [output_size, 2], z [output_size, d+1]).
        logit_c = -d_L(z_i, P_c)   (closer prototype → higher score).
        """
        K = self.K
        N = des_x.size(0) if des_x is not None else feat_x.size(0)
        h = self.encode(des_x, tweet_x, num_x, cat_x, edge_index, N, feat_x, edge_type)
        z = h[:output_size]                                             # seed nodes

        P     = self.get_prototypes()                                   # [2, d+1]
        z_exp = z.unsqueeze(1).expand(-1, 2, -1)                       # [S, 2, d+1]
        P_exp = P.unsqueeze(0).expand(output_size, -1, -1)             # [S, 2, d+1]
        dist  = lorentz_distance(z_exp, P_exp, K)                      # [S, 2]
        logits = -dist                                                  # [S, 2]

        return logits, z
