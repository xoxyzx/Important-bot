"""
Dual Structural Layer (Louvain 預計算版本):

歐式分支：
  SIGN (k=1,2): Ax → h1, A²x → h2
  Louvain HypergraphConv: hyp_conv1/2(x, hyp_ei) → h_hgc
  融合: h_euc = norm(dropout(act(W_out([h1; h2]))) + h_hgc)

雙曲分支（iHGNN 風格）：
  W_hyp(h_euc) → expmap0 → ball
  局部 Möbius agg (正規化鄰接邊)     → h_local_ball
  社群 Möbius agg (Louvain 雙向邊)   → h_comm_ball
  平均: h_hyp_tan = (logmap0(h_local) + logmap0(h_comm)) / 2

對比損失：BotSTHCL 風格 InfoNCE（歐式，projector(h1+x) vs 打亂）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HypergraphConv
from torch_geometric.utils import add_self_loops, degree
from models.HyperbolicUtils import expmap0, logmap0, mobius_agg


class DualStructuralLayer(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.hidden_dim = hidden_dim

        # --- 歐式分支 ---
        # SIGN k=1,2
        self.W1    = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W2    = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_out = nn.Linear(hidden_dim * 2, hidden_dim, bias=True)

        # Louvain HypergraphConv（與 BotSTHCL 相同）
        self.hyp_conv1 = HypergraphConv(hidden_dim, hidden_dim)
        self.hyp_conv2 = HypergraphConv(hidden_dim, hidden_dim)

        # --- 雙曲分支 ---
        self.W_hyp = nn.Linear(hidden_dim, hidden_dim, bias=True)

        # --- 共用 ---
        self.act     = nn.PReLU()
        self.dropout = nn.Dropout(dropout)
        self.norm    = nn.LayerNorm(hidden_dim)

        # 對比損失 projector
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self._init_weights()

    def _init_weights(self):
        for m in [self.W1, self.W2, self.W_out, self.W_hyp]:
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()

    def _normalize_adj(self, edge_index, num_nodes):
        """D^{-1/2} A D^{-1/2}（含自環）"""
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        row, col = edge_index
        deg = degree(col, num_nodes, dtype=torch.float)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0.0
        ew = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        return edge_index, ew

    def _spmm(self, edge_index, edge_weight, x, num_nodes):
        row, col = edge_index
        out = torch.zeros_like(x)
        out.scatter_add_(0, col.unsqueeze(-1).expand_as(x[row]),
                         x[row] * edge_weight.unsqueeze(-1))
        return out

    def forward(self, x, edge_index, hyper_edge_index):
        """
        x               : [N, d]
        edge_index      : [2, E]   原始鄰接邊（局部鄰居）
        hyper_edge_index: [2, H]   Louvain 預計算社群邊（pairwise within community）
        Returns:
            h_euc     : [N, d]
            h_hyp_tan : [N, d]  切線空間
            cl        : scalar
        """
        N = x.size(0)
        norm_ei, ew = self._normalize_adj(edge_index, N)

        # ── 歐式分支 ──────────────────────────────────────────────────────
        # SIGN k=1,2
        Ax   = self._spmm(norm_ei, ew, x, N)
        h1   = self.act(self.W1(Ax))
        AAx  = self._spmm(norm_ei, ew, Ax, N)
        h2   = self.act(self.W2(AAx))
        h_sign = self.act(self.W_out(torch.cat([h1, h2], dim=-1)))  # [N, d]
        h_sign = self.dropout(h_sign)

        # Louvain HypergraphConv（BotSTHCL 相同做法）
        h_hgc = self.act(self.hyp_conv1(x, hyper_edge_index))
        h_hgc = self.dropout(h_hgc)
        h_hgc = self.act(self.hyp_conv2(h_hgc, hyper_edge_index))

        # 殘差融合 + LayerNorm
        h_euc = self.norm(h_sign + h_hgc)                           # [N, d]

        # 對比損失（BotSTHCL 風格）
        h_pos = self.projector(h1 + x)
        h_neg = self.projector(h_pos[torch.randperm(N, device=x.device)])
        cl = self._contrastive_loss(h_pos, h_neg)

        # ── 雙曲分支（iHGNN 風格）──────────────────────────────────────────
        h_proj = self.W_hyp(h_euc)
        h_ball = expmap0(h_proj)

        # 1) 局部 Möbius agg（正規化鄰接邊，含自環）
        row_local, col_local = norm_ei
        h_local_ball = mobius_agg(h_ball, row_local, col_local, N)
        h_local_tan  = logmap0(h_local_ball)                         # [N, d]

        # 2) 社群 Möbius agg（Louvain 邊，雙向）
        row_c = torch.cat([hyper_edge_index[0], hyper_edge_index[1]])
        col_c = torch.cat([hyper_edge_index[1], hyper_edge_index[0]])
        h_comm_ball = mobius_agg(h_ball, row_c, col_c, N)
        h_comm_tan  = logmap0(h_comm_ball)                           # [N, d]

        # 平均（切線空間加法）
        h_hyp_tan = (h_local_tan + h_comm_tan) * 0.5                # [N, d]

        return h_euc, h_hyp_tan, cl

    def _contrastive_loss(self, h_pos, h_neg, temperature=0.1, max_nodes=512):
        N = h_pos.size(0)
        if N > max_nodes:
            idx = torch.randperm(N, device=h_pos.device)[:max_nodes]
            h_pos = h_pos[idx]
            h_neg = h_neg[idx]
        h_pos = F.normalize(h_pos, dim=-1)
        h_neg = F.normalize(h_neg, dim=-1)
        pos_sim = F.cosine_similarity(h_pos, h_neg, dim=-1) / temperature
        neg_sim = F.cosine_similarity(h_pos.unsqueeze(1), h_neg, dim=-1) / temperature
        loss = -torch.log(
            torch.exp(pos_sim) /
            (torch.exp(pos_sim) + torch.exp(neg_sim).sum(dim=-1))
        )
        return loss.mean()
