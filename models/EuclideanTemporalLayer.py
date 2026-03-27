"""
Euclidean Temporal Layer — identical logic to BotSTHCL's GraphTemporalLayer
(attention branch only, no GRU/LSTM), but returns last-timestep embedding [B, d]
instead of classification logits.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EuclideanTemporalLayer(nn.Module):
    def __init__(self, hidden_dim, n_heads, dropout, num_time_steps):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads = n_heads
        self.hidden_dim = hidden_dim
        self.num_time_steps = num_time_steps

        # Projection weight matrices (same style as BotSTHCL)
        self.Q_w = nn.Parameter(torch.Tensor(hidden_dim, hidden_dim))
        self.K_w = nn.Parameter(torch.Tensor(hidden_dim, hidden_dim))
        self.V_w = nn.Parameter(torch.Tensor(hidden_dim, hidden_dim))

        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)

        # Temporal position embedding (same as BotSTHCL)
        self.pos_temporal = nn.Embedding(num_time_steps, hidden_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.Q_w)
        nn.init.kaiming_uniform_(self.K_w)
        nn.init.kaiming_uniform_(self.V_w)
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight.data.fill_(1.0)
                m.bias.data.zero_()

    def forward(self, h_seq, pos_cc, pos_bl, exist_nodes):
        """
        h_seq      : [B, T, d]
        pos_cc     : [B, T, d]
        pos_bl     : [B, T, d]
        exist_nodes: [B, T]   (unused here — BotSTHCL only uses causal mask)
        Returns    : [B, d]   last-timestep embedding
        """
        B, T, d = h_seq.shape

        # Temporal position encoding
        pos_idx = torch.arange(T, device=h_seq.device).unsqueeze(0).expand(B, -1)
        pos_t = self.pos_temporal(pos_idx)   # [B, T, d]

        x = h_seq + pos_t + pos_cc + pos_bl
        x = self.layer_norm(x)

        # Q, K, V projections (tensordot = matmul along last dim, same as BotSTHCL)
        q = torch.tensordot(x, self.Q_w, dims=([2], [0]))  # [B, T, d]
        k = torch.tensordot(x, self.K_w, dims=([2], [0]))
        v = torch.tensordot(x, self.V_w, dims=([2], [0]))

        split_size = d // self.n_heads
        # Split into heads along feature dim, stack along batch dim → [B*H, T, d/H]
        q_ = torch.cat(torch.split(q, split_size, dim=2), dim=0)
        k_ = torch.cat(torch.split(k, split_size, dim=2), dim=0)
        v_ = torch.cat(torch.split(v, split_size, dim=2), dim=0)

        scores = torch.matmul(q_, k_.permute(0, 2, 1)) / (split_size ** 0.5)  # [B*H, T, T]

        # Causal lower-triangular mask (BotSTHCL identical)
        tril = torch.tril(torch.ones(T, T, device=h_seq.device))
        scores = scores.masked_fill(tril.unsqueeze(0) == 0, -1e9)

        attn = F.softmax(scores, dim=2)        # [B*H, T, T]
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v_)           # [B*H, T, d/H]
        # Recombine heads: split along batch dim, concat along feature dim → [B, T, d]
        out = torch.cat(torch.split(out, B, dim=0), dim=2)

        # Residual + norm (same as BotSTHCL)
        out = out + h_seq
        out = self.layer_norm(out)             # [B, T, d]

        return out[:, -1, :]   # [B, d]  last timestep
