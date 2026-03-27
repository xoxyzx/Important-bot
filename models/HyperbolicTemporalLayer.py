"""
HTGN-style Hyperbolic Temporal Layer.

Architecture (per HTGN paper):
  Input: h_seq [B, T, d] — hyperbolic structural embeddings in tangent space

  Step 1 — Position encoding: add pos_cc + pos_bl in tangent space.

  Step 2 — HTA (Hyperbolic Temporal Attention) at each timestep t:
    Gather past HGRU outputs M = [h_0, ..., h_{t-1}] in tangent space.
    Att_i = r^T · tanh(Q_hta · h_i)   for i in 0..t-1
    α = softmax(Att),  context = Σ_i α_i · h_i   (tangent space weighted sum)

  Step 3 — HGRU: GRU operating in tangent space.
    Input at t: concat(h_t, context_t)   →  hidden_{t} = GRU(input_t, hidden_{t-1})

  Output: last GRU hidden state [B, d] (tangent space), after dropout + LayerNorm.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HyperbolicTemporalLayer(nn.Module):
    def __init__(self, hidden_dim, n_heads, dropout, num_time_steps):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_time_steps = num_time_steps

        # HTA attention components
        self.Q_hta = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.r_hta = nn.Parameter(torch.zeros(hidden_dim))

        # HGRU: input = concat(h_t, context) → 2*d; hidden = d
        self.gru = nn.GRU(
            input_size=hidden_dim * 2,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.Q_hta.weight)
        nn.init.zeros_(self.r_hta)
        for name, param in self.gru.named_parameters():
            if 'weight_ih' in name:
                nn.init.kaiming_normal_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                param.data.zero_()

    def forward(self, h_seq, pos_cc, pos_bl, exist_nodes):
        """
        h_seq      : [B, T, d]  structural output in tangent space
        pos_cc     : [B, T, d]  clustering-coefficient position encoding
        pos_bl     : [B, T, d]  bidirectional-links position encoding
        exist_nodes: [B, T]     mask — 1 = snapshot exists
        Returns    : [B, d]     tangent-space embedding at last timestep
        """
        B, T, d = h_seq.shape

        # Add position encodings in tangent space
        h_tan = h_seq + pos_cc + pos_bl   # [B, T, d]

        gru_hidden = h_tan.new_zeros(1, B, d)   # [1, B, d]
        collected = []                           # HGRU outputs so far

        for t in range(T):
            h_t = h_tan[:, t, :]   # [B, d] current tangent-space embedding

            # --- HTA: attend to past HGRU outputs ---
            if len(collected) == 0:
                context = h_t.new_zeros(B, d)
            else:
                past = torch.stack(collected, dim=1)          # [B, t, d]
                Qpast = torch.tanh(self.Q_hta(past))          # [B, t, d]
                att = (Qpast * self.r_hta).sum(dim=-1)        # [B, t]
                # Mask non-existent past snapshots
                past_mask = (exist_nodes[:, :t] == 0)
                att = att.masked_fill(past_mask, -1e9)
                alpha = torch.softmax(att, dim=-1)            # [B, t]
                context = (past * alpha.unsqueeze(-1)).sum(dim=1)  # [B, d]

            # --- HGRU step ---
            gru_in = torch.cat([h_t, context], dim=-1).unsqueeze(1)  # [B, 1, 2d]
            gru_out, gru_hidden = self.gru(gru_in, gru_hidden)       # [B, 1, d]
            collected.append(gru_out.squeeze(1))                      # [B, d]

        last = collected[-1]          # [B, d]
        last = self.dropout(last)
        last = self.norm(last)
        return last
