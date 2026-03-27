import torch
import torch.nn as nn
from models.NodeFeatureEmbeddingLayer import NodeFeatureEmbeddingLayer
from models.PositionEmbeddingLayer import PositionEncodingClusteringCoefficient, PositionEncodingBidirectionalLinks
from models.DualStructuralLayer import DualStructuralLayer
from models.EuclideanTemporalLayer import EuclideanTemporalLayer
from models.HyperbolicTemporalLayer import HyperbolicTemporalLayer


class BotDAHG(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        d = args.hidden_dim

        self.node_feat_layer = NodeFeatureEmbeddingLayer(
            dataset_name=args.dataset_name, hidden_dim=d)

        self.pos_cc = PositionEncodingClusteringCoefficient(d)
        self.pos_bl = PositionEncodingBidirectionalLinks(d)

        # 雙分支結構層（SIGN + HypergraphConv 歐式；iHGNN Möbius 雙曲）
        self.structural_layer = DualStructuralLayer(
            hidden_dim=d, dropout=args.structural_drop)

        # 歐式時序：BotSTHCL 風格 Causal Multi-Head Attention → [B, d]
        self.euc_temporal = EuclideanTemporalLayer(
            hidden_dim=d,
            n_heads=args.temporal_head_config,
            dropout=args.temporal_drop,
            num_time_steps=args.window_size)

        # 雙曲時序：HTGN 風格（HTA + HGRU）→ [B, d]
        self.hyp_temporal = HyperbolicTemporalLayer(
            hidden_dim=d,
            n_heads=args.temporal_head_config,
            dropout=args.temporal_drop,
            num_time_steps=args.window_size)

        # M2GNN 融合：λ = sigmoid(lambda_raw)
        # 初始 -2.0 → λ ≈ 0.12（歐式主導，讓雙曲分支慢慢學起來）
        self.lambda_raw = nn.Parameter(torch.tensor(-2.0))

        # 分類器
        self.classifier = nn.Sequential(
            nn.Linear(d, d),
            nn.PReLU(),
            nn.Dropout(args.temporal_drop),
            nn.Linear(d, 2)
        )

        # 可學習的對比損失權重
        self.contrastive_loss_weight = nn.Parameter(torch.tensor(1.0))

        self._init_classifier()

    def _init_classifier(self):
        for layer in self.classifier:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight)
                if layer.bias is not None:
                    layer.bias.data.zero_()

    def forward(self, all_des, all_tweet, all_num, all_cat,
                all_edge_index, all_cc, all_bl, all_exist_nodes,
                all_hyper_edge_index, current_batch_size):
        """
        all_*              : list of T tensors
        all_hyper_edge_index: list of T tensors [2, H]（Louvain 預計算社群邊）
        Returns: logits [B, 2], weighted_contrastive_loss scalar
        """
        T = len(all_des)
        euc_outputs = []
        hyp_outputs = []
        total_cl = 0.0

        for t in range(T):
            x = self.node_feat_layer(all_des[t], all_tweet[t], all_num[t], all_cat[t])
            h_euc, h_hyp_tan, cl = self.structural_layer(
                x, all_edge_index[t], all_hyper_edge_index[t])
            total_cl += cl
            euc_outputs.append(h_euc[:current_batch_size])
            hyp_outputs.append(h_hyp_tan[:current_batch_size])

        # Stack: [B, T, d]
        euc_seq = torch.stack(euc_outputs, dim=1)
        hyp_seq = torch.stack(hyp_outputs, dim=1)

        if torch.any(torch.isnan(euc_seq)):
            print('[BotDAHG] NaN in Euclidean structural output')
        if torch.any(torch.isnan(hyp_seq)):
            print('[BotDAHG] NaN in Hyperbolic structural output')

        # Position encodings: [B, T, d]
        pos_cc = torch.stack(
            [self.pos_cc(all_cc[t])[:current_batch_size] for t in range(T)], dim=1)
        pos_bl = torch.stack(
            [self.pos_bl(all_bl[t])[:current_batch_size] for t in range(T)], dim=1)

        # exist_nodes: [T, B] → [B, T]
        exist_nodes = all_exist_nodes.transpose(0, 1)

        # 歐式時序: [B, d]
        h_euc_final = self.euc_temporal(euc_seq, pos_cc, pos_bl, exist_nodes)

        # 雙曲時序（HTGN 風格）: [B, d]
        h_hyp_final = self.hyp_temporal(hyp_seq, pos_cc, pos_bl, exist_nodes)

        if torch.any(torch.isnan(h_euc_final)):
            print('[BotDAHG] NaN in Euclidean temporal output')
        if torch.any(torch.isnan(h_hyp_final)):
            print('[BotDAHG] NaN in Hyperbolic temporal output')

        # M2GNN 融合: λ·h_hyp + (1-λ)·h_euc
        lam = torch.sigmoid(self.lambda_raw)
        h_fused = lam * h_hyp_final + (1 - lam) * h_euc_final

        logits = self.classifier(h_fused)  # [B, 2]

        if torch.any(torch.isnan(logits)):
            print('[BotDAHG] NaN in logits')

        clw = torch.nn.functional.softplus(self.contrastive_loss_weight)
        return logits, total_cl * clw
