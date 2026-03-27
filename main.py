import os
from copy import deepcopy
import torch
from config import get_train_args
from utils.loss import all_snapshots_loss
from utils.metrics import is_better, null_metrics, compute_metrics_one_snapshot
from utils.dataset import Dataset
from pytorch_lightning import seed_everything
from tqdm import tqdm
from models.model import BotDAHG


class Trainer:
    def __init__(self, args):
        self.args = args

        self.dataset = Dataset(
            args.dataset_name, args.interval, args.batch_size,
            args.seed, args.window_size, args.device)

        ds = self.dataset

        # Class-weighted loss to handle bot/human imbalance (~10% bots in Twibot-22)
        lbl = ds.labels
        valid = lbl[lbl < 2]   # exclude padding label 3
        n_human = (valid == 0).sum().float()
        n_bot   = (valid == 1).sum().float()
        w_human = (n_human + n_bot) / (2.0 * n_human)
        w_bot   = (n_human + n_bot) / (2.0 * n_bot)
        class_weight = torch.tensor([w_human, w_bot], device=args.device)
        print(f'Class weights: human={w_human:.3f}, bot={w_bot:.3f}')
        self.criterion = torch.nn.CrossEntropyLoss(weight=class_weight, reduction='mean')
        self.des_tensor      = ds.des_tensor
        self.tweets_tensor   = ds.tweets_tensor
        self.num_prop        = ds.num_prop
        self.category_prop   = ds.category_prop
        self.labels          = ds.labels

        self.train_right   = ds.train_right
        self.train_n_id    = ds.train_n_id
        self.train_edge_index = ds.train_edge_index
        self.train_edge_type  = ds.train_edge_type
        self.train_exist_nodes = ds.train_exist_nodes
        self.train_cc      = ds.train_clustering_coefficient
        self.train_bl      = ds.train_bidirectional_links_ratio
        self.train_hyp_ei  = ds.train_hyper_edge_index

        self.val_right   = ds.val_right
        self.val_n_id    = ds.val_n_id
        self.val_edge_index = ds.val_edge_index
        self.val_edge_type  = ds.val_edge_type
        self.val_exist_nodes = ds.val_exist_nodes
        self.val_cc      = ds.val_clustering_coefficient
        self.val_bl      = ds.val_bidirectional_links_ratio
        self.val_hyp_ei  = ds.val_hyper_edge_index

        self.test_right   = ds.test_right
        self.test_n_id    = ds.test_n_id
        self.test_edge_index = ds.test_edge_index
        self.test_edge_type  = ds.test_edge_type
        self.test_exist_nodes = ds.test_exist_nodes
        self.test_cc      = ds.test_clustering_coefficient
        self.test_bl      = ds.test_bidirectional_links_ratio
        self.test_hyp_ei  = ds.test_hyper_edge_index

        if args.dataset_name == 'Twibot-20':
            pad = 3 * torch.ones(229580 - len(self.labels), device=args.device).long()
            self.labels = torch.cat((self.labels, pad), dim=0)

        self.args.window_size = ds.window_size

        self.model = BotDAHG(self.args).to(args.device)

        params = [
            {"params": self.model.node_feat_layer.parameters(),  "lr": args.structural_learning_rate},
            {"params": self.model.structural_layer.parameters(), "lr": args.structural_learning_rate},
            {"params": self.model.pos_cc.parameters(),           "lr": args.temporal_learning_rate},
            {"params": self.model.pos_bl.parameters(),           "lr": args.temporal_learning_rate},
            {"params": self.model.euc_temporal.parameters(),     "lr": args.temporal_learning_rate},
            # hyp_temporal & classifier use higher LR so the HGRU learns within 20 epochs
            {"params": self.model.hyp_temporal.parameters(),     "lr": args.contrastive_learning_rate},
            {"params": [self.model.lambda_raw],                  "lr": args.contrastive_learning_rate},
            {"params": self.model.classifier.parameters(),       "lr": args.contrastive_learning_rate},
            {"params": [self.model.contrastive_loss_weight],     "lr": args.contrastive_learning_rate},
        ]
        self.optimizer = torch.optim.AdamW(params, weight_decay=args.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=args.epoch, eta_min=0)

        self.best_val_metrics    = null_metrics()
        self.test_state_dict_list = []
        self.test_epoch_list     = []
        self.last_state_dict     = None

    # ------------------------------------------------------------------
    def _build_batch(self, batch_size, batch_n_id, batch_edge_index,
                     batch_exist_nodes, batch_cc, batch_bl, batch_hyp_ei):
        dev = self.args.device
        des_list    = [self.des_tensor[n].to(dev)      for n in batch_n_id]
        tweet_list  = [self.tweets_tensor[n].to(dev)   for n in batch_n_id]
        num_list    = [self.num_prop[n].to(dev)         for n in batch_n_id]
        cat_list    = [self.category_prop[n].to(dev)    for n in batch_n_id]
        ei_list     = [e.to(dev)                        for e in batch_edge_index]
        cc_list     = [c.to(dev)                        for c in batch_cc]
        bl_list     = [b.to(dev)                        for b in batch_bl]
        hyp_ei_list = [h.to(dev)                        for h in batch_hyp_ei]

        label_list  = torch.stack(
            [self.labels[n][:batch_size].to(dev) for n in batch_n_id], dim=0)   # [T, B]
        exist_list  = torch.stack(
            [e[:batch_size].to(dev) for e in batch_exist_nodes], dim=0)          # [T, B]

        return (des_list, tweet_list, num_list, cat_list,
                ei_list, cc_list, bl_list, hyp_ei_list,
                label_list, exist_list)

    def _forward_batch(self, batch_size, batch_n_id, batch_edge_index,
                       batch_exist_nodes, batch_cc, batch_bl, batch_hyp_ei):
        (des, tweet, num, cat, ei, cc, bl, hyp_ei,
         label_list, exist_list) = self._build_batch(
            batch_size, batch_n_id, batch_edge_index,
            batch_exist_nodes, batch_cc, batch_bl, batch_hyp_ei)

        logits, cl = self.model(des, tweet, num, cat, ei, cc, bl,
                                exist_list, hyp_ei, batch_size)  # logits [B,2]

        # Use last snapshot labels / exist for classification loss
        label_last = label_list[-1]    # [B]
        exist_last = exist_list[-1]    # [B]

        valid = exist_last == 1
        loss = self.criterion(logits[valid], label_last[valid])

        return logits, loss, label_last, exist_last, cl

    # ------------------------------------------------------------------
    def _run_epoch(self, right, n_id, edge_index, exist_nodes, cc, bl, hyp_ei, train=False):
        all_logits, all_labels, all_exist = [], [], []
        total_loss = 0.0

        iterator = tqdm(zip(right, n_id, edge_index, exist_nodes, cc, bl, hyp_ei)) if train \
                   else zip(right, n_id, edge_index, exist_nodes, cc, bl, hyp_ei)

        for batch_size, b_nid, b_ei, b_ex, b_cc, b_bl, b_hei in iterator:
            if train:
                self.optimizer.zero_grad()

            logits, loss, label_last, exist_last, cl = self._forward_batch(
                batch_size, b_nid, b_ei, b_ex, b_cc, b_bl, b_hei)

            clw = torch.nn.functional.softplus(self.model.contrastive_loss_weight)
            total = loss + cl * clw

            if train:
                total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            total_loss  += loss.item() / len(right)
            all_logits.append(logits.detach())
            all_labels.append(label_last)
            all_exist.append(exist_last)

        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        all_exist  = torch.cat(all_exist,  dim=0)

        metrics = compute_metrics_one_snapshot(all_labels, all_logits, all_exist)
        metrics['loss'] = total_loss
        return metrics

    # ------------------------------------------------------------------
    def train_per_epoch(self, epoch):
        self.model.train()
        metrics = self._run_epoch(
            self.train_right, self.train_n_id, self.train_edge_index,
            self.train_exist_nodes, self.train_cc, self.train_bl,
            self.train_hyp_ei, train=True)
        self.scheduler.step()
        clw = torch.nn.functional.softplus(self.model.contrastive_loss_weight).item()
        lam = torch.sigmoid(self.model.lambda_raw).item()
        print(f'Epoch-{epoch} train  loss={metrics["loss"]:.4f}  '
              f'acc={metrics["accuracy"]:.4f}  f1={metrics["f1"]:.4f}  '
              f'clw={clw:.4f}  λ={lam:.3f}')
        return metrics

    @torch.no_grad()
    def val_per_epoch(self, epoch):
        self.model.eval()
        metrics = self._run_epoch(
            self.val_right, self.val_n_id, self.val_edge_index,
            self.val_exist_nodes, self.val_cc, self.val_bl,
            self.val_hyp_ei)
        print(f'Epoch-{epoch} val    loss={metrics["loss"]:.4f}  '
              f'acc={metrics["accuracy"]:.4f}  f1={metrics["f1"]:.4f}')
        return metrics

    @torch.no_grad()
    def test_model(self, state_dict, tag='test'):
        self.model.load_state_dict(state_dict)
        self.model.eval()
        metrics = self._run_epoch(
            self.test_right, self.test_n_id, self.test_edge_index,
            self.test_exist_nodes, self.test_cc, self.test_bl,
            self.test_hyp_ei)
        print(f'[{tag}] loss={metrics["loss"]:.4f}  '
              f'acc={metrics["accuracy"]:.4f}  f1={metrics["f1"]:.4f}  '
              f'precision={metrics["precision"]:.4f}  recall={metrics["recall"]:.4f}')
        return metrics

    # ------------------------------------------------------------------
    def train(self):
        no_improve = 0
        for epoch in range(self.args.epoch):
            self.train_per_epoch(epoch)
            val_metrics = self.val_per_epoch(epoch)
            self.last_state_dict = deepcopy(self.model.state_dict())

            if is_better(val_metrics, self.best_val_metrics):
                self.best_val_metrics = val_metrics
                self.test_state_dict_list.append(deepcopy(self.model.state_dict()))
                self.test_epoch_list.append(epoch)
                no_improve = 0
            else:
                no_improve += 1

            if self.args.early_stop and no_improve >= self.args.patience:
                print(f'Early stop at epoch {epoch}')
                break

        # Test
        if self.args.early_stop and self.test_state_dict_list:
            best_sd = self.test_state_dict_list[-1]
            best_epoch = self.test_epoch_list[-1]
            test_metrics = self.test_model(best_sd, tag=f'best-epoch-{best_epoch}')
        else:
            test_metrics = self.test_model(self.last_state_dict, tag='last-epoch')

        # Save
        os.makedirs(f'output/{self.args.dataset_name}', exist_ok=True)
        fname = (f"{self.args.interval}_{self.args.seed}_"
                 f"{test_metrics['accuracy']:.4f}_{test_metrics['f1']:.4f}.pt")
        torch.save(self.model.state_dict(),
                   f'output/{self.args.dataset_name}/{fname}')
        print(f'Model saved: output/{self.args.dataset_name}/{fname}')


def main(args):
    seed_everything(args.seed)
    trainer = Trainer(args)
    trainer.train()


if __name__ == '__main__':
    args = get_train_args()
    print(args)
    main(args)
