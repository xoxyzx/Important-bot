"""
HyperPCGNN training script.
Supports Twibot-20, Twibot-22, MGTAB.

Key differences vs baseline:
  - Lorentz HGCN (not Poincaré ball)
  - Prototype-distance classifier instead of linear FC
  - CL = original graph vs DropEdge augmented graph (same encoder)
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from tqdm import tqdm

from models.HyperPCGNN import HyperPCGNN
from models.LorentzUtils import logmap0


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Logger:
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / "train.log"
        self.log_path.write_text("")

    def log(self, msg: str) -> None:
        print(msg, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    if labels.numel() == 0:
        return {"acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    pred = logits.argmax(dim=-1)
    acc  = float((pred == labels).float().mean())
    tp   = int(((pred == 1) & (labels == 1)).sum())
    fp   = int(((pred == 1) & (labels == 0)).sum())
    fn   = int(((pred == 0) & (labels == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1   = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return {"acc": acc, "precision": float(prec), "recall": float(rec), "f1": float(f1)}


def is_better(val_m: dict, best_f1: float, best_acc: float, metric: str = "f1") -> bool:
    if metric == "acc":
        if val_m["acc"] > best_acc:
            return True
        return math.isclose(val_m["acc"], best_acc) and val_m["f1"] > best_f1
    # default: f1-primary
    if val_m["f1"] > best_f1:
        return True
    return math.isclose(val_m["f1"], best_f1) and val_m["acc"] > best_acc


def standardize(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return (x - ref.mean(0, keepdim=True)) / ref.std(0, keepdim=True).clamp(min=1e-6)


# ---------------------------------------------------------------------------
# CL helpers
# ---------------------------------------------------------------------------

def sym_cl_loss(z0: torch.Tensor, z1: torch.Tensor, temperature: float) -> torch.Tensor:
    if z0.size(0) < 2:
        return z0.new_zeros(())
    z0 = F.normalize(z0, dim=-1)
    z1 = F.normalize(z1, dim=-1)
    tau = max(temperature, 1e-6)
    target = torch.arange(z0.size(0), device=z0.device)
    return 0.5 * (
        F.cross_entropy(z0 @ z1.t() / tau, target) +
        F.cross_entropy(z1 @ z0.t() / tau, target)
    )


def drop_edges(edge_index: torch.Tensor, rate: float,
               edge_attr: torch.Tensor | None = None):
    """Drop edges randomly at `rate`.  Returns (ei, attr) or just ei."""
    if rate <= 0.0 or edge_index.size(1) == 0:
        return (edge_index, edge_attr) if edge_attr is not None else edge_index
    keep = torch.rand(edge_index.size(1), device=edge_index.device) > rate
    ei   = edge_index[:, keep].contiguous()
    if edge_attr is not None:
        return ei, edge_attr[keep].contiguous()
    return ei


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def build_graph(args, logger: Logger):
    processed = Path(args.data_root) / "processed_data"

    des       = torch.load(processed / "des_tensor.pt",            weights_only=False).float()
    tweets    = torch.load(processed / "tweets_tensor.pt",         weights_only=False).float()
    num_props = torch.load(processed / "num_properties_tensor.pt", weights_only=False).float()
    cat_props = torch.load(processed / "cat_properties_tensor.pt", weights_only=False).float()

    edge_path  = Path(args.edge_index_path) if args.edge_index_path else processed / "edge_index.pt"
    edge_index = torch.load(edge_path, weights_only=False).long().contiguous()

    edge_type_path = processed / "edge_type.pt"
    edge_type = (
        torch.load(edge_type_path, weights_only=False).long().contiguous()
        if edge_type_path.exists() else None
    )

    labels    = torch.load(processed / "label.pt",     weights_only=False).long()
    train_idx = torch.load(processed / "train_idx.pt", weights_only=False).long().contiguous()
    val_idx   = torch.load(processed / "val_idx.pt",   weights_only=False).long().contiguous()
    test_idx  = torch.load(processed / "test_idx.pt",  weights_only=False).long().contiguous()

    num_users = des.size(0)
    if args.max_user_nodes > 0:
        num_users  = min(num_users, args.max_user_nodes)
        des        = des[:num_users]
        tweets     = tweets[:num_users]
        num_props  = num_props[:num_users]
        cat_props  = cat_props[:num_users]
        mask       = (edge_index[0] < num_users) & (edge_index[1] < num_users)
        edge_index = edge_index[:, mask].contiguous()
        if edge_type is not None:
            edge_type = edge_type[mask].contiguous()
        labels     = labels[:num_users]
        train_idx  = train_idx[train_idx < num_users].contiguous()
        val_idx    = val_idx[val_idx < num_users].contiguous()
        test_idx   = test_idx[test_idx < num_users].contiguous()

    # train-stats standardisation
    des       = standardize(des,       des[train_idx])
    tweets    = standardize(tweets,    tweets[train_idx])
    num_props = standardize(num_props, num_props[train_idx])

    labels_full = torch.full((num_users,), -1, dtype=torch.long)
    labels_full[:min(labels.numel(), num_users)] = labels[:num_users]

    graph = Data(
        des_x=des.contiguous(), tweet_x=tweets.contiguous(),
        num_x=num_props.contiguous(), cat_x=cat_props.contiguous(),
        edge_index=edge_index,
        edge_type=edge_type if edge_type is not None else torch.zeros(edge_index.size(1), dtype=torch.long),
        y=labels_full.contiguous(), num_nodes=num_users,
    )
    logger.log(
        f"[Data] users={num_users} edges={edge_index.size(1)} "
        f"train={train_idx.numel()} val={val_idx.numel()} test={test_idx.numel()}"
    )
    return graph, train_idx, val_idx, test_idx


def build_graph_mgtab(args, logger: Logger):
    """Load MGTAB dataset (single unified feature vector, bot label=y2)."""
    root = Path(args.data_root)

    features   = torch.load(root / "features.pt",    weights_only=False).float()
    labels     = torch.load(root / "labels_bot.pt",  weights_only=False).long()
    edge_index = torch.load(root / "edge_index.pt",  weights_only=False).long().contiguous()
    edge_type  = torch.load(root / "edge_type.pt",   weights_only=False).long().contiguous()

    num_users = features.size(0)
    # standardize features using train-set stats
    n_train = int(0.7 * num_users)
    n_val   = int(0.9 * num_users)
    features = standardize(features, features[:n_train])

    train_idx = torch.arange(n_train, dtype=torch.long)
    val_idx   = torch.arange(n_train, n_val, dtype=torch.long)
    test_idx  = torch.arange(n_val, num_users, dtype=torch.long)

    graph = Data(
        feat_x=features.contiguous(),
        edge_index=edge_index,
        edge_type=edge_type,
        y=labels.contiguous(), num_nodes=num_users,
    )
    logger.log(
        f"[Data/MGTAB] users={num_users} edges={edge_index.size(1)} "
        f"edge_types={edge_type.max().item()+1} "
        f"train={train_idx.numel()} val={val_idx.numel()} test={test_idx.numel()} "
        f"feat_dim={features.size(1)}"
    )
    return graph, train_idx, val_idx, test_idx


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _batch_feats(batch, unified: bool):
    """Return (des_x, tweet_x, num_x, cat_x, feat_x, edge_type) depending on mode."""
    et = getattr(batch, "edge_type", None)
    if unified:
        return None, None, None, None, batch.feat_x, et
    return batch.des_x, batch.tweet_x, batch.num_x, batch.cat_x, getattr(batch, "feat_x", None), et


def evaluate_loader(model: HyperPCGNN, loader, device) -> dict[str, float]:
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch  = batch.to(device)
            seed   = int(batch.batch_size)
            des_x, tweet_x, num_x, cat_x, feat_x, edge_type = _batch_feats(batch, model.unified)
            logits, _ = model(
                des_x, tweet_x, num_x, cat_x,
                batch.edge_index, seed, feat_x, edge_type,
            )
            all_logits.append(logits)
            all_labels.append(batch.y[:seed])
    return compute_metrics(torch.cat(all_logits), torch.cat(all_labels))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    set_seed(args.seed)
    logger = Logger(args.output_dir)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    logger.log(
        f"[Setup] device={device} seed={args.seed} dataset={args.dataset_name} "
        f"hidden={args.hidden_dim} layers={args.num_layers} K_init={args.K_init} "
        f"lr={args.lr} wd={args.weight_decay} "
        f"lambda_cl={args.lambda_cl} tau={args.cl_temperature} "
        f"drop_rate={args.drop_rate} ls={args.label_smoothing} "
        f"batch={args.batch_size} epochs={args.epochs}"
    )

    if args.dataset_name == "MGTAB":
        graph, train_idx, val_idx, test_idx = build_graph_mgtab(args, logger)
    else:
        graph, train_idx, val_idx, test_idx = build_graph(args, logger)
    graph     = graph.to(device)
    train_idx = train_idx.to(device)
    val_idx   = val_idx.to(device)
    test_idx  = test_idx.to(device)

    unified       = (args.dataset_name == "MGTAB")
    num_relations = args.num_relations
    num_bases     = args.num_bases
    if unified:
        model = HyperPCGNN(
            feat_dim      = graph.feat_x.size(1),
            hidden_dim    = args.hidden_dim,
            num_layers    = args.num_layers,
            K_init        = args.K_init,
            dropout       = args.dropout,
            proj_dim      = args.proj_dim,
            num_relations = num_relations,
            num_bases     = num_bases,
        ).to(device)
    else:
        model = HyperPCGNN(
            des_dim       = graph.des_x.size(1),
            tweet_dim     = graph.tweet_x.size(1),
            num_dim       = graph.num_x.size(1),
            cat_dim       = graph.cat_x.size(1),
            hidden_dim    = args.hidden_dim,
            num_layers    = args.num_layers,
            K_init        = args.K_init,
            dropout       = args.dropout,
            proj_dim      = args.proj_dim,
            num_relations = num_relations,
            num_bases     = num_bases,
        ).to(device)

    # class-weighted CE for imbalanced datasets (e.g. MGTAB 73/27)
    if args.class_weight > 0.0:
        # weight[0]=1.0 (human), weight[1]=args.class_weight (bot)
        ce_weight = torch.tensor([1.0, args.class_weight], device=device)
    else:
        ce_weight = None

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.log(f"[Model] params={n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    nn_s      = args.num_neighbors
    graph_cpu = graph.cpu()
    # NeighborLoader needs a node feature tensor as the anchor
    # Use feat_x for MGTAB, des_x for Twibot
    loader_kwargs = dict(batch_size=args.batch_size, num_neighbors=nn_s)
    train_loader      = NeighborLoader(graph_cpu, input_nodes=train_idx.cpu(), shuffle=True,  **loader_kwargs)
    eval_train_loader = NeighborLoader(graph_cpu, input_nodes=train_idx.cpu(), shuffle=False, **loader_kwargs)
    val_loader        = NeighborLoader(graph_cpu, input_nodes=val_idx.cpu(),   shuffle=False, **loader_kwargs)
    test_loader       = NeighborLoader(graph_cpu, input_nodes=test_idx.cpu(),  shuffle=False, **loader_kwargs)

    best_val_f1  = -1.0
    best_val_acc = -1.0
    best_state   = None
    no_improve   = 0
    history      = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_ce = total_cl = total_n = 0.0
        total_norm = 0.0  # mean tangent norm tracker

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)
        for batch in pbar:
            batch  = batch.to(device)
            seed   = int(batch.batch_size)
            labels = batch.y[:seed]
            if labels.numel() == 0:
                continue

            des_x, tweet_x, num_x, cat_x, feat_x, edge_type = _batch_feats(batch, unified)
            N = feat_x.size(0) if unified else des_x.size(0)

            optimizer.zero_grad()

            # ---- original graph forward (CE loss) ----
            logits, z_orig = model(
                des_x, tweet_x, num_x, cat_x,
                batch.edge_index, seed, feat_x, edge_type,
            )
            ce_loss = F.cross_entropy(logits, labels,
                                      label_smoothing=args.label_smoothing,
                                      weight=ce_weight)

            # ---- augmented graph forward (CL loss) ----
            cl_loss = ce_loss.new_zeros(())
            if args.lambda_cl > 0.0:
                ei_aug, et_aug = drop_edges(batch.edge_index, args.drop_rate, edge_type)
                z_aug  = model.encode(
                    des_x, tweet_x, num_x, cat_x,
                    ei_aug, N, feat_x, et_aug,
                )[:seed]

                K = model.K
                proj_orig = model.projector(logmap0(z_orig, K))
                proj_aug  = model.projector(logmap0(z_aug,  K))
                cl_loss   = sym_cl_loss(proj_orig, proj_aug, args.cl_temperature)

            loss = ce_loss + args.lambda_cl * cl_loss

            # NaN guard: skip batch if loss explodes
            if not torch.isfinite(loss):
                optimizer.zero_grad()
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()

            # track mean spatial norm of seed embeddings (diagnostic)
            with torch.no_grad():
                total_norm += float(z_orig[:, 1:].norm(dim=-1).mean()) * seed

            total_ce += ce_loss.item() * seed
            total_cl += cl_loss.item() * seed
            total_n  += seed
            pbar.set_postfix(
                ce=f"{ce_loss:.4f}", cl=f"{cl_loss:.4f}",
                K=f"{model.K.detach().item():.3f}",
            )

        ep_ce      = total_ce  / max(total_n, 1)
        ep_cl      = total_cl  / max(total_n, 1)
        ep_norm    = total_norm / max(total_n, 1)

        train_m = evaluate_loader(model, eval_train_loader, device)
        val_m   = evaluate_loader(model, val_loader,        device)
        test_m  = evaluate_loader(model, test_loader,       device)
        model.train()

        K_val = model.K.detach().item()
        with torch.no_grad():
            P     = model.get_prototypes()
            pdist = float(model.K.sqrt() * torch.acosh(
                (-((P[0] * P[1]).sum() - 2 * P[0, 0] * P[1, 0])
                 / model.K).clamp(min=1.0 + 1e-5)
            ).item())

        logger.log(
            f"[E{epoch}/{args.epochs}] ce={ep_ce:.4f} cl={ep_cl:.4f} "
            f"K={K_val:.4f} pdist={pdist:.3f} mnorm={ep_norm:.3f} "
            f"tr_acc={train_m['acc']:.4f} tr_f1={train_m['f1']:.4f} "
            f"val_acc={val_m['acc']:.4f} val_f1={val_m['f1']:.4f} "
            f"val_p={val_m['precision']:.4f} val_r={val_m['recall']:.4f} "
            f"te_acc={test_m['acc']:.4f} te_f1={test_m['f1']:.4f} "
            f"te_p={test_m['precision']:.4f} te_r={test_m['recall']:.4f}"
        )
        history.append({"epoch": epoch, "ce": ep_ce, "cl": ep_cl,
                        "K": K_val, "pdist": pdist, "mnorm": ep_norm,
                        "train": train_m, "val": val_m, "test": test_m})

        if is_better(val_m, best_val_f1, best_val_acc, args.early_stop_metric):
            best_val_f1  = val_m["f1"]
            best_val_acc = val_m["acc"]
            no_improve   = 0
            best_state   = {
                "model":               {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "best_epoch":          epoch,
                "best_val_acc":        val_m["acc"],
                "best_val_f1":         val_m["f1"],
                "best_val_precision":  val_m["precision"],
                "best_val_recall":     val_m["recall"],
                "best_test_acc":       test_m["acc"],
                "best_test_f1":        test_m["f1"],
                "best_test_precision": test_m["precision"],
                "best_test_recall":    test_m["recall"],
            }
            torch.save(best_state, Path(args.output_dir) / "best_model.pt")
        else:
            no_improve += 1

        if args.early_stop_patience > 0 and no_improve >= args.early_stop_patience:
            logger.log(f"[EarlyStop] epoch={epoch} patience={args.early_stop_patience}")
            break

    metrics = {k: best_state[k] if best_state else (0 if k != "best_epoch" else -1)
               for k in ["best_epoch", "best_val_acc", "best_val_f1", "best_val_precision",
                          "best_val_recall", "best_test_acc", "best_test_f1",
                          "best_test_precision", "best_test_recall"]}
    Path(args.output_dir, "metrics.json").write_text(json.dumps(metrics, indent=2))
    Path(args.output_dir, "epoch_history.json").write_text(json.dumps(history, indent=2))
    logger.log(f"[Done] best_epoch={metrics['best_epoch']} best_test_f1={metrics['best_test_f1']:.4f}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-name",      type=str,   default="Twibot-20",
                   choices=["Twibot-20", "Twibot-22", "MGTAB"])
    p.add_argument("--data-root",         type=str,   default="/root/DATA/Twibot-20")
    p.add_argument("--edge-index-path",   type=str,   default="")
    p.add_argument("--output-dir",        type=str,   default="/root/BotDAHG/output/twibot20_hpcgnn")
    p.add_argument("--device",            type=str,   default="cuda:0")
    p.add_argument("--seed",              type=int,   default=89)
    p.add_argument("--epochs",            type=int,   default=30)
    p.add_argument("--lr",                type=float, default=3e-4)
    p.add_argument("--weight-decay",      type=float, default=1e-4)
    p.add_argument("--hidden-dim",        type=int,   default=None)
    p.add_argument("--num-layers",        type=int,   default=2)
    p.add_argument("--K-init",            type=float, default=1.0)
    p.add_argument("--dropout",           type=float, default=0.1)
    p.add_argument("--proj-dim",          type=int,   default=64)
    p.add_argument("--batch-size",        type=int,   default=None)
    p.add_argument("--num-neighbors",     type=int,   nargs="*", default=[512, 512])
    p.add_argument("--max-user-nodes",    type=int,   default=0)
    p.add_argument("--lambda-cl",         type=float, default=0.05)
    p.add_argument("--cl-temperature",    type=float, default=0.1)
    p.add_argument("--drop-rate",         type=float, default=0.3)
    p.add_argument("--label-smoothing",   type=float, default=0.1)
    p.add_argument("--early-stop-patience", type=int,   default=10)
    p.add_argument("--grad-clip",           type=float, default=1.0)
    p.add_argument("--num-relations",       type=int,   default=1,
                   help="number of edge types for RGCN (1=uniform aggregation)")
    p.add_argument("--num-bases",           type=int,   default=4,
                   help="bases for RGCN basis decomposition")
    p.add_argument("--class-weight",        type=float, default=0.0,
                   help="weight for class-1 (bot) in CE loss (0=uniform)")
    p.add_argument("--early-stop-metric",   type=str,   default="f1",
                   choices=["f1", "acc"],
                   help="val metric for best-model selection and early stopping")
    args = p.parse_args()
    # dataset-specific defaults
    if args.hidden_dim is None:
        if args.dataset_name == "Twibot-22":
            args.hidden_dim = 64
        elif args.dataset_name == "MGTAB":
            args.hidden_dim = 128
        else:
            args.hidden_dim = 128
    if args.batch_size is None:
        if args.dataset_name == "Twibot-22":
            args.batch_size = 256
        elif args.dataset_name == "MGTAB":
            args.batch_size = 128
        else:
            args.batch_size = 64
    return args


if __name__ == "__main__":
    train(parse_args())
