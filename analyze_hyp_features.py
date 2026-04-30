"""
Diagnostic: verify that hyperbolic-space features carry unique signal
for bot detection on MGTAB.

Tests:
  1. Prototype distance distributions  (d_L(z, P_bot/human) for bots vs humans)
  2. x0 (timelike) component distributions
  3. Logistic regression on different feature sets:
       A. Only hyperbolic prototype distances  [d_L(z,P_0), d_L(z,P_1)]   2-dim
       B. Only logmap0(z) tangent coordinates                             128-dim
       C. Euclidean prototype distances in logmap0 space                    2-dim
       D. Original raw features (788-dim, Euclidean baseline)
       E. (A) + (D) : raw features + hyp distances                       790-dim
       F. (B) + (D) : raw features + tangent coords                      916-dim
  4. Separation ratio: how well d_L separates bots from humans vs
     how well Euclidean distance does the same
"""

import sys
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

# ── make sure BotDAHG is in path ─────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from models.HyperPCGNN import HyperPCGNN
from models.LorentzUtils import lorentz_distance, logmap0

# ── helpers ───────────────────────────────────────────────────────────────────

def standardize(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    mu  = ref.mean(0, keepdim=True)
    std = ref.std(0, keepdim=True).clamp(min=1e-6)
    return (x - mu) / std


def lr_eval(X_train, y_train, X_test, y_test, tag: str, max_iter=1000):
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)
    clf = LogisticRegression(max_iter=max_iter, C=1.0, solver="lbfgs",
                             multi_class="auto", n_jobs=-1)
    clf.fit(X_tr, y_train)
    pred = clf.predict(X_te)
    acc = accuracy_score(y_test, pred)
    f1  = f1_score(y_test, pred, zero_division=0)
    print(f"  [{tag:<50s}] acc={acc:.4f}  f1={f1:.4f}")
    return acc, f1


def sep_ratio(vals_bot: np.ndarray, vals_human: np.ndarray) -> float:
    """(mean_human - mean_bot) / (std_bot + std_human) — larger = better separated."""
    return (vals_human.mean() - vals_bot.mean()) / (vals_bot.std() + vals_human.std() + 1e-9)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",      default="output/mgtab_hpcgnn_rel_noweight_seed89/best_model.pt")
    ap.add_argument("--data-root", default="/root/MGTAB")
    ap.add_argument("--device",    default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    root   = Path(args.data_root)

    # ── load MGTAB data ───────────────────────────────────────────────────────
    print("Loading MGTAB data …")
    features   = torch.load(root / "features.pt",    weights_only=False).float()
    labels     = torch.load(root / "labels_bot.pt",  weights_only=False).long()
    edge_index = torch.load(root / "edge_index.pt",  weights_only=False).long()
    edge_type  = torch.load(root / "edge_type.pt",   weights_only=False).long()

    num_users = features.size(0)
    n_train   = int(0.7 * num_users)
    n_val     = int(0.9 * num_users)

    # standardize on train stats (same as training)
    features = standardize(features, features[:n_train])

    train_idx = torch.arange(n_train)
    val_idx   = torch.arange(n_train, n_val)
    test_idx  = torch.arange(n_val, num_users)

    print(f"  users={num_users}  edges={edge_index.size(1)}  "
          f"train={n_train}  val={n_val-n_train}  test={num_users-n_val}")
    print(f"  bot ratio (test): {labels[test_idx].float().mean():.3f}")

    # ── load checkpoint ───────────────────────────────────────────────────────
    print(f"\nLoading checkpoint: {args.ckpt}")
    ck = torch.load(args.ckpt, weights_only=False, map_location="cpu")
    sd = ck["model"]
    print(f"  best_epoch={ck['best_epoch']}  "
          f"val_acc={ck['best_val_acc']:.4f}  "
          f"test_acc={ck['best_test_acc']:.4f}")

    # infer model hyper-params from state-dict shapes
    hidden_dim    = sd["proto_raw"].shape[1]
    # att: [num_relations, num_bases];  basis: [num_bases, d, d]
    num_relations = sd["layers.0.att"].shape[0]  if "layers.0.att"   in sd else 1
    num_bases     = sd["layers.0.att"].shape[1]  if "layers.0.att"   in sd else 4
    num_layers    = sum(1 for k in sd if k.startswith("layers.") and k.endswith(".linear.weight"))
    feat_dim      = sd["feat_proj.0.weight"].shape[1] if "feat_proj.0.weight" in sd else 0
    proj_dim      = sd["projector.2.weight"].shape[0]

    print(f"  model: hidden={hidden_dim}  layers={num_layers}  "
          f"feat_dim={feat_dim}  relations={num_relations}  bases={num_bases}")

    model = HyperPCGNN(
        feat_dim=feat_dim, hidden_dim=hidden_dim, num_layers=num_layers,
        K_init=1.0, dropout=0.0, proj_dim=proj_dim,
        num_relations=num_relations, num_bases=num_bases,
    )
    model.load_state_dict(sd)
    model.eval().to(device)

    features   = features.to(device)
    edge_index = edge_index.to(device)
    edge_type  = edge_type.to(device)
    labels     = labels.to(device)

    # ── full-graph inference ──────────────────────────────────────────────────
    print("\nRunning full-graph inference …")
    with torch.no_grad():
        K = model.K
        z = model.encode(
            None, None, None, None,
            edge_index, num_users,
            feat_x=features,
            edge_type=edge_type,
        )                               # [N, d+1]  on H^d_K
        P = model.get_prototypes()      # [2, d+1]

        # hyperbolic distances to each prototype
        dist0 = lorentz_distance(z, P[0:1].expand(num_users, -1), K)  # [N]  human proto
        dist1 = lorentz_distance(z, P[1:2].expand(num_users, -1), K)  # [N]  bot proto

        # tangent-space coordinates (logmap0)
        tang = logmap0(z, K)            # [N, d]

        # Euclidean prototype centroids in tangent space
        tang_np  = tang.cpu().numpy()
        labs_np  = labels.cpu().numpy()
        P_euc_0  = tang_np[labs_np == 0].mean(0)   # human centroid in tangent
        P_euc_1  = tang_np[labs_np == 1].mean(0)   # bot   centroid in tangent

        euc_d0 = np.linalg.norm(tang_np - P_euc_0, axis=1)  # Euclidean to human
        euc_d1 = np.linalg.norm(tang_np - P_euc_1, axis=1)  # Euclidean to bot

    d0_np   = dist0.cpu().numpy()
    d1_np   = dist1.cpu().numpy()
    z_x0_np = z[:, 0].cpu().numpy()    # timelike (depth) component
    feat_np = features.cpu().numpy()

    te = test_idx.numpy()
    tr = train_idx.numpy()
    y_te = labs_np[te]
    y_tr = labs_np[tr]

    # ── 1. Prototype distance distributions ───────────────────────────────────
    print("\n── 1. Hyperbolic distance to BOT prototype (d_L(z, P_bot)) ──")
    for split_name, idx in [("val", val_idx.numpy()), ("test", te)]:
        bots   = d1_np[idx][labs_np[idx] == 1]
        humans = d1_np[idx][labs_np[idx] == 0]
        ratio  = sep_ratio(bots, humans)
        print(f"  {split_name}:  bot  μ={bots.mean():.3f} σ={bots.std():.3f}  |  "
              f"human μ={humans.mean():.3f} σ={humans.std():.3f}  "
              f"sep={ratio:.3f}")

    print("\n── 2. Timelike (x₀) component — hierarchy depth ──")
    for split_name, idx in [("val", val_idx.numpy()), ("test", te)]:
        bots   = z_x0_np[idx][labs_np[idx] == 1]
        humans = z_x0_np[idx][labs_np[idx] == 0]
        ratio  = sep_ratio(bots, humans)
        print(f"  {split_name}:  bot  μ={bots.mean():.3f} σ={bots.std():.3f}  |  "
              f"human μ={humans.mean():.3f} σ={humans.std():.3f}  "
              f"sep={ratio:.3f}")

    print("\n── 3. Euclidean distance to bot CENTROID (in tangent space) ──")
    for split_name, idx in [("val", val_idx.numpy()), ("test", te)]:
        bots   = euc_d1[idx][labs_np[idx] == 1]
        humans = euc_d1[idx][labs_np[idx] == 0]
        ratio  = sep_ratio(bots, humans)
        print(f"  {split_name}:  bot  μ={bots.mean():.3f} σ={bots.std():.3f}  |  "
              f"human μ={humans.mean():.3f} σ={humans.std():.3f}  "
              f"sep={ratio:.3f}")

    # ── 4. Logistic regression ablations ─────────────────────────────────────
    print("\n── 4. Logistic regression classifiers (train → test) ──")

    hyp_dist = np.stack([d0_np, d1_np], axis=1)              # [N, 2]
    euc_dist = np.stack([euc_d0, euc_d1], axis=1)            # [N, 2]

    lr_eval(hyp_dist[tr], y_tr, hyp_dist[te], y_te,
            "A: hyp prototype dists (d_L × 2)")
    lr_eval(tang_np[tr],  y_tr, tang_np[te],  y_te,
            "B: logmap0(z) tangent coords (128-d)")
    lr_eval(euc_dist[tr], y_tr, euc_dist[te], y_te,
            "C: Euclid prototype dists in tangent (× 2)")
    lr_eval(feat_np[tr],  y_tr, feat_np[te],  y_te,
            "D: raw original features (788-d, Euclid)")
    lr_eval(np.hstack([feat_np[tr], hyp_dist[tr]]),
            y_tr,
            np.hstack([feat_np[te], hyp_dist[te]]),
            y_te,
            "E: raw + hyp dists (790-d)")
    lr_eval(np.hstack([feat_np[tr], tang_np[tr]]),
            y_tr,
            np.hstack([feat_np[te], tang_np[te]]),
            y_te,
            "F: raw + tangent coords (916-d)")

    # ── 5. Unique info: hyp dist delta vs Euclidean delta ────────────────────
    print("\n── 5. Separation: hyperbolic vs Euclidean (larger = better) ──")
    hyp_margin = d0_np - d1_np    # positive → closer to human proto (correct for humans)
    euc_margin = euc_d0 - euc_d1

    for split_name, idx in [("test", te)]:
        bots   = hyp_margin[idx][labs_np[idx] == 1]
        humans = hyp_margin[idx][labs_np[idx] == 0]
        sr_h   = sep_ratio(bots, humans)

        bots_e   = euc_margin[idx][labs_np[idx] == 1]
        humans_e = euc_margin[idx][labs_np[idx] == 0]
        sr_e   = sep_ratio(bots_e, humans_e)

        print(f"  {split_name}: hyp margin sep={sr_h:.3f}  |  euc margin sep={sr_e:.3f}  "
              f"  → hyp {'BETTER' if sr_h > sr_e else 'WORSE'} by {abs(sr_h-sr_e):.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
