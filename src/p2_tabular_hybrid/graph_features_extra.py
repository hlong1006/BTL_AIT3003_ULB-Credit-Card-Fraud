"""
Step 6: 2-hop neighbor aggregation & unsupervised snapshot graph embeddings.

Research question:
    Can leak-free 2-hop neighbor aggregations and per-snapshot unsupervised
    random-walk SVD (DeepWalk/NetMF-style) embeddings improve upon local93
    (with or without P1 graph features), and how do they compare against
    the built-in 72 1-hop aggregated features (full165)?

Strict anti-leakage rules:
    - Edges in Elliptic only connect nodes within the same timestep.
    - PCA for 2-hop mean aggregation and top-8 variance selection are fitted
      ONLY on train_time_mask (timesteps 1-28, unsupervised).
    - Snapshot embeddings are computed strictly per timestep (no labels used).
    - XGBoost max_depth in (4, 6) is selected on validation PR-AUC (seed 42)
      and evaluated across 3 seeds (42, 123, 456).

Outputs:
    outputs/predictions/snapshot_deepwalk_svd_embeddings.npy
    outputs/tables/p2_extra_graph_features_benchmark.csv
    outputs/figures/p2_extra_graph_features_comparison.png
"""
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.utils.extmath import randomized_svd
import xgboost as xgb

from src.p2_tabular_hybrid import common as C

SEEDS = [42, 123, 456]


def build_undirected_adjacency(edge_index: np.ndarray, n_nodes: int) -> sp.csr_matrix:
    """Symmetrized sparse binary adjacency with zero diagonal."""
    src = edge_index[0]
    dst = edge_index[1]
    rows = np.concatenate([src, dst])
    cols = np.concatenate([dst, src])
    data = np.ones(len(rows), dtype=np.float32)
    A = sp.csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))
    A.setdiag(0.0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    return A


def _sparse_neighbor_max(B: sp.csr_matrix, X_sub: np.ndarray) -> np.ndarray:
    """Compute per-node max over neighbors defined by nonzero entries of B."""
    n_nodes, n_cols = X_sub.shape
    rows, cols_nz = B.nonzero()
    deg = np.asarray(B.getnnz(axis=1)).ravel()
    out = np.zeros((n_nodes, n_cols), dtype=np.float32)
    has_nbr = deg > 0
    for j in range(n_cols):
        col_max = np.full(n_nodes, -np.inf, dtype=np.float32)
        np.maximum.at(col_max, rows, X_sub[cols_nz, j])
        out[has_nbr, j] = col_max[has_nbr]
    return out


def compute_two_hop_features(
    X_local: np.ndarray,
    A: sp.csr_matrix,
    train_time_mask: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, list[str]]:
    """
    Compute 33 leak-free 1-hop/2-hop neighborhood features:
      - two_hop_mean_pca_0..15 (16)
      - two_hop_deg_log1p (1)
      - one_hop_max_top8 (8)
      - two_hop_max_top8 (8)
    """
    n_nodes = X_local.shape[0]
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_local[train_time_mask])
    pca = PCA(n_components=16, random_state=seed)
    pca.fit(X_tr_scaled)
    X_pca16 = pca.transform(scaler.transform(X_local)).astype(np.float32)

    # 2-hop adjacency (excluding self-loops)
    A2 = (A @ A).tocsr()
    A2.setdiag(0.0)
    A2.eliminate_zeros()
    A2.data[:] = 1.0

    deg2 = np.asarray(A2.sum(axis=1)).ravel().astype(np.float32)
    inv_deg2 = np.where(deg2 > 0, 1.0 / np.maximum(deg2, 1.0), 0.0).astype(np.float32)
    A2_norm = sp.diags(inv_deg2) @ A2
    two_hop_mean = (A2_norm @ X_pca16).astype(np.float32)
    two_hop_deg = np.log1p(deg2).reshape(-1, 1).astype(np.float32)

    # Top-8 local features by variance on train_time_mask
    var_tr = X_local[train_time_mask].var(axis=0)
    top8_idx = np.argsort(-var_tr)[:8]
    X_top8 = X_local[:, top8_idx].astype(np.float32)

    one_hop_max = _sparse_neighbor_max(A, X_top8)
    two_hop_max = _sparse_neighbor_max(A2, X_top8)

    feats = np.hstack([two_hop_mean, two_hop_deg, one_hop_max, two_hop_max]).astype(np.float32)
    names = (
        [f"two_hop_pca_{i}" for i in range(16)]
        + ["two_hop_deg_log1p"]
        + [f"one_hop_max_local_{int(idx)+1}" for idx in top8_idx]
        + [f"two_hop_max_local_{int(idx)+1}" for idx in top8_idx]
    )
    return feats, names


def compute_snapshot_deepwalk_svd(
    A: sp.csr_matrix,
    timestep: np.ndarray,
    n_components: int = 16,
    seed: int = 42,
) -> np.ndarray:
    """
    Per-snapshot unsupervised DeepWalk/NetMF-style 2-step random walk SVD.
    Strictly isolated per timestep; zero label usage.
    """
    n_nodes = A.shape[0]
    emb = np.zeros((n_nodes, n_components), dtype=np.float32)

    for t in range(1, 50):
        idx = np.where(timestep == t)[0]
        if len(idx) == 0:
            continue
        A_t = A[idx][:, idx].tocsr()
        deg = np.asarray(A_t.sum(axis=1)).ravel().astype(np.float32)
        inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
        P_t = sp.diags(inv_deg) @ A_t
        M_t = 0.5 * P_t + 0.5 * (P_t @ P_t)
        k = min(n_components, max(1, len(idx) - 1))
        U, S, _ = randomized_svd(M_t, n_components=k, n_iter=5, random_state=seed)
        emb[idx, :k] = (U * np.sqrt(np.maximum(S, 0.0))).astype(np.float32)

    return emb


def fit_xgb(X, y, tr, va, seed, max_depth):
    spw = float((y[tr] == 0).sum() / (y[tr] == 1).sum())
    model = xgb.XGBClassifier(
        n_estimators=600,
        max_depth=max_depth,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=40,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    return model.predict_proba(X)[:, 1].astype(np.float32)


def main():
    t0 = time.perf_counter()
    C.ensure_dirs()
    base = C.load_base()
    X_local = base["X_local"].astype(np.float32)
    X_full = base["X_full"].astype(np.float32)
    y = base["y"].astype(int)
    ts = base["timestep"]
    ei = base["edge_index"]
    train_time_mask = base["train_time_mask"].astype(bool)
    tr, va, te = C.split_idx(base)

    # Verify edges are strictly within the same timestep
    assert (ts[ei[0]] == ts[ei[1]]).all(), "Cross-timestep edge detected!"

    print("Building undirected adjacency & 2-hop features...")
    A = build_undirected_adjacency(ei, len(y))
    F_2hop, _ = compute_two_hop_features(X_local, A, train_time_mask, seed=42)

    print("Computing per-snapshot DeepWalk/NetMF SVD embeddings (16-d)...")
    E_dw = compute_snapshot_deepwalk_svd(A, ts, n_components=16, seed=42)
    np.save(C.PRED_DIR / "snapshot_deepwalk_svd_embeddings.npy", E_dw)

    G_p1, _ = C.load_graph_features(base["tx_ids"])

    configs = {
        "local93": X_local,
        "local93+graph(P1)": np.hstack([X_local, G_p1]),
        "local93+2hop": np.hstack([X_local, F_2hop]),
        "local93+deepwalk_emb": np.hstack([X_local, E_dw]),
        "local93+graph+2hop+deepwalk": np.hstack([X_local, G_p1, F_2hop, E_dw]),
        "full165": X_full,
        "full165+graph+2hop+deepwalk": np.hstack([X_full, G_p1, F_2hop, E_dw]),
    }

    run_rows = []
    for cfg_name, X_mat in configs.items():
        best_depth = max(
            (4, 6),
            key=lambda d: C.eval_split(y, fit_xgb(X_mat, y, tr, va, 42, d), va)["pr_auc"],
        )
        for seed in SEEDS:
            probs = fit_xgb(X_mat, y, tr, va, seed, best_depth)
            for split_name, idx in [("val", va), ("test", te)]:
                m = C.eval_split(y, probs, idx, threshold=0.5)
                run_rows.append({
                    "config": cfg_name,
                    "n_features": int(X_mat.shape[1]),
                    "best_depth": int(best_depth),
                    "seed": int(seed),
                    "split": split_name,
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                    "f1": m["f1"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                })
        print(f"  [{cfg_name:28s}] dim={X_mat.shape[1]:3d} depth={best_depth} done", flush=True)

    runs_df = pd.DataFrame(run_rows)
    agg = runs_df.groupby(["config", "n_features", "best_depth", "split"])[
        ["pr_auc", "roc_auc", "f1", "precision", "recall"]
    ].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()

    # Preserve readable order
    order_map = {name: i for i, name in enumerate(configs.keys())}
    agg["order"] = agg["config"].map(order_map)
    agg = agg.sort_values(["split", "order"]).drop(columns=["order"]).reset_index(drop=True)
    agg.to_csv(C.TABLE_DIR / "p2_extra_graph_features_benchmark.csv", index=False)

    # Plot Test PR-AUC & F1 comparison
    test_agg = agg[agg["split"] == "test"].copy()
    x = np.arange(len(test_agg))
    width = 0.36
    label_map = {
        "local93": "Cục bộ\n(93)",
        "local93+graph(P1)": "+ Đồ thị\n(P1)",
        "local93+2hop": "+ Láng giềng\n2-hop",
        "local93+deepwalk_emb": "+ DeepWalk\n(SVD)",
        "local93+graph+2hop+deepwalk": "Cục bộ +\nTất cả đồ thị",
        "full165": "Đầy đủ\n(165)",
        "full165+graph+2hop+deepwalk": "165 +\nTất cả đồ thị",
    }
    x_labels = [label_map.get(c, c) for c in test_agg["config"]]

    fig, ax = plt.subplots(figsize=(11, 5.2))
    b1 = ax.bar(
        x - width / 2,
        test_agg["pr_auc_mean"],
        width,
        yerr=test_agg["pr_auc_std"],
        capsize=4,
        color="#2980b9",
        label="PR-AUC (Test)",
    )
    b2 = ax.bar(
        x + width / 2,
        test_agg["f1_mean"],
        width,
        yerr=test_agg["f1_std"],
        capsize=4,
        color="#27ae60",
        label="F1 (Test)",
    )
    for bar, err in zip(list(b1) + list(b2), list(test_agg["pr_auc_std"]) + list(test_agg["f1_std"])):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + err + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=0, ha="center", fontsize=9.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Điểm đánh giá (trung bình 3 seed)")
    ax.set_title("Hiệu năng XGBoost khi bổ sung đặc trưng đồ thị", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "p2_extra_graph_features_comparison.png", dpi=200)
    plt.close(fig)

    print("\n=== TEST RESULTS (3 seeds mean ± std) ===")
    print(
        test_agg[["config", "n_features", "pr_auc_mean", "pr_auc_std", "f1_mean", "f1_std"]]
        .round(4)
        .to_string(index=False)
    )
    print(f"Completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
