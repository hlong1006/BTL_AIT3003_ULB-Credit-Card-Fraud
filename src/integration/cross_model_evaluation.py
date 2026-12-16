"""
Cross-model integration script (Day 10-11 milestone):
Combines P0, P1, P2, P3, and P4 predictions into unified comparison tables
and figures:
    1. outputs/tables/master_model_comparison.csv
    2. outputs/tables/p4_cross_model_drift.csv
    3. outputs/figures/p4_cross_model_drift.png
    4. outputs/tables/p0_cross_model_cost.csv
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.p0_data_cost.metrics import evaluate_binary_classifier
from src.p4_drift_streaming.drift import load_data, TEST_TIMESTEPS, VAL_TIMESTEPS
from src.p4_drift_streaming.streaming import select_threshold_f1, select_threshold_cost, COST_RATIOS, C_FP

ROOT = Path(__file__).resolve().parents[2]
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"
PRED_DIR = ROOT / "outputs" / "predictions"


def load_models_probs():
    specs = [
        ("P0_Baseline_XGB", PRED_DIR / "baseline_xgb_probs.npy"),
        ("P2_Best_Tabular", PRED_DIR / "best_tabular_probs.npy"),
        ("P2_Best_Hybrid_XGB_GNN", PRED_DIR / "best_hybrid_probs.npy"),
        ("P3_Best_GNN", PRED_DIR / "best_gnn_probs.npy"),
        ("P4_Streaming_S2_Window5", PRED_DIR / "p4_S2_window5_probs.npy"),
    ]
    out = {}
    for name, path in specs:
        if path.exists():
            out[name] = np.load(path).astype(np.float64).reshape(-1)
    return out


def build_master_comparison(data, probs_map):
    y = data["y"]
    ts = data["timestep"]
    val_mask = data["val_mask"]
    test_mask = data["test_mask"]
    pre_mask = test_mask & (ts < 43)
    post_mask = test_mask & (ts >= 43)

    rows = []
    # Include unsupervised baselines from P0 if available
    for uname, upath in [
        ("P0_Unsup_IsolationForest", PRED_DIR / "isolation_forest_scores.npy"),
        ("P0_Unsup_Autoencoder", PRED_DIR / "autoencoder_scores.npy"),
        ("P0_Unsup_LOF", PRED_DIR / "lof_scores.npy"),
    ]:
        if upath.exists():
            sc = np.load(upath).astype(np.float64).reshape(-1)
            thr = select_threshold_f1(y[val_mask], sc[val_mask])
            m_all = evaluate_binary_classifier(y[test_mask], sc[test_mask], threshold=thr)
            m_pre = evaluate_binary_classifier(y[pre_mask], sc[pre_mask], threshold=thr)
            m_post = evaluate_binary_classifier(y[post_mask], sc[post_mask], threshold=thr)
            rows.append({
                "model": uname,
                "family": "Unsupervised",
                "val_opt_threshold": thr,
                "test_pr_auc": m_all["pr_auc"],
                "test_roc_auc": m_all["roc_auc"],
                "test_f1": m_all["f1"],
                "test_precision": m_all["precision"],
                "test_recall": m_all["recall"],
                "pre_drift_pr_auc": m_pre["pr_auc"],
                "pre_drift_f1": m_pre["f1"],
                "post_drift_pr_auc": m_post["pr_auc"],
                "post_drift_f1": m_post["f1"],
            })

    family_map = {
        "P0_Baseline_XGB": "Tabular (Baseline)",
        "P2_Best_Tabular": "Tabular (Tuned)",
        "P2_Best_Hybrid_XGB_GNN": "Hybrid (XGB+GNN)",
        "P3_Best_GNN": "GNN",
        "P4_Streaming_S2_Window5": "Streaming (Adaptive)",
    }

    for name, probs in probs_map.items():
        if name.startswith("P4_"):
            # P4 streaming vectors only populate test timesteps; use its recorded threshold
            s_df = pd.read_csv(TABLE_DIR / "p4_streaming_per_timestep.csv")
            thr = float(s_df[s_df["strategy"] == "S2_window5"]["threshold"].iloc[0])
        else:
            thr = select_threshold_f1(y[val_mask], probs[val_mask])

        m_all = evaluate_binary_classifier(y[test_mask], probs[test_mask], threshold=thr)
        m_pre = evaluate_binary_classifier(y[pre_mask], probs[pre_mask], threshold=thr)
        m_post = evaluate_binary_classifier(y[post_mask], probs[post_mask], threshold=thr)

        rows.append({
            "model": name,
            "family": family_map.get(name, "Other"),
            "val_opt_threshold": thr,
            "test_pr_auc": m_all["pr_auc"],
            "test_roc_auc": m_all["roc_auc"],
            "test_f1": m_all["f1"],
            "test_precision": m_all["precision"],
            "test_recall": m_all["recall"],
            "pre_drift_pr_auc": m_pre["pr_auc"],
            "pre_drift_f1": m_pre["f1"],
            "post_drift_pr_auc": m_post["pr_auc"],
            "post_drift_f1": m_post["f1"],
        })

    df = pd.DataFrame(rows).sort_values("test_pr_auc", ascending=False).reset_index(drop=True)
    df.to_csv(TABLE_DIR / "master_model_comparison.csv", index=False)
    return df


def build_cross_model_drift(data, probs_map):
    y = data["y"]
    ts = data["timestep"]
    val_mask = data["val_mask"]

    per_t_rows = []
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True)

    for name, probs in probs_map.items():
        if name.startswith("P4_"):
            s_df = pd.read_csv(TABLE_DIR / "p4_streaming_per_timestep.csv")
            thr = float(s_df[s_df["strategy"] == "S2_window5"]["threshold"].iloc[0])
        else:
            thr = select_threshold_f1(y[val_mask], probs[val_mask])

        f1s, aps = [], []
        for t in TEST_TIMESTEPS:
            m = (ts == t) & (y >= 0)
            res = evaluate_binary_classifier(y[m], probs[m], threshold=thr)
            f1s.append(res["f1"])
            aps.append(res["pr_auc"])
            per_t_rows.append({
                "model": name,
                "timestep": t,
                "threshold": thr,
                "pr_auc": res["pr_auc"],
                "f1": res["f1"],
                "precision": res["precision"],
                "recall": res["recall"],
            })

        axes[0].plot(TEST_TIMESTEPS, f1s, marker="o", linewidth=1.8, label=name)
        axes[1].plot(TEST_TIMESTEPS, aps, marker="s", linewidth=1.8, label=name)

    for ax in axes:
        ax.axvline(43, color="black", linestyle="--", linewidth=1.2, label="Drift point (t=43)")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("F1 (Illicit)")
    axes[0].set_title("Cross-Model Degradation over Test Timesteps (P0 vs P2 vs P3 vs P4)")
    axes[0].legend(fontsize=8, ncol=2)

    axes[1].set_ylabel("PR-AUC (Illicit)")
    axes[1].set_xlabel("Timestep")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "p4_cross_model_drift.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    df = pd.DataFrame(per_t_rows)
    df.to_csv(TABLE_DIR / "p4_cross_model_drift.csv", index=False)
    return df


def build_cross_model_cost(data, probs_map):
    y = data["y"]
    ts = data["timestep"]
    val_mask = data["val_mask"]
    test_mask = data["test_mask"]
    pre_mask = test_mask & (ts < 43)
    post_mask = test_mask & (ts >= 43)

    rows = []
    for name, probs in probs_map.items():
        if name.startswith("P4_"):
            continue
        for ratio in COST_RATIOS:
            thr = select_threshold_cost(y[val_mask], probs[val_mask], ratio)
            for wname, mask in [("test_all", test_mask), ("pre_drift", pre_mask), ("post_drift", post_mask)]:
                yt = y[mask]
                pred = probs[mask] >= thr
                tp = int(((yt == 1) & pred).sum())
                fp = int(((yt == 0) & pred).sum())
                fn = int(((yt == 1) & (~pred)).sum())
                cost = ratio * fn + C_FP * fp
                rows.append({
                    "model": name,
                    "cost_ratio": ratio,
                    "window": wname,
                    "threshold": thr,
                    "recall": tp / max(tp + fn, 1),
                    "alerts": tp + fp,
                    "cost": cost,
                    "cost_per_illicit": cost / max(tp + fn, 1),
                })

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "p0_cross_model_cost.csv", index=False)
    return df


def main():
    data = load_data()
    probs_map = load_models_probs()
    print("Loaded models:", list(probs_map.keys()))

    master = build_master_comparison(data, probs_map)
    print("\n=== MASTER MODEL COMPARISON (Test 35-49) ===")
    print(master[["model", "family", "test_pr_auc", "test_f1", "pre_drift_f1", "post_drift_f1"]].round(4).to_string(index=False))

    build_cross_model_drift(data, probs_map)
    cost_df = build_cross_model_cost(data, probs_map)
    print("\n=== CROSS-MODEL COST AT C_FN/C_FP = 10 & 100 (post_drift) ===")
    sub = cost_df[(cost_df["window"] == "post_drift") & (cost_df["cost_ratio"].isin([10, 100]))]
    print(sub[["model", "cost_ratio", "threshold", "recall", "alerts", "cost_per_illicit"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
