"""
Step 8: Unsupervised Outlier Detection baseline — Local Outlier Factor (LOF).

Follows the exact P0 anti-leakage protocol used by Isolation Forest & Autoencoder:
    - Fits StandardScaler + PCA(30) + LOF(novelty=True) ONLY on train_time_mask
      (timesteps 1-28, including unknown nodes, NO labels used).
    - Uses a 25,000-node random sample (SEED=42) from train_time_mask for LOF
      fitting so CPU scoring across all 203,769 nodes completes cleanly.
    - Verifies score direction and selects F1-optimal threshold on val_mask.
    - Evaluates on val_mask and test_mask (excluding unknown nodes).

Outputs:
    outputs/predictions/lof_scores.npy
    outputs/tables/lof_metrics.json
    outputs/tables/unsupervised_results.csv (updated with IF, AE, and LOF)
"""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from src.p0_data_cost.metrics import evaluate_binary_classifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "processed_data.npz"
OUT_DIR = PROJECT_ROOT / "outputs"
PRED_DIR = OUT_DIR / "predictions"
TABLE_DIR = OUT_DIR / "tables"

SEED = 42
TRAIN_SAMPLE_SIZE = 25000
PCA_COMPONENTS = 30
N_NEIGHBORS = 20


def select_validation_threshold(y_val, scores_val):
    mask = y_val >= 0
    yv = y_val[mask]
    sv = scores_val[mask]
    p, r, t = precision_recall_curve(yv, sv)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def rebuild_unsupervised_table(lof_metrics):
    """Build clean unsupervised_results.csv combining IF, AE, and LOF."""
    rows = []
    specs = [
        ("IsolationForest", TABLE_DIR / "isolation_forest_metrics.json"),
        ("Autoencoder", TABLE_DIR / "autoencoder_metrics.json"),
    ]
    for name, path in specs:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                m = json.load(f)
            for split_key, split_label in [("validation", "Validation"), ("test", "Test")]:
                if split_key in m:
                    rows.append({"model": name, "split": split_label, **m[split_key]})

    for split_key, split_label in [("validation", "Validation"), ("test", "Test")]:
        rows.append({"model": "LocalOutlierFactor", "split": split_label, **lof_metrics[split_key]})

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "unsupervised_results.csv", index=False)
    return df


def main():
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(DATA_PATH, allow_pickle=False) as d:
        X = d["X_full"].astype(np.float32)
        y = d["y"].copy()
        train_time_mask = d["train_time_mask"].astype(bool)
        val_mask = d["val_mask"].astype(bool)
        test_mask = d["test_mask"].astype(bool)

    X_train_all = X[train_time_mask]
    rng = np.random.default_rng(SEED)
    if len(X_train_all) > TRAIN_SAMPLE_SIZE:
        sample_idx = rng.choice(len(X_train_all), size=TRAIN_SAMPLE_SIZE, replace=False)
        X_train_sample = X_train_all[sample_idx]
    else:
        X_train_sample = X_train_all

    t0 = time.perf_counter()
    scaler = StandardScaler()
    scaler.fit(X_train_all)
    pca = PCA(n_components=PCA_COMPONENTS, random_state=SEED)
    pca.fit(scaler.transform(X_train_all))

    X_tr_pca = pca.transform(scaler.transform(X_train_sample))
    lof = LocalOutlierFactor(n_neighbors=N_NEIGHBORS, novelty=True, n_jobs=-1)
    lof.fit(X_tr_pca)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    X_all_pca = pca.transform(scaler.transform(X))
    # Negate score_samples so higher = more anomalous (further from density)
    raw_scores = -lof.score_samples(X_all_pca).astype(np.float64)
    score_time = time.perf_counter() - t1

    # Verify orientation on validation PR-AUC (same protocol as IsolationForest)
    m_pos = evaluate_binary_classifier(y[val_mask], raw_scores[val_mask], threshold=0.0)
    m_neg = evaluate_binary_classifier(y[val_mask], -raw_scores[val_mask], threshold=0.0)
    if m_neg["pr_auc"] > m_pos["pr_auc"]:
        scores = -raw_scores
        direction = "score_samples (flipped to match validation illicit polarity)"
    else:
        scores = raw_scores
        direction = "Negative score_samples (higher = lower local density)"

    threshold = select_validation_threshold(y[val_mask], scores[val_mask])
    val_metrics = evaluate_binary_classifier(y[val_mask], scores[val_mask], threshold=threshold)
    test_metrics = evaluate_binary_classifier(y[test_mask], scores[test_mask], threshold=threshold)

    np.save(PRED_DIR / "lof_scores.npy", scores.astype(np.float32))

    payload = {
        "algorithm": "LocalOutlierFactor",
        "seed": SEED,
        "train_sample_size": int(len(X_train_sample)),
        "pca_components": PCA_COMPONENTS,
        "n_neighbors": N_NEIGHBORS,
        "score_direction": direction,
        "threshold": threshold,
        "training_time_seconds": float(train_time),
        "scoring_time_seconds": float(score_time),
        "validation": val_metrics,
        "test": test_metrics,
    }
    with open(TABLE_DIR / "lof_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)

    df = rebuild_unsupervised_table(payload)
    print(f"LOF done in {train_time + score_time:.2f}s | Val PR-AUC={val_metrics['pr_auc']:.4f}, Test PR-AUC={test_metrics['pr_auc']:.4f}, Test F1={test_metrics['f1']:.4f}")
    print(df[["model", "split", "pr_auc", "roc_auc", "f1", "precision", "recall"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
