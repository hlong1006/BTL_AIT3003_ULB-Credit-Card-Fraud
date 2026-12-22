
"""
P4 - Concept drift measurement and per-timestep evaluation.

This module answers two questions independently of P1/P2/P3:

    1. Does the input distribution drift after timestep ~43?
       -> PSI and KS tests on the 165 features, plus PSI on model scores.
    2. How does a model degrade over timesteps 35-49?
       -> F1 / precision / recall / PR-AUC per timestep, pooled
          pre/post the data-driven degradation point.

Only P0 artifacts are required:
    data/processed/processed_data.npz
    outputs/predictions/baseline_xgb_probs.npy

Any other all-node probability vector with shape (203769,) can be
substituted, e.g. best_tabular_probs.npy or best_gnn_probs.npy.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.p0_data_cost.metrics import evaluate_binary_classifier


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "processed_data.npz"

DEFAULT_PROBS_PATH = (
    PROJECT_ROOT / "outputs" / "predictions" / "baseline_xgb_probs.npy"
)

TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"

TRAIN_TIMESTEPS = list(range(1, 29))
VAL_TIMESTEPS = list(range(29, 35))
TEST_TIMESTEPS = list(range(35, 50))


# =========================================================
# 2. DRIFT CONFIGURATION
# =========================================================

PSI_BINS = 10

# Conventional interpretation thresholds
PSI_MODERATE = 0.10
PSI_MAJOR = 0.25

# Timesteps with fewer positives than this produce very noisy
# per-timestep metrics and are flagged as unreliable.
MIN_POSITIVES_RELIABLE = 10

SEED = 42


# =========================================================
# 3. HELPERS
# =========================================================

def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def create_output_directories():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def feature_names():
    """
    Elliptic features are anonymised. Keep the local/aggregated
    distinction because it matters for interpretation.
    """

    local = [f"local_{i:02d}" for i in range(93)]
    aggregated = [f"agg_{i:02d}" for i in range(72)]

    return local + aggregated


def load_data():
    """
    Load the standardized P0 dataset. Timestep is loaded separately
    and is never used as a model feature.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Processed dataset not found: {DATA_PATH}")

    with np.load(DATA_PATH, allow_pickle=False) as data:
        return {
            "X": data["X_full"].astype(np.float32, copy=False),
            "y": data["y"].copy(),
            "timestep": data["timestep"].copy(),
            "tx_ids": data["tx_ids"].copy(),
            "train_time_mask": data["train_time_mask"].copy(),
            "val_time_mask": data["val_time_mask"].copy(),
            "test_time_mask": data["test_time_mask"].copy(),
            "train_mask": data["train_mask"].copy(),
            "val_mask": data["val_mask"].copy(),
            "test_mask": data["test_mask"].copy(),
        }


def load_probs(path=None):
    """
    Load an all-node probability vector.

    Contract required from P2/P3:
        shape (203769,), row order identical to processed_data.npz
        (i.e. original feature CSV row order), float in [0, 1].
    """

    path = Path(path) if path is not None else DEFAULT_PROBS_PATH

    if not path.exists():
        raise FileNotFoundError(f"Probability file not found: {path}")

    probs = np.load(path).astype(np.float64).reshape(-1)

    if probs.shape != (203769,):
        raise ValueError(
            f"Expected probabilities with shape (203769,), got {probs.shape}. "
            "P2/P3 must export an all-node vector aligned to the npz row order."
        )

    if not np.isfinite(probs).all():
        raise ValueError("Probability vector contains NaN or Inf.")

    if probs.min() < 0 or probs.max() > 1:
        raise ValueError("Probabilities must be in [0, 1].")

    return probs, path


# =========================================================
# 4. POPULATION STABILITY INDEX
# =========================================================

def psi(reference, current, n_bins=PSI_BINS, eps=1e-6):
    """
    Population Stability Index.

    Bin edges are quantiles of the reference distribution, so bins
    are equally populated under the reference. Empty bins are clipped
    with epsilon to keep the log finite.

    Interpretation (conventional):
        < 0.10  : stable
        0.10-0.25 : moderate shift
        > 0.25  : major shift
    """

    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) == 0 or len(current) == 0:
        return np.nan

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))

    # Constant feature: no binning is possible, hence no measurable shift
    if len(edges) < 3:
        return 0.0

    edges = edges.astype(np.float64)
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = np.clip(ref_counts / len(reference), eps, None)
    cur_pct = np.clip(cur_counts / len(current), eps, None)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


# =========================================================
# 5. FEATURE-LEVEL DRIFT
# =========================================================

def compute_feature_drift(
    X,
    timestep,
    names,
    reference_mask,
    target_timesteps,
    compute_ks=True
):
    """
    Long-format table:
        timestep, feature, feature_group, psi, ks_stat, ks_pvalue

    Reference distribution: training timesteps 1-28 (all nodes,
    including unknown, because features are unsupervised).
    """

    records = []

    reference = X[reference_mask]

    for t in target_timesteps:

        current_mask = timestep == t
        current = X[current_mask]

        for j, name in enumerate(names):

            ref_col = reference[:, j]
            cur_col = current[:, j]

            row = {
                "timestep": int(t),
                "feature": name,
                "feature_group": "local" if name.startswith("local") else "aggregated",
                "psi": psi(ref_col, cur_col),
                "n_reference": int(len(ref_col)),
                "n_current": int(len(cur_col)),
            }

            if compute_ks:
                stat, pvalue = ks_2samp(ref_col, cur_col)
                row["ks_stat"] = float(stat)
                row["ks_pvalue"] = float(pvalue)
            else:
                row["ks_stat"] = np.nan
                row["ks_pvalue"] = np.nan

            records.append(row)

    return pd.DataFrame(records)


def summarise_feature_drift(drift_df):
    """
    One row per timestep: how many features shifted, and how much.
    """

    grouped = drift_df.groupby("timestep")

    summary = grouped.agg(
        mean_psi=("psi", "mean"),
        median_psi=("psi", "median"),
        max_psi=("psi", "max"),
        n_features_psi_moderate=("psi", lambda s: int((s >= PSI_MODERATE).sum())),
        n_features_psi_major=("psi", lambda s: int((s >= PSI_MAJOR).sum())),
        mean_ks=("ks_stat", "mean"),
        max_ks=("ks_stat", "max"),
        frac_ks_significant=("ks_pvalue", lambda s: float((s < 0.01).mean())),
        n_features=("feature", "nunique"),
    ).reset_index()

    summary["frac_features_psi_major"] = (
        summary["n_features_psi_major"] / summary["n_features"]
    )

    return summary


def top_drift_features(drift_df, k=25):
    """
    Rank features by mean PSI across test timesteps, and report
    the timestep of maximum shift.
    """

    agg = drift_df.groupby(["feature", "feature_group"]).agg(
        mean_psi=("psi", "mean"),
        max_psi=("psi", "max"),
        mean_ks=("ks_stat", "mean"),
    ).reset_index()

    peak = drift_df.loc[drift_df.groupby("feature")["psi"].idxmax()]
    peak = peak[["feature", "timestep"]].rename(
        columns={"timestep": "peak_timestep"}
    )

    agg = agg.merge(peak, on="feature", how="left")
    agg = agg.sort_values("mean_psi", ascending=False)

    return agg.head(k).reset_index(drop=True)


def compute_variance_collapse(
    X,
    timestep,
    names,
    reference_mask,
    target_timesteps,
    ratio_threshold=0.10
):
    """
    Share of features whose standard deviation collapses relative to
    training (std_test / std_train < ratio_threshold).

    This matters for Elliptic: many of the 72 aggregated features
    become almost constant in later timesteps, which removes the
    signal a tabular model was trained on. A GNN can recompute
    neighbourhood aggregation on the current snapshot instead.
    """

    reference = X[reference_mask]
    ref_std = reference.std(axis=0)

    valid = ref_std > 1e-8

    is_local = np.array([n.startswith("local") for n in names])

    records = []

    for t in target_timesteps:

        cur_std = X[timestep == t].std(axis=0)

        ratio = np.full(len(names), np.nan)
        ratio[valid] = cur_std[valid] / ref_std[valid]

        records.append({
            "timestep": int(t),
            "frac_features_collapsed": float(np.nanmean(ratio < ratio_threshold)),
            "frac_local_collapsed": float(
                np.nanmean(ratio[is_local & valid] < ratio_threshold)
            ),
            "frac_aggregated_collapsed": float(
                np.nanmean(ratio[(~is_local) & valid] < ratio_threshold)
            ),
            "median_std_ratio": float(np.nanmedian(ratio)),
            "n_features_considered": int(valid.sum()),
        })

    return pd.DataFrame(records)


# =========================================================
# 6. SCORE-LEVEL DRIFT + PER-TIMESTEP PERFORMANCE
# =========================================================

def per_timestep_report(
    y,
    probs,
    timestep,
    timesteps,
    threshold,
    reference_scores
):
    """
    Per-timestep metrics on labeled nodes only, plus unsupervised
    score drift (PSI/KS) computed on all nodes.

    reference_scores should be out-of-sample scores, e.g. validation
    scores 29-34, not training scores.
    """

    records = []

    for t in timesteps:

        mask = timestep == t

        scores = probs[mask]
        labels = y[mask]

        labeled = labels >= 0

        row = {
            "timestep": int(t),
            "n_nodes": int(mask.sum()),
            "n_labeled": int(labeled.sum()),
            "n_positive": int((labels == 1).sum()),
            "n_negative": int((labels == 0).sum()),
            "positive_rate": (
                float((labels == 1).sum() / labeled.sum())
                if labeled.sum() > 0 else np.nan
            ),
            "mean_score": float(scores.mean()),
            "median_score": float(np.median(scores)),
            "alert_rate": float((scores >= threshold).mean()),
            "score_psi": psi(reference_scores, scores),
        }

        if labeled.sum() > 0:
            stat, pvalue = ks_2samp(reference_scores, scores)
            row["score_ks"] = float(stat)
            row["score_ks_pvalue"] = float(pvalue)
        else:
            row["score_ks"] = np.nan
            row["score_ks_pvalue"] = np.nan

        if labeled.sum() > 0 and (labels == 1).sum() > 0:

            metrics = evaluate_binary_classifier(
                y_true=labels,
                y_score=scores,
                threshold=threshold
            )

            for key in [
                "pr_auc",
                "pr_auc_trapezoid",
                "roc_auc",
                "precision",
                "recall",
                "f1",
                "tp",
                "fp",
                "tn",
                "fn"
            ]:
                row[key] = metrics[key]

            row["ap_over_prevalence"] = (
                metrics["pr_auc"] / row["positive_rate"]
                if row["positive_rate"] > 0 else np.nan
            )

        else:
            for key in [
                "pr_auc",
                "pr_auc_trapezoid",
                "roc_auc",
                "precision",
                "recall",
                "f1",
                "tp",
                "fp",
                "tn",
                "fn",
                "ap_over_prevalence"
            ]:
                row[key] = np.nan

        row["reliable"] = row["n_positive"] >= MIN_POSITIVES_RELIABLE

        records.append(row)

    return pd.DataFrame(records)


def pooled_report(y, probs, timestep, timesteps, threshold):
    """
    Micro-aggregated metrics over a set of timesteps.

    Unknown nodes are removed inside evaluate_binary_classifier.
    """

    mask = np.isin(timestep, timesteps)

    metrics = evaluate_binary_classifier(
        y_true=y[mask],
        y_score=probs[mask],
        threshold=threshold
    )

    metrics["timesteps"] = f"{min(timesteps)}-{max(timesteps)}"

    metrics["ap_over_prevalence"] = (
        metrics["pr_auc"] / metrics["positive_rate"]
        if metrics["positive_rate"] > 0 else np.nan
    )

    return metrics


def detect_degradation_point(df, metric="f1", window=3, min_segment=3):
    """
    Data-driven change point, not a hard-coded timestep.

    The series is smoothed with a centred rolling mean (because some
    test timesteps contain very few illicit nodes). Every candidate
    split with at least min_segment timesteps on both sides is scored
    by (mean before - mean after); the largest drop wins.

    Returns a dict with the point and the drop size.
    """

    d = df.dropna(subset=[metric]).sort_values("timestep")

    if len(d) < 2 * min_segment:
        return {
            "metric": metric,
            "window": window,
            "changepoint": None,
            "drop": np.nan,
            "before_mean": np.nan,
            "after_mean": np.nan,
        }

    d = d.set_index("timestep")

    smooth = d[metric].rolling(window, center=True, min_periods=1).mean()

    best = {
        "metric": metric,
        "window": window,
        "changepoint": None,
        "drop": -np.inf,
        "before_mean": np.nan,
        "after_mean": np.nan,
    }

    for t in smooth.index.to_numpy():

        before = smooth[smooth.index < t]
        after = smooth[smooth.index >= t]

        if len(before) < min_segment or len(after) < min_segment:
            continue

        drop = float(before.mean() - after.mean())

        if drop > best["drop"]:
            best = {
                "metric": metric,
                "window": window,
                "changepoint": int(t),
                "drop": drop,
                "before_mean": float(before.mean()),
                "after_mean": float(after.mean()),
            }

    if best["changepoint"] is None:
        best["drop"] = np.nan

    return best


# =========================================================
# 7. FIGURES
# =========================================================

def plot_psi_heatmap(drift_df, path, top_n=20):
    """
    Heatmap: top drifting features x test timesteps.
    """

    agg = drift_df.groupby("feature")["psi"].mean().sort_values(ascending=False)
    top = agg.head(top_n).index.tolist()

    matrix = (
        drift_df[drift_df["feature"].isin(top)]
        .pivot(index="feature", columns="timestep", values="psi")
        .reindex(top)
    )

    y_labels = [
        f.replace("agg_", "Tổng hợp ").replace("local_", "Cục bộ ")
        for f in matrix.index
    ]

    fig, ax = plt.subplots(figsize=(10.5, 7))

    image = ax.imshow(
        matrix.to_numpy(),
        aspect="auto",
        cmap="YlOrRd",
        vmin=0,
        vmax=2.0
    )

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, rotation=0, fontsize=9.5)
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=9.5)

    ax.set_xlabel("Mốc thời gian (Timestep)", fontsize=10.5)
    ax.set_ylabel(f"Top {top_n} đặc trưng biến động mạnh", fontsize=10.5)
    ax.set_title(
        "Mức độ dịch chuyển đặc trưng (PSI)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )

    fig.colorbar(image, ax=ax, label="PSI (> 0.25: lệch mạnh)")

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_drift_timeline(summary, path):
    """
    Mean PSI, share of features with major shift, and KS share.
    """

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)

    axes[0].plot(summary["timestep"], summary["mean_psi"], marker="o", color="#c0392b")
    axes[0].axhline(PSI_MODERATE, color="orange", linestyle="--", label="PSI 0.10")
    axes[0].axhline(PSI_MAJOR, color="red", linestyle=":", label="PSI 0.25")
    axes[0].set_ylabel("Mean PSI")
    axes[0].set_title("Feature distribution drift over test timesteps")
    axes[0].legend()

    axes[1].bar(
        summary["timestep"],
        summary["frac_features_psi_major"],
        color="#e67e22"
    )
    axes[1].set_ylabel("Share of features\nwith PSI > 0.25")

    axes[2].plot(
        summary["timestep"],
        summary["frac_ks_significant"],
        marker="s",
        color="#2980b9"
    )
    axes[2].set_ylabel("Share of features\nwith KS p < 0.01")
    axes[2].set_xlabel("Timestep")

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_timestep_metrics(df, path, changepoint=None):
    """
    F1 / precision / recall per timestep, with unreliable timesteps
    (too few positives) shaded and the detected change point marked.
    """

    fig, axes = plt.subplots(
        2, 1, figsize=(10.5, 7.8), sharex=True,
        gridspec_kw={"height_ratios": [1.3, 1.0]}
    )

    for metric, label, color, marker in [
        ("f1", "F1", "#c0392b", "o"),
        ("precision", "Precision", "#2980b9", "s"),
        ("recall", "Recall", "#27ae60", "^")
    ]:

        axes[0].plot(
            df["timestep"],
            df[metric],
            marker=marker,
            linewidth=1.8,
            color=color,
            label=label
        )

    unreliable = df[~df["reliable"]]

    for i, (_, row) in enumerate(unreliable.iterrows()):
        axes[0].axvspan(
            row["timestep"] - 0.4, row["timestep"] + 0.4,
            color="grey", alpha=0.14, linewidth=0,
            label="Ít mẫu (<10)" if i == 0 else None
        )

    axes[0].set_ylabel("Điểm đánh giá", fontsize=10.5)
    axes[0].set_ylim(-0.02, 1.04)
    axes[0].set_title(
        "Hiệu năng mô hình qua từng mốc thời gian",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    axes[0].legend(ncol=4, loc="lower left", frameon=False, fontsize=9.5)
    axes[0].grid(alpha=0.25)

    axes[1].bar(df["timestep"], df["n_positive"], color="#7f8c8d", alpha=0.75)
    axes[1].set_ylabel("Số giao dịch phi pháp", fontsize=10.5)
    axes[1].set_xlabel("Mốc thời gian (Timestep)", fontsize=10.5)
    axes[1].grid(axis="y", alpha=0.25)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if changepoint is not None:
        for ax in axes:
            ax.axvline(changepoint, color="black", linestyle="--", linewidth=1.4)
        axes[0].annotate(
            f"Điểm sụp (t={changepoint})",
            xy=(changepoint, 0.05),
            xytext=(changepoint - 4.2, 0.22),
            fontsize=9.5,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="black", lw=1.2)
        )

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_score_drift(probs, y, timestep, path, timesteps=None):
    """
    Distribution of predicted scores for labeled illicit vs licit
    nodes at each timestep. Compression of the illicit distribution
    is the visual signature of ranking degradation.
    """

    if timesteps is None:
        timesteps = VAL_TIMESTEPS + TEST_TIMESTEPS

    illicit = [probs[(timestep == t) & (y == 1)] for t in timesteps]
    licit = [probs[(timestep == t) & (y == 0)] for t in timesteps]

    positions = np.arange(len(timesteps))

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.boxplot(
        illicit,
        positions=positions - 0.18,
        widths=0.32,
        patch_artist=True,
        boxprops=dict(facecolor="#e74c3c", alpha=0.75),
        medianprops=dict(color="black"),
        showfliers=False
    )

    ax.boxplot(
        licit,
        positions=positions + 0.18,
        widths=0.32,
        patch_artist=True,
        boxprops=dict(facecolor="#3498db", alpha=0.75),
        medianprops=dict(color="black"),
        showfliers=False
    )

    ax.axvspan(-0.5, len(VAL_TIMESTEPS) - 0.5, color="green", alpha=0.07)
    ax.text(
        0.2, 1.02, "validation",
        transform=ax.get_xaxis_transform(),
        fontsize=9, color="green"
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(timesteps)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Predicted illicit probability")
    ax.set_title("Score distribution drift (red = illicit, blue = licit)")
    ax.set_ylim(-0.02, 1.02)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_variance_collapse(collapse_df, path):
    """
    Share of features whose variance collapses, split local vs aggregated.
    """

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        collapse_df["timestep"],
        collapse_df["frac_local_collapsed"],
        marker="o",
        color="#2980b9",
        label="93 local features"
    )

    ax.plot(
        collapse_df["timestep"],
        collapse_df["frac_aggregated_collapsed"],
        marker="s",
        color="#c0392b",
        label="72 aggregated features"
    )

    ax.set_xlabel("Timestep")
    ax.set_ylabel("Share of features with\nstd_test / std_train < 0.10")
    ax.set_title(
        "Variance collapse is rare: only a handful of features freeze "
        "(null result)"
    )
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pca(X, timestep, path, n_per_split=6000, seed=SEED):
    """
    PCA fitted on a training sample; train / validation / test
    projected into the same 2-D space.
    """

    rng = np.random.default_rng(seed)

    def sample(mask):
        idx = np.where(mask)[0]
        if len(idx) > n_per_split:
            idx = rng.choice(idx, n_per_split, replace=False)
        return idx

    splits = {
        "train 1-28": sample(np.isin(timestep, TRAIN_TIMESTEPS)),
        "validation 29-34": sample(np.isin(timestep, VAL_TIMESTEPS)),
        "test 35-49": sample(np.isin(timestep, TEST_TIMESTEPS)),
    }

    scaler = StandardScaler()

    train_raw = X[splits["train 1-28"]]

    lower = np.percentile(train_raw, 0.5, axis=0)
    upper = np.percentile(train_raw, 99.5, axis=0)

    train_clipped = np.clip(train_raw, lower, upper)

    scaler.fit(train_clipped)
    train_X = scaler.transform(train_clipped)

    pca = PCA(n_components=2, random_state=seed)
    pca.fit(train_X)

    fig, ax = plt.subplots(figsize=(9, 8))

    colors = {
        "train 1-28": "#95a5a6",
        "validation 29-34": "#f39c12",
        "test 35-49": "#c0392b",
    }

    projected_train = None

    for name, idx in splits.items():
        projected = pca.transform(
            scaler.transform(np.clip(X[idx], lower, upper))
        )
        if projected_train is None:
            projected_train = projected
        ax.scatter(
            projected[:, 0],
            projected[:, 1],
            s=4,
            alpha=0.35,
            label=name,
            color=colors[name],
            linewidths=0
        )

    # Robust axis limits so a few outliers do not flatten the plot
    x_low, x_high = np.percentile(projected_train[:, 0], [1, 99])
    y_low, y_high = np.percentile(projected_train[:, 1], [1, 99])
    x_pad = 0.15 * (x_high - x_low + 1e-9)
    y_pad = 0.15 * (y_high - y_low + 1e-9)

    ax.set_xlim(x_low - x_pad, x_high + x_pad)
    ax.set_ylim(y_low - y_pad, y_high + y_pad)

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} var)")
    ax.set_title("PCA of raw features: train vs validation vs test")
    ax.legend(markerscale=3)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# 8. MAIN ANALYSIS
# =========================================================

def run_drift_analysis(probs_path=None, threshold=0.5, make_figures=True):
    """
    Full drift analysis for one probability vector.

    Returns a dict of DataFrames so the pipeline can reuse it.
    """

    print_section("P4 / CONCEPT DRIFT ANALYSIS")

    create_output_directories()

    data = load_data()
    probs, used_path = load_probs(probs_path)

    X = data["X"]
    y = data["y"]
    timestep = data["timestep"]

    print(f"Probability file: {used_path}")
    print(f"Nodes: {len(y):,} | labeled: {(y >= 0).sum():,}")

    names = feature_names()

    reference_mask = np.isin(timestep, TRAIN_TIMESTEPS)
    reference_scores = probs[np.isin(timestep, VAL_TIMESTEPS)]

    # -----------------------------------------------------
    # 1. Feature drift
    # -----------------------------------------------------

    print("\n[1/4] Feature drift (PSI + KS) on 165 features ...")

    drift_df = compute_feature_drift(
        X=X,
        timestep=timestep,
        names=names,
        reference_mask=reference_mask,
        target_timesteps=TEST_TIMESTEPS
    )

    drift_summary = summarise_feature_drift(drift_df)
    top_features = top_drift_features(drift_df, k=25)

    collapse_df = compute_variance_collapse(
        X=X,
        timestep=timestep,
        names=names,
        reference_mask=reference_mask,
        target_timesteps=TEST_TIMESTEPS
    )

    drift_df.to_csv(TABLE_DIR / "p4_feature_drift_long.csv", index=False)
    drift_summary.to_csv(TABLE_DIR / "p4_feature_drift_summary.csv", index=False)
    top_features.to_csv(TABLE_DIR / "p4_top_drift_features.csv", index=False)
    collapse_df.to_csv(TABLE_DIR / "p4_variance_collapse.csv", index=False)

    print("\nDrift summary by timestep:")
    print(
        drift_summary[[
            "timestep", "mean_psi", "max_psi",
            "n_features_psi_major", "frac_ks_significant"
        ]].to_string(index=False)
    )

    # -----------------------------------------------------
    # 2. Per-timestep performance
    # -----------------------------------------------------

    print("\n[2/4] Per-timestep performance (test 35-49) ...")

    per_ts = per_timestep_report(
        y=y,
        probs=probs,
        timestep=timestep,
        timesteps=TEST_TIMESTEPS,
        threshold=threshold,
        reference_scores=reference_scores
    )

    per_ts.to_csv(TABLE_DIR / "p4_per_timestep_metrics.csv", index=False)

    print(per_ts[[
        "timestep", "n_positive", "f1", "precision", "recall",
        "pr_auc", "score_psi", "reliable"
    ]].to_string(index=False))

    # -----------------------------------------------------
    # 3. Degradation point
    # -----------------------------------------------------

    print("\n[3/4] Data-driven degradation point ...")

    changepoint_f1 = detect_degradation_point(per_ts, metric="f1")
    changepoint_ap = detect_degradation_point(per_ts, metric="pr_auc")

    cp = changepoint_f1["changepoint"]

    pooled = {
        "validation_29_34": pooled_report(
            y, probs, timestep, VAL_TIMESTEPS, threshold
        ),
        "test_35_49": pooled_report(
            y, probs, timestep, TEST_TIMESTEPS, threshold
        ),
    }

    if cp is not None:
        pooled[f"pre_drift_35_{cp - 1}"] = pooled_report(
            y, probs, timestep,
            [t for t in TEST_TIMESTEPS if t < cp],
            threshold
        )
        pooled[f"post_drift_{cp}_49"] = pooled_report(
            y, probs, timestep,
            [t for t in TEST_TIMESTEPS if t >= cp],
            threshold
        )

    print(f"\nDetected F1 change point: {cp}")
    print(f"  before mean F1 = {changepoint_f1['before_mean']:.4f}")
    print(f"  after  mean F1 = {changepoint_f1['after_mean']:.4f}")
    print(f"  drop           = {changepoint_f1['drop']:.4f}")

    print("\nPooled metrics:")
    for name, metrics in pooled.items():
        print(
            f"  {name:18s} n={metrics['n_samples']:5d} "
            f"pos={metrics['n_positive']:4d} "
            f"PR-AUC={metrics['pr_auc']:.4f} "
            f"F1={metrics['f1']:.4f} "
            f"AP/prev={metrics['ap_over_prevalence']:.2f}"
        )

    summary_json = {
        "probability_file": str(used_path),
        "threshold": threshold,
        "changepoint_f1": changepoint_f1,
        "changepoint_pr_auc": changepoint_ap,
        "pooled": pooled,
    }

    with open(TABLE_DIR / "p4_degradation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=4, ensure_ascii=False)

    # -----------------------------------------------------
    # 4. Figures
    # -----------------------------------------------------

    if make_figures:

        print("\n[4/4] Figures ...")

        plot_psi_heatmap(drift_df, FIGURE_DIR / "p4_psi_heatmap.png")
        plot_drift_timeline(drift_summary, FIGURE_DIR / "p4_drift_timeline.png")
        plot_variance_collapse(
            collapse_df, FIGURE_DIR / "p4_variance_collapse.png"
        )
        plot_per_timestep_metrics(
            per_ts, FIGURE_DIR / "p4_per_timestep_metrics.png", cp
        )
        plot_score_drift(
            probs, y, timestep, FIGURE_DIR / "p4_score_distribution_drift.png"
        )
        plot_pca(X, timestep, FIGURE_DIR / "p4_pca_train_vs_test.png")

        print(f"Figures written to {FIGURE_DIR}")

    return {
        "data": data,
        "probs": probs,
        "drift_long": drift_df,
        "drift_summary": drift_summary,
        "top_features": top_features,
        "variance_collapse": collapse_df,
        "per_timestep": per_ts,
        "changepoint_f1": changepoint_f1,
        "changepoint_pr_auc": changepoint_ap,
        "pooled": pooled,
    }


if __name__ == "__main__":

    run_drift_analysis()
