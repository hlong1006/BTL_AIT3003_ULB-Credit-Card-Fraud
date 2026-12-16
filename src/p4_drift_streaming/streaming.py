
"""
P4 - Streaming / drift-adaptation strategies.

Five strategies required by the project plan:

    S1  Static model, never updated (P0 baseline probabilities)
    S2  Sliding-window retraining (k most recent labelled timesteps)
    S3  Retrain only when ADWIN / Page-Hinkley detects drift
    S4  Online learning with river (Hoeffding Tree / Adaptive Random Forest)
    S5  Threshold-only adaptation (no retraining)

All strategies are evaluated in a strictly causal way:

    - At test timestep t, only labels from timesteps <= t - 1 - delay
      are visible (delay simulates late-arriving labels).
    - Unknown nodes are never used for training or metrics.
    - Timestep is never used as a feature.

Everything here depends only on P0 artifacts. A different all-node
probability vector (P2/P3) can be plugged into S1 with --probs.
"""

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

from river import drift, forest, tree

from src.p0_data_cost.metrics import evaluate_binary_classifier
from src.p4_drift_streaming.drift import (
    TABLE_DIR,
    FIGURE_DIR,
    TEST_TIMESTEPS,
    TRAIN_TIMESTEPS,
    VAL_TIMESTEPS,
    feature_names,
    load_data,
    load_probs,
    print_section,
    create_output_directories,
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

SEED = 42

# Fixed light recipe so that S2/S3 retraining stays cheap.
# S1 uses the P0 baseline (2000 trees + early stopping), which is
# stronger; the difference is reported explicitly.
RETRAIN_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "random_state": SEED,
    "n_jobs": -1,
    "verbosity": 0,
}

MAIN_WINDOW = 5
WINDOW_ABLATION = [3, 10]
DELAY_ABLATION = [1, 2]
MIN_POSITIVES = 10
MAX_WINDOW = 20

COST_RATIOS = [1, 5, 10, 50, 100]
C_FP = 1.0


# =========================================================
# 2. THRESHOLD SELECTION
# =========================================================

def select_threshold_f1(y_true, y_score):
    """
    Threshold maximising F1 on labelled nodes.
    """

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    mask = y_true >= 0
    y_true = y_true[mask]
    y_score = y_score[mask]

    if len(y_true) == 0 or (y_true == 1).sum() == 0:
        return 0.5

    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    fn = tp[-1] - tp

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)

    best = int(np.argmax(f1))

    return float(s_sorted[best])


def select_threshold_cost(y_true, y_score, cost_ratio, c_fp=C_FP):
    """
    Threshold minimising Cost = C_FN * FN + C_FP * FP on labelled nodes.
    """

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    mask = y_true >= 0
    y_true = y_true[mask]
    y_score = y_score[mask]

    if len(y_true) == 0 or (y_true == 1).sum() == 0:
        return 0.5

    thresholds = np.unique(
        np.quantile(y_score, np.linspace(0.0, 1.0, 300))
    )

    best_threshold = 0.5
    best_cost = np.inf

    for threshold in thresholds:

        predicted = y_score >= threshold

        fn = int(((y_true == 1) & (~predicted)).sum())
        fp = int(((y_true == 0) & predicted).sum())

        cost = cost_ratio * fn + c_fp * fp

        if cost < best_cost:
            best_cost = cost
            best_threshold = float(threshold)

    return best_threshold


# =========================================================
# 3. MODEL HELPERS
# =========================================================

def fit_xgb(X, y, seed=SEED):
    """
    Fit the shared light XGBoost recipe. Returns (model, seconds).
    Returns (None, 0.0) when a window has too few samples/classes.
    """

    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())

    if positives < 2 or negatives < 2:
        return None, 0.0

    params = RETRAIN_PARAMS.copy()
    params["scale_pos_weight"] = negatives / positives
    params["random_state"] = seed

    model = XGBClassifier(**params)

    start = time.perf_counter()
    model.fit(X, y)
    elapsed = time.perf_counter() - start

    return model, elapsed


def predict(model, X):
    return model.predict_proba(X)[:, 1].astype(np.float64)


def labeled_timestep_mask(timestep, y, timesteps):
    return np.isin(timestep, list(timesteps)) & (y >= 0)


def select_window(available, y, timestep, k, min_positives=MIN_POSITIVES,
                  max_window=MAX_WINDOW):
    """
    Last k available timesteps, extended backwards until the window
    contains at least min_positives illicit nodes (capped at max_window).

    The extension is intentional because illicit labels are rare. The
    effective range is recorded in each per-timestep result.
    """

    available = sorted(available)

    if not available:
        return []

    start = max(0, len(available) - k)
    start = max(start, len(available) - max_window)

    while start > 0:
        window = available[start:]
        mask = labeled_timestep_mask(timestep, y, window)
        if int((y[mask] == 1).sum()) >= min_positives:
            break
        start -= 1

    return available[start:]


# =========================================================
# 4. PER-STEP EVALUATION
# =========================================================

def step_metrics(y_step, scores_step, threshold):
    """
    Metrics on labelled nodes of one timestep, plus alert statistics.
    """

    labeled = y_step >= 0

    row = {
        "n_nodes": int(len(y_step)),
        "n_labeled": int(labeled.sum()),
        "n_positive": int((y_step == 1).sum()),
        "threshold": float(threshold),
        "alerts": int((scores_step >= threshold).sum()),
        "alert_rate": float((scores_step >= threshold).mean()),
    }

    if labeled.sum() > 0 and (y_step == 1).sum() > 0:

        metrics = evaluate_binary_classifier(
            y_true=y_step,
            y_score=scores_step,
            threshold=threshold
        )

        for key in [
            "precision", "recall", "f1",
            "pr_auc", "roc_auc",
            "tp", "fp", "tn", "fn"
        ]:
            row[key] = metrics[key]

        row["positive_rate"] = metrics["positive_rate"]
        row["ap_over_prevalence"] = (
            metrics["pr_auc"] / metrics["positive_rate"]
            if metrics["positive_rate"] > 0 else np.nan
        )

    else:
        for key in [
            "precision", "recall", "f1",
            "pr_auc", "roc_auc",
            "tp", "fp", "tn", "fn",
            "positive_rate", "ap_over_prevalence"
        ]:
            row[key] = np.nan

    return row


# =========================================================
# 5. STRATEGY S1 - STATIC
# =========================================================

def run_static(data, probs_path=None, threshold=None, seed=SEED):
    """
    S1: one model trained on timesteps 1-28, never updated.

    By default the P0 baseline probabilities are used. If threshold is
    None it is selected on validation (29-34) by F1.
    """

    y = data["y"]
    timestep = data["timestep"]
    val_mask = data["val_mask"]

    probs, used_path = load_probs(probs_path)

    if threshold is None:
        threshold = select_threshold_f1(y[val_mask], probs[val_mask])

    records = []

    for t in TEST_TIMESTEPS:

        mask = timestep == t

        row = {
            "strategy": "S1_static",
            "timestep": t,
            "retrained": False,
            "retrain_time": 0.0,
            "window": "",
            **step_metrics(y[mask], probs[mask], threshold)
        }

        records.append(row)

    df = pd.DataFrame(records)

    return {
        "name": "S1_static",
        "per_timestep": df,
        "scores": {t: probs[timestep == t] for t in TEST_TIMESTEPS},
        "val_scores": probs[val_mask],
        "threshold": float(threshold),
        "info": {
            "probs_path": str(used_path),
            "total_retrain_seconds": 0.0,
            "n_retrains": 0,
        },
    }


def run_static_light(data, seed=SEED):
    """
    Diagnostic only: same recipe as the retrained strategies, fitted
    once on 1-28. Isolates recipe strength from adaptation effect.
    """

    X = data["X"]
    y = data["y"]
    timestep = data["timestep"]

    train_mask = data["train_mask"]
    val_mask = data["val_mask"]

    model, fit_time = fit_xgb(X[train_mask], y[train_mask], seed=seed)

    if model is None:
        raise RuntimeError("Not enough training samples.")

    val_scores = predict(model, X[val_mask])
    threshold = select_threshold_f1(y[val_mask], val_scores)

    records = []

    for t in TEST_TIMESTEPS:
        mask = timestep == t
        scores = predict(model, X[mask])
        records.append({
            "strategy": "S1_light",
            "timestep": t,
            "retrained": False,
            "retrain_time": 0.0,
            "window": "",
            **step_metrics(y[mask], scores, threshold)
        })

    df = pd.DataFrame(records)

    return {
        "name": "S1_light",
        "per_timestep": df,
        "scores": {t: predict(model, X[timestep == t]) for t in TEST_TIMESTEPS},
        "val_scores": val_scores,
        "threshold": float(threshold),
        "info": {
            "total_retrain_seconds": float(fit_time),
            "n_retrains": 1,
        },
    }


# =========================================================
# 6. STRATEGY S2 - SLIDING WINDOW
# =========================================================

def run_sliding_window(data, k=MAIN_WINDOW, delay=0, seed=SEED):
    """
    S2: retrain at every test timestep on the last k available
    labelled timesteps. Threshold stays fixed at the initial
    validation-optimal value, so the measured effect is retraining
    alone, not threshold adaptation.
    """

    X = data["X"]
    y = data["y"]
    timestep = data["timestep"]

    train_mask = data["train_mask"]
    val_mask = data["val_mask"]

    name = f"S2_window{k}" + (f"_d{delay}" if delay else "")

    # Initial model: needed for the fixed threshold and as a fallback
    model, initial_fit = fit_xgb(X[train_mask], y[train_mask], seed=seed)

    if model is None:
        raise RuntimeError("Not enough training samples.")

    val_scores = predict(model, X[val_mask])
    threshold = select_threshold_f1(y[val_mask], val_scores)

    records = []
    scores_by_timestep = {}
    n_retrains = 0
    total_time = 0.0

    for t in TEST_TIMESTEPS:

        available = list(range(1, t - delay))

        window = select_window(available, y, timestep, k)

        mask_window = labeled_timestep_mask(timestep, y, window)

        new_model, fit_time = fit_xgb(
            X[mask_window], y[mask_window].astype(np.int32), seed=seed
        )

        retrained = new_model is not None

        if retrained:
            model = new_model
            total_time += fit_time
            n_retrains += 1

        mask = timestep == t
        scores = predict(model, X[mask])
        scores_by_timestep[t] = scores

        records.append({
            "strategy": name,
            "timestep": t,
            "retrained": retrained,
            "retrain_time": float(fit_time),
            "window": f"{window[0]}-{window[-1]}" if window else "",
            **step_metrics(y[mask], scores, threshold)
        })

    df = pd.DataFrame(records)

    return {
        "name": name,
        "per_timestep": df,
        "scores": scores_by_timestep,
        "val_scores": val_scores,
        "threshold": float(threshold),
        "info": {
            "window": k,
            "delay": delay,
            "initial_fit_seconds": float(initial_fit),
            "total_retrain_seconds": float(total_time),
            "total_runtime_seconds": float(initial_fit + total_time),
            "n_retrains": n_retrains,
        },
    }


# =========================================================
# 7. STRATEGY S3 - DRIFT-TRIGGERED RETRAINING
# =========================================================

def build_detector(name):
    if name == "adwin":
        return drift.ADWIN(delta=0.002)
    if name == "page_hinkley":
        return drift.PageHinkley()
    raise ValueError(f"Unknown detector: {name}")


def detector_update(detector, value):
    """
    River drift detectors differ slightly across versions: update()
    may return a bool or set .drift_detected. Support both.
    """

    output = detector.update(value)

    if isinstance(output, bool):
        return output

    return bool(getattr(detector, "drift_detected", False))


def run_drift_triggered(
    data,
    detector_name="adwin",
    k=MAIN_WINDOW,
    delay=0,
    signal="error",
    seed=SEED
):
    """
    S3: retrain only when the detector fires.

    The monitored stream is the per-node prediction error on labels
    that have become available (signal='error'), or the predicted
    probability itself (signal='score', label-free but less targeted).
    """

    X = data["X"]
    y = data["y"]
    timestep = data["timestep"]

    train_mask = data["train_mask"]
    val_mask = data["val_mask"]

    model, initial_fit = fit_xgb(X[train_mask], y[train_mask], seed=seed)

    if model is None:
        raise RuntimeError("Not enough training samples.")

    val_scores = predict(model, X[val_mask])
    threshold = select_threshold_f1(y[val_mask], val_scores)

    detector = build_detector(detector_name)

    total_time = 0.0

    name = f"S3_{detector_name}" + (f"_d{delay}" if delay else "")

    scores_by_timestep = {
        t: predict(model, X[timestep == t]) for t in VAL_TIMESTEPS
    }

    released = set()

    records = []
    n_retrains = 0
    n_detections = 0

    for t in TEST_TIMESTEPS:

        # -------------------------------------------------
        # Release labels that have arrived by now
        # -------------------------------------------------

        available = [u for u in range(1, t - delay) if u not in released]

        drift_detected = False

        for u in available:

            released.add(u)

            if u not in scores_by_timestep:
                continue

            mask_u = timestep == u
            labels_u = y[mask_u]
            scores_u = scores_by_timestep[u]

            labeled = labels_u >= 0

            if labeled.sum() == 0:
                continue

            if signal == "error":
                predicted = (scores_u >= threshold).astype(np.int8)
                values = (predicted[labeled] != labels_u[labeled]).astype(int)
            elif signal == "score":
                values = scores_u[labeled].astype(float)
            else:
                raise ValueError(f"Unknown signal: {signal}")

            for value in values:
                if detector_update(detector, value):
                    drift_detected = True

        # -------------------------------------------------
        # Retrain if drift was detected
        # -------------------------------------------------

        retrained = False
        fit_time = 0.0

        if drift_detected:

            n_detections += 1

            window = select_window(
                list(range(1, t - delay)), y, timestep, k
            )

            mask_window = labeled_timestep_mask(timestep, y, window)

            new_model, fit_time = fit_xgb(
                X[mask_window], y[mask_window].astype(np.int32), seed=seed
            )

            if new_model is not None:
                model = new_model
                retrained = True
                n_retrains += 1
                total_time += fit_time

            detector = build_detector(detector_name)

        # -------------------------------------------------
        # Score current timestep
        # -------------------------------------------------

        mask = timestep == t
        scores = predict(model, X[mask])
        scores_by_timestep[t] = scores

        records.append({
            "strategy": name,
            "timestep": t,
            "retrained": retrained,
            "retrain_time": float(fit_time),
            "drift_detected": drift_detected,
            "window": "",
            **step_metrics(y[mask], scores, threshold)
        })

    df = pd.DataFrame(records)

    return {
        "name": name,
        "per_timestep": df,
        "scores": scores_by_timestep,
        "val_scores": val_scores,
        "threshold": float(threshold),
        "info": {
            "detector": detector_name,
            "window": k,
            "delay": delay,
            "signal": signal,
            "initial_fit_seconds": float(initial_fit),
            "total_retrain_seconds": float(total_time),
            "total_runtime_seconds": float(initial_fit + total_time),
            "n_retrains": n_retrains,
            "n_detections": n_detections,
        },
    }


def run_score_drift_triggered(
    data,
    detector_name="adwin",
    k=MAIN_WINDOW,
    delay=0,
    seed=SEED
):
    """
    Label-free variant of S3.

    The monitored stream is the predicted score of every node
    (including unknown), fed timestep by timestep. This can react to
    a possible performance collapse one step earlier than an error-rate
    detector, which is diluted by the rare positive class.

    Retraining still uses only labels available under the delay rule.
    """

    X = data["X"]
    y = data["y"]
    timestep = data["timestep"]

    train_mask = data["train_mask"]
    val_mask = data["val_mask"]

    model, initial_fit = fit_xgb(X[train_mask], y[train_mask], seed=seed)

    if model is None:
        raise RuntimeError("Not enough training samples.")

    val_scores = predict(model, X[val_mask])
    threshold = select_threshold_f1(y[val_mask], val_scores)

    detector = build_detector(detector_name)

    total_time = 0.0

    name = f"S3score_{detector_name}" + (f"_d{delay}" if delay else "")

    scores_by_timestep = {
        t: predict(model, X[timestep == t]) for t in VAL_TIMESTEPS
    }

    # Warm the detector on validation score streams
    for u in VAL_TIMESTEPS:
        for value in scores_by_timestep[u]:
            detector_update(detector, float(value))

    fed = set(VAL_TIMESTEPS)

    records = []
    n_retrains = 0
    n_detections = 0

    for t in TEST_TIMESTEPS:

        # Feed the previous timestep's scores (no labels required)
        previous = t - 1
        drift_detected = False

        if previous not in fed and previous in scores_by_timestep:

            for value in scores_by_timestep[previous]:
                if detector_update(detector, float(value)):
                    drift_detected = True

            fed.add(previous)

        retrained = False
        fit_time = 0.0

        if drift_detected:

            n_detections += 1

            window = select_window(
                list(range(1, t - delay)), y, timestep, k
            )

            mask_window = labeled_timestep_mask(timestep, y, window)

            new_model, fit_time = fit_xgb(
                X[mask_window], y[mask_window].astype(np.int32), seed=seed
            )

            if new_model is not None:
                model = new_model
                retrained = True
                n_retrains += 1
                total_time += fit_time

            detector = build_detector(detector_name)

        mask = timestep == t
        scores = predict(model, X[mask])
        scores_by_timestep[t] = scores

        records.append({
            "strategy": name,
            "timestep": t,
            "retrained": retrained,
            "retrain_time": float(fit_time),
            "drift_detected": drift_detected,
            "window": "",
            **step_metrics(y[mask], scores, threshold)
        })

    df = pd.DataFrame(records)

    return {
        "name": name,
        "per_timestep": df,
        "scores": scores_by_timestep,
        "val_scores": val_scores,
        "threshold": float(threshold),
        "info": {
            "detector": detector_name,
            "window": k,
            "delay": delay,
            "signal": "score",
            "initial_fit_seconds": float(initial_fit),
            "total_retrain_seconds": float(total_time),
            "total_runtime_seconds": float(initial_fit + total_time),
            "n_retrains": n_retrains,
            "n_detections": n_detections,
        },
    }


# =========================================================
# 8. STRATEGY S4 - ONLINE LEARNING (RIVER)
# =========================================================

def build_online_model(name, seed=SEED):
    if name == "arf":
        return forest.ARFClassifier(n_models=5, seed=seed, grace_period=50)
    if name == "hoeffding":
        return tree.HoeffdingTreeClassifier(grace_period=50)
    raise ValueError(f"Unknown online model: {name}")


def run_online(data, model_name="arf", delay=0, seed=SEED):
    """
    S4: prequential online learning with river.

    Train timesteps 1-28 are learned first. Validation is scored
    before being learned, so the threshold is honest. During test,
    each timestep is predicted before its labels are learned.
    """

    X = data["X"]
    y = data["y"]
    timestep = data["timestep"]

    names = feature_names()

    scaler = StandardScaler()
    scaler.fit(X[np.isin(timestep, TRAIN_TIMESTEPS)])

    def to_rows(matrix):
        scaled = scaler.transform(matrix)
        for row in scaled:
            yield dict(zip(names, row.tolist()))

    model = build_online_model(model_name, seed=seed)

    name = f"S4_{model_name}" + (f"_d{delay}" if delay else "")

    start = time.perf_counter()
    update_seconds = 0.0

    def learn_rows(matrix, labels):
        nonlocal update_seconds
        for row, label in zip(to_rows(matrix), labels):
            t0 = time.perf_counter()
            model.learn_one(row, int(label))
            update_seconds += time.perf_counter() - t0

    # -----------------------------------------------------
    # Warm-up on labelled training nodes
    # -----------------------------------------------------

    for t in TRAIN_TIMESTEPS:

        mask = (timestep == t) & (y >= 0)

        learn_rows(X[mask], y[mask])

    # -----------------------------------------------------
    # Validation: score first, then learn
    # -----------------------------------------------------

    val_labeled_mask = np.isin(timestep, VAL_TIMESTEPS) & (y >= 0)

    val_scores = np.zeros(int(val_labeled_mask.sum()), dtype=np.float64)
    val_labels = y[val_labeled_mask]

    position = 0

    for t in VAL_TIMESTEPS:

        mask = (timestep == t) & (y >= 0)
        n = int(mask.sum())

        scores_t = np.array([
            model.predict_proba_one(row).get(1, 0.0)
            for row in to_rows(X[mask])
        ], dtype=np.float64)

        val_scores[position:position + n] = scores_t
        position += n

        # Labels for validation become available after scoring
        learn_rows(X[mask], y[mask])

    threshold = select_threshold_f1(val_labels, val_scores)

    # Validation timesteps have already been learned; avoid re-learning
    # them when delay pushes the first test update back into validation.
    learned = set(VAL_TIMESTEPS)

    # -----------------------------------------------------
    # Test loop
    # -----------------------------------------------------

    records = []
    scores_by_timestep = {}

    for t in TEST_TIMESTEPS:

        mask = timestep == t

        scores = np.array([
            model.predict_proba_one(row).get(1, 0.0)
            for row in to_rows(X[mask])
        ], dtype=np.float64)

        scores_by_timestep[t] = scores

        records.append({
            "strategy": name,
            "timestep": t,
            "retrained": True,
            "retrain_time": 0.0,
            "window": "",
            **step_metrics(y[mask], scores, threshold)
        })

        # Learn labels that are now available (delay simulated)
        learn_timestep = t - delay

        if learn_timestep >= 1 and learn_timestep not in learned:

            learn_mask = (timestep == learn_timestep) & (y >= 0)

            learn_rows(X[learn_mask], y[learn_mask])
            learned.add(learn_timestep)

    elapsed = time.perf_counter() - start

    df = pd.DataFrame(records)

    return {
        "name": name,
        "per_timestep": df,
        "scores": scores_by_timestep,
        "val_scores": val_scores,
        "threshold": float(threshold),
        "info": {
            "model": model_name,
            "delay": delay,
            "initial_fit_seconds": 0.0,
            "total_retrain_seconds": float(update_seconds),
            "total_runtime_seconds": float(elapsed),
            "n_retrains": len(TEST_TIMESTEPS),
            "note": "online updates, no batch retraining",
        },
    }


# =========================================================
# 9. STRATEGY S5 - THRESHOLD ONLY
# =========================================================

def run_threshold_only(data, probs_path=None, k=MAIN_WINDOW, delay=0):
    """
    S5: scores from S1 never change; only the decision threshold is
    re-optimised on the most recent available labels.
    """

    y = data["y"]
    timestep = data["timestep"]
    val_mask = data["val_mask"]

    probs, used_path = load_probs(probs_path)

    initial_threshold = select_threshold_f1(y[val_mask], probs[val_mask])

    name = "S5_threshold" + (f"_d{delay}" if delay else "")

    records = []
    scores_by_timestep = {}

    for t in TEST_TIMESTEPS:

        available = list(range(1, t - delay))
        window = select_window(available, y, timestep, k)

        mask_window = labeled_timestep_mask(timestep, y, window)

        if mask_window.sum() > 0 and (y[mask_window] == 1).sum() > 0:
            threshold = select_threshold_f1(
                y[mask_window], probs[mask_window]
            )
        else:
            threshold = initial_threshold

        mask = timestep == t
        scores = probs[mask]
        scores_by_timestep[t] = scores

        records.append({
            "strategy": name,
            "timestep": t,
            "retrained": False,
            "retrain_time": 0.0,
            "window": f"{window[0]}-{window[-1]}" if window else "",
            **step_metrics(y[mask], scores, threshold)
        })

    df = pd.DataFrame(records)

    return {
        "name": name,
        "per_timestep": df,
        "scores": scores_by_timestep,
        "val_scores": probs[val_mask],
        "threshold": float(initial_threshold),
        "info": {
            "probs_path": str(used_path),
            "window": k,
            "delay": delay,
            "total_retrain_seconds": 0.0,
            "n_retrains": 0,
        },
    }


# =========================================================
# 10. SUMMARIES
# =========================================================

def summarise_result(result, data, changepoint=None):
    """
    Pooled test metrics, pre/post drift metrics, retraining cost.
    """

    y = data["y"]
    timestep = data["timestep"]

    df = result["per_timestep"]
    pre = [t for t in TEST_TIMESTEPS if changepoint is None or t < changepoint]
    post = [t for t in TEST_TIMESTEPS if changepoint is not None and t >= changepoint]

    def pooled(ts):
        selected = [r for r in df.to_dict("records") if r["timestep"] in ts]
        tp = sum(int(r["tp"]) for r in selected if np.isfinite(r["tp"]))
        fp = sum(int(r["fp"]) for r in selected if np.isfinite(r["fp"]))
        fn = sum(int(r["fn"]) for r in selected if np.isfinite(r["fn"]))
        tn = sum(int(r["tn"]) for r in selected if np.isfinite(r["tn"]))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        return {
            "n_labeled": tp + fp + fn + tn,
            "n_positive": tp + fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "alerts": tp + fp,
        }

    overall = pooled(TEST_TIMESTEPS)
    pre_metrics = pooled(pre) if pre else {}
    post_metrics = pooled(post) if post else {}

    total_time = result["info"].get("total_retrain_seconds", 0.0)
    initial_fit = result["info"].get("initial_fit_seconds", 0.0)
    total_runtime = result["info"].get(
        "total_runtime_seconds", initial_fit + total_time
    )
    n_retrains = result["info"].get("n_retrains", 0)

    if result["name"].startswith("S4"):
        update_mode = "online"
    elif result["name"].startswith("S1") or result["name"].startswith("S5"):
        update_mode = "none"
    else:
        update_mode = "batch"

    return {
        "strategy": result["name"],
        "update_mode": update_mode,
        "test_f1": overall["f1"],
        "test_precision": overall["precision"],
        "test_recall": overall["recall"],
        "test_tp": overall["tp"],
        "test_fp": overall["fp"],
        "test_fn": overall["fn"],
        "test_alerts": overall["alerts"],
        "pre_drift_f1": pre_metrics.get("f1", np.nan),
        "post_drift_f1": post_metrics.get("f1", np.nan),
        "pre_drift_recall": pre_metrics.get("recall", np.nan),
        "post_drift_recall": post_metrics.get("recall", np.nan),
        "n_retrains": n_retrains,
        "initial_fit_seconds": initial_fit,
        "total_retrain_seconds": total_time,
        "total_runtime_seconds": total_runtime,
        "mean_retrain_seconds": (
            total_time / n_retrains if n_retrains > 0 else 0.0
        ),
    }


# =========================================================
# 11. COST / THRESHOLD ROBUSTNESS
# =========================================================

def threshold_robustness(results, data, changepoint, cost_ratios=COST_RATIOS):
    """
    For each strategy and each C_FN / C_FP ratio:
        - choose the threshold on validation
        - measure cost per labelled node before and after the drift point
        - compare with the threshold that would have been optimal in
          hindsight on the post-drift window

    S5 is evaluated with its own rolling thresholds (that is the
    strategy), so its rows use the recorded per-timestep thresholds.
    """

    y = data["y"]
    timestep = data["timestep"]

    pre = [t for t in TEST_TIMESTEPS if t < changepoint]
    post = [t for t in TEST_TIMESTEPS if t >= changepoint]

    rows = []

    for result in results:

        val_scores = result["val_scores"]
        val_labels = y[data["val_mask"]]

        for ratio in cost_ratios:

            if result["name"] == "S5_threshold":
                threshold = None
            else:
                threshold = select_threshold_cost(
                    val_labels, val_scores, ratio
                )

            for window_name, window in [("pre_drift", pre), ("post_drift", post)]:

                tp = fp = fn = tn = 0
                effective_thresholds = []

                for t in window:

                    scores = result["scores"][t]
                    mask = timestep == t
                    labels = y[mask]

                    if threshold is None:
                        row = result["per_timestep"]
                        threshold_t = float(
                            row.loc[row["timestep"] == t, "threshold"].iloc[0]
                        )
                        effective_thresholds.append(threshold_t)
                    else:
                        threshold_t = threshold

                    predicted = scores >= threshold_t

                    tp += int(((labels == 1) & predicted).sum())
                    fp += int(((labels == 0) & predicted).sum())
                    fn += int(((labels == 1) & (~predicted)).sum())
                    tn += int(((labels == 0) & (~predicted)).sum())

                n = max(tp + fp + fn + tn, 1)
                positives = max(tp + fn, 1)
                cost = ratio * fn + C_FP * fp

                rows.append({
                    "strategy": result["name"],
                    "cost_ratio": ratio,
                    "threshold": (
                        threshold if threshold is not None
                        else float(np.mean(effective_thresholds))
                    ),
                    "window": window_name,
                    "n_labeled": tp + fp + fn + tn,
                    "n_positive": tp + fn,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                    "precision": tp / max(tp + fp, 1),
                    "recall": tp / max(tp + fn, 1),
                    "cost": cost,
                    "cost_per_labeled": cost / n,
                    "cost_per_positive": cost / positives,
                })

    return pd.DataFrame(rows)


# =========================================================
# 12. SEED ROBUSTNESS
# =========================================================

def run_seed_robustness(data, changepoint, seeds=(42, 43, 44)):
    """
    Re-run the batch-adaptive and online strategies under several seeds
    and report mean +/- standard deviation.

    S1/S5 are deterministic given the probability vector, so they are
    excluded.
    """

    per_seed = []

    for seed in seeds:

        print(f"\n[Seed {seed}] S2 window=5 ...")
        s2 = run_sliding_window(data, k=MAIN_WINDOW, delay=0, seed=seed)
        per_seed.append({"seed": seed, **summarise_result(s2, data, changepoint)})

        print(f"[Seed {seed}] S3 ADWIN ...")
        s3 = run_drift_triggered(
            data, detector_name="adwin", k=MAIN_WINDOW, delay=0, seed=seed
        )
        per_seed.append({"seed": seed, **summarise_result(s3, data, changepoint)})

        print(f"[Seed {seed}] S4 ARF ...")
        s4 = run_online(data, model_name="arf", delay=0, seed=seed)
        per_seed.append({"seed": seed, **summarise_result(s4, data, changepoint)})

    per_seed_df = pd.DataFrame(per_seed)

    aggregate = per_seed_df.groupby("strategy").agg(
        n_seeds=("seed", "nunique"),
        test_f1_mean=("test_f1", "mean"),
        test_f1_std=("test_f1", "std"),
        post_drift_f1_mean=("post_drift_f1", "mean"),
        post_drift_f1_std=("post_drift_f1", "std"),
        test_recall_mean=("test_recall", "mean"),
        test_recall_std=("test_recall", "std"),
        test_precision_mean=("test_precision", "mean"),
        test_precision_std=("test_precision", "std"),
    ).reset_index()

    return per_seed_df, aggregate


# =========================================================
# 13. FIGURES
# =========================================================

def plot_strategy_f1(results, path, changepoint=None):
    """
    F1 per timestep for all strategies, plus pooled test F1 in the legend.
    """

    fig, ax = plt.subplots(figsize=(12, 6))

    for result in results:

        df = result["per_timestep"]

        ax.plot(
            df["timestep"],
            df["f1"],
            marker="o",
            linewidth=1.6,
            label=result["name"]
        )

    if changepoint is not None:
        ax.axvline(
            changepoint, color="black", linestyle="--", linewidth=1.2,
            label=f"drift point {changepoint}"
        )

    ax.set_xlabel("Timestep")
    ax.set_ylabel("F1 (illicit)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("F1 by timestep: drift adaptation strategies")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_strategy_prf(results, path):
    """
    Precision and recall per timestep (two panels).
    """

    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)

    for result in results:

        df = result["per_timestep"]

        axes[0].plot(df["timestep"], df["precision"], marker="s", label=result["name"])
        axes[1].plot(df["timestep"], df["recall"], marker="^", label=result["name"])

    axes[0].set_ylabel("Precision (illicit)")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].grid(alpha=0.25)

    axes[1].set_ylabel("Recall (illicit)")
    axes[1].set_xlabel("Timestep")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cost_robustness(cost_df, path, strategy="S1_static"):
    """
    Cost before vs after drift, normalized both by labelled nodes and
    by actual illicit nodes (the latter is comparable across windows
    with different prevalence).
    """

    subset = cost_df[cost_df["strategy"] == strategy]

    if subset.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for ax, metric, title in [
        (axes[0], "cost_per_labeled", "Cost per labelled node"),
        (axes[1], "cost_per_positive", "Cost per illicit node"),
    ]:

        for window_name, color, marker in [
            ("pre_drift", "#2980b9", "o"),
            ("post_drift", "#c0392b", "s")
        ]:

            data = subset[subset["window"] == window_name].sort_values("cost_ratio")

            ax.plot(
                data["cost_ratio"],
                data[metric],
                marker=marker,
                color=color,
                label=window_name
            )

        ax.set_xscale("log")
        ax.set_xlabel("C_FN / C_FP (log scale)")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.25)

    fig.suptitle(f"Threshold transfer before/after drift - {strategy}")

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# 13. ORCHESTRATION
# =========================================================

def run_streaming_experiments(
    probs_path=None,
    changepoint=None,
    run_ablations=True,
    seed=SEED
):
    """
    Run S1-S5, plus window/detector/online/delay ablations.

    Returns (results, summary_df, ablation_df, cost_df).
    """

    print_section("P4 / STREAMING STRATEGIES")

    data = load_data()

    results = []

    # -----------------------------------------------------
    # Main comparison
    # -----------------------------------------------------

    print("\n[S1] static baseline ...")
    s1 = run_static(data, probs_path=probs_path)
    results.append(s1)
    print(f"  threshold={s1['threshold']:.4f}")

    print("\n[S2] sliding window k=5 ...")
    s2 = run_sliding_window(data, k=MAIN_WINDOW, delay=0, seed=seed)
    results.append(s2)
    print(f"  retrains={s2['info']['n_retrains']} "
          f"time={s2['info']['total_retrain_seconds']:.1f}s")

    print("\n[S3] ADWIN-triggered retraining ...")
    s3 = run_drift_triggered(data, detector_name="adwin", k=MAIN_WINDOW, delay=0)
    results.append(s3)
    print(f"  detections={s3['info']['n_detections']} "
          f"retrains={s3['info']['n_retrains']}")

    print("\n[S4] online ARF ...")
    s4 = run_online(data, model_name="arf", delay=0)
    results.append(s4)
    print(f"  time={s4['info']['total_retrain_seconds']:.1f}s")

    print("\n[S5] threshold-only ...")
    s5 = run_threshold_only(data, probs_path=probs_path, k=MAIN_WINDOW, delay=0)
    results.append(s5)

    summary = pd.DataFrame([
        summarise_result(r, data, changepoint) for r in results
    ])

    # -----------------------------------------------------
    # Ablations
    # -----------------------------------------------------

    ablations = []

    if run_ablations:

        print("\n[Ablation] S2 window sizes ...")
        for k in WINDOW_ABLATION:
            ablations.append(run_sliding_window(data, k=k, delay=0, seed=seed))

        print("\n[Ablation] label delay (S2 k=5) ...")
        for delay in DELAY_ABLATION:
            ablations.append(
                run_sliding_window(data, k=MAIN_WINDOW, delay=delay, seed=seed)
            )

        print("\n[Ablation] Page-Hinkley detector ...")
        ablations.append(
            run_drift_triggered(
                data, detector_name="page_hinkley", k=MAIN_WINDOW, delay=0
            )
        )

        print("\n[Ablation] score-based ADWIN (label-free trigger) ...")
        ablations.append(
            run_score_drift_triggered(
                data, detector_name="adwin", k=MAIN_WINDOW, delay=0
            )
        )

        print("\n[Ablation] Hoeffding Tree online ...")
        ablations.append(run_online(data, model_name="hoeffding", delay=0))

        print("\n[Ablation] label delay (S3 ADWIN) ...")
        for delay in DELAY_ABLATION:
            ablations.append(
                run_drift_triggered(
                    data, detector_name="adwin", k=MAIN_WINDOW,
                    delay=delay, seed=seed
                )
            )

        print("\n[Ablation] label delay (S4 ARF) ...")
        for delay in DELAY_ABLATION:
            ablations.append(
                run_online(data, model_name="arf", delay=delay, seed=seed)
            )

        print("\n[Ablation] S5 threshold-only with delay=2 ...")
        ablations.append(
            run_threshold_only(
                data, probs_path=probs_path, k=MAIN_WINDOW, delay=2
            )
        )

    ablation_summary = pd.DataFrame([
        summarise_result(r, data, changepoint) for r in ablations
    ])

    # -----------------------------------------------------
    # Cost robustness
    # -----------------------------------------------------

    if changepoint is None:
        changepoint = 43

    cost_df = threshold_robustness(results, data, changepoint)

    return results, summary, ablation_summary, cost_df, ablations


def save_streaming_outputs(
    results,
    summary,
    ablation_summary,
    cost_df,
    ablation_results=None
):
    """
    Persist all P4 deliverables.
    """

    create_output_directories()

    per_timestep = pd.concat(
        [r["per_timestep"] for r in results],
        ignore_index=True
    )

    per_timestep.to_csv(
        TABLE_DIR / "p4_streaming_per_timestep.csv", index=False
    )

    if ablation_results:
        pd.concat(
            [r["per_timestep"] for r in ablation_results],
            ignore_index=True
        ).to_csv(
            TABLE_DIR / "p4_streaming_ablation_per_timestep.csv",
            index=False
        )

    summary.to_csv(
        TABLE_DIR / "p4_streaming_summary.csv", index=False
    )

    if not ablation_summary.empty:
        ablation_summary.to_csv(
            TABLE_DIR / "p4_streaming_ablation.csv", index=False
        )

    cost_df.to_csv(
        TABLE_DIR / "p4_cost_threshold_robustness.csv", index=False
    )

    # Retraining cost table (explicit deliverable)
    retrain_cols = [
        "strategy", "update_mode", "n_retrains", "initial_fit_seconds",
        "total_retrain_seconds", "total_runtime_seconds",
        "mean_retrain_seconds",
    ]

    retrain = summary[retrain_cols].copy()

    if not ablation_summary.empty:
        retrain = pd.concat([
            retrain,
            ablation_summary[retrain_cols]
        ], ignore_index=True)

    retrain.to_csv(TABLE_DIR / "p4_retrain_cost.csv", index=False)

    # All-node score vectors, reusable by the Streamlit demo.
    # Only test timesteps are populated; other rows stay at 0.
    prediction_dir = Path(TABLE_DIR).parent / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    for result in results:
        full = np.zeros(203769, dtype=np.float32)
        for t, scores in result["scores"].items():
            if t in TEST_TIMESTEPS:
                mask = load_timestep_mask(t)
                full[mask] = scores.astype(np.float32)
        np.save(
            prediction_dir / f"p4_{result['name']}_probs.npy",
            full
        )

    return per_timestep


_TIMESTEP_CACHE = {}


def load_timestep_mask(t):
    """
    Small cache to avoid reloading the npz for every timestep when
    writing all-node probability vectors.
    """

    if "timestep" not in _TIMESTEP_CACHE:
        _TIMESTEP_CACHE["timestep"] = load_data()["timestep"]

    return _TIMESTEP_CACHE["timestep"] == t


# =========================================================
# 14. BOOTSTRAP COMPARISON
# =========================================================

def bootstrap_strategy_comparison(
    results, data, n_bootstrap=1000, seed=42, methods=("node", "timestep")
):
    """
    Bootstrap the pooled test F1 difference between each strategy and S1.

    Two resampling schemes are reported because nodes are not independent:

        - "node": resample labelled nodes i.i.d. (anti-conservative)
        - "timestep": resample whole timesteps (respects temporal clustering)

    Thresholds are each strategy's own recorded per-timestep threshold, so
    S5's rolling threshold is evaluated exactly as implemented.
    """

    timestep = data["timestep"]
    y = data["y"]

    test_mask = np.isin(timestep, TEST_TIMESTEPS)
    labeled_mask = test_mask & (y >= 0)

    y_test = y[labeled_mask].astype(int)
    ts_test = timestep[labeled_mask]

    pred_arrays = {}
    for result in results:
        arr = np.zeros(len(timestep), dtype=np.float64)
        thr_arr = np.zeros(len(timestep), dtype=np.float64)
        pt = result["per_timestep"]
        for t in TEST_TIMESTEPS:
            idx = np.where(timestep == t)[0]
            arr[idx] = result["scores"][t]
            row = pt.loc[pt["timestep"] == t, "threshold"]
            thr_arr[idx] = (
                float(row.iloc[0]) if len(row) else float(result["threshold"])
            )
        pred_arrays[result["name"]] = (
            arr[labeled_mask] >= thr_arr[labeled_mask]
        ).astype(int)

    base_name = "S1_static"
    base_pred = pred_arrays[base_name]
    names = [r["name"] for r in results if r["name"] != base_name]

    rng = np.random.default_rng(seed)
    n = len(y_test)

    unique_ts = np.array(sorted(set(ts_test.tolist())))
    blocks = [np.where(ts_test == t)[0] for t in unique_ts]

    rows = []
    for method in methods:
        diffs = {name: np.zeros(n_bootstrap, dtype=np.float64) for name in names}

        for b in range(n_bootstrap):
            if method == "node":
                sample = rng.integers(0, n, size=n)
            elif method == "timestep":
                chosen = rng.integers(0, len(blocks), size=len(blocks))
                sample = np.concatenate([blocks[i] for i in chosen])
            else:
                raise ValueError(f"Unknown bootstrap method: {method}")

            yb = y_test[sample]
            f1_base = f1_score(yb, base_pred[sample], zero_division=0)

            for name in names:
                f1_name = f1_score(
                    yb, pred_arrays[name][sample], zero_division=0
                )
                diffs[name][b] = f1_name - f1_base

        for name in names:
            d = diffs[name]
            observed = f1_score(
                y_test, pred_arrays[name], zero_division=0
            ) - f1_score(y_test, base_pred, zero_division=0)

            p_value = min(
                1.0,
                2 * min(
                    (np.sum(d <= 0) + 1) / (n_bootstrap + 1),
                    (np.sum(d >= 0) + 1) / (n_bootstrap + 1),
                ),
            )

            rows.append({
                "strategy": name,
                "baseline": base_name,
                "method": method,
                "observed_f1_diff": float(observed),
                "ci_low": float(np.percentile(d, 2.5)),
                "ci_high": float(np.percentile(d, 97.5)),
                "p_value_two_sided": float(p_value),
                "n_bootstrap": int(n_bootstrap),
                "n_labeled_test": int(n),
            })

    return pd.DataFrame(rows)
