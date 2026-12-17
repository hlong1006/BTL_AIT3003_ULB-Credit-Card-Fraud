
"""
P4 pipeline entry point.

Runs the complete concept-drift + streaming study on P0 artifacts and
writes every deliverable listed for P4:

    outputs/tables/p4_*.csv
    outputs/tables/p4_degradation_summary.json
    outputs/figures/p4_*.png
    outputs/predictions/p4_*_probs.npy

Usage
-----
    python -m src.p4_drift_streaming.pipeline
    python -m src.p4_drift_streaming.pipeline --probs outputs/predictions/best_tabular_probs.npy
    python -m src.p4_drift_streaming.pipeline --skip-ablations

When P2/P3 deliver their probability vector, only the --probs argument
changes; the drift analysis and S1/S5 are then computed on the best
model instead of the P0 baseline.
"""

import argparse
import os
import pandas as pd
import sys
import time
import json
import platform
import subprocess

# Allow running both as `python -m src.p4_drift_streaming.pipeline` and `python src/p4_drift_streaming/pipeline.py`.
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from src.p4_drift_streaming.drift import (
    FIGURE_DIR,
    TABLE_DIR,
    run_drift_analysis,
    print_section,
    create_output_directories,
)
from src.p4_drift_streaming.streaming import (
    run_streaming_experiments,
    save_streaming_outputs,
    run_seed_robustness,
    bootstrap_strategy_comparison,
    plot_strategy_f1,
    plot_strategy_prf,
    plot_cost_robustness,
)


# =========================================================
# 1. REPORT-READY SUMMARY
# =========================================================

def write_markdown_summary(drift, summary, ablation, cost_df, probs_path,
                           seed_summary=None):
    """
    A compact markdown block that can be pasted into the report.
    All numbers are read from the computed artifacts, nothing is
    hard-coded.
    """

    cp_f1 = drift["changepoint_f1"]
    cp_ap = drift["changepoint_pr_auc"]
    pooled = drift["pooled"]

    lines = []

    lines.append("# P4 - Concept drift & streaming: automatic summary\n")
    lines.append(f"Probability file: `{probs_path}`\n")

    lines.append("## Drift evidence\n")
    lines.append(
        f"- F1 change point detected at timestep **{cp_f1['changepoint']}** "
        f"(rolling-{cp_f1['window']} mean, drop {cp_f1['drop']:.3f}: "
        f"{cp_f1['before_mean']:.3f} -> {cp_f1['after_mean']:.3f})."
    )
    lines.append(
        f"- PR-AUC change point: **{cp_ap['changepoint']}** "
        f"(drop {cp_ap['drop']:.3f})."
    )

    for name in ["validation_29_34", "test_35_49"]:
        if name in pooled:
            m = pooled[name]
            lines.append(
                f"- {name}: n={m['n_samples']}, pos={m['n_positive']}, "
                f"PR-AUC={m['pr_auc']:.4f}, F1={m['f1']:.4f}, "
                f"AP/prevalence={m['ap_over_prevalence']:.2f}."
            )

    for name in ["pre_drift", "post_drift"]:
        key = [k for k in pooled if k.startswith(name)]
        for k in key:
            m = pooled[k]
            lines.append(
                f"- {k}: n={m['n_samples']}, pos={m['n_positive']}, "
                f"PR-AUC={m['pr_auc']:.4f}, F1={m['f1']:.4f}."
            )

    lines.append("\n## Strategy comparison (pooled test 35-49)\n")
    lines.append(
        "| Strategy | Update | F1 | Precision | Recall | F1 pre-drift | F1 post-drift | "
        "Retrains | Retrain time (s) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")

    for _, row in summary.iterrows():
        lines.append(
            f"| {row['strategy']} | {row['update_mode']} | {row['test_f1']:.4f} | "
            f"{row['test_precision']:.4f} | {row['test_recall']:.4f} | "
            f"{row['pre_drift_f1']:.4f} | {row['post_drift_f1']:.4f} | "
            f"{int(row['n_retrains'])} | {row['total_retrain_seconds']:.1f} |"
        )

    lines.append(
        "\n_Retrain time excludes the initial fit on timesteps 1-28; "
        "S4 online time is the cumulative `learn_one` time._\n"
    )

    if not ablation.empty:
        lines.append("\n## Ablations\n")
        lines.append(
            "| Strategy | Update | F1 | Precision | Recall | F1 pre-drift | F1 post-drift | Retrains | Time (s) |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for _, row in ablation.iterrows():
            lines.append(
                f"| {row['strategy']} | {row['update_mode']} | {row['test_f1']:.4f} | "
                f"{row['test_precision']:.4f} | {row['test_recall']:.4f} | "
                f"{row['pre_drift_f1']:.4f} | {row['post_drift_f1']:.4f} | "
                f"{int(row['n_retrains'])} | {row['total_retrain_seconds']:.1f} |"
            )

    if seed_summary is not None and not seed_summary.empty:
        lines.append("\n## Seed robustness (S2/S3/S4)\n")
        lines.append(
            "| Strategy | Seeds | F1 mean | F1 std | Post-drift F1 mean | Post-drift F1 std |"
        )
        lines.append("|---|---|---|---|---|---|")
        for _, row in seed_summary.iterrows():
            lines.append(
                f"| {row['strategy']} | {int(row['n_seeds'])} | "
                f"{row['test_f1_mean']:.4f} | {row['test_f1_std']:.4f} | "
                f"{row['post_drift_f1_mean']:.4f} | {row['post_drift_f1_std']:.4f} |"
            )

    lines.append("\n## Threshold robustness (S1_static)\n")
    lines.append("| C_FN/C_FP | Window | Threshold | Recall | Cost/labelled | Cost/illicit |")
    lines.append("|---|---|---|---|---|---|")

    subset = cost_df[cost_df["strategy"] == "S1_static"]

    for _, row in subset.iterrows():
        lines.append(
            f"| {int(row['cost_ratio'])} | {row['window']} | "
            f"{row['threshold']:.4f} | {row['recall']:.4f} | "
            f"{row['cost_per_labeled']:.4f} | {row['cost_per_positive']:.2f} |"
        )

    path = TABLE_DIR / "p4_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")

    return path


# =========================================================
# 2. MAIN
# =========================================================

def main():

    start_time = time.perf_counter()

    parser = argparse.ArgumentParser(description="P4 drift & streaming pipeline")

    parser.add_argument(
        "--probs",
        type=str,
        default=None,
        help="All-node probability vector (203769,). Defaults to P0 baseline."
    )

    parser.add_argument(
        "--skip-ablations",
        action="store_true",
        help="Only run S1-S5, skip window/detector/delay ablations."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fixed threshold for per-timestep drift analysis."
    )

    parser.add_argument(
        "--drift-only",
        action="store_true",
        help="Only run drift analysis and figures, skip streaming strategies."
    )

    parser.add_argument(
        "--multi-seed",
        type=int,
        default=3,
        help="Number of seeds for S2/S3 robustness (1 disables it)."
    )

    args = parser.parse_args()

    create_output_directories()

    print_section("P4 PIPELINE START")

    # -----------------------------------------------------
    # 1. Drift analysis (unsupervised + per-timestep metrics)
    # -----------------------------------------------------

    drift = run_drift_analysis(
        probs_path=args.probs,
        threshold=args.threshold,
        make_figures=True
    )

    changepoint = drift["changepoint_f1"]["changepoint"]

    if args.drift_only:
        print_section("P4 DRIFT ANALYSIS COMPLETED")
        print(f"Detected change point: {changepoint}")
        return 0

    if changepoint is None:
        raise RuntimeError(
            "No quantitative F1 degradation point was detected; "
            "refusing to assume a change point for pre/post reporting."
        )
        print(
            "\n[WARN] No change point could be detected; "
            "falling back to timestep 43 for pre/post reporting."
        )

    # -----------------------------------------------------
    # 2. Streaming strategies
    # -----------------------------------------------------

    results, summary, ablation, cost_df, ablation_results = run_streaming_experiments(
        probs_path=args.probs,
        changepoint=changepoint,
        run_ablations=not args.skip_ablations
    )

    per_timestep = save_streaming_outputs(
        results, summary, ablation, cost_df,
        ablation_results=ablation_results
    )

    # -----------------------------------------------------
    # 3. Seed robustness for batch-adaptive strategies
    # -----------------------------------------------------

    seed_summary = None

    if args.multi_seed > 1:

        print_section("P4 / SEED ROBUSTNESS")

        seeds = tuple(range(42, 42 + args.multi_seed))

        seed_per_run, seed_summary = run_seed_robustness(
            drift["data"], changepoint, seeds=seeds
        )

        seed_per_run.to_csv(
            TABLE_DIR / "p4_seed_robustness_per_run.csv", index=False
        )
        seed_summary.to_csv(
            TABLE_DIR / "p4_seed_robustness.csv", index=False
        )

        print("\nSeed robustness (mean +/- std):")
        print(seed_summary.round(4).to_string(index=False))

    # -----------------------------------------------------
    # 3. Figures
    # -----------------------------------------------------

    print_section("P4 / FIGURES")

    plot_strategy_f1(
        results,
        FIGURE_DIR / "p4_streaming_f1.png",
        changepoint=changepoint
    )

    plot_strategy_prf(
        results,
        FIGURE_DIR / "p4_streaming_precision_recall.png"
    )

    plot_cost_robustness(
        cost_df,
        FIGURE_DIR / "p4_cost_threshold_robustness.png",
        strategy="S1_static"
    )

    print(f"Figures written to {FIGURE_DIR}")

    # -----------------------------------------------------
    # 4. Markdown summary
    # -----------------------------------------------------

    markdown_path = write_markdown_summary(
        drift=drift,
        summary=summary,
        ablation=ablation,
        cost_df=cost_df,
        probs_path=args.probs or "outputs/predictions/baseline_xgb_probs.npy",
        seed_summary=seed_summary
    )

    # -----------------------------------------------------
    # 4b. Bootstrap CI for strategy differences vs S1
    # -----------------------------------------------------
    try:
        print_section("P4 / BOOTSTRAP CI")
        bootstrap_df = bootstrap_strategy_comparison(
            results, drift["data"], n_bootstrap=1000, seed=42
        )
        bootstrap_df.to_csv(
            TABLE_DIR / "p4_bootstrap_ci.csv", index=False
        )
        print(bootstrap_df.round(4).to_string(index=False))
    except Exception as exc:  # never break the pipeline on a diagnostic
        print(f"[WARN] bootstrap comparison failed: {exc}")

    # -----------------------------------------------------
    # 4c. Detector alarm table (S3 variants)
    # -----------------------------------------------------
    try:
        alarm_rows = []
        for r in list(results) + list(ablation_results or []):
            df = r["per_timestep"]
            if "drift_detected" not in df.columns:
                continue
            detected = sorted(
                int(t) for t in
                df.loc[df["drift_detected"] == True, "timestep"].tolist()
            )
            after_cp = [t for t in detected if t >= changepoint]
            before_cp = [t for t in detected if t < changepoint]
            alarm_rows.append({
                "strategy": r["name"],
                "n_detections": int(len(detected)),
                "n_retrains": int(r["info"].get("n_retrains", 0)),
                "first_detection": (detected[0] if detected else None),
                "first_detection_after_cp": (after_cp[0] if after_cp else None),
                "detection_lag": (
                    int(after_cp[0] - changepoint) if after_cp else None
                ),
                "false_alarms_before_cp": int(len(before_cp)),
                "last_detection": (detected[-1] if detected else None),
                "detected_timesteps": ",".join(str(t) for t in detected),
            })
        if alarm_rows:
            pd.DataFrame(alarm_rows).to_csv(
                TABLE_DIR / "p4_detector_alarms.csv", index=False
            )
    except Exception as exc:
        print(f"[WARN] detector alarm table failed: {exc}")

    # -----------------------------------------------------
    # 4d. Run manifest
    # -----------------------------------------------------
    try:
        def _git_commit():
            try:
                return subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    stderr=subprocess.DEVNULL, text=True
                ).strip()
            except Exception:
                return None

        def _git_dirty():
            try:
                out = subprocess.check_output(
                    ["git", "status", "--porcelain"],
                    stderr=subprocess.DEVNULL, text=True
                )
                return bool(out.strip())
            except Exception:
                return None

        manifest = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_commit": _git_commit(),
            "git_dirty": _git_dirty(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "probs_path": args.probs or "outputs/predictions/baseline_xgb_probs.npy",
            "threshold_drift": args.threshold,
            "changepoint": int(changepoint),
            "multi_seed": int(args.multi_seed),
            "skip_ablations": bool(args.skip_ablations),
            "drift_only": bool(args.drift_only),
            "elapsed_seconds": round(time.perf_counter() - start_time, 2),
        }
        with open(TABLE_DIR / "p4_run_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
    except Exception as exc:
        print(f"[WARN] manifest write failed: {exc}")

    # -----------------------------------------------------
    # 5. Final console summary
    # -----------------------------------------------------

    print_section("P4 COMPLETED")

    print("\nStreaming summary (pooled test 35-49):")
    print(summary[[
        "strategy", "update_mode", "test_f1", "test_precision", "test_recall",
        "pre_drift_f1", "post_drift_f1",
        "n_retrains", "total_retrain_seconds"
    ]].to_string(index=False))

    if not ablation.empty:
        print("\nAblations:")
        print(ablation[[
            "strategy", "update_mode", "test_f1", "test_precision", "test_recall",
            "n_retrains", "total_retrain_seconds"
        ]].to_string(index=False))

    print(f"\nMarkdown summary: {markdown_path}")

    print("\nDeliverables:")
    print(f"  Tables : {TABLE_DIR}")
    print(f"  Figures: {FIGURE_DIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
