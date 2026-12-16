"""End-to-end integrity, artifact, and UI helper tests for the Elliptic AML project."""

from pathlib import Path
import sys
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_PATH = ROOT / "data" / "processed" / "processed_data.npz"
TABLE_DIR = ROOT / "outputs" / "tables"
PRED_DIR = ROOT / "outputs" / "predictions"
MODEL_DIR = ROOT / "outputs" / "models"


def test_processed_data_integrity():
    assert DATA_PATH.exists(), "processed_data.npz missing"
    with np.load(DATA_PATH, allow_pickle=False) as d:
        X_full = d["X_full"]
        y = d["y"]
        ts = d["timestep"]
        ei = d["edge_index"]
        tr = d["train_mask"].astype(bool)
        va = d["val_mask"].astype(bool)
        te = d["test_mask"].astype(bool)

    assert X_full.shape == (203769, 165)
    assert np.isfinite(X_full).all(), "X_full contains NaN or Inf"
    assert ei.shape == (2, 234355)
    assert len(np.unique(ts)) == 49
    assert int((y == 1).sum()) == 4545
    assert int((y == 0).sum()) == 42019
    assert int((y == -1).sum()) == 157205

    # Temporal split & zero overlap
    assert not (tr & va).any()
    assert not (tr & te).any()
    assert not (va & te).any()
    assert set(np.unique(ts[tr])).issubset(set(range(1, 29)))
    assert set(np.unique(ts[va])).issubset(set(range(29, 35)))
    assert set(np.unique(ts[te])).issubset(set(range(35, 50)))

    # Every edge must connect nodes in the exact same timestep
    assert (ts[ei[0]] == ts[ei[1]]).all(), "Cross-timestep edge detected"


def test_graph_features_alignment():
    gf_path = TABLE_DIR / "graph_features.parquet"
    assert gf_path.exists(), "graph_features.parquet missing"
    with np.load(DATA_PATH, allow_pickle=False) as d:
        tx_ids = d["tx_ids"]

    gf = pd.read_parquet(gf_path)
    assert len(gf) == 203769
    assert (gf["tx_id"].to_numpy() == tx_ids).all(), "tx_id order mismatch with processed_data.npz"


def test_prediction_vectors():
    expected = [
        "baseline_xgb_probs.npy",
        "best_tabular_probs.npy",
        "best_hybrid_probs.npy",
        "best_gnn_probs.npy",
        "isolation_forest_scores.npy",
        "autoencoder_scores.npy",
        "lof_scores.npy",
        "p4_S1_static_probs.npy",
        "p4_S2_window5_probs.npy",
        "p4_S3_adwin_probs.npy",
        "p4_S4_arf_probs.npy",
        "p4_S5_threshold_probs.npy",
    ]
    for fname in expected:
        p = PRED_DIR / fname
        assert p.exists(), f"Missing prediction vector: {fname}"
        arr = np.load(p).reshape(-1)
        assert arr.shape == (203769,), f"Bad shape for {fname}: {arr.shape}"
        assert np.isfinite(arr).all(), f"Non-finite values in {fname}"


def test_key_tables_non_empty():
    tables = [
        "master_model_comparison.csv",
        "tabular_benchmark.csv",
        "hybrid_benchmark.csv",
        "gnn_benchmark.csv",
        "p2_extra_graph_features_benchmark.csv",
        "unsupervised_results.csv",
        "p4_streaming_summary.csv",
        "p0_cross_model_cost.csv",
    ]
    for fname in tables:
        p = TABLE_DIR / fname
        assert p.exists(), f"Missing table: {fname}"
        df = pd.read_csv(p)
        assert len(df) > 0, f"Empty table: {fname}"


def test_streamlit_visualization_helpers():
    from app.streamlit_app import (
        build_adjacency,
        build_ego_subgraph_figure,
        feature_names_165,
        local_shap_figure,
    )

    with np.load(DATA_PATH, allow_pickle=False) as d:
        X_full = d["X_full"].astype(np.float32)
        y = d["y"].astype(np.int8)
        tx_ids = d["tx_ids"].astype(np.int64)
        ei = d["edge_index"].astype(np.int64)
        ts = d["timestep"].astype(np.int32)

    probs = np.load(PRED_DIR / "baseline_xgb_probs.npy").astype(np.float32).reshape(-1)
    out_adj, in_adj = build_adjacency(ei, len(y))

    # Pick an illicit node in timestep 42
    candidates = np.where((ts == 42) & (y == 1))[0]
    node_idx = int(candidates[0])

    fig_sub = build_ego_subgraph_figure(node_idx, 1, out_adj, in_adj, y, tx_ids, probs)
    assert isinstance(fig_sub, go.Figure)
    assert len(fig_sub.data) == 2

    model_path = MODEL_DIR / "tabular_xgb_full165.json"
    if not model_path.exists():
        model_path = MODEL_DIR / "baseline_xgb.json"
    assert model_path.exists(), "No saved XGBoost model for SHAP test"
    m = xgb.XGBClassifier()
    m.load_model(str(model_path))

    fig_shap = local_shap_figure(m, X_full[node_idx], feature_names_165(), top_k=10)
    assert isinstance(fig_shap, go.Figure)
    assert len(fig_shap.data) == 1


def test_subpackage_imports_and_roots():
    import importlib
    import py_compile

    modules = [
        ("src.p0_data_cost.data", "PROJECT_ROOT"),
        ("src.p0_data_cost.baseline_xgb", "PROJECT_ROOT"),
        ("src.p0_data_cost.unsupervised", "PROJECT_ROOT"),
        ("src.p0_data_cost.autoencoder", "PROJECT_ROOT"),
        ("src.p0_data_cost.lof_baseline", "PROJECT_ROOT"),
        ("src.p0_data_cost.compare_baselines", "PROJECT_ROOT"),
        ("src.p0_data_cost.cost", "PROJECT_ROOT"),
        ("src.p2_tabular_hybrid.common", "ROOT"),
        ("src.p2_tabular_hybrid.tabular", None),
        ("src.p2_tabular_hybrid.graph_features_extra", None),
        ("src.p2_tabular_hybrid.hybrid", None),
        ("src.p2_tabular_hybrid.shap_analysis", None),
        ("src.p4_drift_streaming.drift", "PROJECT_ROOT"),
        ("src.p4_drift_streaming.streaming", None),
        ("src.p4_drift_streaming.pipeline", None),
        ("src.integration.cross_model_evaluation", "ROOT"),
        ("src.integration.build_deliverables", "ROOT"),
    ]
    for mod_name, root_attr in modules:
        mod = importlib.import_module(mod_name)
        if root_attr is not None:
            assert Path(getattr(mod, root_attr)).resolve() == ROOT.resolve(), (
                f"{mod_name}.{root_attr} != {ROOT}"
            )

    # Syntax-verify P3 GNN scripts (torch_geometric may be optional in some local envs)
    for py_file in (ROOT / "src" / "p3_gnn").glob("*.py"):
        py_compile.compile(str(py_file), doraise=True)
