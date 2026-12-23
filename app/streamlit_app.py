"""
Streamlit Interactive Demo - Bitcoin Anti-Money Laundering (Elliptic Graph)

Loads precomputed data, models, predictions, tables, and figures (no training
inside the demo).

Run:
    python -m streamlit run app/streamlit_app.py
"""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "processed_data.npz"
OUT_DIR = ROOT / "outputs"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
PRED_DIR = OUT_DIR / "predictions"
MODEL_DIR = OUT_DIR / "models"


# =============================================================================
# CACHED LOADERS
# =============================================================================

@st.cache_data(show_spinner="Đang tải dữ liệu giao dịch Elliptic...")
def load_dataset():
    with np.load(DATA_PATH, allow_pickle=False) as d:
        return {
            "X_full": d["X_full"].astype(np.float32),
            "y": d["y"].astype(np.int8),
            "timestep": d["timestep"].astype(np.int32),
            "tx_ids": d["tx_ids"].astype(np.int64),
            "edge_index": d["edge_index"].astype(np.int64),
            "val_mask": d["val_mask"].astype(bool),
            "test_mask": d["test_mask"].astype(bool),
        }


@st.cache_data(show_spinner=False)
def load_graph_features():
    path = TABLE_DIR / "graph_features.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return None


@st.cache_data(show_spinner=False)
def load_available_predictions():
    candidates = {
        "XGBoost cơ bản (165 đặc trưng)": PRED_DIR / "baseline_xgb_probs.npy",
        "Random Forest tối ưu (Tabular)": PRED_DIR / "best_tabular_probs.npy",
        "Mô hình lai XGBoost + GNN (Hybrid)": PRED_DIR / "best_hybrid_probs.npy",
        "GraphSAGE (Mạng nơ-ron đồ thị)": PRED_DIR / "best_gnn_probs.npy",
        "Streaming: Cửa sổ trượt k=5 (Test 35–49)": PRED_DIR / "p4_S2_window5_probs.npy",
        "Streaming: Phát hiện Drift ADWIN (Test 35–49)": PRED_DIR / "p4_S3_adwin_probs.npy",
    }
    loaded = {}
    for label, path in candidates.items():
        if path.exists():
            loaded[label] = np.load(path).astype(np.float32).reshape(-1)
    return loaded


@st.cache_resource(show_spinner=False)
def load_xgb_for_shap():
    for candidate in [
        MODEL_DIR / "tabular_xgb_full165.json",
        MODEL_DIR / "baseline_xgb.json",
    ]:
        if candidate.exists():
            model = xgb.XGBClassifier()
            model.load_model(str(candidate))
            return model, candidate.name
    return None, None


@st.cache_data(show_spinner=False)
def build_adjacency(edge_index, n_nodes):
    out_adj = [[] for _ in range(n_nodes)]
    in_adj = [[] for _ in range(n_nodes)]
    srcs = edge_index[0]
    dsts = edge_index[1]
    for u, v in zip(srcs.tolist(), dsts.tolist()):
        out_adj[u].append(v)
        in_adj[v].append(u)
    return out_adj, in_adj


def feature_names_165():
    return [f"Cục bộ {i + 1}" for i in range(93)] + [f"Tổng hợp {i + 1}" for i in range(72)]


def label_str(y_val):
    if y_val == 1:
        return "Phi pháp (Illicit)"
    if y_val == 0:
        return "Hợp pháp (Licit)"
    return "Chưa nhãn (Unknown)"


def _fmt_pm(mean_s: pd.Series, std_s: pd.Series | None = None, digits: int = 3) -> pd.Series:
    """Format mean ± std compactly; if std is missing/NaN, show mean only."""
    if std_s is None:
        return mean_s.map(lambda v: f"{v:.{digits}f}" if pd.notna(v) else "—")
    out = []
    for m, s in zip(mean_s, std_s):
        if pd.isna(m):
            out.append("—")
        elif pd.isna(s) or s == 0:
            out.append(f"{m:.{digits}f}")
        else:
            out.append(f"{m:.{digits}f} ± {s:.{digits}f}")
    return pd.Series(out, index=mean_s.index)


# =============================================================================
# VISUALIZATION HELPERS
# =============================================================================

def build_ego_subgraph_figure(center_idx, hops, out_adj, in_adj, y, tx_ids, probs, max_nodes=80):
    visited = {center_idx}
    frontier = {center_idx}
    for _ in range(hops):
        nxt = set()
        for u in frontier:
            for v in out_adj[u]:
                if v not in visited and len(visited) + len(nxt) < max_nodes:
                    nxt.add(v)
            for v in in_adj[u]:
                if v not in visited and len(visited) + len(nxt) < max_nodes:
                    nxt.add(v)
        visited |= nxt
        frontier = nxt
        if not frontier or len(visited) >= max_nodes:
            break

    G = nx.DiGraph()
    for u in visited:
        G.add_node(u)
    for u in visited:
        for v in out_adj[u]:
            if v in visited:
                G.add_edge(u, v)

    pos = nx.spring_layout(G, seed=42, k=0.65)

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=1.3, color="rgba(148, 163, 184, 0.55)"),
        hoverinfo="none",
        showlegend=False,
    )

    color_map = {1: "#ef4444", 0: "#22c55e", -1: "#94a3b8"}
    node_x, node_y, node_color, node_size, node_line, hover_text = [], [], [], [], [], []

    for u in G.nodes():
        x0, y0 = pos[u]
        node_x.append(x0)
        node_y.append(y0)
        node_color.append(color_map.get(int(y[u]), "#94a3b8"))
        is_center = u == center_idx
        node_size.append(25 if is_center else 13)
        node_line.append("#facc15" if is_center else "#0f172a")
        hover_text.append(
            f"<b>Node #{u}</b> (Mã GD: {tx_ids[u]})<br>"
            f"Nhãn: {label_str(int(y[u]))}<br>"
            f"Xác suất rửa tiền: {probs[u]:.2%}<br>"
            f"Bậc vào: {len(in_adj[u])} | Bậc ra: {len(out_adj[u])}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers",
        hoverinfo="text",
        text=hover_text,
        marker=dict(
            color=node_color,
            size=node_size,
            line=dict(color=node_line, width=[3.4 if u == center_idx else 1.2 for u in G.nodes()]),
        ),
        showlegend=False,
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title=dict(
            text=f"Mạng lưới dòng tiền quanh Node #{center_idx} ({hops}-hop • {G.number_of_nodes()} node, {G.number_of_edges()} cạnh)",
            font=dict(size=14),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=42, b=8),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=440,
    )
    return fig


def local_shap_figure(model, x_row, feat_names, top_k=15):
    booster = model.get_booster()
    contribs = booster.predict(xgb.DMatrix(x_row.reshape(1, -1)), pred_contribs=True)[0, :-1]
    order = np.argsort(np.abs(contribs))[::-1][:top_k][::-1]
    names = [feat_names[i] for i in order]
    vals = contribs[order]
    colors = ["#ef4444" if v > 0 else "#3b82f6" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate="%{y}: %{x:+.4f} log-odds<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Top {top_k} đặc trưng giải thích (TreeSHAP)",
            font=dict(size=14),
        ),
        xaxis_title="Đóng góp SHAP (Đỏ: tăng nghi ngờ • Xanh: kéo về hợp pháp)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=42, b=36),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.2)", zerolinecolor="rgba(148, 163, 184, 0.5)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.1)"),
        height=440,
    )
    return fig


def build_master_comparison_chart(df_master: pd.DataFrame):
    """Interactive Plotly grouped bar chart for Tab 3."""
    df_plot = df_master.iloc[::-1]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="PR-AUC (Test 35–49)",
            y=df_plot["Mô hình"],
            x=df_plot["PR-AUC"],
            orientation="h",
            marker_color="#3b82f6",
            text=df_plot["PR-AUC"].map(lambda v: f"{v:.3f}"),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="F1 trước Drift (35–42)",
            y=df_plot["Mô hình"],
            x=df_plot["F1 trước Drift"],
            orientation="h",
            marker_color="#10b981",
            text=df_plot["F1 trước Drift"].map(lambda v: f"{v:.3f}"),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="F1 sau Drift (43–49)",
            y=df_plot["Mô hình"],
            x=df_plot["F1 sau Drift"],
            orientation="h",
            marker_color="#f59e0b",
            text=df_plot["F1 sau Drift"].map(lambda v: f"{v:.3f}"),
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        title=dict(text="So sánh trực quan PR-AUC & độ bền F1 trước/sau Drift", font=dict(size=15)),
        xaxis=dict(title="Điểm số (0.0 – 1.0)", range=[0, 1.08], gridcolor="rgba(148, 163, 184, 0.2)"),
        yaxis=dict(title=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=24, t=60, b=36),
        height=430,
    )
    return fig


def build_live_cost_curve(p_vec, y_all, ts_all, val_m, model_label):
    """Interactive Plotly cost-per-illicit comparison before vs after drift."""
    ratios = [1, 5, 10, 20, 50, 100]
    val_scores = p_vec[val_m]
    val_y = y_all[val_m]
    grid = np.unique(np.quantile(val_scores, np.linspace(0.0, 1.0, 250)))
    pre_m = (ts_all >= 35) & (ts_all < 43) & (y_all >= 0)
    post_m = (ts_all >= 43) & (y_all >= 0)

    pre_costs, post_costs = [], []
    for r in ratios:
        best_thr, best_c = 0.5, np.inf
        for thr in grid:
            pred = val_scores >= thr
            c = r * int(((val_y == 1) & (~pred)).sum()) + int(((val_y == 0) & pred).sum())
            if c < best_c:
                best_c = c
                best_thr = float(thr)
        for m, bucket in [(pre_m, pre_costs), (post_m, post_costs)]:
            yt, ps = y_all[m], p_vec[m]
            pred = ps >= best_thr
            fn = int(((yt == 1) & (~pred)).sum())
            fp = int(((yt == 0) & pred).sum())
            pos = max(int((yt == 1).sum()), 1)
            bucket.append((r * fn + fp) / pos)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[str(r) for r in ratios],
            y=pre_costs,
            mode="lines+markers",
            name="Trước Drift (35–42)",
            line=dict(color="#10b981", width=3),
            marker=dict(size=8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[str(r) for r in ratios],
            y=post_costs,
            mode="lines+markers",
            name="Sau Drift (43–49)",
            line=dict(color="#ef4444", width=3),
            marker=dict(size=8),
        )
    )
    fig.update_layout(
        title=dict(text=f"Chi phí trung bình / 1 giao dịch phi pháp — {model_label}", font=dict(size=14)),
        xaxis_title="Tỷ lệ phạt C_FN / C_FP",
        yaxis_title="Chi phí / giao dịch phi pháp",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.2)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.2)"),
        margin=dict(l=10, r=10, t=55, b=36),
        height=360,
    )
    return fig


# =============================================================================
# CLEAN TABLE FORMATTERS
# =============================================================================

MODEL_NAME_MAP = {
    "P4_Streaming_S2_Window5": "Streaming: Cửa sổ trượt (k=5)",
    "P0_Baseline_XGB": "XGBoost cơ bản",
    "P2_Best_Tabular": "Random Forest tối ưu",
    "P2_Best_Hybrid_XGB_GNN": "Hybrid (XGBoost + GNN)",
    "P3_Best_GNN": "GraphSAGE (GNN)",
    "P0_Unsup_IsolationForest": "Isolation Forest",
    "P0_Unsup_Autoencoder": "Autoencoder",
    "P0_Unsup_LOF": "Local Outlier Factor",
    "LogReg": "Logistic Regression",
    "RandomForest": "Random Forest",
    "XGBoost": "XGBoost",
    "IsolationForest": "Isolation Forest",
    "LocalOutlierFactor": "Local Outlier Factor",
}

FAMILY_NAME_MAP = {
    "Streaming (Adaptive)": "Thích ứng (Streaming)",
    "Tabular (Baseline)": "Dữ liệu bảng (Cơ bản)",
    "Tabular (Tuned)": "Dữ liệu bảng (Tối ưu)",
    "Hybrid (XGB+GNN)": "Mô hình lai",
    "GNN": "Mạng đồ thị (GNN)",
    "Unsupervised": "Không giám sát",
}

CONFIG_NAME_MAP = {
    "local93": "93 cục bộ",
    "local93+graph": "93 cục bộ + Đồ thị",
    "local93+graph(P1)": "93 cục bộ + Đồ thị cơ bản",
    "local93+2hop": "93 cục bộ + 2-Hop",
    "local93+deepwalk_emb": "93 cục bộ + DeepWalk",
    "local93+graph+2hop+deepwalk": "93 cục bộ + Tất cả đồ thị",
    "local93+gnn": "93 cục bộ + GNN",
    "local93+graph+gnn": "93 cục bộ + Đồ thị + GNN",
    "full165": "165 đầy đủ",
    "full165+graph": "165 đầy đủ + Đồ thị",
    "full165+gnn": "165 đầy đủ + GNN",
    "full165+graph+gnn": "165 đầy đủ + Đồ thị + GNN",
    "full165+graph+2hop+deepwalk": "165 đầy đủ + Tất cả đồ thị",
}

STRATEGY_NAME_MAP = {
    "S1_static": "S1: Mô hình tĩnh",
    "S2_window5": "S2: Cửa sổ trượt (k=5)",
    "S2_window3": "S2: Cửa sổ trượt (k=3)",
    "S2_window10": "S2: Cửa sổ trượt (k=10)",
    "S2_window5_d1": "S2 (k=5, trễ 1 bước)",
    "S2_window5_d2": "S2 (k=5, trễ 2 bước)",
    "S3_adwin": "S3: Phát hiện Drift (ADWIN)",
    "S3_page_hinkley": "S3: Page-Hinkley",
    "S3score_adwin": "S3: ADWIN theo điểm số",
    "S4_arf": "S4: Học trực tuyến (ARF)",
    "S4_hoeffding": "S4: Hoeffding Tree",
    "S5_threshold": "S5: Chỉ chỉnh ngưỡng",
    "S5_threshold_d2": "S5: Chỉnh ngưỡng (trễ 2 bước)",
}


def load_clean_master_table() -> pd.DataFrame | None:
    path = TABLE_DIR / "master_model_comparison.csv"
    if not path.exists():
        return None
    raw = pd.read_csv(path)
    return pd.DataFrame({
        "Mô hình": raw["model"].replace(MODEL_NAME_MAP),
        "Nhóm": raw["family"].replace(FAMILY_NAME_MAP),
        "PR-AUC": raw["test_pr_auc"].round(4),
        "F1": raw["test_f1"].round(4),
        "Precision": raw["test_precision"].round(4),
        "Recall": raw["test_recall"].round(4),
        "F1 trước Drift": raw["pre_drift_f1"].round(4),
        "F1 sau Drift": raw["post_drift_f1"].round(4),
    })


def load_clean_tabular_table() -> pd.DataFrame | None:
    path = TABLE_DIR / "tabular_benchmark.csv"
    if not path.exists():
        return None
    raw = pd.read_csv(path)
    sub = raw[(raw["split"] == "test") & (raw["thr_kind"] == "val_F1_opt")].copy()
    sub = sub.sort_values("pr_auc_mean", ascending=False)
    return pd.DataFrame({
        "Mô hình": sub["model"].replace(MODEL_NAME_MAP),
        "Tập đặc trưng": sub["config"].replace(CONFIG_NAME_MAP),
        "PR-AUC": _fmt_pm(sub["pr_auc_mean"], sub["pr_auc_std"]),
        "F1": _fmt_pm(sub["f1_mean"], sub["f1_std"]),
        "Precision": _fmt_pm(sub["precision_mean"], sub["precision_std"]),
        "Recall": _fmt_pm(sub["recall_mean"], sub["recall_std"]),
    })


def load_clean_gnn_table() -> pd.DataFrame | None:
    path = TABLE_DIR / "gnn_benchmark.csv"
    if not path.exists():
        return None
    raw = pd.read_csv(path)
    sub = raw[raw["split"] == "Test"].copy()
    # Keep best F1 configuration per GNN architecture for clean summary
    best_idx = sub.groupby("model")["f1_mean"].idxmax()
    sub = sub.loc[best_idx].sort_values("pr_auc_mean", ascending=False)
    return pd.DataFrame({
        "Kiến trúc": sub["model"],
        "PR-AUC": _fmt_pm(sub["pr_auc_mean"], sub["pr_auc_std"]),
        "F1": _fmt_pm(sub["f1_mean"], sub["f1_std"]),
        "Precision": _fmt_pm(sub["precision_mean"], sub["precision_std"]),
        "Recall": _fmt_pm(sub["recall_mean"], sub["recall_std"]),
        "Thời gian (s)": sub["time_mean"].round(1),
    })


def load_clean_hybrid_table() -> pd.DataFrame | None:
    path = TABLE_DIR / "hybrid_benchmark.csv"
    if not path.exists():
        return None
    raw = pd.read_csv(path)
    sub = raw[raw["split"] == "test"].copy()
    proto_map = {
        "A_standard": "Chuẩn (Full Train)",
        "B_clean_fit": "Chống rò rỉ (Clean Fit)",
    }
    sub = sub.sort_values(["protocol", "pr_auc_mean"], ascending=[True, False])
    return pd.DataFrame({
        "Giao thức": sub["protocol"].replace(proto_map),
        "Cấu hình": sub["config"].replace(CONFIG_NAME_MAP),
        "PR-AUC": _fmt_pm(sub["pr_auc_mean"], sub["pr_auc_std"]),
        "F1": _fmt_pm(sub["f1_mean"], sub["f1_std"]),
        "Precision": _fmt_pm(sub["precision_mean"], sub["precision_std"]),
        "Recall": _fmt_pm(sub["recall_mean"], sub["recall_std"]),
    })


def load_clean_unsupervised_table() -> pd.DataFrame | None:
    path = TABLE_DIR / "unsupervised_results.csv"
    if not path.exists():
        return None
    raw = pd.read_csv(path)
    sub = raw[raw["split"] == "Test"].copy().sort_values("pr_auc", ascending=False)
    return pd.DataFrame({
        "Mô hình": sub["model"].replace(MODEL_NAME_MAP),
        "PR-AUC": sub["pr_auc"].round(4),
        "ROC-AUC": sub["roc_auc"].round(4),
        "F1": sub["f1"].round(4),
        "Precision": sub["precision"].round(4),
        "Recall": sub["recall"].round(4),
    })


def load_clean_extra_graph_table() -> pd.DataFrame | None:
    path = TABLE_DIR / "p2_extra_graph_features_benchmark.csv"
    if not path.exists():
        return None
    raw = pd.read_csv(path)
    sub = raw[raw["split"] == "test"].copy().sort_values("pr_auc_mean", ascending=False)
    return pd.DataFrame({
        "Cấu hình đặc trưng": sub["config"].replace(CONFIG_NAME_MAP),
        "Số đặc trưng": sub["n_features"],
        "PR-AUC": _fmt_pm(sub["pr_auc_mean"], sub["pr_auc_std"]),
        "F1": _fmt_pm(sub["f1_mean"], sub["f1_std"]),
        "Precision": _fmt_pm(sub["precision_mean"], sub["precision_std"]),
        "Recall": _fmt_pm(sub["recall_mean"], sub["recall_std"]),
    })


def load_clean_streaming_table(filename: str) -> pd.DataFrame | None:
    path = TABLE_DIR / filename
    if not path.exists():
        return None
    raw = pd.read_csv(path)
    return pd.DataFrame({
        "Chiến lược": raw["strategy"].replace(STRATEGY_NAME_MAP),
        "F1 (Test)": raw["test_f1"].round(4),
        "Precision": raw["test_precision"].round(4),
        "Recall": raw["test_recall"].round(4),
        "F1 trước Drift": raw["pre_drift_f1"].round(4),
        "F1 sau Drift": raw["post_drift_f1"].round(4),
        "Số lần Retrain": raw["n_retrains"],
        "Tổng thời gian (s)": raw["total_runtime_seconds"].round(2),
    })


def load_clean_eda_struct_table() -> pd.DataFrame | None:
    path = TABLE_DIR / "graph_structural_class_comparison.csv"
    if not path.exists():
        return None
    raw = pd.read_csv(path)
    metric_map = {
        "in_degree": "Bậc vào (In-degree)",
        "out_degree": "Bậc ra (Out-degree)",
        "total_degree": "Tổng bậc (Degree)",
        "pagerank": "PageRank",
        "clustering": "Hệ số cụm (Clustering)",
        "core_number": "Chỉ số K-Core",
    }
    return pd.DataFrame({
        "Chỉ số cấu trúc": raw["metric"].replace(metric_map),
        "Trung vị (Hợp pháp)": raw["licit_median"].round(5),
        "Trung vị (Phi pháp)": raw["illicit_median"].round(5),
        "P95 (Hợp pháp)": raw["licit_p95"].round(5),
        "P95 (Phi pháp)": raw["illicit_p95"].round(5),
        "p-value": raw["p_value"].map(lambda v: f"{v:.2e}" if pd.notna(v) else "—"),
        "Effect Size (r)": raw["rank_biserial"].round(4),
    })


def load_clean_motif_table() -> pd.DataFrame | None:
    path = TABLE_DIR / "graph_motif_by_class.csv"
    if not path.exists():
        return None
    raw = pd.read_csv(path)
    motif_map = {
        "one_in_one_out_chain": "Chuỗi 1-vào-1-ra (Peeling)",
        "fan_out": "Tán tiền (Fan-out)",
        "fan_in": "Gom tiền (Fan-in)",
        "diamond": "Hình thoi (Diamond)",
        "triangle": "Tam giác (Triangle)",
        "directed_cycle": "Vòng lặp (Cycle)",
    }
    cls_map = {"illicit": "Phi pháp", "licit": "Hợp pháp"}
    return pd.DataFrame({
        "Cấu trúc dòng tiền": raw["motif"].replace(motif_map),
        "Lớp giao dịch": raw["class"].replace(cls_map),
        "Số giao dịch": raw["node_count"],
        "Số ca có motif": raw["member_count"],
        "Tỷ lệ xuất hiện (%)": (raw["member_rate"] * 100).round(2),
    })


def load_clean_cost_table() -> pd.DataFrame | None:
    path = TABLE_DIR / "p4_cost_threshold_robustness.csv"
    if not path.exists():
        return None
    raw = pd.read_csv(path)
    win_map = {"pre_drift": "Trước Drift (35–42)", "post_drift": "Sau Drift (43–49)"}
    return pd.DataFrame({
        "Chiến lược": raw["strategy"].replace(STRATEGY_NAME_MAP),
        "Giai đoạn": raw["window"].replace(win_map),
        "C_FN / C_FP": raw["cost_ratio"],
        "Ngưỡng": raw["threshold"].round(4),
        "Precision": raw["precision"].round(3),
        "Recall": raw["recall"].round(3),
        "Tổng chi phí": raw["cost"].round(0).astype(int),
        "Chi phí / ca phi pháp": raw["cost_per_positive"].round(2),
    })


def show_figure_if_exists(filename, caption=None):
    path = FIG_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Chưa tìm thấy biểu đồ: `{filename}`")


def inject_custom_css():
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2.4rem;
            max-width: 1380px;
        }
        .hero-box {
            padding: 1.45rem 1.75rem;
            border-radius: 14px;
            border: 1px solid rgba(59, 130, 246, 0.35);
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.24) 0%, rgba(14, 165, 233, 0.14) 50%, rgba(99, 102, 241, 0.18) 100%);
            box-shadow: 0 8px 28px rgba(15, 23, 42, 0.16);
            margin-bottom: 1.25rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 800;
            margin: 0 0 0.4rem 0;
            letter-spacing: -0.015em;
            background: linear-gradient(90deg, #60a5fa, #38bdf8, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-sub {
            font-size: 0.96rem;
            opacity: 0.9;
            margin: 0 0 0.85rem 0;
            line-height: 1.5;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
        }
        .badge-pill {
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            border: 1px solid rgba(96, 165, 250, 0.4);
            background: rgba(37, 99, 235, 0.16);
        }
        .badge-pill-warn {
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            border: 1px solid rgba(245, 158, 11, 0.45);
            background: rgba(245, 158, 11, 0.16);
        }
        .phase-banner {
            padding: 0.6rem 1rem;
            border-radius: 10px;
            font-size: 0.9rem;
            font-weight: 600;
            margin-bottom: 0.85rem;
            border-left: 4px solid #3b82f6;
            background: rgba(59, 130, 246, 0.12);
        }
        .phase-pre {
            border-left-color: #10b981;
            background: rgba(16, 185, 129, 0.12);
        }
        .phase-post {
            border-left-color: #ef4444;
            background: rgba(239, 68, 68, 0.14);
        }
        .phase-val {
            border-left-color: #8b5cf6;
            background: rgba(139, 92, 246, 0.12);
        }
        [data-testid="stMetric"] {
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-top: 3px solid #3b82f6;
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            background: rgba(148, 163, 184, 0.06);
            transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 18px rgba(37, 99, 235, 0.18);
            border-top-color: #38bdf8;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.84rem;
            opacity: 0.85;
            font-weight: 600;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.25);
            padding-bottom: 0.35rem;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 0.55rem 1.15rem;
            font-weight: 600;
            border-radius: 9px;
            transition: background 0.15s ease;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(59, 130, 246, 0.18) !important;
            border-bottom: 2px solid #38bdf8 !important;
        }
        .section-card-title {
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
            padding-left: 0.65rem;
            border-left: 3.5px solid #38bdf8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# MAIN APP
# =============================================================================

def main():
    st.set_page_config(
        page_title="Elliptic Bitcoin AML — Phân tích Đồ thị & Concept Drift",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()

    # Sidebar overview
    with st.sidebar:
        st.markdown("### Tổng quan hệ thống")
        st.markdown(
            """
            **Tập dữ liệu:** Elliptic Bitcoin  
            - Giao dịch (node): `203,769`  
            - Dòng tiền (cạnh): `234,355`  
            - Mốc thời gian: `49` (~2 tuần/bước)  
            - Đặc trưng: `165` (93 cục bộ + 72 tổng hợp)
            """
        )
        st.divider()
        st.markdown("### Phân chia theo thời gian")
        st.markdown(
            """
            - **Train:** Timestep `1 – 28`  
            - **Validation:** Timestep `29 – 34`  
            - **Test ổn định:** Timestep `35 – 42`  
            - **Test sau Drift:** Timestep `43 – 49`
            """
        )
        st.divider()
        st.markdown("### Chú thích màu đồ thị")
        st.markdown(
            """
            - **Đỏ:** Giao dịch phi pháp (`Illicit`)  
            - **Xanh lá:** Giao dịch hợp pháp (`Licit`)  
            - **Xám:** Chưa có nhãn (`Unknown`)  
            - **Viền vàng:** Giao dịch đang chọn
            """
        )

    # Hero header
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">Phát hiện Rửa tiền trên Đồ thị Giao dịch Bitcoin Động (Elliptic)</div>
            <div class="hero-sub">
                Nền tảng phân tích mạng lưới dòng tiền, so sánh mô hình học máy &amp; GNN, giám sát Concept Drift theo thời gian thực và tối ưu ngưỡng cảnh báo theo chi phí nghiệp vụ.
            </div>
            <div class="badge-row">
                <span class="badge-pill">203,769 giao dịch</span>
                <span class="badge-pill">234,355 cạnh có hướng</span>
                <span class="badge-pill">49 mốc thời gian</span>
                <span class="badge-pill">Temporal Split 1–28 / 29–34 / 35–49</span>
                <span class="badge-pill-warn">Điểm sụp Concept Drift: Timestep 43</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not DATA_PATH.exists():
        st.error(
            f"Không tìm thấy dữ liệu đã xử lý tại `{DATA_PATH}`. "
            "Vui lòng chạy `python -m src.p0_data_cost.data` trước."
        )
        st.stop()

    data = load_dataset()
    preds = load_available_predictions()
    gdf = load_graph_features()

    tabs = st.tabs([
        "Điều tra giao dịch",
        "Phân tích đồ thị (EDA)",
        "So sánh mô hình & Giải thích",
        "Concept Drift & Streaming",
        "Tối ưu ngưỡng chi phí",
    ])

    # -------------------------------------------------------------------------
    # TAB 1: TRANSACTION EXPLORER
    # -------------------------------------------------------------------------
    with tabs[0]:
        st.subheader("Tra cứu & điều tra giao dịch nghi vấn theo mốc thời gian")

        with st.container(border=True):
            col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2.2, 2.5, 1.0])
            with col_ctrl1:
                selected_model = st.selectbox(
                    "Mô hình chấm điểm",
                    options=list(preds.keys()),
                    index=0,
                )
            probs = preds[selected_model]

            with col_ctrl2:
                selected_t = st.slider(
                    "Mốc thời gian (Train: 1–28 | Val: 29–34 | Test: 35–49 | Drift: 43)",
                    min_value=1,
                    max_value=49,
                    value=42,
                )

            with col_ctrl3:
                top_n = st.number_input("Số lượng Top-N", min_value=5, max_value=100, value=20, step=5)

            only_labeled = st.checkbox(
                "Chỉ hiển thị giao dịch đã có nhãn thực tế (ẩn Unknown để đối chiếu độ chính xác)",
                value=False,
            )

        # Dynamic phase banner
        if selected_t <= 28:
            phase_cls, phase_msg = "phase-banner", f"Timestep {selected_t} thuộc giai đoạn Huấn luyện (Train 1–28)."
        elif selected_t <= 34:
            phase_cls, phase_msg = "phase-banner phase-val", f"Timestep {selected_t} thuộc giai đoạn Tinh chỉnh (Validation 29–34)."
        elif selected_t < 43:
            phase_cls, phase_msg = "phase-banner phase-pre", f"Timestep {selected_t} thuộc giai đoạn Kiểm thử ổn định (Test trước Drift 35–42)."
        else:
            phase_cls, phase_msg = "phase-banner phase-post", f"Timestep {selected_t} thuộc giai đoạn SAU CONCEPT DRIFT (43–49) — mô hình tĩnh suy giảm mạnh, hãy so sánh với Streaming Cửa sổ trượt."
        st.markdown(f'<div class="{phase_cls}">{phase_msg}</div>', unsafe_allow_html=True)

        t_mask = data["timestep"] == selected_t
        t_indices = np.where(t_mask)[0]
        t_probs = probs[t_indices]
        t_y = data["y"][t_indices]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tổng số giao dịch", f"{len(t_indices):,}")
        c2.metric("Đã có nhãn", f"{int((t_y >= 0).sum()):,}")
        c3.metric("Phi pháp thực tế", f"{int((t_y == 1).sum()):,}")
        c4.metric("Cảnh báo (p ≥ 0.5)", f"{int((t_probs >= 0.5).sum()):,}")

        filt_indices = t_indices[t_y >= 0] if only_labeled else t_indices
        filt_probs = probs[filt_indices]
        order = np.argsort(-filt_probs)[: int(top_n)]
        top_nodes = filt_indices[order]

        top_df = pd.DataFrame({
            "Node": top_nodes,
            "Mã giao dịch": data["tx_ids"][top_nodes],
            "Xác suất rửa tiền": np.round(probs[top_nodes].astype(float), 4),
            "Nhãn thực tế": [label_str(int(data["y"][i])) for i in top_nodes],
        })
        if gdf is not None:
            col_rename = {
                "in_degree": "Bậc vào",
                "out_degree": "Bậc ra",
                "pagerank": "PageRank",
                "core_number": "K-Core",
            }
            for col, vn in col_rename.items():
                if col in gdf.columns:
                    top_df[vn] = gdf[col].to_numpy()[top_nodes]

        st.markdown(
            f'<div class="section-card-title">Top {len(top_nodes)} giao dịch nghi vấn nhất tại Timestep {selected_t}</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            top_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Xác suất rửa tiền": st.column_config.ProgressColumn(
                    "Xác suất rửa tiền",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.4f",
                ),
            },
        )

        st.markdown(
            '<div class="section-card-title">Phân tích chi tiết từng giao dịch (Đồ thị dòng tiền &amp; TreeSHAP)</div>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            sel_col1, sel_col2 = st.columns([3, 1])
            with sel_col1:
                selected_node = st.selectbox(
                    "Chọn giao dịch từ danh sách Top-N",
                    options=top_nodes.tolist(),
                    format_func=lambda idx: (
                        f"Node #{idx}  |  Mã GD: {data['tx_ids'][idx]}  |  "
                        f"Xác suất: {probs[idx]:.2%}  |  {label_str(int(data['y'][idx]))}"
                    ),
                )
            with sel_col2:
                hops = st.radio("Bán kính đồ thị con", [1, 2], format_func=lambda h: f"{h}-hop", horizontal=True)

        out_adj, in_adj = build_adjacency(data["edge_index"], len(data["y"]))
        left_viz, right_viz = st.columns(2)

        with left_viz:
            with st.container(border=True):
                fig_sub = build_ego_subgraph_figure(
                    selected_node, hops, out_adj, in_adj, data["y"], data["tx_ids"], probs
                )
                st.plotly_chart(fig_sub, width="stretch")
                st.caption("Đỏ: Phi pháp • Xanh lá: Hợp pháp • Xám: Chưa nhãn • Viền vàng: Giao dịch đang chọn.")

        with right_viz:
            with st.container(border=True):
                xgb_model, xgb_name = load_xgb_for_shap()
                if xgb_model is not None:
                    fig_shap = local_shap_figure(
                        xgb_model, data["X_full"][selected_node], feature_names_165(), top_k=15
                    )
                    st.plotly_chart(fig_shap, width="stretch")
                    st.caption(f"TreeSHAP tính trực tiếp từ mô hình `{xgb_name}` (165 đặc trưng).")
                else:
                    st.warning("Chưa tìm thấy mô hình XGBoost đã lưu trong `outputs/models/`.")

    # -------------------------------------------------------------------------
    # TAB 2: GRAPH EDA
    # -------------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Phân tích cấu trúc đồ thị giao dịch Bitcoin")
        st.caption(
            "Mỗi node đại diện cho một giao dịch Bitcoin (không phải địa chỉ ví), cạnh có hướng biểu diễn dòng tiền "
            "trong cùng mốc thời gian (49 snapshot rời nhau)."
        )
        c_a, c_b = st.columns(2)
        with c_a:
            with st.container(border=True):
                show_figure_if_exists("eda_01_nodes_edges_by_timestep.png", "Quy mô giao dịch và cạnh theo 49 mốc thời gian")
            with st.container(border=True):
                show_figure_if_exists("graph_label_rates_by_timestep.png", "Tỷ lệ giao dịch phi pháp và chưa nhãn theo thời gian")
            with st.container(border=True):
                show_figure_if_exists("graph_structural_boxplots_by_class.png", "So sánh chỉ số cấu trúc giữa hai lớp")
        with c_b:
            with st.container(border=True):
                show_figure_if_exists("eda_04_top_features_boxplot.png", "Top 6 đặc trưng phân biệt mạnh nhất")
            with st.container(border=True):
                show_figure_if_exists("graph_illicit_connections.png", "Mức độ liên kết cùng lớp (Homophily)")
            with st.container(border=True):
                show_figure_if_exists("subgraph_transaction_chain.png", "Minh họa chuỗi giao dịch 1-vào-1-ra")

        c_t1, c_t2 = st.columns(2)
        with c_t1:
            st.markdown('<div class="section-card-title">Kiểm định thống kê cấu trúc (Mann-Whitney U)</div>', unsafe_allow_html=True)
            df_struct = load_clean_eda_struct_table()
            if df_struct is not None:
                st.dataframe(df_struct, width="stretch", hide_index=True)
        with c_t2:
            st.markdown('<div class="section-card-title">Tần suất xuất hiện Motif dòng tiền theo lớp</div>', unsafe_allow_html=True)
            df_motif = load_clean_motif_table()
            if df_motif is not None:
                st.dataframe(df_motif, width="stretch", hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 3: MODELS & EXPLAINABILITY
    # -------------------------------------------------------------------------
    with tabs[2]:
        st.subheader("So sánh các họ mô hình & Giải thích quyết định (Test 35–49)")

        # Top KPI summary cards
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Tốt nhất (Thích ứng)", "0.9048", "Streaming Cửa sổ trượt (PR-AUC)")
        k2.metric("Tốt nhất (Mô hình tĩnh)", "0.7860", "XGBoost / Random Forest 165")
        k3.metric("Đỉnh thêm 2-Hop + DeepWalk", "0.7942", "+0.009 so với 165 gốc")
        k4.metric("Đóng góp 72 đặc trưng 1-hop", "38.0%", "Tổng |SHAP| toàn mô hình")

        df_master = load_clean_master_table()
        if df_master is not None:
            with st.container(border=True):
                st.plotly_chart(build_master_comparison_chart(df_master), width="stretch")

            st.markdown('<div class="section-card-title">Bảng xếp hạng tổng hợp toàn bộ mô hình (Test 35–49)</div>', unsafe_allow_html=True)
            st.dataframe(
                df_master,
                width="stretch",
                hide_index=True,
                column_config={
                    "PR-AUC": st.column_config.ProgressColumn("PR-AUC", min_value=0.0, max_value=1.0, format="%.4f"),
                    "F1": st.column_config.ProgressColumn("F1", min_value=0.0, max_value=1.0, format="%.4f"),
                    "F1 trước Drift": st.column_config.NumberColumn("F1 trước Drift", format="%.4f"),
                    "F1 sau Drift": st.column_config.NumberColumn("F1 sau Drift", format="%.4f"),
                },
            )

        st.divider()
        c_m1, c_m2 = st.columns(2)
        with c_m1:
            with st.container(border=True):
                st.markdown('<div class="section-card-title">Nhóm dữ liệu bảng — Tabular (Test 35–49)</div>', unsafe_allow_html=True)
                df_tab = load_clean_tabular_table()
                if df_tab is not None:
                    st.dataframe(df_tab, width="stretch", hide_index=True)

            with st.container(border=True):
                st.markdown('<div class="section-card-title">Nhóm Mô hình lai — XGBoost + GNN (Test 35–49)</div>', unsafe_allow_html=True)
                df_hyb = load_clean_hybrid_table()
                if df_hyb is not None:
                    st.dataframe(df_hyb, width="stretch", hide_index=True)

        with c_m2:
            with st.container(border=True):
                st.markdown('<div class="section-card-title">Nhóm Mạng nơ-ron đồ thị — GNN (Test 35–49)</div>', unsafe_allow_html=True)
                df_gnn = load_clean_gnn_table()
                if df_gnn is not None:
                    st.dataframe(df_gnn, width="stretch", hide_index=True)

            with st.container(border=True):
                st.markdown('<div class="section-card-title">Nhóm Không giám sát — Outlier Detection (Test 35–49)</div>', unsafe_allow_html=True)
                df_unsup = load_clean_unsupervised_table()
                if df_unsup is not None:
                    st.dataframe(
                        df_unsup,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "PR-AUC": st.column_config.ProgressColumn("PR-AUC", min_value=0.0, max_value=1.0, format="%.4f"),
                        },
                    )

        df_extra = load_clean_extra_graph_table()
        if df_extra is not None:
            st.markdown('<div class="section-card-title">Kiểm chứng bổ sung đặc trưng 2-Hop &amp; DeepWalk/SVD (XGBoost)</div>', unsafe_allow_html=True)
            c_x1, c_x2 = st.columns([1.15, 1.0])
            with c_x1:
                with st.container(border=True):
                    st.dataframe(df_extra, width="stretch", hide_index=True)
            with c_x2:
                with st.container(border=True):
                    show_figure_if_exists("p2_extra_graph_features_comparison.png", "Hiệu năng XGBoost khi ghép thêm đặc trưng đồ thị")

        st.markdown('<div class="section-card-title">Giải thích mô hình &amp; Phân tích lỗi</div>', unsafe_allow_html=True)
        c_e1, c_e2 = st.columns(2)
        with c_e1:
            with st.container(border=True):
                show_figure_if_exists("shap_top15_full165.png", "Top 15 đặc trưng quan trọng nhất (TreeSHAP)")
            with st.container(border=True):
                show_figure_if_exists("fn_analysis_full165.png", "Phân tích giao dịch bị bỏ sót (False Negative)")
        with c_e2:
            with st.container(border=True):
                show_figure_if_exists("gnn_depth_oversmoothing.png", "Đánh giá Over-smoothing theo độ sâu GNN (1–4 lớp)")
            with st.container(border=True):
                show_figure_if_exists("gnn_explainer_case_1_node_148166.png", "Giải thích ca điển hình bằng GNNExplainer")

    # -------------------------------------------------------------------------
    # TAB 4: CONCEPT DRIFT & STREAMING
    # -------------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Giám sát Concept Drift & So sánh chiến lược cập nhật")
        c_d1, c_d2 = st.columns(2)
        with c_d1:
            with st.container(border=True):
                show_figure_if_exists("p4_per_timestep_metrics.png", "Hiệu năng theo mốc thời gian và điểm sụp t=43")
            with st.container(border=True):
                show_figure_if_exists("p4_psi_heatmap.png", "Mức độ dịch chuyển phân phối đặc trưng (PSI)")
        with c_d2:
            with st.container(border=True):
                show_figure_if_exists("p4_streaming_f1.png", "So sánh F1 của 5 chiến lược thích ứng S1–S5")
            with st.container(border=True):
                show_figure_if_exists("p4_score_distribution_drift.png", "Dịch chuyển phân phối điểm số dự đoán")

        st.markdown('<div class="section-card-title">Tổng hợp hiệu năng &amp; chi phí cập nhật của 5 chiến lược (Test 35–49)</div>', unsafe_allow_html=True)
        df_s_sum = load_clean_streaming_table("p4_streaming_summary.csv")
        if df_s_sum is not None:
            st.dataframe(
                df_s_sum,
                width="stretch",
                hide_index=True,
                column_config={
                    "F1 (Test)": st.column_config.ProgressColumn("F1 (Test)", min_value=0.0, max_value=1.0, format="%.4f"),
                    "F1 sau Drift": st.column_config.ProgressColumn("F1 sau Drift", min_value=0.0, max_value=1.0, format="%.4f"),
                },
            )

        st.markdown('<div class="section-card-title">Thử nghiệm mở rộng: Kích thước cửa sổ &amp; Độ trễ nhãn (1–2 mốc thời gian)</div>', unsafe_allow_html=True)
        df_s_abl = load_clean_streaming_table("p4_streaming_ablation.csv")
        if df_s_abl is not None:
            st.dataframe(df_s_abl, width="stretch", hide_index=True)

        if (FIG_DIR / "p4_cross_model_drift.png").exists():
            st.markdown('<div class="section-card-title">So sánh suy giảm trước và sau Drift giữa các họ mô hình</div>', unsafe_allow_html=True)
            with st.container(border=True):
                show_figure_if_exists("p4_cross_model_drift.png", "Diễn biến hiệu năng các họ mô hình qua mốc 43")

    # -------------------------------------------------------------------------
    # TAB 5: COST-SENSITIVE THRESHOLD OPTIMIZATION
    # -------------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Tối ưu ngưỡng cảnh báo theo chi phí nghiệp vụ")
        st.caption(
            "Hàm thiệt hại: Cost = C_FN × FN + C_FP × FP (chuẩn hóa C_FP = 1). "
            "Ngưỡng tối ưu được tìm trên tập Validation (29–34) và kiểm chứng trên Test trước/sau drift."
        )

        with st.container(border=True):
            col_c1, col_c2 = st.columns([2, 1.5])
            with col_c1:
                cost_model = st.selectbox("Mô hình đánh giá chi phí", options=list(preds.keys()), key="cost_model")
            with col_c2:
                cost_ratio = st.select_slider(
                    "Tỷ lệ chi phí bỏ sót / báo nhầm (C_FN / C_FP)",
                    options=[1, 5, 10, 20, 50, 100],
                    value=10,
                )

        p_vec = preds[cost_model]
        y_all = data["y"]
        ts_all = data["timestep"]
        val_m = data["val_mask"]
        test_pre_m = data["test_mask"] & (ts_all < 43)
        test_post_m = data["test_mask"] & (ts_all >= 43)

        val_scores = p_vec[val_m]
        val_y = y_all[val_m]
        grid = np.unique(np.quantile(val_scores, np.linspace(0.0, 1.0, 300)))
        best_thr, best_val_cost = 0.5, np.inf
        for thr in grid:
            pred = val_scores >= thr
            fn = int(((val_y == 1) & (~pred)).sum())
            fp = int(((val_y == 0) & pred).sum())
            cost = cost_ratio * fn + fp
            if cost < best_val_cost:
                best_val_cost = cost
                best_thr = float(thr)

        def eval_window(mask):
            yt = y_all[mask]
            ps = p_vec[mask]
            pred = ps >= best_thr
            tp = int(((yt == 1) & pred).sum())
            fp = int(((yt == 0) & pred).sum())
            fn = int(((yt == 1) & (~pred)).sum())
            recall = tp / max(tp + fn, 1)
            alerts = tp + fp
            cost = cost_ratio * fn + fp
            return recall, alerts, cost, cost / max(tp + fn, 1)

        rec_pre, al_pre, _, cpi_pre = eval_window(test_pre_m)
        rec_post, al_post, _, cpi_post = eval_window(test_post_m)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ngưỡng tối ưu (Validation)", f"{best_thr:.4f}")
        m2.metric("Recall trước drift (35–42)", f"{rec_pre:.1%}", f"{al_pre:,} cảnh báo")
        m3.metric("Recall sau drift (43–49)", f"{rec_post:.1%}", f"{al_post:,} cảnh báo")
        m4.metric("Chi phí / giao dịch phi pháp", f"{cpi_pre:.2f} → {cpi_post:.2f}")

        with st.container(border=True):
            st.plotly_chart(
                build_live_cost_curve(p_vec, y_all, ts_all, val_m, cost_model),
                width="stretch",
            )

        c_f1, c_f2 = st.columns(2)
        with c_f1:
            with st.container(border=True):
                show_figure_if_exists("recall_vs_alerts_test.png", "Tỷ lệ bắt được (Recall) theo khối lượng cảnh báo điều tra")
        with c_f2:
            with st.container(border=True):
                show_figure_if_exists("p4_cost_threshold_robustness.png", "So sánh chi phí trước và sau mốc drift 43")

        st.markdown('<div class="section-card-title">Bảng chi phí chi tiết theo các mức tỷ lệ C_FN / C_FP</div>', unsafe_allow_html=True)
        df_cost = load_clean_cost_table()
        if df_cost is not None:
            st.dataframe(df_cost, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
