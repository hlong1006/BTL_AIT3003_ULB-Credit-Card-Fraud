"""
Streamlit Interactive Demo - Bitcoin Anti-Money Laundering (Elliptic Graph)

Loads precomputed data, models, predictions, tables, and figures (no training
inside the demo).

Run:
    streamlit run app/streamlit_app.py
"""
from pathlib import Path
import json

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
SUBGRAPH_DIR = OUT_DIR / "subgraphs"


# =============================================================================
# CACHED LOADERS
# =============================================================================

@st.cache_data(show_spinner="Loading Elliptic processed dataset...")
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
        "Baseline XGBoost (P0)": PRED_DIR / "baseline_xgb_probs.npy",
        "Best Tabular (P2)": PRED_DIR / "best_tabular_probs.npy",
        "Best Hybrid XGB+GNN (P2+P3)": PRED_DIR / "best_hybrid_probs.npy",
        "Best GNN (P3)": PRED_DIR / "best_gnn_probs.npy",
        "Streaming S2 Window-5 (P4, test only)": PRED_DIR / "p4_S2_window5_probs.npy",
        "Streaming S3 ADWIN (P4, test only)": PRED_DIR / "p4_S3_adwin_probs.npy",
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
    return [f"local_{i + 1}" for i in range(93)] + [f"agg_{i + 1}" for i in range(72)]


def label_str(y_val):
    if y_val == 1:
        return "Illicit"
    if y_val == 0:
        return "Licit"
    return "Unknown"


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

    pos = nx.spring_layout(G, seed=42, k=0.6)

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
        line=dict(width=1.0, color="#888888"),
        hoverinfo="none",
        showlegend=False,
    )

    color_map = {1: "#e74c3c", 0: "#2ecc71", -1: "#95a5a6"}
    node_x, node_y, node_color, node_size, node_line, hover_text = [], [], [], [], [], []

    for u in G.nodes():
        x0, y0 = pos[u]
        node_x.append(x0)
        node_y.append(y0)
        node_color.append(color_map.get(int(y[u]), "#95a5a6"))
        is_center = u == center_idx
        node_size.append(22 if is_center else 12)
        node_line.append("#f1c40f" if is_center else "#2c3e50")
        hover_text.append(
            f"<b>Node #{u}</b> (txId: {tx_ids[u]})<br>"
            f"Label: {label_str(int(y[u]))}<br>"
            f"Predicted Illicit Prob: {probs[u]:.4f}<br>"
            f"In-degree: {len(in_adj[u])} | Out-degree: {len(out_adj[u])}"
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
            line=dict(color=node_line, width=[3 if u == center_idx else 1 for u in G.nodes()]),
        ),
        showlegend=False,
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title=f"Ego Subgraph around Node #{center_idx} ({hops}-hop, {G.number_of_nodes()} nodes, {G.number_of_edges()} edges)",
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=460,
    )
    return fig


def local_shap_figure(model, x_row, feat_names, top_k=15):
    booster = model.get_booster()
    contribs = booster.predict(xgb.DMatrix(x_row.reshape(1, -1)), pred_contribs=True)[0, :-1]
    order = np.argsort(np.abs(contribs))[::-1][:top_k][::-1]
    names = [feat_names[i] for i in order]
    vals = contribs[order]
    colors = ["#e74c3c" if v > 0 else "#3498db" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}: %{x:.4f} log-odds<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Top-{top_k} Local TreeSHAP Contributions (red = pushes Illicit, blue = pushes Licit)",
        xaxis_title="SHAP value (log-odds)",
        margin=dict(l=10, r=10, t=40, b=30),
        height=460,
    )
    return fig


def show_figure_if_exists(filename, caption=None):
    path = FIG_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption or filename, use_container_width=True)
    else:
        st.info(f"Figure not found: `{filename}`")


def show_csv_if_exists(filename, max_rows=30):
    path = TABLE_DIR / filename
    if path.exists():
        df = pd.read_csv(path)
        st.dataframe(df.head(max_rows), use_container_width=True)
        return df
    st.info(f"Table not found: `{filename}`")
    return None


# =============================================================================
# MAIN APP
# =============================================================================

def main():
    st.set_page_config(
        page_title="Elliptic Bitcoin AML - Graph & Drift Analytics",
        page_icon="🔍",
        layout="wide",
    )

    st.title("🔍 Phát hiện Rửa tiền trên Đồ thị Giao dịch Bitcoin Động (Elliptic)")
    st.caption(
        "AIT3003 Course Project — Graph EDA (P1) • Tabular & Hybrid + SHAP (P2) • "
        "GNN & GNNExplainer (P3) • Concept Drift & Streaming (P4) • Cost Optimization (P0)"
    )

    if not DATA_PATH.exists():
        st.error(
            f"Processed dataset not found at `{DATA_PATH}`. "
            "Please run `python -m src.data` first."
        )
        st.stop()

    data = load_dataset()
    preds = load_available_predictions()
    gdf = load_graph_features()

    tabs = st.tabs([
        "🔎 Transaction Explorer (Demo)",
        "🕸️ Bài 1: Graph EDA",
        "🤖 Bài 2: Tabular / GNN / Hybrid & SHAP",
        "📉 Bài 3: Concept Drift & Streaming",
        "💰 Bài 4: Cost-Sensitive Threshold",
    ])


    # -----------------------------------------------------------------------------
    # TAB 1: INTERACTIVE TRANSACTION EXPLORER
    # -----------------------------------------------------------------------------
    with tabs[0]:
        st.subheader("Điều tra giao dịch đáng ngờ theo Timestep")
        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 1])

        with col_ctrl1:
            selected_model = st.selectbox(
                "Chọn mô hình chấm điểm",
                options=list(preds.keys()),
                index=0,
            )
        probs = preds[selected_model]

        with col_ctrl2:
            default_t = 42
            selected_t = st.slider(
                "Chọn Timestep (Train: 1-28 | Val: 29-34 | Test: 35-49 | Drift: ~43)",
                min_value=1,
                max_value=49,
                value=default_t,
            )

        with col_ctrl3:
            top_n = st.number_input("Top-N giao dịch", min_value=5, max_value=100, value=20, step=5)

        t_mask = data["timestep"] == selected_t
        t_indices = np.where(t_mask)[0]
        t_probs = probs[t_indices]
        t_y = data["y"][t_indices]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tổng số giao dịch (t)", f"{len(t_indices):,}")
        c2.metric("Có nhãn", f"{int((t_y >= 0).sum()):,}")
        c3.metric("Illicit thật", f"{int((t_y == 1).sum()):,}")
        c4.metric("Cảnh báo (p ≥ 0.5)", f"{int((t_probs >= 0.5).sum()):,}")

        order = np.argsort(-t_probs)[: int(top_n)]
        top_nodes = t_indices[order]

        top_df = pd.DataFrame({
            "node_idx": top_nodes,
            "tx_id": data["tx_ids"][top_nodes],
            "illicit_prob": np.round(probs[top_nodes], 4),
            "true_label": [label_str(int(data["y"][i])) for i in top_nodes],
        })
        if gdf is not None:
            for col in ["in_degree", "out_degree", "pagerank", "core_number"]:
                if col in gdf.columns:
                    top_df[col] = gdf[col].to_numpy()[top_nodes]

        st.markdown(f"#### Top-{int(top_n)} giao dịch nghi vấn nhất tại Timestep {selected_t}")
        st.dataframe(top_df, use_container_width=True, hide_index=True)

        st.markdown("#### Phân tích chi tiết 1 giao dịch (Subgraph + Local TreeSHAP)")
        sel_col1, sel_col2 = st.columns([2, 1])
        with sel_col1:
            selected_node = st.selectbox(
                "Chọn node từ bảng Top-N",
                options=top_nodes.tolist(),
                format_func=lambda idx: (
                    f"Node #{idx} | txId={data['tx_ids'][idx]} | "
                    f"p={probs[idx]:.4f} | Label={label_str(int(data['y'][idx]))}"
                ),
            )
        with sel_col2:
            hops = st.radio("Bán kính đồ thị con (hops)", [1, 2], horizontal=True)

        out_adj, in_adj = build_adjacency(data["edge_index"], len(data["y"]))
        left_viz, right_viz = st.columns(2)

        with left_viz:
            fig_sub = build_ego_subgraph_figure(
                selected_node, hops, out_adj, in_adj, data["y"], data["tx_ids"], probs
            )
            st.plotly_chart(fig_sub, use_container_width=True)
            st.caption("Màu node: Đỏ = Illicit | Xanh lá = Licit | Xám = Unknown | Viền vàng = Node đang chọn.")

        with right_viz:
            xgb_model, xgb_name = load_xgb_for_shap()
            if xgb_model is not None:
                fig_shap = local_shap_figure(
                    xgb_model, data["X_full"][selected_node], feature_names_165(), top_k=15
                )
                st.plotly_chart(fig_shap, use_container_width=True)
                st.caption(f"Exact TreeSHAP computed live via `{xgb_name}` (165 features).")
            else:
                st.warning("No saved XGBoost model found in `outputs/models/` for local SHAP.")


    # -----------------------------------------------------------------------------
    # TAB 2: GRAPH EDA (P1)
    # -----------------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Bài toán 1: Graph EDA & Tín hiệu cấu trúc đồ thị (P1)")
        st.markdown(
            "Mỗi node là một **giao dịch Bitcoin** (không phải ví), cạnh có hướng biểu diễn dòng tiền "
            "trong cùng timestep (49 snapshot rời nhau)."
        )
        c_a, c_b = st.columns(2)
        with c_a:
            show_figure_if_exists("eda_01_nodes_edges_by_timestep.png", "Số lượng Node & Cạnh theo Timestep")
            show_figure_if_exists("graph_label_rates_by_timestep.png", "Tỷ lệ nhãn theo Timestep")
            show_figure_if_exists("graph_structural_boxplots_by_class.png", "So sánh cấu trúc Licit vs Illicit")
        with c_b:
            show_figure_if_exists("eda_04_top_features_boxplot.png", "Top-6 đặc trưng phân biệt Licit vs Illicit")
            show_figure_if_exists("graph_illicit_connections.png", "Homophily & kết nối Illicit")
            show_figure_if_exists("subgraph_transaction_chain.png", "Subgraph chuỗi giao dịch (peeling-like)")

        st.markdown("#### Thống kê cấu trúc & kiểm định Mann-Whitney U")
        show_csv_if_exists("graph_structural_class_comparison.csv")
        st.markdown("#### Tần suất Motif theo lớp")
        show_csv_if_exists("graph_motif_by_class.csv")


    # -----------------------------------------------------------------------------
    # TAB 3: MODELS & EXPLAINABILITY (P0 / P2 / P3)
    # -----------------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Bài toán 2: Tabular vs GNN vs Hybrid & Giải thích mô hình")

        if (TABLE_DIR / "master_model_comparison.csv").exists():
            st.markdown("#### Bảng tổng hợp toàn bộ mô hình (Test Timesteps 35–49)")
            show_csv_if_exists("master_model_comparison.csv", max_rows=50)

        c_m1, c_m2 = st.columns(2)
        with c_m1:
            st.markdown("#### Tabular Benchmark (P2)")
            show_csv_if_exists("tabular_benchmark.csv", max_rows=40)
            st.markdown("#### Hybrid XGB + GNN Benchmark (P2 + P3)")
            show_csv_if_exists("hybrid_benchmark.csv", max_rows=30)
        with c_m2:
            st.markdown("#### GNN Benchmark (P3)")
            show_csv_if_exists("gnn_benchmark.csv", max_rows=30)
            st.markdown("#### Unsupervised Baseline (P0: IF, Autoencoder, LOF)")
            show_csv_if_exists("unsupervised_results.csv", max_rows=20)

        if (TABLE_DIR / "p2_extra_graph_features_benchmark.csv").exists():
            st.markdown("#### Bổ sung Bước 6: 2-Hop Aggregation & Snapshot DeepWalk/SVD Embeddings")
            c_x1, c_x2 = st.columns(2)
            with c_x1:
                show_csv_if_exists("p2_extra_graph_features_benchmark.csv", max_rows=20)
            with c_x2:
                show_figure_if_exists("p2_extra_graph_features_comparison.png", "Ablation 2-Hop & DeepWalk/SVD")

        st.markdown("#### Giải thích mô hình (SHAP, False Negative & GNN Over-smoothing / GNNExplainer)")
        c_e1, c_e2 = st.columns(2)
        with c_e1:
            show_figure_if_exists("shap_summary_full165.png", "SHAP Summary - XGBoost (165 features)")
            show_figure_if_exists("fn_analysis_full165.png", "Phân tích lỗi False Negative")
        with c_e2:
            show_figure_if_exists("gnn_depth_oversmoothing.png", "GNN Over-smoothing theo độ sâu 1-4 lớp")
            show_figure_if_exists("gnn_explainer_case_1_node_148166.png", "GNNExplainer Case Study #1")


    # -----------------------------------------------------------------------------
    # TAB 4: CONCEPT DRIFT & STREAMING (P4)
    # -----------------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Bài toán 3: Concept Drift & Chiến lược cập nhật Streaming (P4)")
        c_d1, c_d2 = st.columns(2)
        with c_d1:
            show_figure_if_exists("p4_per_timestep_metrics.png", "Suy giảm hiệu năng & điểm sụp t=43")
            show_figure_if_exists("p4_psi_heatmap.png", "Heatmap PSI trên 165 features")
        with c_d2:
            show_figure_if_exists("p4_streaming_f1.png", "So sánh F1 của 5 chiến lược S1-S5")
            show_figure_if_exists("p4_score_distribution_drift.png", "Dịch chuyển phân phối điểm số")

        st.markdown("#### Tổng hợp 5 chiến lược Streaming (Test 35–49)")
        show_csv_if_exists("p4_streaming_summary.csv")
        st.markdown("#### Ablation (Kích thước cửa sổ, Độ trễ nhãn 1–2 timestep, Detector)")
        show_csv_if_exists("p4_streaming_ablation.csv")
        if (TABLE_DIR / "p4_cross_model_drift.csv").exists():
            st.markdown("#### So sánh độ bền trước/sau Drift giữa các họ mô hình (P0 vs P2 vs P3)")
            show_csv_if_exists("p4_cross_model_drift.csv")


    # -----------------------------------------------------------------------------
    # TAB 5: COST-SENSITIVE THRESHOLD OPTIMIZATION (P0 / P4)
    # -----------------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Bài toán 4: Tối ưu ngưỡng theo Chi phí nghiệp vụ")
        st.markdown(r"Hàm chi phí: $\text{Cost} = C_{FN} \times FN + C_{FP} \times FP$ với $C_{FP} = 1$.")

        col_c1, col_c2 = st.columns([2, 1])
        with col_c1:
            cost_model = st.selectbox("Chọn mô hình đánh giá chi phí", options=list(preds.keys()), key="cost_model")
        with col_c2:
            cost_ratio = st.select_slider("Tỷ lệ chi phí C_FN / C_FP", options=[1, 5, 10, 20, 50, 100], value=10)

        p_vec = preds[cost_model]
        y_all = data["y"]
        ts_all = data["timestep"]
        val_m = data["val_mask"]
        test_pre_m = data["test_mask"] & (ts_all < 43)
        test_post_m = data["test_mask"] & (ts_all >= 43)

        # Optimal threshold on validation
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

        rec_pre, al_pre, cost_pre, cpi_pre = eval_window(test_pre_m)
        rec_post, al_post, cost_post, cpi_post = eval_window(test_post_m)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ngưỡng tối ưu (Val 29-34)", f"{best_thr:.4f}")
        m2.metric("Recall trước drift (35-42)", f"{rec_pre:.1%}", f"{al_pre} cảnh báo")
        m3.metric("Recall sau drift (43-49)", f"{rec_post:.1%}", f"{al_post} cảnh báo")
        m4.metric("Cost / Illicit (Trước → Sau)", f"{cpi_pre:.2f} → {cpi_post:.2f}")

        c_f1, c_f2 = st.columns(2)
        with c_f1:
            show_figure_if_exists("recall_vs_alerts_test.png", "Recall theo số cảnh báo phải điều tra")
        with c_f2:
            show_figure_if_exists("p4_cost_threshold_robustness.png", "Độ bền ngưỡng chi phí trước và sau Drift")

        st.markdown("#### Bảng chi phí chuẩn trên các tỷ lệ C_FN / C_FP")
        show_csv_if_exists("p4_cost_threshold_robustness.csv", max_rows=30)


if __name__ == "__main__":
    main()
