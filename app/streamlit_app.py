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
        line=dict(width=1.2, color="rgba(160, 174, 192, 0.55)"),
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
        node_size.append(24 if is_center else 13)
        node_line.append("#facc15" if is_center else "#1e293b")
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
            line=dict(color=node_line, width=[3.2 if u == center_idx else 1.2 for u in G.nodes()]),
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
            marker_color=colors,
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


def _clean_display_df(df: pd.DataFrame) -> pd.DataFrame:
    """Make internal model/strategy identifiers human-readable for display."""
    out = df.copy()
    name_map = {
        "P4_Streaming_S2_Window5": "Streaming: Cửa sổ trượt (k=5)",
        "P0_Baseline_XGB": "XGBoost cơ bản",
        "P2_Best_Tabular": "Random Forest tối ưu",
        "P2_Best_Hybrid_XGB_GNN": "Hybrid (XGBoost + GNN)",
        "P3_Best_GNN": "GraphSAGE (GNN tốt nhất)",
        "P0_Unsup_IsolationForest": "Isolation Forest",
        "P0_Unsup_Autoencoder": "Autoencoder",
        "P0_Unsup_LOF": "Local Outlier Factor (LOF)",
        "S1_static": "S1: Mô hình tĩnh",
        "S2_window5": "S2: Cửa sổ trượt (k=5)",
        "S3_adwin": "S3: Phát hiện drift (ADWIN)",
        "S4_arf": "S4: Học trực tuyến (ARF)",
        "S5_threshold": "S5: Chỉ chỉnh ngưỡng",
        "S2_window3": "S2: Cửa sổ trượt (k=3)",
        "S2_window10": "S2: Cửa sổ trượt (k=10)",
        "S2_window5_d1": "S2 (k=5, nhãn trễ 1 bước)",
        "S2_window5_d2": "S2 (k=5, nhãn trễ 2 bước)",
        "S3_page_hinkley": "S3: Page-Hinkley",
        "S3score_adwin": "S3: ADWIN trên điểm số",
        "S4_hoeffding": "S4: Hoeffding Tree",
        "S5_threshold_d2": "S5: Chỉnh ngưỡng (trễ 2 bước)",
    }
    for col in ["model", "strategy"]:
        if col in out.columns:
            out[col] = out[col].replace(name_map)
    return out


def show_figure_if_exists(filename, caption=None):
    path = FIG_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Chưa tìm thấy biểu đồ: `{filename}`")


def show_csv_if_exists(filename, max_rows=30):
    path = TABLE_DIR / filename
    if path.exists():
        df = _clean_display_df(pd.read_csv(path))
        st.dataframe(df.head(max_rows), width="stretch", hide_index=True)
        return df
    st.info(f"Chưa tìm thấy bảng dữ liệu: `{filename}`")
    return None


def inject_custom_css():
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1360px;
        }
        .hero-box {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: linear-gradient(135deg, rgba(30, 58, 138, 0.22) 0%, rgba(15, 23, 42, 0.12) 100%);
            margin-bottom: 1.2rem;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.01em;
        }
        .hero-sub {
            font-size: 0.95rem;
            opacity: 0.85;
            margin: 0 0 0.75rem 0;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .badge-pill {
            font-size: 0.78rem;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.32);
            background: rgba(148, 163, 184, 0.10);
        }
        [data-testid="stMetric"] {
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
            padding: 0.85rem 1rem;
            background: rgba(148, 163, 184, 0.05);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.85rem;
            opacity: 0.82;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.22);
            padding-bottom: 0.2rem;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 0.55rem 1.05rem;
            font-weight: 600;
            border-radius: 8px 8px 0 0;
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
        st.markdown("### Thông tin hệ thống")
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
        st.markdown("### Chia tập theo thời gian")
        st.markdown(
            """
            - **Train:** Timestep `1 – 28`  
            - **Validation:** Timestep `29 – 34`  
            - **Test:** Timestep `35 – 49`  
            - **Điểm sụp Drift:** Timestep `43`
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
                Hệ thống phân tích cấu trúc đồ thị dòng tiền, phân loại giao dịch phi pháp, giám sát Concept Drift và tối ưu chi phí điều tra.
            </div>
            <div class="badge-row">
                <span class="badge-pill">203,769 giao dịch</span>
                <span class="badge-pill">234,355 cạnh có hướng</span>
                <span class="badge-pill">49 mốc thời gian</span>
                <span class="badge-pill">Temporal Split 1–28 / 29–34 / 35–49</span>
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
                    "Mốc thời gian (Train: 1–28 | Val: 29–34 | Test: 35–49 | Drift: ~43)",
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

        t_mask = data["timestep"] == selected_t
        t_indices = np.where(t_mask)[0]
        t_probs = probs[t_indices]
        t_y = data["y"][t_indices]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tổng số giao dịch", f"{len(t_indices):,}")
        c2.metric("Đã có nhãn", f"{int((t_y >= 0).sum()):,}")
        c3.metric("Phi pháp thực tế", f"{int((t_y == 1).sum()):,}")
        c4.metric("Cảnh báo (p ≥ 0.5)", f"{int((t_probs >= 0.5).sum()):,}")

        if only_labeled:
            filt_indices = t_indices[t_y >= 0]
        else:
            filt_indices = t_indices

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

        st.markdown(f"#### Top {len(top_nodes)} giao dịch nghi vấn nhất tại Timestep {selected_t}")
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

        st.markdown("#### Phân tích chi tiết từng giao dịch (Đồ thị dòng tiền & TreeSHAP)")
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
                    st.caption(f"TreeSHAP tính trực tiếp bằng mô hình `{xgb_name}` (165 đặc trưng).")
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
            show_figure_if_exists("eda_01_nodes_edges_by_timestep.png", "Quy mô giao dịch và cạnh theo 49 mốc thời gian")
            show_figure_if_exists("graph_label_rates_by_timestep.png", "Tỷ lệ giao dịch phi pháp và chưa nhãn theo thời gian")
            show_figure_if_exists("graph_structural_boxplots_by_class.png", "So sánh chỉ số cấu trúc giữa hai lớp")
        with c_b:
            show_figure_if_exists("eda_04_top_features_boxplot.png", "Top 6 đặc trưng phân biệt mạnh nhất")
            show_figure_if_exists("graph_illicit_connections.png", "Mức độ liên kết cùng lớp (Homophily)")
            show_figure_if_exists("subgraph_transaction_chain.png", "Minh họa chuỗi giao dịch 1-vào-1-ra")

        st.markdown("#### Kiểm định thống kê cấu trúc (Mann-Whitney U)")
        show_csv_if_exists("graph_structural_class_comparison.csv")
        st.markdown("#### Tần suất xuất hiện các Motif dòng tiền theo lớp")
        show_csv_if_exists("graph_motif_by_class.csv")

    # -------------------------------------------------------------------------
    # TAB 3: MODELS & EXPLAINABILITY
    # -------------------------------------------------------------------------
    with tabs[2]:
        st.subheader("So sánh các họ mô hình & Giải thích quyết định")

        if (TABLE_DIR / "master_model_comparison.csv").exists():
            st.markdown("#### Bảng xếp hạng tổng hợp toàn bộ mô hình (Test 35–49)")
            show_csv_if_exists("master_model_comparison.csv", max_rows=50)

        c_m1, c_m2 = st.columns(2)
        with c_m1:
            st.markdown("#### Nhóm mô hình dữ liệu bảng (Tabular)")
            show_csv_if_exists("tabular_benchmark.csv", max_rows=40)
            st.markdown("#### Nhóm mô hình lai (XGBoost + GNN Embedding)")
            show_csv_if_exists("hybrid_benchmark.csv", max_rows=30)
        with c_m2:
            st.markdown("#### Nhóm Mạng nơ-ron đồ thị (GNN)")
            show_csv_if_exists("gnn_benchmark.csv", max_rows=30)
            st.markdown("#### Nhóm Không giám sát (Isolation Forest, Autoencoder, LOF)")
            show_csv_if_exists("unsupervised_results.csv", max_rows=20)

        if (TABLE_DIR / "p2_extra_graph_features_benchmark.csv").exists():
            st.markdown("#### Đánh giá bổ sung đặc trưng 2-Hop & DeepWalk/SVD")
            c_x1, c_x2 = st.columns(2)
            with c_x1:
                show_csv_if_exists("p2_extra_graph_features_benchmark.csv", max_rows=20)
            with c_x2:
                show_figure_if_exists("p2_extra_graph_features_comparison.png", "Hiệu năng XGBoost khi thêm đặc trưng đồ thị")

        st.markdown("#### Giải thích mô hình & Phân tích lỗi")
        c_e1, c_e2 = st.columns(2)
        with c_e1:
            show_figure_if_exists("shap_top15_full165.png", "Top 15 đặc trưng quan trọng nhất (TreeSHAP)")
            show_figure_if_exists("fn_analysis_full165.png", "Phân tích giao dịch bị bỏ sót (False Negative)")
        with c_e2:
            show_figure_if_exists("gnn_depth_oversmoothing.png", "Đánh giá Over-smoothing theo độ sâu GNN (1–4 lớp)")
            show_figure_if_exists("gnn_explainer_case_1_node_148166.png", "Giải thích ca điển hình bằng GNNExplainer")

    # -------------------------------------------------------------------------
    # TAB 4: CONCEPT DRIFT & STREAMING
    # -------------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Giám sát Concept Drift & So sánh chiến lược cập nhật")
        c_d1, c_d2 = st.columns(2)
        with c_d1:
            show_figure_if_exists("p4_per_timestep_metrics.png", "Hiệu năng theo mốc thời gian và điểm sụp t=43")
            show_figure_if_exists("p4_psi_heatmap.png", "Mức độ dịch chuyển phân phối đặc trưng (PSI)")
        with c_d2:
            show_figure_if_exists("p4_streaming_f1.png", "So sánh F1 của 5 chiến lược thích ứng S1–S5")
            show_figure_if_exists("p4_score_distribution_drift.png", "Dịch chuyển phân phối điểm số dự đoán")

        st.markdown("#### Tổng hợp hiệu năng & chi phí cập nhật của 5 chiến lược (Test 35–49)")
        show_csv_if_exists("p4_streaming_summary.csv")
        st.markdown("#### Thử nghiệm mở rộng: Kích thước cửa sổ & Độ trễ nhãn (1–2 mốc thời gian)")
        show_csv_if_exists("p4_streaming_ablation.csv")
        if (TABLE_DIR / "p4_cross_model_drift.csv").exists():
            st.markdown("#### So sánh suy giảm trước và sau Drift giữa các họ mô hình")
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

        c_f1, c_f2 = st.columns(2)
        with c_f1:
            show_figure_if_exists("recall_vs_alerts_test.png", "Tỷ lệ bắt được (Recall) theo khối lượng cảnh báo điều tra")
        with c_f2:
            show_figure_if_exists("p4_cost_threshold_robustness.png", "So sánh chi phí trước và sau mốc drift 43")

        st.markdown("#### Bảng chi phí chi tiết theo các mức tỷ lệ C_FN / C_FP")
        show_csv_if_exists("p4_cost_threshold_robustness.csv", max_rows=30)


if __name__ == "__main__":
    main()
