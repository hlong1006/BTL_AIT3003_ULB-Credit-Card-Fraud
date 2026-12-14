"""
Build final academic deliverables directly from computed tables and figures:
    1. report/Bao_cao_Do_an_Elliptic_AML.docx
    2. report/Slide_Thuyet_trinh_Elliptic_AML.pptx

Run:
    python -m src.build_deliverables
"""
from pathlib import Path
import json

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pptx import Presentation
from pptx.util import Inches as PInches, Pt as PPt
from pptx.dml.color import RGBColor as PRGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "report"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures"


def _add_docx_table(doc: Document, df: pd.DataFrame, max_rows: int = 20):
    sub = df.head(max_rows)
    table = doc.add_table(rows=1, cols=len(sub.columns))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for j, col in enumerate(sub.columns):
        hdr[j].text = str(col)
        for p in hdr[j].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9)
    for _, row in sub.iterrows():
        cells = table.add_row().cells
        for j, val in enumerate(row):
            if isinstance(val, float):
                cells[j].text = f"{val:.4f}"
            else:
                cells[j].text = str(val)
            for p in cells[j].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    doc.add_paragraph()


def _add_docx_fig(doc: Document, filename: str, caption: str, width_in: float = 6.0):
    path = FIG_DIR / filename
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width_in))
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in cap.runs:
        r.italic = True
        r.font.size = Pt(9.5)


def build_word_report():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    # Title Page
    t = doc.add_heading("BÁO CÁO ĐỒ ÁN MÔN HỌC AIT3003", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph(
        "Phát hiện Rửa tiền trên Đồ thị Giao dịch Bitcoin Động (Elliptic)"
    )
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in sub.runs:
        r.bold = True
        r.font.size = Pt(16)
        r.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    meta = doc.add_paragraph(
        "Chuyên đề tích hợp: Mining Graph Data • Outlier Detection • "
        "Advanced Classification • Mining Data Streams • Social Network Analysis\n"
        "Dataset: Elliptic Bitcoin Transaction Graph (203,769 nodes, 234,355 edges, 49 timesteps)"
    )
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    # Section 1
    doc.add_heading("1. Giới thiệu & Bốn câu hỏi nghiên cứu", level=1)
    doc.add_paragraph(
        "Bài toán phát hiện rửa tiền (AML) trên đồ thị giao dịch Bitcoin đối mặt với 4 thách thức lớn: "
        "(1) cấu trúc dòng tiền phức tạp; (2) nhãn khan hiếm (~77% unknown) và lệch lớp nặng (~9.8% illicit trong số có nhãn); "
        "(3) phân phối dữ liệu trôi mạnh theo thời gian (concept drift); và (4) chi phí nghiệp vụ bất đối xứng giữa bỏ sót (FN) và cảnh báo sai (FP)."
    )
    for rq in [
        "RQ1 (Bài 1 - Graph EDA): Giao dịch illicit khác licit ở điểm nào về cấu trúc đồ thị?",
        "RQ2 (Bài 2 - Phân loại): GNN, feature cấu trúc (1-hop, 2-hop, DeepWalk/SVD) và Hybrid có vượt mô hình cây trên feature gốc không?",
        "RQ3 (Bài 3 - Drift & Streaming): Mô hình suy giảm thế nào khi dữ liệu trôi (từ timestep ~43), và chiến lược cập nhật nào bền nhất?",
        "RQ4 (Bài 4 - Chi phí nghiệp vụ): Với tỷ lệ chi phí C_FN/C_FP cụ thể, nên chọn ngưỡng nào và ngưỡng có bền qua drift không?",
    ]:
        doc.add_paragraph(rq, style="List Bullet")

    # Section 2
    doc.add_heading("2. Dữ liệu & Nguyên tắc chống rò rỉ", level=1)
    doc.add_paragraph(
        "Dữ liệu Elliptic gồm 203,769 node (mỗi node là một giao dịch Bitcoin, không phải ví), 234,355 cạnh có hướng nằm hoàn toàn trong từng snapshot (49 timestep, mỗi bước ~2 tuần), "
        "và 165 đặc trưng ẩn danh (93 cục bộ + 72 tổng hợp láng giềng 1-hop; cột timestep tách riêng). "
        "Chia tập theo thời gian: Train (1–28), Validation (29–34), Test (35–49). "
        "Node unknown (-1) được giữ trong đồ thị cho message passing và các phương pháp không giám sát, nhưng tuyệt đối loại khỏi loss và metric."
    )
    _add_docx_fig(doc, "eda_01_nodes_edges_by_timestep.png", "Hình 2.1: Số lượng giao dịch và cạnh theo 49 timestep (Train/Val/Test).")
    _add_docx_fig(doc, "eda_02_label_distribution_by_timestep.png", "Hình 2.2: Tỷ lệ Illicit (trên tập có nhãn) và tỷ lệ Unknown theo timestep.")

    # Section 3
    doc.add_heading("3. Bài toán 1: Graph EDA & Tín hiệu cấu trúc (RQ1)", level=1)
    doc.add_paragraph(
        "Dựng 49 snapshot có hướng bằng NetworkX và trích xuất 11 đặc trưng cấu trúc (outputs/tables/graph_features.parquet). "
        "Kiểm định Mann-Whitney U kèm rank-biserial effect size cho thấy cấu trúc có tín hiệu phân biệt có ý nghĩa thống kê nhưng ở mức nhỏ–trung bình: "
        "illicit có tỷ lệ tham gia chuỗi giao dịch 1-vào-1-ra cao hơn (14.15% vs 11.09%), trong khi licit tập trung nhiều ở fan-out (23.32% vs 6.71%) và fan-in (20.07% vs 3.85%)."
    )
    if (TABLE_DIR / "graph_structural_class_comparison.csv").exists():
        df_s = pd.read_csv(TABLE_DIR / "graph_structural_class_comparison.csv")
        _add_docx_table(doc, df_s)
    if (TABLE_DIR / "graph_motif_by_class.csv").exists():
        df_m = pd.read_csv(TABLE_DIR / "graph_motif_by_class.csv")
        _add_docx_table(doc, df_m)
    _add_docx_fig(doc, "graph_structural_boxplots_by_class.png", "Hình 3.1: So sánh đặc trưng cấu trúc giữa Licit và Illicit.")
    _add_docx_fig(doc, "subgraph_transaction_chain.png", "Hình 3.2: Minh họa subgraph chuỗi giao dịch (lưu ý: node là giao dịch, không phải ví).")

    # Section 4
    doc.add_heading("4. Bài toán 2: Phân loại Node & Giải thích mô hình (RQ2)", level=1)
    if (TABLE_DIR / "master_model_comparison.csv").exists():
        df_master = pd.read_csv(TABLE_DIR / "master_model_comparison.csv")
        _add_docx_table(doc, df_master[["model", "family", "test_pr_auc", "test_f1", "pre_drift_f1", "post_drift_f1"]])

    doc.add_paragraph(
        "Kết quả thực nghiệm chỉ ra mô hình cây (XGBoost/RandomForest trên 165 feature) đạt PR-AUC ~0.786, vượt trội các GNN thuần (GraphSAGE ~0.646, GCN ~0.404, GAT ~0.195) và Hybrid (~0.769). "
        "Nguyên nhân được kiểm chứng qua so sánh local93 vs full165 và TreeSHAP: 72 feature tổng hợp 1-hop đóng góp tới 38.0% tổng |SHAP|."
    )
    if (TABLE_DIR / "p2_extra_graph_features_benchmark.csv").exists():
        doc.add_heading("4.1. Thực nghiệm bổ sung Bước 6: 2-Hop Aggregation & Snapshot DeepWalk/SVD", level=2)
        df_ex = pd.read_csv(TABLE_DIR / "p2_extra_graph_features_benchmark.csv")
        _add_docx_table(doc, df_ex[df_ex["split"] == "test"][["config", "n_features", "pr_auc_mean", "pr_auc_std", "f1_mean", "f1_std"]])
        _add_docx_fig(doc, "p2_extra_graph_features_comparison.png", "Hình 4.1: So sánh hiệu năng XGBoost khi thêm feature cấu trúc P1, 2-hop và DeepWalk/SVD.")

    if (TABLE_DIR / "gnn_oversmoothing_depth.csv").exists():
        doc.add_heading("4.2. Kiểm chứng Over-smoothing trên GNN (1–4 lớp) & GNNExplainer", level=2)
        df_os = pd.read_csv(TABLE_DIR / "gnn_oversmoothing_depth.csv")
        _add_docx_table(doc, df_os[["model", "num_layers", "val_pr_auc", "test_pr_auc", "test_f1"]])
    _add_docx_fig(doc, "gnn_depth_oversmoothing.png", "Hình 4.2: Hiệu năng GNN theo số lớp (1–4 lớp) kiểm chứng over-smoothing.")
    _add_docx_fig(doc, "shap_top15_full165.png", "Hình 4.3: Top-15 đặc trưng quan trọng nhất theo Exact TreeSHAP.")

    if (TABLE_DIR / "unsupervised_results.csv").exists():
        doc.add_heading("4.3. Baseline Không giám sát (Isolation Forest, Autoencoder, LOF)", level=2)
        df_un = pd.read_csv(TABLE_DIR / "unsupervised_results.csv")
        _add_docx_table(doc, df_un[["model", "split", "pr_auc", "roc_auc", "f1", "precision", "recall"]])

    # Section 5
    doc.add_heading("5. Bài toán 3: Concept Drift & Chiến lược Streaming (RQ3)", level=1)
    doc.add_paragraph(
        "Thuật toán tìm điểm sụp tự động phát hiện cú sụp hiệu năng tại timestep 43 (rolling F1 giảm từ 0.805 xuống 0.084; PR-AUC gộp từ 0.911 còn 0.043). "
        "Mọi mô hình tĩnh đều sụp đổ sau t=43. Trong 5 chiến lược S1–S5, S2 Sliding Window (k=5) bền nhất (Test F1 = 0.858, Post-drift F1 = 0.528), "
        "nhưng nếu nhãn đến trễ 1–2 timestep thì Post-drift F1 rơi xuống 0.086–0.101."
    )
    if (TABLE_DIR / "p4_streaming_summary.csv").exists():
        df_st = pd.read_csv(TABLE_DIR / "p4_streaming_summary.csv")
        _add_docx_table(doc, df_st[["strategy", "update_mode", "test_f1", "pre_drift_f1", "post_drift_f1", "n_retrains", "total_retrain_seconds"]])
    _add_docx_fig(doc, "p4_per_timestep_metrics.png", "Hình 5.1: Suy giảm hiệu năng và điểm sụp t=43 phát hiện từ dữ liệu.")
    _add_docx_fig(doc, "p4_psi_heatmap.png", "Hình 5.2: Heatmap PSI trên các đặc trưng dịch chuyển mạnh nhất.")
    _add_docx_fig(doc, "p4_streaming_f1.png", "Hình 5.3: So sánh F1 theo timestep của 5 chiến lược S1–S5.")
    _add_docx_fig(doc, "p4_cross_model_drift.png", "Hình 5.4: So sánh độ bền qua drift giữa P0, P2, P3 và P4.")

    # Section 6
    doc.add_heading("6. Bài toán 4: Đánh giá theo Chi phí nghiệp vụ (RQ4)", level=1)
    doc.add_paragraph(
        "Với hàm chi phí Cost = C_FN × FN + C_FP × FP (C_FP=1), ngưỡng tối ưu chọn trên Validation (29–34) không bền vững qua drift: "
        "ở C_FN/C_FP = 100, chi phí trên mỗi giao dịch illicit của S1 tĩnh tăng hơn 10 lần (từ 7.55 lên 81.04). "
        "Do đó bắt buộc phải đồng thời cập nhật mô hình và chủ động hạ ngưỡng sau drift."
    )
    if (TABLE_DIR / "p0_cross_model_cost.csv").exists():
        df_cost = pd.read_csv(TABLE_DIR / "p0_cross_model_cost.csv")
        sub_c = df_cost[(df_cost["window"] == "post_drift") & (df_cost["cost_ratio"].isin([10, 100]))]
        _add_docx_table(doc, sub_c[["model", "cost_ratio", "threshold", "recall", "alerts", "cost_per_illicit"]])
    _add_docx_fig(doc, "p4_cost_threshold_robustness.png", "Hình 6.1: So sánh chi phí trước và sau drift theo tỷ lệ C_FN/C_FP.")

    # Section 7
    doc.add_heading("7. Hạn chế & Kết luận", level=1)
    for lim in [
        "Đơn vị phân tích là giao dịch Bitcoin, không phải địa chỉ ví (cần Elliptic++ để nghiên cứu chuỗi ví thật).",
        "Sự kiện dark market đóng cửa quanh timestep 43 là giả thuyết tài liệu (Weber et al., 2019); dataset không tự chứng minh nguyên nhân.",
        "Hiệu quả cao của Sliding Window (S2) phụ thuộc vào việc có nhãn mới ngay; độ trễ nhãn thực tế làm giảm mạnh lợi thế này.",
        "Các timestep 45–46 chỉ có 5 và 2 mẫu illicit nên metric từng bước có độ nhiễu cao.",
    ]:
        doc.add_paragraph(lim, style="List Bullet")

    out_path = REPORT_DIR / "Bao_cao_Do_an_Elliptic_AML.docx"
    doc.save(str(out_path))
    return out_path


# =============================================================================
# POWERPOINT DECK BUILDER (16:9 WIDESCREEN)
# =============================================================================

NAVY = PRGBColor(0x16, 0x33, 0x5B)
ACCENT = PRGBColor(0xC0, 0x39, 0x2B)
DARK = PRGBColor(0x22, 0x22, 0x22)
MUTED = PRGBColor(0x55, 0x55, 0x55)


def _new_slide(prs: Presentation, title_text: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    tb = slide.shapes.add_textbox(PInches(0.6), PInches(0.3), PInches(12.1), PInches(0.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.size = PPt(26)
    p.font.bold = True
    p.font.color.rgb = NAVY
    return slide


def _add_bullets(slide, left, top, width, height, items, font_size=15):
    tb = slide.shapes.add_textbox(PInches(left), PInches(top), PInches(width), PInches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, text in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {text}"
        p.font.size = PPt(font_size)
        p.font.color.rgb = DARK
        p.space_after = PPt(8)


def _add_slide_image(slide, filename, left, top, width):
    path = FIG_DIR / filename
    if path.exists():
        slide.shapes.add_picture(str(path), PInches(left), PInches(top), width=PInches(width))


def _add_slide_table(slide, df: pd.DataFrame, left, top, width, height, font_size=11):
    rows, cols = df.shape
    shape = slide.shapes.add_table(rows + 1, cols, PInches(left), PInches(top), PInches(width), PInches(height))
    table = shape.table
    for j, col in enumerate(df.columns):
        cell = table.cell(0, j)
        cell.text = str(col)
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                r.font.bold = True
                r.font.size = PPt(font_size)
    for i, (_, row) in enumerate(df.iterrows()):
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            cell.text = f"{val:.4f}" if isinstance(val, float) else str(val)
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = PPt(font_size)


def build_pptx_deck():
    prs = Presentation()
    prs.slide_width = PInches(13.333)
    prs.slide_height = PInches(7.5)

    # Slide 1: Cover
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    tb = s1.shapes.add_textbox(PInches(0.9), PInches(1.8), PInches(11.5), PInches(2.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "PHÁT HIỆN RỬA TIỀN TRÊN ĐỒ THỊ GIAO DỊCH BITCOIN ĐỘNG (ELLIPTIC)"
    p0.alignment = PP_ALIGN.CENTER
    p0.font.size = PPt(34)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p1 = tf.add_paragraph()
    p1.text = "\nĐồ án AIT3003 — Graph EDA • Tabular/GNN/Hybrid • Concept Drift & Streaming • Cost Optimization"
    p1.alignment = PP_ALIGN.CENTER
    p1.font.size = PPt(18)
    p1.font.color.rgb = MUTED

    # Slide 2: Overview & Research Questions
    s2 = _new_slide(prs, "1. Tổng quan bài toán & 4 Câu hỏi nghiên cứu")
    _add_bullets(s2, 0.6, 1.3, 12.0, 5.5, [
        "Dataset Elliptic: 203,769 node (giao dịch Bitcoin), 234,355 cạnh có hướng, 49 snapshot rời nhau (~2 tuần/bước).",
        "Nhãn: ~2.2% Illicit (4,545), ~20.6% Licit (42,019), ~77.2% Unknown (157,205). Chia thời gian: Train 1–28, Val 29–34, Test 35–49.",
        "RQ1: Giao dịch illicit khác licit ở điểm nào về cấu trúc đồ thị?",
        "RQ2: GNN, feature cấu trúc (1-hop, 2-hop, DeepWalk) và Hybrid có vượt mô hình cây trên feature gốc không?",
        "RQ3: Mô hình suy giảm thế nào sau drift (~t=43), và chiến lược cập nhật nào bền nhất?",
        "RQ4: Với chi phí C_FN/C_FP cụ thể, nên chọn ngưỡng nào?",
    ], font_size=17)

    # Slide 3: EDA Overview
    s3 = _new_slide(prs, "2. Dữ liệu Elliptic & Chống rò rỉ dữ liệu")
    _add_slide_image(s3, "eda_01_nodes_edges_by_timestep.png", 0.5, 1.3, 6.1)
    _add_slide_image(s3, "graph_label_rates_by_timestep.png", 6.7, 1.3, 6.1)
    _add_bullets(s3, 0.6, 5.4, 12.0, 1.6, [
        "Tuyệt đối không dùng timestep làm feature; scaler, PCA, hyperparameter và threshold chỉ fit trên Train/Val.",
        "Node Unknown chỉ tham gia message passing & unsupervised learning; hoàn toàn loại khỏi loss và metric.",
    ], font_size=14)

    # Slide 4: Graph EDA (RQ1)
    s4 = _new_slide(prs, "3. Bài toán 1 (RQ1): Giao dịch Illicit khác Licit về cấu trúc?")
    _add_slide_image(s4, "graph_structural_boxplots_by_class.png", 0.5, 1.3, 6.0)
    _add_slide_image(s4, "subgraph_transaction_chain.png", 6.7, 1.3, 6.0)
    _add_bullets(s4, 0.6, 5.3, 12.0, 1.8, [
        "Chuỗi 1-vào-1-ra (peeling-like tx chain): Illicit 14.15% > Licit 11.09%. Fan-out/Fan-in: Licit (23.3%/20.1%) >> Illicit (6.7%/3.9%).",
        "PageRank & k-core khác biệt có ý nghĩa thống kê (p < 1e-30), nhưng effect size nhỏ-trung bình (r ≈ 0.11–0.17).",
    ], font_size=14)

    # Slide 5: Master Comparison (RQ2)
    s5 = _new_slide(prs, "4. Bài toán 2 (RQ2): So sánh tổng hợp các họ mô hình (Test 35–49)")
    if (TABLE_DIR / "master_model_comparison.csv").exists():
        df_m = pd.read_csv(TABLE_DIR / "master_model_comparison.csv")[
            ["model", "family", "test_pr_auc", "test_f1", "pre_drift_f1", "post_drift_f1"]
        ]
        _add_slide_table(s5, df_m, 0.6, 1.3, 12.1, 3.8, font_size=11)
    _add_bullets(s5, 0.6, 5.4, 12.0, 1.6, [
        "Cây (RandomForest / XGBoost 165 features) đạt PR-AUC ~0.786, vượt xa GNN thuần (GraphSAGE ~0.58–0.65) và Unsupervised (0.05–0.25).",
        "Mọi mô hình tĩnh (kể cả Tabular, Hybrid, GNN) đều sụp đổ sau timestep 43 (Post-drift F1 chỉ còn 0.019–0.045).",
    ], font_size=14)

    # Slide 6: Why Trees Beat GNN + Extra Graph Features
    s6 = _new_slide(prs, "5. Kiểm chứng giả thuyết: 1-hop tổng hợp, 2-hop & DeepWalk/SVD")
    _add_slide_image(s6, "p2_extra_graph_features_comparison.png", 0.5, 1.3, 6.3)
    _add_slide_image(s6, "shap_top15_full165.png", 7.0, 1.3, 5.8)
    _add_bullets(s6, 0.6, 5.4, 12.0, 1.7, [
        "72 feature tổng hợp 1-hop sẵn có đóng góp 38.0% tổng |SHAP|, nâng PR-AUC từ 0.7511 (local93) lên 0.7853 (full165).",
        "Bổ sung 2-hop + graph(P1) + snapshot DeepWalk/SVD giúp local93 đạt 0.7724 và đẩy full165 lên đỉnh mới PR-AUC = 0.7942.",
    ], font_size=14)

    # Slide 7: GNN Over-smoothing & Hybrid
    s7 = _new_slide(prs, "6. Thực nghiệm GNN Over-smoothing (1–4 lớp) & Hybrid")
    _add_slide_image(s7, "gnn_depth_oversmoothing.png", 0.5, 1.3, 6.3)
    _add_slide_image(s7, "gnn_explainer_case_1_node_148166.png", 7.0, 1.3, 5.8)
    _add_bullets(s7, 0.6, 5.4, 12.0, 1.7, [
        "VanillaGCN & Skip-GCN đạt đỉnh tại 2 lớp rồi suy giảm ở 3–4 lớp (over-smoothing); GraphSAGE tăng đến 3 lớp (PR-AUC 0.640).",
        "Hybrid (XGB + GNN emb) không thắng Tabular thuần dưới cả Protocol A (0.768) và Protocol B clean-fit (0.767).",
    ], font_size=14)

    # Slide 8: Concept Drift Evidence (RQ3)
    s8 = _new_slide(prs, "7. Bài toán 3 (RQ3): Điểm sụp t=43 & Bằng chứng Concept Drift")
    _add_slide_image(s8, "p4_per_timestep_metrics.png", 0.5, 1.3, 6.1)
    _add_slide_image(s8, "p4_psi_heatmap.png", 6.8, 1.3, 6.0)
    _add_bullets(s8, 0.6, 5.4, 12.0, 1.7, [
        "Change-point tự phát hiện tại t=43 (F1 rơi 0.842 → 0.000; PR-AUC gộp 0.911 → 0.043). Giả thuyết dark market đóng cửa không tự chứng minh từ dữ liệu.",
        "Feature drift (PSI > 0.25) đã có từ t=35; kết hợp null result về variance collapse → t=43 là concept drift thực sự.",
    ], font_size=14)

    # Slide 9: Streaming Strategies S1-S5 + Label Delay
    s9 = _new_slide(prs, "8. Chiến lược cập nhật S1–S5 & Tác động độ trễ nhãn")
    _add_slide_image(s9, "p4_streaming_f1.png", 0.5, 1.3, 6.3)
    if (TABLE_DIR / "p4_streaming_summary.csv").exists():
        df_s = pd.read_csv(TABLE_DIR / "p4_streaming_summary.csv")[
            ["strategy", "test_f1", "pre_drift_f1", "post_drift_f1", "n_retrains"]
        ]
        _add_slide_table(s9, df_s, 7.0, 1.4, 5.8, 2.7, font_size=11)
    _add_bullets(s9, 7.0, 4.3, 5.8, 2.7, [
        "S2 Sliding Window (k=5) tốt nhất: Test F1 = 0.858, Post-drift F1 = 0.528 (Bootstrap p=0.002 vs S1).",
        "Cảnh báo thực tế: nếu nhãn trễ 1–2 timestep, Post-drift F1 của S2 rơi từ 0.528 xuống 0.086–0.101!",
        "S3 ADWIN chỉ retrain 2 lần (Post-drift F1 = 0.438); S5 chỉnh ngưỡng miễn phí (0.236).",
    ], font_size=13)

    # Slide 10: Cross-model Drift Comparison
    s10 = _new_slide(prs, "9. So sánh suy giảm qua Drift giữa các họ mô hình (P0–P4)")
    _add_slide_image(s10, "p4_cross_model_drift.png", 1.5, 1.25, 10.3)

    # Slide 11: Cost-sensitive Threshold (RQ4)
    s11 = _new_slide(prs, "10. Bài toán 4 (RQ4): Tối ưu ngưỡng theo Chi phí nghiệp vụ")
    _add_slide_image(s11, "p4_cost_threshold_robustness.png", 0.5, 1.3, 6.2)
    _add_slide_image(s11, "recall_vs_alerts_test.png", 6.9, 1.3, 5.9)
    _add_bullets(s11, 0.6, 5.3, 12.0, 1.8, [
        "Cost = C_FN × FN + C_FP × FP. Ngưỡng validation không bền qua drift: tại C_FN/C_FP=100, cost/illicit của S1 tăng từ 7.55 lên 81.04.",
        "Khuyến nghị: không dùng ngưỡng 0.5 cố định; cần kết hợp retrain + hạ ngưỡng khi phân phối dịch chuyển.",
    ], font_size=14)

    # Slide 12: Conclusion & Limitations
    s12 = _new_slide(prs, "11. Kết luận, Hạn chế & Demo Streamlit")
    _add_bullets(s12, 0.6, 1.3, 12.0, 5.6, [
        "Kết luận 1 (Cấu trúc): Đồ thị có tín hiệu phân biệt ở motif peeling & homophily; thêm 2-hop + DeepWalk/SVD cải thiện PR-AUC lên 0.7942.",
        "Kết luận 2 (Mô hình): Cây quyết định thắng GNN thuần vì 72 feature tổng hợp gốc đã mã hóa sẵn thông tin láng giềng 1-hop.",
        "Kết luận 3 (Drift): Timestep 43 đánh dấu sụp đổ concept drift; Sliding Window k=5 cứu vãn hiệu năng tốt nhất nếu có nhãn kịp thời.",
        "Kết luận 4 (Nghiệp vụ): Ngưỡng chi phí phải hiệu chỉnh liên tục theo trạng thái drift.",
        "Hạn chế: Node là giao dịch (không phải ví); nhãn đến chậm trong thực tế; t=45–46 rất ít illicit (5 và 2 mẫu).",
        "Demo: Ứng dụng Streamlit tương tác 5 tab tại app/streamlit_app.py (Explorer, Subgraph, Live TreeSHAP, Drift, Cost).",
    ], font_size=16)

    out_path = REPORT_DIR / "Slide_Thuyet_trinh_Elliptic_AML.pptx"
    prs.save(str(out_path))
    return out_path


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    docx_path = build_word_report()
    pptx_path = build_pptx_deck()
    print(f"Generated Word report: {docx_path} ({docx_path.stat().st_size:,} bytes)")
    print(f"Generated PPTX slides: {pptx_path} ({pptx_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
