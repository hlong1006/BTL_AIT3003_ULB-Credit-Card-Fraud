# Anti-Money Laundering on Dynamic Bitcoin Transaction Graphs (Elliptic)

Đồ án môn học **AIT3003** nghiên cứu bài toán phát hiện giao dịch rửa tiền (illicit) trên đồ thị giao dịch Bitcoin theo thời gian bằng tập dữ liệu **Elliptic**, kết hợp các chủ đề: *Mining Graph Data*, *Outlier Detection*, *Advanced Classification*, *Mining Data Streams*, và *Social Network Analysis*.

## 1. Tổng quan & Câu hỏi nghiên cứu

Hệ thống đánh giá toàn diện vòng đời mô hình phát hiện giao dịch phi pháp trong điều kiện nhãn khan hiếm (~77% không nhãn), lệch lớp nặng (~9.8% illicit trong tập có nhãn), phân phối dữ liệu dịch chuyển theo thời gian (*concept drift*), và chi phí nghiệp vụ bất đối xứng:

- **RQ1 (Graph EDA — P1):** Giao dịch illicit khác licit ở điểm nào về cấu trúc đồ thị?
- **RQ2 (Node Classification — P0, P2, P3):** GNN, đặc trưng cấu trúc (1-hop, 2-hop, DeepWalk/SVD) và mô hình Hybrid có vượt mô hình cây trên đặc trưng gốc không?
- **RQ3 (Concept Drift & Streaming — P4):** Mô hình suy giảm thế nào sau điểm sụp dữ liệu (timestep ~43), và chiến lược cập nhật nào bền vững nhất khi xét cả độ trễ nhãn?
- **RQ4 (Cost-Sensitive Evaluation — P0, P4):** Với tỷ lệ chi phí nghiệp vụ $C_{FN}/C_{FP}$ cụ thể, nên chọn ngưỡng nào và ngưỡng đó có bền qua drift không?

## 2. Dữ liệu & Nguyên tắc thực nghiệm

- **Nguồn dữ liệu:** Elliptic Bitcoin Dataset (Kaggle), gồm 3 file gốc đặt tại `data/raw/`: `elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv`.
- **Quy mô:** 203,769 node (mỗi node là một *giao dịch Bitcoin*, không phải địa chỉ ví), 234,355 cạnh có hướng nối các giao dịch trong cùng timestep, trải dài 49 snapshot rời nhau (~2 tuần/bước).
- **Đặc trưng:** 165 đặc trưng ẩn danh (93 cục bộ + 72 tổng hợp láng giềng 1-hop). Cột `timestep` được tách riêng và không dùng làm đầu vào dự đoán.
- **Nhãn:** `1` = Illicit (4,545), `0` = Licit (42,019), `-1` = Unknown (157,205).
- **Chia tập theo thời gian (Temporal Split):**
  - Train: timesteps `1–28`
  - Validation: timesteps `29–34` (dùng cho early stopping, chọn siêu tham số và chọn ngưỡng)
  - Test: timesteps `35–49` (chỉ dùng đánh giá cuối cùng)
- **Nguyên tắc chống rò rỉ:** Không dùng random split; scaler, PCA và ngưỡng chỉ fit trên train/validation; node `unknown` được giữ trong đồ thị cho message passing và các thuật toán không giám sát, nhưng bị loại khỏi loss và metric.

> **Lưu ý về Git:** Repository trên GitHub chỉ lưu mã nguồn (`src/`, `app/`, `configs/`, `tests/`) và `notebooks/`. Các thư mục dữ liệu (`data/`), kết quả thực nghiệm (`outputs/`) và báo cáo/slide (`report/`) được bỏ qua trong `.gitignore`. Đặt bộ dữ liệu gốc vào `data/raw/` và chạy pipeline ở Mục 5 để tái tạo.

## 3. Cấu trúc thư mục

```text
BTL_AIT3003_ULB-Credit-Card-Fraud/
├── app/
│   └── streamlit_app.py                         # Ứng dụng demo Streamlit (5 tab)
├── configs/
│   └── config.py                                # Đường dẫn chuẩn, seed=42, cấu hình temporal split
├── data/
│   ├── raw/                                     # 3 file CSV Elliptic gốc (ignored)
│   └── processed/                               # processed_data.npz do P0 xuất (ignored)
├── notebooks/
│   ├── 01_p0_basic_eda.ipynb                    # [P0] EDA cơ bản (node, cạnh, nhãn, scale)
│   ├── 02_p1_graph_eda.ipynb                    # [P1] Graph EDA, Mann-Whitney U, homophily, motif, PyVis
│   ├── 03_p3_gnn_benchmark.ipynb                # [P3] Huấn luyện và đánh giá GNN
│   └── 04_p4_concept_drift_streaming.ipynb      # [P4] Phân tích Concept Drift & Streaming
├── src/
│   ├── p0_data_cost/                            # [P0] Hạ tầng dữ liệu, Baselines & Tối ưu chi phí
│   │   ├── data.py                              # Nạp CSV, map txId, chia temporal split
│   │   ├── metrics.py                           # Hàm đánh giá chuẩn (PR-AUC, Precision, Recall, F1)
│   │   ├── baseline_xgb.py                      # Baseline XGBoost
│   │   ├── unsupervised.py                      # Isolation Forest
│   │   ├── autoencoder.py                       # Autoencoder
│   │   ├── lof_baseline.py                      # Local Outlier Factor (LOF)
│   │   ├── compare_baselines.py                 # Tổng hợp baseline P0
│   │   └── cost.py                              # Tối ưu ngưỡng theo hàm chi phí
│   ├── p1_graph_eda/
│   │   └── README.md                            # [P1] Trỏ tới notebooks/02_p1_graph_eda.ipynb
│   ├── p2_tabular_hybrid/                       # [P2] Tabular, 2-hop/DeepWalk, Hybrid & SHAP
│   │   ├── common.py                            # Loaders và hàm đánh giá dùng chung
│   │   ├── tabular.py                           # LogReg, RandomForest, XGBoost (local93/full165/+graph)
│   │   ├── graph_features_extra.py              # 2-hop aggregation & snapshot DeepWalk/SVD embeddings
│   │   ├── hybrid.py                            # Hybrid XGB + GNN embeddings (Standard & Clean-fit)
│   │   ├── shap_analysis.py                     # Exact TreeSHAP & phân tích False Negative
│   │   └── run_all.py                           # Chạy tuần tự toàn bộ pipeline P2
│   ├── p3_gnn/                                  # [P3] GNN (PyTorch Geometric) & GNNExplainer
│   │   ├── gnn.py                               # Kiến trúc GCN, Skip-GCN, GraphSAGE, GAT
│   │   ├── train_gnn.py                         # Huấn luyện đa seed, xuất probs & embeddings
│   │   ├── gnn_depth_experiment.py              # Kiểm chứng over-smoothing (1-4 lớp)
│   │   ├── explain_gnn.py                       # GNNExplainer case studies
│   │   └── combine_model_comparison.py          # Gộp kết quả P0 & P3
│   ├── p4_drift_streaming/                      # [P4] Concept Drift & Streaming (S1-S5)
│   │   ├── drift.py                             # PSI, KS-test, variance collapse, change point
│   │   ├── streaming.py                         # Chiến lược S1-S5, label delay, seed & cost robustness
│   │   └── pipeline.py                          # Entry point chạy toàn bộ P4
│   └── integration/                             # [Tích hợp] So sánh liên mô hình & xuất báo cáo
│       ├── cross_model_evaluation.py            # Tổng hợp P0 vs P2 vs P3 vs P4
│       └── build_deliverables.py                # Xuất báo cáo .docx và slide .pptx
├── outputs/
│   ├── figures/                                 # Biểu đồ EDA, SHAP, GNN, Drift, Streaming, Cost
│   ├── tables/                                  # Bảng kết quả CSV, JSON và graph_features.parquet
│   ├── subgraphs/                               # Subgraph tương tác PyVis HTML (P1)
│   ├── models/                                  # Trọng số mô hình (ignored)
│   └── predictions/                             # Vector xác suất (203769,) cho toàn bộ node (ignored)
├── report/
│   ├── Bao_cao_Do_an_Elliptic_AML.docx          # Báo cáo đồ án bản Word
│   ├── Slide_Thuyet_trinh_Elliptic_AML.pptx     # Slide thuyết trình (12 trang)
│   ├── final_report.md                          # Báo cáo tổng hợp bản Markdown
│   ├── p4_findings.md                           # Báo cáo chi tiết phần Concept Drift & Streaming
│   └── references/                              # Tài liệu tham khảo và đề cương
├── tests/
│   ├── test_p4.py                               # Unit tests cho drift & streaming
│   └── test_pipeline.py                         # Kiểm thử toàn vẹn dữ liệu, imports, outputs & UI helpers
└── requirements.txt
```

## 4. Cài đặt môi trường

Yêu cầu Python 3.10+. Cài đặt các thư viện cần thiết:

```bash
pip install -r requirements.txt
```

## 5. Hướng dẫn chạy Pipeline và Kiểm thử

### 5.1. Tái tạo toàn bộ thực nghiệm

```bash
# 1. P0 - Tiền xử lý, baseline (XGBoost, Isolation Forest, Autoencoder, LOF) và tối ưu chi phí
python -m src.p0_data_cost.data
python -m src.p0_data_cost.baseline_xgb
python -m src.p0_data_cost.unsupervised
python -m src.p0_data_cost.autoencoder
python -m src.p0_data_cost.lof_baseline
python -m src.p0_data_cost.compare_baselines
python -m src.p0_data_cost.cost

# 2. P1 - Graph EDA và xuất outputs/tables/graph_features.parquet
# Chạy notebooks/01_p0_basic_eda.ipynb và notebooks/02_p1_graph_eda.ipynb trong Jupyter

# 3. P3 - Huấn luyện GNN (GCN, GraphSAGE, GAT), over-smoothing và GNNExplainer
python -m src.p3_gnn.train_gnn
python -m src.p3_gnn.gnn_depth_experiment
python -m src.p3_gnn.explain_gnn

# 4. P2 - Tabular, 2-hop/DeepWalk features, Hybrid (XGB + GNN) và TreeSHAP
python -m src.p2_tabular_hybrid.run_all
python -m src.p2_tabular_hybrid.graph_features_extra

# 5. P4 - Concept Drift và 5 chiến lược Streaming (S1-S5)
python -m src.p4_drift_streaming.pipeline
# Có thể chạy phân tích drift trên vector xác suất của mô hình khác:
python -m src.p4_drift_streaming.pipeline --probs outputs/predictions/best_tabular_probs.npy
python -m src.p4_drift_streaming.pipeline --probs outputs/predictions/best_gnn_probs.npy

# 6. Tích hợp - So sánh liên mô hình và xuất báo cáo Word / Slide
python -m src.integration.cross_model_evaluation
python -m src.integration.build_deliverables
```

### 5.2. Kiểm thử tự động

```bash
python -m pytest tests/ -v
```

Bộ kiểm thử (11 test cases) xác minh: kích thước và tính không rò rỉ của `processed_data.npz`, khớp thứ tự `tx_id` của `graph_features.parquet`, hợp lệ của 12 vector dự đoán `.npy`, tồn tại của các bảng kết quả chính, import/root path của toàn bộ subpackage, và các hàm trực quan hóa của Streamlit.

## 6. Hướng dẫn sử dụng Demo Streamlit

### 6.1. Khởi chạy

```bash
python -m streamlit run app/streamlit_app.py
```

Trên Windows có nhiều môi trường Python (ví dụ Anaconda và Python 3.12), chỉ định rõ bản Python đã cài đủ thư viện:

```powershell
& "C:\Program Files\Python312\python.exe" -m streamlit run app/streamlit_app.py
```

Ứng dụng chạy tại `http://localhost:8501`, nạp trực tiếp các model và bảng kết quả đã tính sẵn (không huấn luyện lại trong giao diện).

### 6.2. Giải thích các chỉ số hiển thị trong Demo

| Chỉ số / Cột | Ý nghĩa | Cách diễn giải |
|---|---|---|
| `timestep` (1–49) | Mốc thời gian của snapshot giao dịch (~2 tuần/bước). | `1–28`: Train; `29–34`: Validation; `35–49`: Test; `43`: điểm sụp drift. |
| `true_label` | Nhãn thực tế (`Illicit`, `Licit`, `Unknown`). | `Illicit` = phi pháp; `Licit` = hợp pháp; `Unknown` = chưa gán nhãn (~77%). |
| `illicit_prob` | Xác suất dự đoán thuộc lớp `Illicit` trong `[0, 1]`. | Giá trị càng cao mức độ nghi ngờ càng lớn; ngưỡng mặc định `0.5`. |
| `PR-AUC` | Diện tích dưới đường cong Precision–Recall của lớp `Illicit`. | Metric xếp hạng chính cho dữ liệu lệch lớp (không dùng Accuracy vì đoán toàn `Licit` đã đạt ~90%). |
| `Precision` / `Recall` / `F1` | Độ chính xác trên cảnh báo / tỷ lệ bắt được illicit / trung bình điều hòa. | Precision cao giảm điều tra nhầm; Recall cao giảm bỏ sót; F1 cân bằng cả hai. |
| `pre_drift` / `post_drift` | Metric gộp trước (`35–42`) và sau (`43–49`) điểm sụp drift. | Đo mức độ suy giảm khi phân phối dữ liệu thay đổi. |
| `in_degree` / `out_degree` | Số giao dịch đầu vào / đầu ra nối với node đang xét. | Chuỗi node có `in=1, out=1` liên tiếp tạo cấu trúc chuỗi giao dịch (peeling-like). |
| `pagerank` / `core_number` | Độ trung tâm PageRank / bậc lõi k-core trong snapshot. | `core_number` cao biểu thị node thuộc vùng kết nối dày; thấp biểu thị nhánh rìa. |
| `SHAP value` (log-odds) | Đóng góp cục bộ của từng đặc trưng vào dự đoán cho 1 node. | Giá trị dương (thanh đỏ) đẩy dự đoán về `Illicit`; giá trị âm (thanh xanh) kéo về `Licit`. |
| `PSI` | Population Stability Index đo mức lệch phân phối giữa test và train. | `< 0.10`: ổn định; `0.10–0.25`: dịch chuyển vừa; `> 0.25`: dịch chuyển mạnh. |
| `ks_pvalue` | p-value của kiểm định Kolmogorov–Smirnov 2 mẫu. | `p < 0.01` cho thấy phân phối test khác train có ý nghĩa thống kê. |
| `C_FN / C_FP` | Tỷ lệ chi phí phạt giữa bỏ sót (FN) và cảnh báo sai (FP), chuẩn hóa `C_FP = 1`. | `C_FN / C_FP = 100` nghĩa là bỏ sót 1 ca illicit tốn gấp 100 lần điều tra 1 cảnh báo nhầm. |
| `Cost / Illicit` | Tổng chi phí chia cho số giao dịch `Illicit` thực tế trong cửa sổ đánh giá. | Càng thấp càng tốt; tăng mạnh sau drift chứng tỏ ngưỡng validation không còn phù hợp. |

### 6.3. Mô tả 5 Tab chức năng

- **Tab 1 — Transaction Explorer (tương tác trực tiếp):**
  - Chọn mô hình chấm điểm (`Baseline XGBoost`, `Best Tabular`, `Best Hybrid`, `Best GNN`, hoặc `Streaming S2/S3` trên tập test) và kéo thanh trượt `Timestep (1–49)` để xem thống kê tổng quan (tổng node, số có nhãn, số illicit thật, số cảnh báo `p >= 0.5`) và bảng `Top-N` giao dịch có xác suất cao nhất.
  - Chọn một giao dịch cụ thể và bán kính `1-hop` hoặc `2-hop` để hiển thị đồng thời: (1) **Ego Subgraph** tương tác quanh giao dịch (đỏ = Illicit, xanh lá = Licit, xám = Unknown, viền vàng = node đang chọn) và (2) biểu đồ **Local TreeSHAP** (Top-15 đặc trưng ảnh hưởng mạnh nhất tới giao dịch đó).
- **Tab 2 — Bài 1: Graph EDA:**
  - Hiển thị biểu đồ số node/cạnh, tỷ lệ nhãn theo 49 timestep, boxplot so sánh cấu trúc Licit vs Illicit, homophily, minh họa subgraph chuỗi giao dịch, cùng bảng kiểm định Mann–Whitney U (`graph_structural_class_comparison.csv`) và tần suất motif (`graph_motif_by_class.csv`).
- **Tab 3 — Bài 2: Tabular / GNN / Hybrid & SHAP:**
  - Hiển thị bảng xếp hạng tổng hợp `master_model_comparison.csv`, bảng chi tiết từng nhóm mô hình (`Tabular`, `GNN`, `Hybrid`, `Unsupervised`), kết quả ablation bổ sung `2-hop + DeepWalk/SVD`, và các biểu đồ giải thích (`SHAP Summary`, phân tích lỗi `False Negative`, `GNN Over-smoothing 1–4 lớp`, `GNNExplainer`).
- **Tab 4 — Bài 3: Concept Drift & Streaming:**
  - Hiển thị biểu đồ suy giảm hiệu năng với điểm sụp tự phát hiện `t=43`, `PSI Heatmap`, phân phối điểm số theo thời gian, đường `F1` của 5 chiến lược `S1–S5`, bảng tổng hợp chi phí retrain và bảng ablation độ trễ nhãn (`delay = 1, 2`).
- **Tab 5 — Bài 4: Cost-Sensitive Threshold (tương tác trực tiếp):**
  - Chọn mô hình và kéo thanh trượt tỷ lệ chi phí `C_FN / C_FP` (`1, 5, 10, 20, 50, 100`). Hệ thống tính trực tiếp ngưỡng tối ưu trên tập Validation (`29–34`), sau đó áp sang tập Test trước drift (`35–42`) và sau drift (`43–49`) để so sánh Recall, số cảnh báo phải điều tra và `Cost / Illicit`.

### 6.4. Luồng kiểm tra nhanh Demo

1. Tại **Tab 1**, chọn `Best Tabular (P2)` ở `timestep = 42` (trước drift): quan sát phần lớn giao dịch trong Top-20 là `Illicit`, chọn 1 giao dịch để xem Ego Subgraph và Local TreeSHAP.
2. Tại **Tab 1**, chuyển sang `timestep = 49` (sau drift): so sánh `Baseline XGBoost (P0)` (mô hình tĩnh suy giảm mạnh) với `Streaming S2 Window-5 (P4, test only)` (phục hồi khả năng phát hiện).
3. Tại **Tab 3** và **Tab 4**: đối chiếu bảng `master_model_comparison.csv`, kết quả `2-hop + DeepWalk/SVD`, điểm sụp `t=43`, và tác động của `delay = 1, 2`.
4. Tại **Tab 5**: kéo `C_FN / C_FP` từ `10` lên `100` trên `Baseline XGBoost (P0)` để quan sát mức tăng của `Cost / Illicit` sau drift (`7.55 -> 81.04`).

## 7. Kết quả chính (Test Timesteps 35–49)

| Mô hình | Họ mô hình | Test PR-AUC | Test F1 | Pre-drift F1 (35–42) | Post-drift F1 (43–49) |
|---|---|---:|---:|---:|---:|
| **S2 Sliding Window (k=5)** | Streaming (Adaptive) | **0.9048** | **0.8576** | **0.9029** | **0.5277** |
| **Baseline XGBoost (`full165`, P0)** | Tabular (Baseline) | 0.7860 | 0.7598 | 0.8690 | 0.0446 |
| **RandomForest (`full165`, P2)** | Tabular (Tuned) | 0.7858 | 0.8008 | 0.8987 | 0.0278 |
| **Hybrid XGB + GNN (`full165+gnn`)** | Hybrid | 0.7690 | 0.7153 | 0.8344 | 0.0191 |
| **GraphSAGE (P3, best run)** | GNN | 0.5764 | 0.4127 | 0.5594 | 0.0232 |
| **Isolation Forest (P0)** | Unsupervised | 0.2465 | 0.3079 | 0.4443 | 0.0180 |
| **Autoencoder (P0)** | Unsupervised | 0.1231 | 0.1921 | 0.2784 | 0.0116 |
| **Local Outlier Factor (P0)** | Unsupervised | 0.0495 | 0.0750 | 0.0898 | 0.0445 |

**Tóm tắt phát hiện chính:**
- **Cấu trúc đồ thị (RQ1):** Có tín hiệu phân biệt có ý nghĩa thống kê (`one_in_one_out_chain`: 14.15% ở illicit vs 11.09% ở licit; homophily enrichment > 1 ở nhiều snapshot), nhưng effect size ở mức nhỏ đến trung bình.
- **So sánh mô hình (RQ2):** Cây quyết định trên `full165` vượt GNN thuần vì 72 đặc trưng tổng hợp 1-hop sẵn có đóng góp 38.0% tổng `|SHAP|`. Bổ sung `graph(P1) + 2-hop + snapshot DeepWalk/SVD` (`src/p2_tabular_hybrid/graph_features_extra.py`) nâng `local93` từ `0.7511` lên `0.7724` và nâng `full165` lên `0.7942 ± 0.0007`.
- **Concept drift (RQ3):** Mọi mô hình tĩnh sụp đổ từ `timestep 43`. `S2 Sliding Window (k=5)` đạt kết quả cao nhất (Bootstrap `p = 0.002` so với `S1`), nhưng nếu nhãn đến trễ 1–2 timestep thì `post_drift_f1` giảm xuống `0.086–0.101`.
- **Chi phí nghiệp vụ (RQ4):** Ngưỡng tối ưu trên validation không chuyển tốt qua drift; cần kết hợp cập nhật mô hình và hiệu chỉnh ngưỡng định kỳ.

Chi tiết đầy đủ xem tại [`report/final_report.md`](report/final_report.md), [`report/Bao_cao_Do_an_Elliptic_AML.docx`](report/Bao_cao_Do_an_Elliptic_AML.docx), và [`report/Slide_Thuyet_trinh_Elliptic_AML.pptx`](report/Slide_Thuyet_trinh_Elliptic_AML.pptx).

## 8. Hạn chế & Tài liệu tham khảo

- **Hạn chế:** Mỗi node đại diện cho một giao dịch chứ không phải địa chỉ ví (cần Elliptic++ để phân tích chuỗi ví); giả thuyết đóng cửa thị trường chợ đen quanh timestep 43 lấy từ tài liệu gốc, không chứng minh trực tiếp từ dữ liệu; hiệu năng của Sliding Window phụ thuộc vào tốc độ có nhãn mới; các timestep 45–46 có rất ít mẫu illicit (5 và 2 mẫu).
- **Tham khảo:** Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*. KDD Workshop on Anomaly Detection in Finance.
