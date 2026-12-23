# Phát hiện Rửa tiền trên Đồ thị Giao dịch Bitcoin (Elliptic)

Đồ án môn học **AIT3003** nghiên cứu bài toán phát hiện giao dịch phi pháp (*illicit*) trên đồ thị giao dịch Bitcoin theo thời gian. Hệ thống giải quyết đồng thời bốn vấn đề cốt lõi: cấu trúc đồ thị dòng tiền, phân loại mất cân bằng bán giám sát, dịch chuyển phân phối (*concept drift*) và tối ưu ngưỡng cảnh báo theo chi phí nghiệp vụ.

## 1. Tập dữ liệu và Nguyên tắc thực nghiệm

- **Nguồn dữ liệu:** [Elliptic Bitcoin Dataset (Kaggle)](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) — đặt 3 file CSV gốc (`elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv`) vào `data/raw/`.
- **Quy mô:** 203,769 giao dịch (node), 234,355 dòng tiền có hướng (cạnh) trải dài trên 49 mốc thời gian rời nhau (~2 tuần/mốc).
- **Đặc trưng:** 165 đặc trưng ẩn danh gồm 93 đặc trưng cục bộ và 72 đặc trưng tổng hợp từ láng giềng 1-hop. Cột `timestep` được tách riêng, không đưa vào làm đầu vào mô hình.
- **Nhãn:** 4,545 phi pháp (`Illicit`), 42,019 hợp pháp (`Licit`) và 157,205 chưa gán nhãn (`Unknown`, ~77.2%). Trong nhóm có nhãn, tỷ lệ `Illicit` chỉ khoảng 9.8%.
- **Chia tập theo thời gian (Temporal Split):**
  - `Train`: mốc `1–28`
  - `Validation`: mốc `29–34` (tinh chỉnh siêu tham số, early stopping, chọn ngưỡng)
  - `Test`: mốc `35–49` (đánh giá cuối cùng; điểm sụp concept drift tại mốc `43`)
- **Nguyên tắc chống rò rỉ:** Không dùng random split; các bước chuẩn hóa và chọn ngưỡng chỉ fit trên tập Train/Validation; node `Unknown` vẫn giữ trong đồ thị cho message passing nhưng không tính vào loss và metric. Không dùng Accuracy làm thước đo chính; đánh giá bằng **PR-AUC**, **Precision**, **Recall** và **F1** của lớp `Illicit`.

## 2. Cấu trúc thư mục

Repository chỉ lưu mã nguồn và notebook; các thư mục `data/`, `outputs/` và `report/` được bỏ qua trong `.gitignore`.

```text
├── app/
│   └── streamlit_app.py              # Ứng dụng web demo tương tác (5 tab)
├── configs/
│   └── config.py                     # Cấu hình đường dẫn, random seed và mốc chia thời gian
├── notebooks/
│   ├── 01_p0_basic_eda.ipynb         # Thống kê mô tả dữ liệu cơ bản
│   ├── 02_p1_graph_eda.ipynb         # Phân tích cấu trúc đồ thị, motif, homophily và PyVis
│   ├── 03_p3_gnn_benchmark.ipynb     # Huấn luyện và so sánh các kiến trúc GNN
│   └── 04_p4_concept_drift_streaming.ipynb  # Phân tích Concept Drift và Streaming
├── src/
│   ├── p0_data_cost/                 # Tiền xử lý, baseline (XGBoost, IF, AE, LOF) và tối ưu chi phí
│   ├── p2_tabular_hybrid/            # Tabular, đặc trưng 2-hop/DeepWalk, Hybrid và TreeSHAP
│   ├── p3_gnn/                       # GCN, Skip-GCN, GraphSAGE, GAT, over-smoothing, GNNExplainer
│   ├── p4_drift_streaming/           # Đo PSI/KS, phát hiện điểm sụp, chiến lược S1–S5, độ trễ nhãn
│   └── integration/                  # Tổng hợp bảng so sánh liên mô hình và xuất báo cáo
├── tests/                            # Kiểm thử tự động toàn vẹn dữ liệu, mô hình và giao diện
└── requirements.txt
```

## 3. Cài đặt và Chạy thực nghiệm

Yêu cầu **Python 3.10+**.

```bash
pip install -r requirements.txt
```

### Tái tạo pipeline từ dữ liệu gốc

```bash
# 1. Tiền xử lý dữ liệu và chạy baseline + tối ưu chi phí
python -m src.p0_data_cost.data
python -m src.p0_data_cost.baseline_xgb
python -m src.p0_data_cost.unsupervised
python -m src.p0_data_cost.autoencoder
python -m src.p0_data_cost.lof_baseline
python -m src.p0_data_cost.compare_baselines
python -m src.p0_data_cost.cost

# 2. Phân tích đồ thị và xuất đặc trưng cấu trúc (chạy notebooks/02_p1_graph_eda.ipynb)

# 3. Huấn luyện GNN, kiểm chứng over-smoothing và GNNExplainer
python -m src.p3_gnn.train_gnn
python -m src.p3_gnn.gnn_depth_experiment
python -m src.p3_gnn.explain_gnn

# 4. Mô hình Tabular, đặc trưng 2-hop/DeepWalk, Hybrid và TreeSHAP
python -m src.p2_tabular_hybrid.run_all
python -m src.p2_tabular_hybrid.graph_features_extra

# 5. Concept Drift và 5 chiến lược Streaming (S1–S5)
python -m src.p4_drift_streaming.pipeline

# 6. Tổng hợp so sánh liên mô hình
python -m src.integration.cross_model_evaluation
```

### Chạy kiểm thử tự động

```bash
python -m pytest tests/ -v
```

## 4. Ứng dụng Demo (Streamlit)

Khởi chạy giao diện web trực tiếp trên các mô hình và kết quả đã tính sẵn:

```bash
python -m streamlit run app/streamlit_app.py
```

Ứng dụng chạy tại `http://localhost:8501` gồm 5 tab:

1. **Điều tra giao dịch:** Chọn mô hình chấm điểm và kéo mốc thời gian `1–49` để xem danh sách Top-N giao dịch nghi vấn nhất (có tùy chọn ẩn `Unknown`). Bấm chọn một giao dịch bất kỳ để xem trực tiếp mạng lưới dòng tiền xung quanh (`1-hop`/`2-hop`) và biểu đồ giải thích **TreeSHAP**.
2. **Phân tích đồ thị (EDA):** Biểu đồ quy mô mạng theo thời gian, kiểm định thống kê cấu trúc (Mann–Whitney U), homophily và tần suất các motif dòng tiền.
3. **So sánh mô hình & Giải thích:** Biểu đồ và bảng xếp hạng các họ mô hình (Tabular, GNN, Hybrid, Không giám sát, Streaming), thử nghiệm bổ sung đặc trưng `2-hop + DeepWalk`, biểu đồ SHAP, GNN Over-smoothing và phân tích lỗi bỏ sót.
4. **Concept Drift & Streaming:** Điểm sụp hiệu năng tại mốc `43`, bản đồ nhiệt dịch chuyển đặc trưng (PSI), so sánh 5 chiến lược thích ứng `S1–S5` và mô phỏng độ trễ nhãn `1–2` mốc thời gian.
5. **Tối ưu ngưỡng chi phí:** Điều chỉnh tỷ lệ chi phí phạt bỏ sót / báo nhầm (`C_FN / C_FP` từ `1` đến `100`) để tính trực tiếp ngưỡng tối ưu trên tập Validation và so sánh chi phí trước/sau Drift.

## 5. Kết quả chính (Test 35–49)

| Mô hình | Nhóm | PR-AUC | F1 | F1 trước Drift (35–42) | F1 sau Drift (43–49) |
|---|---|---:|---:|---:|---:|
| **Streaming: Cửa sổ trượt (k=5)** | Thích ứng | **0.9048** | **0.8576** | **0.9029** | **0.5277** |
| **XGBoost cơ bản (165 đặc trưng)** | Dữ liệu bảng | 0.7860 | 0.7598 | 0.8690 | 0.0446 |
| **Random Forest tối ưu** | Dữ liệu bảng | 0.7858 | 0.8008 | 0.8987 | 0.0278 |
| **Hybrid (XGBoost + GNN)** | Mô hình lai | 0.7690 | 0.7153 | 0.8344 | 0.0191 |
| **GraphSAGE** | Mạng đồ thị (GNN) | 0.5764 | 0.4127 | 0.5594 | 0.0232 |
| **Isolation Forest** | Không giám sát | 0.2465 | 0.3079 | 0.4443 | 0.0180 |
| **Autoencoder** | Không giám sát | 0.1231 | 0.1921 | 0.2784 | 0.0116 |
| **Local Outlier Factor** | Không giám sát | 0.0495 | 0.0750 | 0.0898 | 0.0445 |

**Phát hiện nổi bật:**
- **Tín hiệu cấu trúc đồ thị:** Chuỗi giao dịch 1-vào-1-ra xuất hiện cao hơn ở lớp phi pháp (`14.15%` so với `11.09%`) cùng mức độ liên kết cùng lớp (homophily) cao hơn ngẫu nhiên. Khi bổ sung đặc trưng `2-hop + DeepWalk/SVD`, XGBoost trên 93 đặc trưng cục bộ tăng PR-AUC từ `0.7511` lên `0.7724`, còn trên 165 đặc trưng đạt `0.7942 ± 0.0007`.
- **Vì sao mô hình cây vượt GNN thuần:** Phân tích TreeSHAP cho thấy 72 đặc trưng tổng hợp 1-hop có sẵn trong bộ dữ liệu đã đóng góp `38.0%` tổng mức độ quan trọng, thực hiện sẵn vai trò gom thông tin láng giềng của một lớp GNN.
- **Tác động của Concept Drift:** Mọi mô hình tĩnh đều sụp đổ từ mốc `43` (F1 sau drift chỉ còn `0.02–0.04`). Cập nhật theo cửa sổ trượt `k=5` phục hồi F1 lên `0.5277` (ADWIN đạt `0.4377` với chỉ 2 lần huấn luyện lại), tuy nhiên hiệu quả giảm mạnh xuống `0.086–0.101` nếu nhãn ngoài thực tế đến chậm `1–2` mốc thời gian.
- **Chi phí nghiệp vụ:** Ngưỡng tối ưu trên tập Validation không giữ được hiệu quả sau drift; cần kết hợp cập nhật mô hình định kỳ cùng điều chỉnh ngưỡng theo tỷ lệ `C_FN / C_FP`.

## 6. Hạn chế và Tài liệu tham khảo

- **Hạn chế:** Dữ liệu biểu diễn ở mức *giao dịch* chứ chưa theo *địa chỉ ví*; tốc độ phục hồi của chiến lược streaming phụ thuộc chặt chẽ vào độ trễ gắn nhãn trong thực tế; một số mốc thời gian sau drift (`45–46`) có rất ít mẫu phi pháp (5 và 2 mẫu).
- **Tham khảo:** Weber et al. (2019), *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*, KDD Workshop on Anomaly Detection in Finance.
