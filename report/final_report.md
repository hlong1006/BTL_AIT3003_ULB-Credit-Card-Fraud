# Báo cáo Tổng hợp Đồ án: Phát hiện Rửa tiền trên Đồ thị Giao dịch Bitcoin Động (Elliptic)

> **Môn học:** AIT3003 — Mining Graph Data, Outlier Detection, Advanced Classification, Mining Data Streams, Social Network Analysis.
> **Tất cả số liệu trong báo cáo này được sinh trực tiếp từ thực nghiệm trên tập dữ liệu Elliptic theo đúng nguyên tắc chia theo thời gian (temporal split), không rò rỉ dữ liệu và báo cáo trung thực mọi kết quả.**

---

## 1. Giới thiệu & Câu hỏi nghiên cứu

Phát hiện giao dịch rửa tiền (Anti-Money Laundering — AML) trên mạng lưới Bitcoin đối mặt với 4 thách thức đồng thời: (1) cấu trúc đồ thị dòng tiền phức tạp, (2) nhãn khan hiếm (~77% không có nhãn) và lệch lớp nghiêm trọng (~9.8% illicit trong số có nhãn), (3) phân phối dữ liệu thay đổi mạnh theo thời gian (concept drift), và (4) chi phí nghiệp vụ bất đối xứng giữa bỏ sót giao dịch phi pháp (FN) và cảnh báo nhầm (FP).

Đồ án trả lời 4 câu hỏi nghiên cứu (RQ1–RQ4):
1. **RQ1 (Graph EDA — P1):** Giao dịch illicit khác licit ở điểm nào về cấu trúc đồ thị?
2. **RQ2 (Phân loại node — P0, P2, P3):** GNN, feature cấu trúc và mô hình hybrid có hơn mô hình cây trên feature gốc không?
3. **RQ3 (Drift & Streaming — P4):** Mô hình suy giảm thế nào khi dữ liệu trôi (sau timestep ~43), và chiến lược cập nhật nào bền nhất?
4. **RQ4 (Chi phí nghiệp vụ — P0, P4):** Với chi phí nghiệp vụ cụ thể, nên chọn ngưỡng nào và ngưỡng đó có bền qua drift không?

---

## 2. Dữ liệu & Nguyên tắc thực nghiệm

- **Dataset:** Elliptic Bitcoin Dataset gồm **203,769 node** (mỗi node là một *giao dịch*, không phải ví), **234,355 cạnh có hướng**, trải dài **49 timestep** (49 snapshot rời nhau, mỗi bước cách nhau ~2 tuần).
- **Đặc trưng:** **165 feature** ẩn danh (93 cục bộ + 72 tổng hợp láng giềng 1-hop). Cột `timestep` được tách riêng, **tuyệt đối không dùng làm feature dự đoán**.
- **Nhãn:** 4,545 illicit (`1`), 42,019 licit (`0`), 157,205 unknown (`-1`). Node `unknown` được giữ trong đồ thị cho message passing nhưng **không tính loss và không tính metric**.
- **Chia theo thời gian (Temporal Split):**
  - Train: timesteps **1–28**
  - Validation: timesteps **29–34** (dùng cho early stopping, chọn hyperparameter và chọn ngưỡng)
  - Test: timesteps **35–49** (chỉ dùng để đánh giá cuối cùng)

---

## 3. Thực nghiệm & Kết quả (E1–E7)

### E1. Graph EDA & Tín hiệu cấu trúc (Bài toán 1 — P1)

Dựng 49 snapshot có hướng bằng NetworkX và trích xuất 11 đặc trưng cấu trúc (`outputs/tables/graph_features.parquet`):
- **So sánh Licit vs Illicit (Mann-Whitney U + Rank-Biserial effect size):**
  - `pagerank`: median illicit `1.34e-4` > licit `1.18e-4` ($p = 3.7 \times 10^{-37}$, effect size $r = +0.115$).
  - `core_number`: illicit có k-core thấp hơn licit ($p = 1.3 \times 10^{-119}$, $r = -0.173$).
  - `clustering`: hiệu ứng nhỏ ($r = -0.034$).
- **Motif dòng tiền (lưu ý: chuỗi giao dịch, không phải chuỗi ví):**
  - `one_in_one_out_chain` (chuỗi giao dịch kiểu peeling): **14.15%** ở illicit cao hơn **11.09%** ở licit.
  - Ngược lại, `fan_out` (**6.71%** vs **23.32%**), `fan_in` (**3.85%** vs **20.07%**) và `triangle` (**0.57%** vs **3.99%**) xuất hiện nhiều hơn ở giao dịch licit (sàn/dịch vụ gom & phát tiền). `directed_cycle` = **0%** do đồ thị dòng giao dịch trong snapshot là DAG.
- **Homophily:** Ở nhiều timestep (ví dụ t=4, 10, 23, 24, 31, 43, 47), tỷ lệ cạnh `illicit–illicit` cao hơn nhiều lần kỳ vọng ngẫu nhiên (enrichment 3x–32x).
- **Trả lời RQ1:** Cấu trúc đồ thị **có tín hiệu phân biệt có ý nghĩa thống kê** (đặc biệt ở motif chuỗi 1-vào-1-ra, fan-in/out và homophily cục bộ), tuy nhiên effect size ở mức nhỏ–trung bình.

---

### E2–E5. Phân loại Node: Tabular vs GNN vs Hybrid vs Unsupervised (Bài toán 2 — P0, P2, P3)

#### Bảng tổng hợp toàn bộ các họ mô hình (Test Timesteps 35–49)

| Mô hình | Họ mô hình | Test PR-AUC | Test F1 | Pre-drift F1 (35–42) | Post-drift F1 (43–49) |
|---|---|---:|---:|---:|---:|
| **S2 Sliding Window (k=5)** | Streaming (Adaptive) | **0.9048** | **0.8576** | **0.9029** | **0.5277** |
| **RandomForest (`full165`, P2)** | Tabular (Tuned) | 0.7858 | 0.8008 | 0.8987 | 0.0278 |
| **Baseline XGBoost (`full165`, P0)** | Tabular (Baseline) | 0.7860 | 0.7598 | 0.8690 | 0.0446 |
| **Hybrid XGB + GNN (`full165+gnn`, P2+P3)** | Hybrid | 0.7690 | 0.7153 | 0.8344 | 0.0191 |
| **GraphSAGE (P3, best run)** | GNN | 0.5764 *(multi-seed: 0.646±0.013)* | 0.4127 | 0.5594 | 0.0232 |
| **Isolation Forest (P0)** | Unsupervised | 0.2465 | 0.3079 | 0.4443 | 0.0180 |
| **Autoencoder (P0)** | Unsupervised | 0.1231 | 0.1921 | 0.2784 | 0.0116 |
| **Local Outlier Factor (P0)** | Unsupervised | 0.0495 | 0.0750 | 0.0898 | 0.0445 |

*(Nguồn: `outputs/tables/master_model_comparison.csv`, `tabular_benchmark.csv`, `gnn_benchmark.csv`, `hybrid_benchmark.csv`, `p2_extra_graph_features_benchmark.csv`, `unsupervised_results.csv`)*

#### Kiểm chứng giả thuyết & Trả lời RQ2:
1. **Mô hình cây trên 165 feature vượt trội GNN thuần** (PR-AUC ~0.786 vs GraphSAGE ~0.646, GCN ~0.404, GAT ~0.195).
2. **Kiểm chứng nguyên nhân qua `local93` vs `full165`, 2-hop, DeepWalk/SVD và SHAP:**
   - Thêm 72 feature tổng hợp láng giềng 1-hop đẩy XGBoost Test PR-AUC từ **0.7511** (`local93`) lên **0.7853** (`full165`).
   - TreeSHAP trên `full165` cho thấy 72 feature tổng hợp chiếm **38.0%** tổng độ quan trọng `|SHAP|` (local chiếm **62.0%**). Điều này xác nhận 72 feature tổng hợp đã thực hiện sẵn phần lớn vai trò message passing 1-hop.
   - Bổ sung Bước 6 (`src/graph_features_extra.py`): thêm feature cấu trúc P1 (`local93+graph`: PR-AUC **0.7698**), tổng hợp láng giềng 2-hop (`local93+2hop`: PR-AUC **0.7688**, F1 **0.7008**), hoặc embedding DeepWalk/NetMF SVD theo từng snapshot (`local93+deepwalk_emb`: PR-AUC **0.7675**) đều cải thiện rõ rệt so với `local93` (**0.7511**). Khi kết hợp cả 3 (`local93+graph+2hop+deepwalk`), PR-AUC đạt **0.7724**, và khi ghép thêm vào `full165` (`full165+graph+2hop+deepwalk`, 225 chiều), Test PR-AUC đạt **0.7942 ± 0.0007**, vượt qua `full165` thuần (**0.7853 ± 0.0031**).
3. **Kiểm chứng Over-smoothing trên GNN (1–4 lớp):**
   - Với **VanillaGCN** và **Skip-GCN**, Test PR-AUC đạt đỉnh ở **2 lớp** (0.272 và 0.421) rồi giảm rõ rệt ở 3–4 lớp (còn 0.199 và 0.316) $\to$ có dấu hiệu over-smoothing.
   - Với **GraphSAGE**, Test PR-AUC tăng tới **3 lớp** (**0.640**, F1 **0.422**) rồi mới giảm ở 4 lớp (0.584).
4. **Hybrid (XGB + GNN embedding) không thắng Tabular thuần:** Dưới cả 2 giao thức đánh giá — Protocol A chuẩn (PR-AUC 0.7676 vs 0.7853) và Protocol B *clean-fit* chống rò rỉ embedding trên ts 29–32 (PR-AUC 0.7665 vs 0.7823) — việc ghép embedding GNN 128 chiều không cải thiện được chất lượng trên tập test do embedding đã overfit nhẹ theo phân phối giai đoạn train.
5. **Unsupervised (Isolation Forest / Autoencoder / LOF):** Không dùng nhãn chỉ đạt PR-AUC 0.050–0.247 (Isolation Forest cao nhất **0.2465**, Autoencoder **0.1231**, LOF **0.0495**), kém xa supervised, xác nhận tín hiệu nhãn là thiết yếu cho bài toán AML này.

---

### E6. Concept Drift & Chiến lược Streaming (Bài toán 3 — P4)

- **Điểm sụp tự phát hiện từ dữ liệu:** **Timestep 43** (rolling F1 giảm từ 0.805 $\to$ 0.084; PR-AUC gộp rơi từ **0.911** xuống **0.043**).
- **Bằng chứng Drift:**
  - 23–59/165 feature có PSI > 0.25 và 76–98% feature có KS $p < 0.01$ ngay từ t=35 $\to$ cú sụp tại t=43 là **concept drift** (thay đổi quan hệ feature $\to$ nhãn) cộng hưởng với prior shift, không chỉ là feature drift biên.
  - Kết quả null: giả thuyết *variance collapse* diện rộng bị bác bỏ (chỉ 0–4.2% feature bị giảm std xuống dưới 10%).
- **So sánh 5 chiến lược Streaming (Test 35–49):**
  - **S2 Sliding Window ($k=5$)** tốt nhất: Test F1 = **0.858** (3 seed: `0.860 ± 0.003`), Post-drift F1 = **0.528** (`0.566 ± 0.038`), vượt trội S1 có ý nghĩa thống kê (Bootstrap 95% CI: `[+0.081, +0.115]`, $p = 0.002$).
  - **S3 ADWIN**: Test F1 = **0.805**, Post-drift F1 = **0.438**, chỉ retrain 2 lần (chi phí tính toán thấp).
  - **S5 Chỉnh ngưỡng**: miễn phí tính toán, Post-drift F1 = **0.236** (so với 0.045 của S1).
  - **S4 Online (River ARF / Hoeffding Tree)**: chưa cạnh tranh khi dùng tham số mặc định (F1 = 0.688 và 0.127).
- **Tác động của độ trễ nhãn (Label Delay):** Nếu nhãn đến trễ 1–2 timestep, Post-drift F1 của S2 rơi từ **0.528** xuống chỉ còn **0.086–0.101**.
- **Trả lời RQ3:** Mọi mô hình tĩnh (P0 XGB, P2 RF, P2 Hybrid, P3 GNN) đều sụp đổ gần như hoàn toàn sau t=43 (Post-drift F1 chỉ còn 0.019–0.045). **Sliding window retraining (S2)** là chiến lược bền nhất *khi có nhãn nhanh*; trong thực tế nhãn đến trễ, cần kết hợp **recalibrate ngưỡng (S5)** và giám sát score drift.

---

### E7. Tối ưu Ngưỡng theo Chi phí Nghiệp vụ (Bài toán 4 — P0 & P4)

Với hàm chi phí $\text{Cost} = C_{FN} \times FN + C_{FP} \times FP$ ($C_{FP}=1$):
- Ở $C_{FN}/C_{FP} = 10$, ngưỡng tối ưu trên validation của S1 tĩnh chỉ bắt được **5.9%** giao dịch illicit sau drift (chi phí/illicit tăng từ **1.61** lên **11.22**); trong khi S2 giữ được recall **61.5%** với chi phí/illicit **4.14**.
- Ở $C_{FN}/C_{FP} = 100$, chi phí/illicit của S1 tĩnh tăng vọt hơn 10 lần từ **7.55** lên **81.04** (recall sau drift chỉ 27.8%). Đáng chú ý, ở tỷ lệ phạt rất cao này, xác suất mềm hơn của **GraphSAGE (P3)** và **RandomForest (P2)** đạt recall sau drift cao hơn (89.9% và 69.2%) với chi phí/illicit thấp hơn XGBoost tĩnh (31.97 và 46.69).
- **Trả lời RQ4:** Không dùng ngưỡng cố định 0.5 và **không thể giữ nguyên ngưỡng validation sau drift**. Tổ chức cần kết hợp cập nhật mô hình định kỳ và hiệu chỉnh ngưỡng theo ngân sách điều tra cảnh báo.

---

## 4. Hạn chế & Hướng phát triển

1. **Đơn vị phân tích là giao dịch, không phải ví:** Các kết luận về chuỗi dòng tiền là *chuỗi giao dịch*; cần tập dữ liệu Elliptic++ để phân tích ở cấp độ ví thật.
2. **Nguyên nhân drift là giả thuyết tài liệu:** Mốc đóng cửa thị trường chợ đen quanh timestep 43 được tham chiếu từ Weber et al. (2019); bản thân dataset không chứa nhãn sự kiện để chứng minh nhân quả.
3. **Độ trễ nhãn thực tế:** Hiệu quả cao của Sliding Window (S2) là cận trên lạc quan; thực tế AML nhãn đến chậm làm giảm đáng kể lợi thế retrain.
4. **Suy giảm mẫu ở t=45, 46:** Hai timestep này chỉ có 5 và 2 mẫu illicit nên metric từng bước nhiễu cao.
