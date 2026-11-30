# P4 — Concept drift & streaming: kết quả và cách đọc

Tất cả số liệu dưới đây được sinh tự động bởi `python -m src.p4_pipeline`
trên artifact P0 (`processed_data.npz` + `baseline_xgb_probs.npy`).
Không có con số nào được viết trước.

---

## 0. TL;DR

- **Drift có thật và rất mạnh.** Thuật toán tự tìm ra điểm sụp tại
  **timestep 43**: F1 trung bình cửa sổ 3 bước giảm từ **0.805 → 0.084**
  (giảm 0.722). PR-AUC gộp trước drift (35–42) là **0.911**, sau drift
  (43–49) còn **0.043**.
- **Không phải chỉ do tỷ lệ lớp thay đổi.** Tỷ lệ illicit giảm từ 11.1%
  (t=42) xuống 1.75% (t=43), nhưng đến t=49 tỷ lệ đã hồi lên 11.8% mà
  AP/prevalence vẫn chỉ 1.92 (trước drift là 7.99–9.95). Tức là **chất
  lượng xếp hạng** suy giảm thật, không chỉ prior shift.
- **Feature drift xuất hiện ngay từ t=35, không đợi t=43.** 23–59/165
  feature có PSI > 0.25 ở mọi timestep test; 76–98% feature có KS
  p < 0.01. Vì vậy không thể giải thích cú sụp t=43 chỉ bằng drift biên
  của feature — phải là drift trong quan hệ feature → nhãn.
- **Retrain theo cửa sổ trượt là chiến lược bền nhất.** S2 (k=5) đạt
  F1 test **0.858** và F1 sau drift **0.528** (qua 3 seed:
  0.860 ± 0.003 và 0.566 ± 0.038), so với S1 tĩnh 0.760 / 0.045.
- **Nhưng lợi ích phụ thuộc vào độ trễ nhãn.** Chỉ cần nhãn đến chậm
  1 timestep, F1 sau drift của S2 rơi từ 0.528 xuống **0.086**; chậm 2
  timestep còn **0.101**. Đây là cảnh báo thực tế quan trọng nhất của P4.
- **ADWIN trên error-rate bỏ lỡ cú sụp** (chỉ bắt 2 lần, không lần nào
  quanh t=43) vì lớp illicit quá hiếm. ADWIN trên phân phối score bắt
  drift thường xuyên hơn (10 lần) nhưng chất lượng sau drift chỉ 0.120.
- **Chỉnh ngưỡng (S5) giúp một phần**: F1 sau drift 0.236 so với 0.045
  của S1. Ngưỡng tối ưu trên validation không chuyển được sang test:
  chi phí/illicit của S1 ở tỷ lệ C_FN/C_FP=100 tăng từ **7.55** (trước
  drift) lên **81.04** (sau drift).

---

## 1. P4 có phụ thuộc P1/P2/P3 không?

**Không, gần như độc lập.** P0 đã giao đủ:

| Thứ cần | P0 đã có | P4 dùng để làm gì |
|---|---|---|
| `processed_data.npz` (X, y, timestep, masks, edge_index) | Có | Toàn bộ phân tích drift và retrain |
| `baseline_xgb_probs.npy` shape `(203769,)` | Có | S1, S5, per-timestep metrics, cost |
| `metrics.py` | Có | Chuẩn metric thống nhất |

Các phần **không cần** P1/P2/P3:

- PSI/KS trên feature, score PSI, PCA, variance collapse.
- Metric từng timestep, tìm change point.
- S1 (tĩnh), S2 (sliding window), S3 (ADWIN/Page-Hinkley), S4 (river),
  S5 (threshold-only), toàn bộ ablation và seed robustness.
- Tối ưu ngưỡng theo chi phí và kiểm tra độ bền ngưỡng trước/sau drift.

Các phần **sẽ thay số khi P1/P2/P3 giao file**:

| File dự kiến | Thay vào đâu | Cách chạy |
|---|---|---|
| `best_tabular_probs.npy` (P2) | `--probs` | `python -m src.p4_pipeline --probs outputs/predictions/best_tabular_probs.npy` |
| `best_gnn_probs.npy` (P3) | `--probs` | `python -m src.p4_pipeline --probs outputs/predictions/best_gnn_probs.npy` |
| `graph_features.parquet` (P1) | Chưa cần cho P4 | P4 đo drift trên 165 feature gốc; có thể bổ sung sau |

**Hợp đồng bắt buộc cho file xác suất:** shape `(203769,)`, đúng thứ tự
node của `processed_data.npz`, giá trị trong `[0, 1]`, không NaN. Nếu file
chỉ có xác suất cho node có nhãn thì không dùng được cho S1/S5 vì P4 cần
score của toàn bộ node (kể cả unknown) để đo score drift.

**Điều P4 không làm thay P2/P3:** P4 không so sánh kiến trúc GNN với cây.
P4 chỉ trả lời "mô hình đó suy giảm thế nào và chiến lược cập nhật nào bền".
Khi có probs của P2/P3, chạy lại cùng pipeline để có đường F1 và cost
tương ứng; bảng so sánh kiến trúc vẫn do P2/P3 làm.

---

## 2. Cách chạy

```bash
# Toàn bộ P4 trên baseline P0 (khoảng 5-6 phút trên CPU)
python -m src.p4_pipeline

# Chỉ đo drift, không chạy streaming
python -m src.p4_pipeline --drift-only

# Bỏ ablation cho nhanh
python -m src.p4_pipeline --skip-ablations

# Đổi sang mô hình tốt nhất của P2/P3
python -m src.p4_pipeline --probs outputs/predictions/best_tabular_probs.npy

# Số seed cho S2/S3 (mặc định 3)
python -m src.p4_pipeline --multi-seed 5
```

---

## 3. Kết quả drift

### 3.1. Metric từng timestep (threshold 0.5, chỉ node có nhãn)

| t | n nhãn | illicit | illicit rate | F1 | PR-AUC | AP/prev | score PSI | tin cậy |
|---|---|---|---|---|---|---|---|---|
| 35 | 1341 | 182 | 13.6% | 0.956 | 0.986 | 7.26 | 0.087 | có |
| 36 | 1708 | 33 | 1.9% | 0.821 | 0.977 | 50.54 | 0.202 | có |
| 37 | 498 | 40 | 8.0% | 0.697 | 0.827 | 10.30 | 0.292 | có |
| 38 | 756 | 111 | 14.7% | 0.899 | 0.947 | 6.45 | 0.078 | có |
| 39 | 1183 | 81 | 6.9% | 0.897 | 0.945 | 13.81 | 0.162 | có |
| 40 | 1211 | 112 | 9.3% | 0.739 | 0.766 | 8.28 | 0.082 | có |
| 41 | 1132 | 116 | 10.3% | 0.896 | 0.960 | 9.37 | 0.018 | có |
| 42 | 2154 | 239 | 11.1% | 0.842 | 0.887 | 7.99 | 0.053 | có |
| **43** | 1370 | 24 | **1.8%** | **0.000** | 0.074 | 4.24 | 0.275 | có |
| 44 | 1591 | 24 | 1.5% | 0.130 | 0.047 | 3.12 | 0.065 | có |
| 45 | 1221 | 5 | 0.4% | 0.000 | 0.007 | 1.69 | 0.176 | **không** |
| 46 | 712 | 2 | 0.3% | 0.091 | 0.110 | 39.31 | 0.047 | **không** |
| 47 | 846 | 22 | 2.6% | 0.000 | 0.043 | 1.65 | 0.086 | có |
| 48 | 471 | 36 | 7.6% | 0.050 | 0.221 | 2.89 | 0.057 | có |
| 49 | 476 | 56 | 11.8% | 0.029 | 0.226 | 1.92 | 0.051 | có |

Ghi chú:

- t=45 và t=46 chỉ có 5 và 2 illicit → F1/PR-AUC ở hai bước này rất nhiễu,
  không nên dùng để tuyên bố "sụp tại đây". Chúng được đánh dấu
  `reliable = False`.
- `AP/prev` = PR-AUC chia tỷ lệ illicit. Chỉ số này tách chất lượng xếp
  hạng khỏi dịch chuyển tỷ lệ lớp. Ở t=36 tỷ lệ illicit chỉ 1.9% nhưng
  AP/prev = 50.5, tức model vẫn xếp hạng rất tốt. Ở t=43 AP/prev = 4.2
  và t=49 = 1.9 → xếp hạng suy giảm thật.

### 3.2. Feature drift (PSI + KS)

- Mean PSI theo timestep: **0.61 – 0.83**.
- Số feature có PSI > 0.25: **23 – 59 / 165** ở mọi timestep test.
- Tỷ lệ feature có KS p < 0.01: **75.8% – 97.6%**.
- Feature drift mạnh nhất: `agg_43`, `agg_45`, `agg_42`, `agg_07`,
  `agg_09`, `agg_06`, `local_01`. Đa số là feature tổng hợp 1-hop.

Hàm ý: drift biên của feature **đã có từ t=35**, trong khi F1 vẫn 0.84–0.96
đến t=42. Do đó không thể nói "feature drift làm sụp model". Cái sụp ở t=43
là thay đổi quan hệ giữa feature và nhãn (concept drift), cộng với prior
shift mạnh.

### 3.3. Variance collapse — kết quả null

Chỉ **0–7/165 feature (0–4.2%)** có `std_test / std_train < 0.10`; median
tỷ lệ std vẫn 0.74–0.97. Giả thuyết "72 feature tổng hợp bị đóng băng dần"
**không được dữ liệu ủng hộ** ở mức tổng thể. Vẫn có vài feature cụ thể
gần như hằng số ở một số timestep (ví dụ `agg_07` ở t=48), nhưng không
phải hiện tượng diện rộng.

Đây là ví dụ của nguyên tắc "báo số thật dù giả thuyết không đúng".

### 3.4. PCA

Train/validation/test chồng lấn mạnh trong vùng dày; test có thêm vài cụm
ở PC1 ≈ 20–25. PCA toàn cục **không** tách được drift thành một dịch
chuyển đơn giản — phù hợp với kết luận drift mang tính feature-specific.

---

## 4. Kết quả streaming

### 4.1. So sánh chính (pooled test 35–49, seed 42)

| Chiến lược | Cập nhật | F1 | Precision | Recall | F1 trước drift | F1 sau drift | Retrain | Thời gian (s) |
|---|---|---|---|---|---|---|---|---|
| S1 tĩnh | không | 0.760 | 0.813 | 0.713 | 0.869 | 0.045 | 0 | 0 |
| **S2 cửa sổ k=5** | batch | **0.858** | 0.968 | 0.770 | 0.903 | **0.528** | 15 | 37.6 |
| S3 ADWIN | batch | 0.805 | 0.826 | 0.785 | 0.873 | 0.438 | 2 | 4.9 |
| S4 ARF (river) | online | 0.688 | 0.957 | 0.537 | 0.757 | 0.138 | 15 | 11.2 |
| S5 chỉnh ngưỡng | không | 0.765 | 0.806 | 0.729 | 0.872 | 0.236 | 0 | 0 |

Thời gian ở cột cuối **không gồm** lần fit ban đầu trên 1–28 (S2: 6.8 s,
S3: 5.5 s); với S4 là tổng thời gian `learn_one`, không gồm scoring. Nhờ vậy
so sánh chi phí cập nhật giữa các chiến lược mới công bằng.

### 4.2. Seed robustness (3 seed: 42, 43, 44)

| Chiến lược | F1 mean ± std | F1 sau drift mean ± std |
|---|---|---|
| S2 k=5 | 0.8596 ± 0.0033 | 0.5655 ± 0.0378 |
| S3 ADWIN | 0.7959 ± 0.0078 | 0.4282 ± 0.0086 |
| S4 ARF | 0.6639 ± 0.0416 | 0.0533 ± 0.0744 |

S2 ổn định về F1 tổng nhưng F1 sau drift dao động ±0.038 — đủ lớn để phải
báo std, không chỉ một seed. S4 ARF dao động rất mạnh (post-drift 0.053 ±
0.074, có seed về 0.000), nên kết luận "S4 kém" là kết luận về **cấu hình
mặc định**, không phải về toàn bộ họ online learning.

### 4.3. Ablation

| Biến thể | F1 | F1 sau drift | Retrain | Thời gian (s) |
|---|---|---|---|---|
| S2 k=3 | 0.844 | 0.398 | 15 | 30.9 |
| S2 k=5 | 0.858 | 0.528 | 15 | 37.6 |
| S2 k=10 | 0.861 | 0.515 | 15 | 47.4 |
| S2 k=5, delay=1 | 0.803 | 0.086 | 15 | 36.5 |
| S2 k=5, delay=2 | 0.789 | 0.101 | 15 | 36.5 |
| S3 Page-Hinkley | 0.787 | 0.113 | 1 | 2.5 |
| S3 ADWIN trên score (label-free) | 0.812 | 0.120 | 10 | 25.2 |
| S3 ADWIN, delay=1 | 0.777 | 0.242 | 1 | 2.4 |
| S3 ADWIN, delay=2 | 0.770 | 0.242 | 1 | 2.5 |
| S4 Hoeffding Tree | 0.127 | 0.024 | 15 | 0.7 |
| S4 ARF, delay=1 | 0.621 | 0.011 | 15 | 11.1 |
| S4 ARF, delay=2 | 0.622 | 0.022 | 15 | 11.2 |
| S5 delay=2 | 0.775 | 0.035 | 0 | 0 |

Đọc bảng:

- **k=10 không hơn k=5 đáng kể** (0.861 vs 0.858) nhưng đắt hơn ~15%.
  k=3 rẻ hơn nhưng F1 sau drift giảm còn 0.398.
- **Delay nhãn là yếu tố quyết định.** Với delay=1, F1 sau drift còn 0.086;
  lợi ích của S2 gần như biến mất. Nguyên nhân: đỉnh hồi phục ở t=49 dựa
  vào nhãn t=48; nếu nhãn t=48 chưa đến thì model không học được pattern mới.
- **ADWIN trên error-rate không hợp với dữ liệu lệch cực mạnh.** Lỗi tổng
  thể bị chi phối bởi licit, nên thay đổi recall của illicit gần như không
  đủ để vượt ngưỡng. ADWIN trên score nhạy hơn nhưng retrain 10 lần mà
  chất lượng sau drift vẫn thấp.
- **Online learning của river không thắng trên bài toán này** khi chưa tune
  và chưa hiệu chỉnh xác suất: ARF 0.688, Hoeffding Tree 0.127 (gần như
  đoán tất cả là illicit ở ngưỡng chọn trên validation).
- **Khi nhãn trễ, S3 giữ F1 cao hơn S2, nhưng phải đọc kỹ nguyên nhân.**
  S3 ADWIN delay=1–2 giữ F1 sau drift 0.242, trong khi S2 delay=1–2 chỉ còn
  0.086–0.101. Tuy nhiên với delay=1, S3 **không báo sau drift**; con số
  0.242 đến từ lần retrain tình cờ ở t=42 (trước drift). Vì vậy đây là
  "S3 ít bị mất hiệu năng khi nhãn trễ", không phải "S3 phát hiện drift tốt
  hơn" — xem mục 4.4.
- **S4 ARF cũng sụp khi nhãn trễ** (post-drift 0.011–0.022), nên không phải
  phương án thay thế.

### 4.4. Detector bắt drift đúng lúc nào?

`p4_detector_alarms.csv` tách "lần báo đầu tiên" khỏi "lần báo đầu tiên
**sau** change point", để không nhầm false alarm trước drift với detection
đúng.

| Detector | Số lần báo | False alarm trước t=43 | Báo đầu tiên sau t=43 | Trễ |
|---|---|---|---|---|
| S3 ADWIN (error) | 2 | 1 (t=41) | t=49 | 6 |
| S3 Page-Hinkley | 1 | 0 | t=43 | 0 |
| S3 ADWIN (score) | 10 | 6 | t=43 | 0 |
| S3 ADWIN, delay=1 | 1 | 1 (t=42) | không báo | – |
| S3 ADWIN, delay=2 | 1 | 0 | t=43 | 0 |

Đọc bảng: ADWIN trên error-rate **bỏ lỡ onset** (chỉ báo ở t=49, trễ 6
bước) và có 1 false alarm; Page-Hinkley bắt đúng t=43 nhưng chỉ 1 lần;
ADWIN trên score bắt đúng t=43 nhưng báo 10 lần (6 false alarm). Không
detector nào vừa nhạy vừa sạch — đây là trade-off thật, không phải lỗi
cài đặt.

Hệ quả khi đọc kết quả S3: F1 sau drift 0.438 của S3 ADWIN **không** đến
từ việc bắt đúng onset. Nó retrain ở t=41 (false alarm, trước drift) và
t=49 (bắt đúng nhưng trễ 6 bước); t=49 mới là lần retrain cứu F1 gộp. Với
delay=1, S3 không báo sau drift, nhưng vẫn retrain tình cờ ở t=42 nên F1
sau drift 0.242 — đây là may mắn về thời điểm, không phải năng lực detection.
Vì vậy không nên trình bày S3 là "detector bắt drift tốt"; nên trình bày
S3 là "retrain thưa, tình cờ giữ được một phần hiệu năng".

### 4.5. Cảnh báo khi đọc "F1 sau drift"

F1 sau drift gộp của S2 (0.528) bị chi phối bởi t=49 (56 illicit, F1 0.869).
Các bước 43–48 vẫn thấp (0.276; 0.143; 0; 0; 0.308; 0.391). Vì vậy phải
đọc **đường F1 từng timestep**, không chỉ số gộp. Báo cáo nên trình bày cả
hai.

### 4.6. Chênh lệch có ý nghĩa thống kê không?

`p4_bootstrap_ci.csv` bootstrap 1000 lần, so từng chiến lược với S1. Vì các
node trong cùng timestep không độc lập, báo cáo cả hai cách resample:

| Chiến lược | ΔF1 | CI 95% (node) | CI 95% (timestep) | p (timestep) |
|---|---|---|---|---|
| S2 k=5 | +0.098 | [0.081, 0.115] | [0.045, 0.220] | 0.002 |
| S3 ADWIN | +0.045 | [0.028, 0.062] | [−0.001, 0.148] | 0.060 |
| S4 ARF | −0.072 | [−0.096, −0.051] | [−0.179, 0.033] | 0.162 |
| S5 ngưỡng | +0.005 | [−0.008, 0.018] | [−0.021, 0.046] | 0.607 |

Kết luận thận trọng: **chỉ S2 cải thiện có ý nghĩa** dưới cả hai cách
bootstrap. S3 tốt hơn S1 khi coi node độc lập nhưng CI chứa 0 khi resample
theo timestep (p=0.06) — nên báo cáo là "gợi ý", không phải bằng chứng
mạnh. S4 không khác S1 có ý nghĩa; S5 gần như trung tính.

---

## 5. Chi phí và ngưỡng

`Cost = C_FN × FN + C_FP × FP`, `C_FP = 1`. Ngưỡng chọn trên validation
(29–34) theo từng tỷ lệ, rồi áp lên test trước/sau drift.

| Chiến lược | C_FN/C_FP | Ngưỡng | Recall trước | Recall sau | Cost/illicit trước | Cost/illicit sau |
|---|---|---|---|---|---|---|
| S1 tĩnh | 10 | 0.214 | 0.877 | 0.059 | 1.61 | 11.22 |
| S1 tĩnh | 100 | 0.014 | 0.944 | 0.278 | 7.55 | 81.04 |
| S2 k=5 | 10 | 0.262 | 0.874 | 0.615 | 1.38 | 4.14 |
| S2 k=5 | 100 | 0.052 | 0.912 | 0.864 | 9.32 | 16.10 |
| S3 ADWIN | 10 | 0.262 | 0.906 | 0.710 | 1.51 | 4.92 |
| S3 ADWIN | 100 | 0.052 | 0.953 | 0.917 | 6.43 | 16.85 |
| S5 ngưỡng | 10 | 0.602 | 0.818 | 0.243 | 1.87 | 8.39 |
| S5 ngưỡng | 100 | 0.602 | 0.818 | 0.243 | 18.22 | 76.55 |

Trả lời câu hỏi nghiệp vụ:

- Nếu **mỗi illicit bỏ sót đắt gấp 10 lần** một cảnh báo sai: ngưỡng
  validation của S1 chỉ bắt được 5.9% illicit sau drift; S2 bắt 61.5%.
  Chi phí/illicit tăng từ 1.6 lên 11.2 (S1) nhưng chỉ 1.4 → 4.1 (S2).
- Nếu **đắt gấp 100 lần**: S2 vẫn bắt 86.4% illicit sau drift với
  cost/illicit 16.1, so với 81.0 của S1.
- Không nên dùng ngưỡng 0.5 cố định: nó không tối ưu cho bất kỳ tỷ lệ
  chi phí nào và đặc biệt tệ sau drift.
- **Ngưỡng tối ưu trên validation không bền qua drift.** Đây là lý do
  phải recalibrate ngưỡng hoặc retrain, không chỉ chọn ngưỡng một lần.

---

## 6. Trả lời câu hỏi nghiên cứu

**RQ3: Mô hình suy giảm thế nào sau drift, chiến lược nào bền nhất?**

- Suy giảm không tuyến tính: F1 còn 0.84–0.96 đến t=42, rơi về 0.00–0.13
  từ t=43, chỉ hồi phục một phần ở t=49.
- Điểm sụp do dữ liệu chỉ ra là **t=43**, khớp giả thuyết dark market
  trong paper gốc. Dataset **không** chứng minh nguyên nhân; chỉ cho thấy
  thời điểm.
- Bền nhất trong 5 chiến lược là **S2 sliding window k=5** (F1 sau drift
  0.528, qua 3 seed 0.566 ± 0.038), nhưng chỉ khi nhãn đến ngay. Đây cũng
  là chiến lược duy nhất có cải thiện ý nghĩa dưới bootstrap theo timestep
  (+0.098, CI [0.045, 0.220]).
- Nếu nhãn trễ 1–2 timestep, **S2 mất gần hết lợi ích** (0.086–0.101).
  Trong điều kiện thực tế đó, **S3 ADWIN** (0.242 khi trễ, 0.438 khi không
  trễ, chỉ 1–2 lần retrain) là lựa chọn hợp lý hơn S2; **S5 chỉnh ngưỡng**
  (0.236, miễn phí) cũng đáng cân nhắc. Tuy nhiên chênh lệch S3–S1 chỉ
  marginally significant (p=0.06 theo timestep bootstrap), và lợi ích của
  S3 đến từ thời điểm retrain tình cờ (t=41/42) chứ không phải detector bắt
  đúng onset — xem mục 4.4.
- S4 online chưa cạnh tranh được khi chưa tune/hiệu chỉnh xác suất, và
  dao động rất mạnh giữa các seed (post-drift 0.053 ± 0.074).

**RQ4: Với chi phí nghiệp vụ cụ thể, chọn ngưỡng nào?**

- Ngưỡng phụ thuộc tỷ lệ C_FN/C_FP và **phải chọn lại sau drift**.
- Với C_FN/C_FP = 10: S1 dùng 0.214; S2 dùng 0.262. S2 giảm cost/illicit
  sau drift từ 11.2 xuống 4.1.
- Với C_FN/C_FP = 100: S1 dùng 0.014; S2 dùng 0.052. S2 đạt recall 86.4%
  sau drift, cost/illicit 16.1 so với 81.0 của S1.
- Kết luận nghiệp vụ: nếu chấp nhận nhiều cảnh báo sai để không bỏ sót,
  phải **retrain + hạ ngưỡng**, không thể giữ ngưỡng validation.

---

## 7. Hạn chế

1. **Node là giao dịch, không phải ví.** Mọi kết luận về "chuỗi" là chuỗi
   giao dịch. Muốn nói theo ví phải dùng Elliptic++.
2. **Nguyên nhân drift chỉ là giả thuyết.** t=43 khớp mốc dark market bị
   đóng trong tài liệu, nhưng dataset không có nhãn sự kiện để chứng minh.
3. **Nhãn đến chậm.** Kết quả S2 là trần trên (optimistic); delay=1–2 cho
   thấy bức tranh thực tế hơn nhiều.
4. **t=45, 46 quá ít illicit** (5 và 2) → metric từng bước không ổn định.
5. **Chưa tune S4.** ARF/Hoeffding dùng hyperparameter mặc định; kết quả
   thấp là kết quả thật của cấu hình đó, không phải kết luận "online
   learning vô dụng".
6. **PR-AUC phụ thuộc prevalence.** Đã báo thêm AP/prev; khi so sánh giữa
   các timestep phải nhìn chỉ số này.
7. **PSI bị inflated ở feature thưa/discrete.** Đã bổ sung KS và báo cáo
   cả hai; không nên chỉ nhìn max PSI.
8. **P4 chưa dùng graph feature/GNN.** Khi P2/P3 giao probs, chạy lại
   pipeline để kiểm tra liệu GNN có bền hơn cây dưới drift hay không — đó
   là câu hỏi mở, chưa có kết luận từ P4.
9. **Hai feature aggregated gần như tuyến tính với timestep** (tương quan
   ~0.994 với t). P4 không dùng `timestep` làm feature, nhưng nếu hai feature
   này mang xu hướng thời gian thì mô hình có thể học "thời điểm" gián tiếp.
   Đây là đặc điểm của artifact P0, không phải lỗi P4; cần kiểm tra thêm nếu
   muốn khẳng định chắc chắn không rò rỉ temporal.
10. **Bootstrap theo node giả định các node độc lập**, trong khi node cùng
    timestep tương quan. Đã bổ sung block bootstrap theo timestep; dưới cách
    này S3 (p=0.06) và S4 (p=0.16) không còn ý nghĩa thống kê ở mức 5%.
11. **Detector dùng hyperparameter mặc định**, chưa tối ưu cho trade-off
    false alarm/detection delay. Bảng alarm chỉ mô tả hành vi thực tế, không
    khẳng định detector nào "tốt nhất".

---

## 8. File sinh ra

Xem mục 7.3 trong `README.md`. Tóm tắt nhanh:

- Bảng: `p4_per_timestep_metrics.csv`, `p4_feature_drift_summary.csv`,
  `p4_top_drift_features.csv`, `p4_variance_collapse.csv`,
  `p4_streaming_summary.csv`, `p4_streaming_ablation.csv`,
  `p4_streaming_per_timestep.csv`,
  `p4_streaming_ablation_per_timestep.csv`,
  `p4_seed_robustness.csv`, `p4_seed_robustness_per_run.csv`,
  `p4_cost_threshold_robustness.csv`, `p4_retrain_cost.csv`,
  `p4_bootstrap_ci.csv`, `p4_detector_alarms.csv`,
  `p4_run_manifest.json`, `p4_summary.md`.
- Test: `tests/test_p4.py` (PSI, change point, threshold, window, unknown mask).
- Hình: `p4_psi_heatmap.png`, `p4_drift_timeline.png`,
  `p4_variance_collapse.png`, `p4_per_timestep_metrics.png`,
  `p4_score_distribution_drift.png`, `p4_pca_train_vs_test.png`,
  `p4_streaming_f1.png`, `p4_streaming_precision_recall.png`,
  `p4_cost_threshold_robustness.png`.
- Dự đoán: `p4_S1_static_probs.npy` … `p4_S5_threshold_probs.npy`
  (chỉ các timestep test được điền; dùng cho demo).
