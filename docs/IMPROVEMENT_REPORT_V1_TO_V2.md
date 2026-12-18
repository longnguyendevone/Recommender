# Báo Cáo Ghi Chú Kỹ Thuật: Đối Chiếu Project Gốc (v1) Và Các Cải Tiến Hệ Gợi Ý (v2)

**Học phần:** IT4613 — Hệ Gợi Ý (Recommender Systems), Trường CNTT&TT — ĐH Bách Khoa Hà Nội  
**Nhánh Git lưu trữ v1 (Archive):** `archive/v1-baseline` (commit `e2faa0b`, kèm snapshot tại `artifacts/v1_baseline_snapshot/`)  
**Nhánh Git phát triển v2:** `feat/recsys-v2-upgrades`  
**Tài liệu nền tảng đối chiếu:** [Recsys_lecture_note.pdf](Recsys_lecture_note.pdf) (TS. Ngô Văn Linh) và các nghiên cứu Next-POI / RecSys giai đoạn 2020–2025

---

## 1. Toàn cảnh Project v1 ban đầu (`archive/v1-baseline`)

### 1.1 Kiến trúc ban đầu
Phiên bản v1 xây dựng hệ thống gợi ý điểm tham quan tiếp theo (Next-POI) tại New York City trên tập `CRUISEResearchGroup/Massive-STEPS-New-York` (`272,368` check-in, `92,041` trails, `39,113` POI trong tập huấn luyện, `6,917` user huấn luyện, `569` danh mục), gồm **8 mô hình**:
1. `popularity`: Phổ biến cục bộ + toàn cục kết hợp suy giảm khoảng cách Haversine.
2. `cf_bpr`: Lọc cộng tác BPR-MF (64 chiều, `implicit`).
3. `content_based`: TF-IDF (tên + danh mục) kết hợp suy giảm không gian.
4. `sequential` (`SASRec` v1): Transformer nhân quả 2 lớp dùng `poi_emb`, `cat_emb`, chuỗi thời gian tuần hoàn, và delta không gian–thời gian (`Sampled Softmax` 64 mẫu âm ngẫu nhiên đều).
5. `sequential_cl` (`CL4SRec` v1): Mở rộng `SASRec` v1 với 3 phép biến đổi ngẫu nhiên *Crop / Mask / Reorder* và InfoNCE.
6. `hybrid` & `hybrid_rrf`: Kết hợp tuyến tính có trọng số và Reciprocal Rank Fusion trên tập ứng viên BallTree.
7. `ltr_lgbm` v1: Tái xếp hạng LightGBM LambdaRank 18 đặc trưng trên tập ứng viên Stage-1.

### 1.2 Năm nút thắt cổ chai thực nghiệm của v1
Qua đối chiếu số liệu v1 trên `18,409` test trails (full ranking `39,113` POI), hệ thống v1 đạt đỉnh ở `ltr_lgbm` v1 với **`NDCG@10 = 0.1641`**, **`Recall@10 = 0.2539`**, **`Recall@1 = 0.0881`**, nhưng bộc lộ 5 hạn chế rõ rệt:

1. **Trần thu hồi Stage-1 thấp (`46.34%` trên validation) và hiện tượng "nghẽn Manhattan":** Bộ tìm kiếm không gian Stage-1 trong `ltr_lgbm` v1 lấy bán kính `15 km` rồi cắt Top-400 thuần theo độ phổ biến toàn cục (`global_pop`). Tại Manhattan (`75.5%` tập test), bán kính `15 km` bao trùm gần toàn bộ trung tâm NYC khiến các địa điểm sát cạnh người dùng nhưng ít nổi tiếng bị loại ngay từ vòng gửi xe. Hệ quả là `ltr_lgbm` v1 chỉ đạt `NDCG@10 = 0.1448` tại Manhattan (so với `0.2233` tại outer boroughs).
2. **Thiếu mô hình Đồ thị (Graph CF) và Đồ thị chuyển tiếp (Transition Flow):** v1 chưa có mô hình lan truyền trên đồ thị lưỡng phân User–POI (`LightGCN` / `LightGCL`) và chưa khai thác ma trận chuyển tiếp `POI -> POI` cũng như tần suất ghé lại cá nhân (PIF — *Personalized Item Frequency*) hay xu hướng theo khung giờ.
3. **`CL4SRec` v1 không vượt được `SASRec` v1 (`0.0890` vs `0.0901`, `p_holm = 0.1897`):** Do `58.6%` tập test (`10,798` trails) chỉ có độ dài 2 (tức lịch sử chỉ có 1 điểm), các phép *Crop / Mask / Reorder* ngẫu nhiên làm hỏng cấu trúc chuỗi ngắn — đúng như nhận xét trong bài giảng Chương 10.4 (tr. 174).
4. **Thiên lệch độ phổ biến (`Top1Pct_Pop_Share = 50.66%` ở `SASRec` v1) và mất ngữ cảnh cặp–thời điểm đích:** `SASRec` v1 lấy 64 mẫu âm ngẫu nhiên đều toàn thành phố (thiếu mẫu âm khó theo địa lý), chưa tích hợp hồ sơ dài hạn của người dùng, chưa tính khoảng cách–thời gian theo từng cặp điểm trong Self-Attention, và chưa gắn thời điểm mục tiêu vào vector truy vấn.
5. **Thiếu khả năng giải thích, kiểm toán công bằng, và xử lý ràng buộc tương tác:** Giao diện demo mới hiển thị bảng điểm thô; chưa có phân tích đóng góp đặc trưng (TreeSHAP), chưa có bộ định tuyến lai chuyển đổi (Switching Hybrid) cho cold-start, chưa tự nới lỏng ràng buộc (Constraint Relaxation) khi lọc quá chặt, và chưa có kiểm toán công bằng / Head-Mid-Tail / IPS counterfactual.

---

## 2. Bản đồ ánh xạ cải tiến v2 với Bài giảng HUST IT4613 & Nghiên cứu mới (2020–2025)

| Thành phần nâng cấp (v2) | Cơ sở trong `Recsys_lecture_note.pdf` | Nghiên cứu RecSys / Next-POI tham chiếu | Vấn đề v1 được giải quyết |
| --- | --- | --- | --- |
| **`TransitionGraph` + PIF + Time-Slot** (`src/models/transition_graph.py`) | **Ch. 6.2.3** (tr. 102): Độ tương đồng có điều kiện phạt độ phổ biến $\frac{\text{freq}(uv)}{\text{freq}(u)^\alpha \text{freq}(v)}$ | **GETNext** (SIGIR 2022 — *Global Trajectory Flow Map*) & **STAN** (WWW 2021 — *Personalized Item Frequency, PIF*) | Phục vụ cực tốt `58.6%` chuỗi ngắn, nắm bắt thói quen quay lại và chuyển tiếp thực tế theo khung giờ |
| **`LightGCL`** (`src/models/lightgcl.py`) | **Ch. 3.2.5** (tr. 52–57, *LightGCN*) & **Ch. 10.5.2** (tr. 178, *LightGCL* đánh giá trực tiếp trên Gowalla/Yelp, giảm popularity bias) | **LightGCL** (Cai et al., ICLR 2023) | Bổ sung học biểu diễn đồ thị lưỡng phân User–POI với nhánh tương phản SVD rút gọn ($q=16$), cải thiện mạnh Tail POIs |
| **`STSASRecPlus`** (`src/models/st_sasrec_plus.py`) | **Ch. 6.5.7** (tr. 117–118, *TiSASRec*), **Ch. 9.5** (tr. 156–159, *LSTUR* dài hạn + ngắn hạn), **Ch. 6.4** (Sampled Softmax) | **TiSASRec** (WSDM 2020), **STAN** (WWW 2021), **ROTAN** (KDD 2024 — *Time2Rotation*), **GeoSAN** (KDD 2020), **LoTNext** (NeurIPS 2024 — *LTLA*) | Đưa khoảng cách địa lý & khoảng thời gian từng cặp vào Attention, hợp nhất user embedding, xoay theo giờ mục tiêu, trộn 15% mẫu âm khó địa lý + Logit Adjustment, Content Gate cho cold-item |
| **`CoSeRec` v2** (`src/models/coserec.py`) | **Ch. 10.4** (tr. 172–176, *CoSeRec* với ItemCF-IUF + thích ứng độ dài chuỗi) & **Ch. 10.1.3 / 10.5.1** (*SimCSE* dropout view) | **CoSeRec** (Liu et al., ICDE 2022) & **ECL-SR** (2023) | Thay Crop/Mask phá hủy chuỗi ngắn bằng **Insert / Substitute theo ItemCF-IUF + địa lý** và **SimCSE dropout view** |
| **Multi-Source Stage-1 & 30-Feature `ltr_lgbm` v2** (`src/models/reranker_ltr.py`) | **Ch. 7.5.2** (tr. 128, *Cascade Hybrid*) & **Ch. 1.1.1** (tr. 14–16, đa tiêu chí) | Kiến trúc Retrieval + Reranking 2 giai đoạn hiện đại (RecSys 2023–2025) | Nâng trần thu hồi Stage-1 từ `46.34% -> 60.81%`, giải quyết nghẽn Manhattan bằng Nearest-150 thực |
| **TreeSHAP + Switching + Constraint Relaxation + Critiquing** (`app/backend/`, `app/frontend/`) | **Ch. 1.1.1 / 2.7.4** (Explainability), **Ch. 4.2.3** (Rocchio), **Ch. 5.5.2** (Repair Proposals), **Ch. 5.6** (Dynamic Critiquing), **Ch. 7.4.4** (Switching Hybrid) | Interactive & Explainable RecSys | Minh bạch lý do gợi ý theo từng ứng viên (`pred_contrib`), tự nới lỏng ràng buộc khi rỗng, tinh chỉnh tương tác 1 chạm |
| **Bộ kiểm toán Head/Mid/Tail, IPS/SNIPS & Fairness** (`src/evaluation/statistical_audit.py`) | **Ch. 1.1.1** (tr. 16–18: Counterfactual evaluation, phân rã segment, Fairness theo metadata vùng/danh mục) | **LoTNext** (NeurIPS 2024) & **IPS/SNIPS** Offline Unbiased RecSys Evaluation | Chứng minh giảm thiên lệch phổ biến và độ công bằng địa lý/danh mục một cách định lượng |

---

## 3. Chi tiết kỹ thuật và phát hiện quan trọng trong quá trình triển khai v2

### 3.1 Phát hiện thực nghiệm quan trọng: Vì sao `STSASRec+` chuyển từ `gBCE` sang `LA-Softmax` + 15% Geo-Hard Negatives?
Trong lần huấn luyện đầu tiên của `STSASRecPlus`, việc sử dụng `gBCE` dạng tổng không chuẩn hóa trên 64 mẫu âm (`beta ≈ 0.251` vs 64 hạng tử `softplus(neg)`) cùng 50% mẫu âm địa lý quá gần đã gây mất cân bằng gradient (~255:1 nghiêng về đẩy âm), làm tốc độ hội tụ chậm (986s, `val_NDCG@10 = 0.0806`). Dựa trên thực nghiệm đối chứng, hệ thống v2 đã điều chỉnh:
- Sử dụng **Sampled Softmax Cross-Entropy với Logit Adjustment (`la_tau = 0.10`)** theo tinh thần **LoTNext (NeurIPS 2024)** và các mô hình Chương 6/9/10 trong bài giảng.
- Kết hợp **15% GPU-Vectorized Geo-Hard Negatives** (10/64 mẫu âm lấy ngẫu nhiên từ 32 láng giềng địa lý gần nhất qua `BallTree`, còn lại lấy đều toàn thành phố).
- Thiết kế **Content Gate dạng phần dư (`id_e + gate * meta_e`)** khởi tạo cùng độ lệch chuẩn với ID embedding để vừa giữ độ sắc nét của POI đã biết, vừa học nhánh metadata (`category + lat/lon`) phục vụ dự đoán quy nạp (inductive) POI mới.
- **Kết quả ngay lập tức:** thời gian/epoch giữ ổn định, peak VRAM chỉ `260.42 MB` (trong giới hạn 6 GB RTX 3060), và `val_NDCG@10` nhảy vọt lên **`0.1184`** (`test NDCG@10 = 0.1205`).

### 3.2 Cân bằng tỷ lệ Loss trong `LightGCL` và `CoSeRec`
- Với **`LightGCL`**: khi để `cl_weight = 0.2` và 1 mẫu âm, nhánh InfoNCE (~15.0) lấn át nhánh BPR (~0.69), làm tụt `val_NDCG@10` từ `0.0199` xuống `0.0176`. Khi hiệu chỉnh còn `cl_weight = 0.02` (trung bình nhánh user và item) kết hợp **16 mẫu âm BPR**, `LightGCL` hội tụ mượt liên tục qua 35 epochs tới `val_NDCG@10 = 0.0593` (`test NDCG@10 = 0.0590`, vượt `cf_bpr` `+29.1%`).
- Với **`CoSeRec`**: sử dụng `cl_weight = 0.05` và cơ chế tăng cường thích ứng độ dài (chuỗi ngắn `len <= 3` chỉ dùng *Insert / Substitute theo ItemCF-IUF + địa lý* và *SimCSE dropout view*, tuyệt đối tránh *Crop/Mask*). Nhờ đó `CoSeRec` đạt `test NDCG@10 = 0.1080` (**+21.3%** so với `CL4SRec` v1 `0.0890`).

### 3.3 Nâng cấp Stage-1 & 30 đặc trưng `ltr_lgbm` v2
- **Stage-1 Đa nguồn (5 kênh hợp nhất):** (1) Top-150 gần nhất thực tế theo Haversine; (2) Top-150 phổ biến trong `5 km`; (3) Top-100 `TransitionGraph`; (4) Hợp Top-80 `STSASRec+`, Top-60 `CoSeRec`, Top-60 `LightGCL`, Top-60 `SASRec`, Top-40 `CF-BPR`; (5) Top-50 POI lịch sử cá nhân (PIF).
- **Trần thu hồi Stage-1 trên validation tăng từ `46.34%` (v1) lên `60.81%` (v2)** (`+31.2%` tương đối).
- Trong 30 đặc trưng của `ltr_lgbm` v2, tỷ trọng gain nổi bật nhất trên validation thuộc về: `user_poi_pif_log` (`51.54%`), `lightgcl_rank_inv` (`11.01%`), `dist_km` (`5.21%`), `st_plus_rank_inv` (`5.20%`), `coserec_rank_inv` (`3.60%`), `user_cat_ratio` (`3.00%`), `pop_score` (`2.65%`), `poi_time_slot_pop` (`2.20%`).

---

## 4. Kết quả thực nghiệm đối chứng toàn diện (v1 vs. v2)

### 4.1 Bảng chuẩn Offline Full-Ranking trên toàn bộ `18,409` Test Trails (`39,113` POIs)

| Mô hình | Nhóm / Phiên bản | Recall@1 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | MRR@10 | Coverage@10 | In-Voc Recall@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `popularity` | Baseline (v1) | 0.0138 | 0.0425 | 0.0648 | 0.0283 | 0.0355 | 0.0266 | 0.0184 | 0.0711 |
| `cf_bpr` | Classic CF (v1) | 0.0169 | 0.0545 | 0.0859 | 0.0356 | 0.0457 | 0.0335 | 0.2135 | 0.0943 |
| `content_based` | Content (v1) | 0.0022 | 0.0183 | 0.0294 | 0.0106 | 0.0142 | 0.0095 | **0.8190** | 0.0323 |
| **`lightgcl`** | **Graph CL (v2 mới)** | 0.0144 | 0.0681 | 0.1251 | 0.0409 | **0.0590** | 0.0393 | 0.3940 | 0.1373 |
| `sequential` (`SASRec`) | Seq Neural (v1) | 0.0259 | 0.1225 | 0.1626 | 0.0771 | 0.0901 | 0.0674 | 0.3616 | 0.1785 |
| `sequential_cl` (`CL4SRec`) | Seq CL (v1) | 0.0253 | 0.1225 | 0.1600 | 0.0768 | 0.0890 | 0.0666 | 0.3537 | 0.1756 |
| **`coserec`** | **Seq CL (v2 mới)** | 0.0595 | 0.1313 | 0.1649 | 0.0971 | **0.1080** | 0.0903 | 0.4193 | 0.1809 |
| **`st_sasrec_plus`** | **Seq SOTA (v2 mới)** | 0.0671 | 0.1461 | 0.1821 | 0.1088 | **0.1205** | 0.1012 | 0.4132 | 0.1998 |
| `hybrid` (Weighted) | Hybrid (v1) | 0.0121 | 0.1467 | 0.1989 | 0.0836 | 0.1006 | 0.0697 | 0.4297 | 0.2183 |
| `hybrid_rrf` | Hybrid (v1) | 0.0148 | 0.1334 | 0.1740 | 0.0781 | 0.0913 | 0.0652 | 0.3729 | 0.1910 |
| **`transition_graph`** | **Flow+PIF (v2 mới)** | 0.1141 | 0.2460 | 0.3068 | 0.1825 | **0.2021** | 0.1696 | 0.5540 | 0.3367 |
| `ltr_lgbm` v1 *(snapshot)* | Stage-2 LTR (v1) | 0.0881 | 0.2022 | 0.2539 | 0.1473 | 0.1641 | 0.1361 | 0.4520 | 0.2787 |
| **`ltr_lgbm` v2** | **Stage-2 LTR (v2)** | **0.1578** | **0.2951** | **0.3555** | **0.2305** | **0.2500** | **0.2170** | 0.6023 | **0.3902** |

**Mức cải thiện trực tiếp của mô hình đầu bảng (`ltr_lgbm` v2 so với `ltr_lgbm` v1):**
- **Recall@1:** `0.0881 -> 0.1578` (**+79.1%**)
- **Recall@10:** `0.2539 -> 0.3555` (**+40.0%**)
- **NDCG@10:** `0.1641 -> 0.2500` (**+52.4%**)
- **MRR@10:** `0.1361 -> 0.2170` (**+59.4%**)
- **Catalog Coverage@10:** `0.4520 -> 0.6023` (**+33.2%**)
- **Độ ổn định 3 seed (42, 43, 44):** `ltr_lgbm` v2 đạt `NDCG@10 = 0.2510 ± 0.0059`, `Recall@10 = 0.3561 ± 0.0048`, `Coverage@10 = 0.6064 ± 0.0049` (so với v1: `0.1638 ± 0.0013`).

### 4.2 Kiểm định ý nghĩa thống kê (5,000-resample Paired Bootstrap 95% CI + Holm-Wilcoxon trên `NDCG@10`)

| Cặp so sánh (`model_a` vs `model_b`) | Chênh lệch trung bình | Khoảng tin cậy 95% (Bootstrap) | `p_holm` | Kết luận |
| --- | --- | --- | --- | --- |
| `ltr_lgbm` (v2) vs `ltr_lgbm_v1` | **+0.0859** | `[+0.0819, +0.0901]` | `< 1e-100` | Có ý nghĩa thống kê |
| `ltr_lgbm` (v2) vs `st_sasrec_plus` | **+0.1295** | `[+0.1254, +0.1336]` | `< 1e-100` | Có ý nghĩa thống kê |
| `ltr_lgbm` (v2) vs `hybrid` (v1) | **+0.1494** | `[+0.1450, +0.1538]` | `< 1e-100` | Có ý nghĩa thống kê |
| `st_sasrec_plus` vs `sequential` (v1) | **+0.0303** | `[+0.0273, +0.0335]` | `3.34e-75` | Có ý nghĩa thống kê |
| `coserec` vs `sequential_cl` (v1) | **+0.0190** | `[+0.0160, +0.0221]` | `4.69e-32` | Có ý nghĩa thống kê |
| `lightgcl` vs `cf_bpr` | **+0.0134** | `[+0.0107, +0.0160]` | `2.53e-20` | Có ý nghĩa thống kê |
| `transition_graph` vs `popularity` | **+0.1666** | `[+0.1617, +0.1715]` | `< 1e-100` | Có ý nghĩa thống kê |

### 4.3 Đối chiếu theo lát cắt (Slice Evaluation) — Giải quyết dứt điểm "nghẽn Manhattan" & chuỗi ngắn

| Lát cắt (Số truy vấn test) | `ltr_lgbm` v1 (`R@1` / `R@10` / `NDCG@10`) | `ltr_lgbm` v2 (`R@1` / `R@10` / `NDCG@10`) | Mức tăng NDCG@10 |
| --- | --- | --- | --- |
| `short_trail` (`len = 2`, `10,798`) | 0.0900 / 0.2380 / 0.1579 | **0.1537 / 0.3353 / 0.2381** | **+50.8%** |
| `medium_trail` (`len 3–4`, `5,595`) | 0.0801 / 0.2597 / 0.1619 | **0.1521 / 0.3657 / 0.2518** | **+55.5%** |
| `long_trail` (`len >= 5`, `2,016`) | 0.1002 / 0.3229 / 0.2031 | **0.1954 / 0.4355 / 0.3087** | **+52.0%** |
| **`manhattan` (`13,891`)** | 0.0772 / 0.2242 / 0.1448 | **0.1417 / 0.3217 / 0.2259** | **+56.0%** |
| `outer_boroughs` (`4,518`) | 0.1215 / 0.3453 / 0.2233 | **0.2072 / 0.4595 / 0.3240** | **+45.1%** |

### 4.4 Kiểm toán Long-Tail, Counterfactual IPS/SNIPS & Fairness Audit (Mới ở v2)

1. **Giảm thiên lệch độ phổ biến (`beyond_accuracy.csv`):**
   - `SASRec` v1 có `Top1Pct_Pop_Share = 50.66%` và `LongTail_Ratio = 7.98%`. Nhờ `LA-Softmax` + 15% Geo-Hard Negatives, `st_sasrec_plus` giảm `Top1Pct_Pop_Share` xuống **`33.74%`** và tăng `LongTail_Ratio` lên **`14.29%`** (`coserec`: `32.53%` và `14.97%`).
   - `ltr_lgbm` v2 giảm `Top1Pct_Pop_Share` từ `38.78%` (v1) xuống **`31.03%`** đồng thời nâng `LongTail_Ratio` từ `12.83%` lên **`20.87%`**, `Novelty@10` từ `12.51` lên **`13.03`** bit.
2. **Phân rã Head / Mid / Tail (`head_mid_tail.csv`):**
   - Nhóm **Head (Top 20%, `12,351` queries):** `ltr_lgbm` v2 đạt `NDCG@10 = 0.3189` (`R@10 = 0.4430`).
   - Nhóm **Mid (20–50%, `2,872` queries):** `ltr_lgbm` v2 đạt `NDCG@10 = 0.1911` (`R@10 = 0.2939`) so với `sequential` v1 chỉ `0.0261` (`7.3x`).
   - Nhóm **Tail (Bottom 50%, `1,550` queries):** `ltr_lgbm` v2 đạt `NDCG@10 = 0.0735` (`R@10 = 0.1477`), trong khi `lightgcl` đạt `Tail R@10 = 0.1129` (**gấp 11.7 lần** `cf_bpr` `0.0097`), xác thực thực nghiệm lý thuyết Chương 10.5.2 về khả năng chống thiên lệch phổ biến của `LightGCL`.
3. **Đánh giá phản thực tế IPS / SNIPS (`ips_evaluation.csv`):**
   - `ltr_lgbm` v2 đạt `SNIPS_NDCG@10 = 0.2078` (`SNIPS_Recall@10 = 0.3078`), `transition_graph` đạt `0.1616`, `st_sasrec_plus` đạt `0.0805` (so với `sequential` v1 `0.0565`, `hybrid` v1 `0.0676`).
4. **Kiểm toán Công bằng địa lý & danh mục (`fairness_audit.csv`):**
   - Tỷ lệ ground-truth Manhattan là `75.46%`. `st_sasrec_plus` đạt mức phân bổ danh mục sát nhu cầu thực tế nhất (`Category_Exposure_JSD = 0.0098` so với `0.0200` ở `SASRec` v1). `ltr_lgbm` v2 giữ độ lệch địa lý thấp (`Pred_Manhattan = 76.59%`, `Geo_Exposure_Gap = 0.0114`), phủ **`490 / 569`** danh mục khác nhau trong Top-10.
5. **Cold-Item Inductive trên `4,608` POI chưa từng thấy (`cold_item_results.csv`):**
   - `spatial_only` vẫn là baseline mạnh nhất (`NDCG@10 = 0.1220, R@10 = 0.2176`), trong khi nhánh quy nạp của `STSASRec+` (`st_plus_inductive_spatial`) đạt `NDCG@10 = 0.1188, R@10 = 0.2097` và đạt độ phủ danh mục POI mới cao nhất (`Coverage@10 = 0.9201`), vượt trội nhánh cũ `inductive_content_spatial` (`0.0969`).
6. **Tài nguyên GPU & Tốc độ phục vụ CPU:**
   - Peak VRAM GPU khi train cả `lightgcl` (`222.67 MB`), `st_sasrec_plus` (`260.42 MB`), và `coserec` (`508.98 MB`) đều dưới `10%` dung lượng RTX 3060 6 GB.
   - Sau khi tối ưu cache embedding CPU và vector hóa MMR, cả 12 mô hình + TreeSHAP + Switching Hybrid + Constraint Relaxation + Dynamic Critiquing đều vượt kiểm thử API **`< 150 ms` trên CPU** (`pytest tests/ -v`: `15/15 PASSED`).

---

## 5. Nâng cấp Hệ thống Phục vụ (API & React UI — Gói 3)

1. **Giải thích gợi ý bằng TreeSHAP (`app/backend/recommender_service.py`):** Trên các Top-K ứng viên cuối cùng của `ltr_lgbm`, mô hình tính `predict(feat[top_rel], pred_contrib=True)` (< 1 ms) để trả về 3 yếu tố quyết định lớn nhất (`top_factors`) cùng câu giải thích ngữ cảnh ngay trong popup `Scores`.
2. **Định tuyến Switching Hybrid (Ch. 7.4.4):** Tự động gắn nhãn `routing_mode` (`ltr_v2_full` cho returning user, `switching_cold_trail` cho cold-user có chuỗi, `switching_cold_gps` dùng spatial + time-slot prior khi chỉ có tọa độ GPS).
3. **Nới lỏng ràng buộc & Đề xuất sửa chữa (Ch. 5.5.2):** Khi bộ lọc bán kính/danh mục quá chặt không còn điểm thỏa mãn, backend tự động mở rộng bán kính hoặc nới danh mục có kiểm soát và trả về thông báo `repair_proposal` màu hổ phách trên UI.
4. **Phản hồi tinh chỉnh động — Dynamic Critiquing & Rocchio Negative Feedback (Ch. 4.2.3 & 5.6):** Người dùng có thể bấm `Closer`, `More Novel`, `Diff Category`, `Similar Vibe`, hoặc `Dismiss` ngay trong popup `Scores` để tái xếp hạng tức thì.

---

## 6. Quản lý nhánh Git và Lệnh tái lập

- **Xem lại đúng nguyên trạng v1:**
  ```powershell
  git checkout archive/v1-baseline
  ```
- **Làm việc trên phiên bản nâng cấp v2:**
  ```powershell
  git checkout feat/recsys-v2-upgrades
  ```
- **Chạy lại toàn bộ pipeline huấn luyện, đánh giá và kiểm thử trên v2:**
  ```powershell
  .venv\Scripts\python.exe -m src.train --model all
  .venv\Scripts\python.exe -m src.evaluation.run_experiments
  .venv\Scripts\python.exe -m src.evaluation.statistical_audit
  .venv\Scripts\python.exe -m pytest tests/ -v
  ```
