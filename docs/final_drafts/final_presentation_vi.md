# BẢN THẢO SLIDE THUYẾT TRÌNH CUỐI KỲ (TIẾNG VIỆT)
**Học phần:** IT4613 -- Hệ Gợi Ý | **Định dạng:** 21 Slide chính + 3 Slide Dự phòng Q&A (tỷ lệ 4:3)

---

### Slide 1: Trang tiêu đề
- **Tiêu đề:** Hệ thống Gợi ý Địa điểm Du lịch Tiếp theo theo Ngữ cảnh tại New York (Next-POI v2)
- **Phụ đề:** Tích hợp Đồ thị chuyển tiếp, Graph Contrastive Learning, Spatio-Temporal Transformers và Two-Stage LambdaRank
- **Thông tin:** Trường CNTT&TT -- Đại học Bách khoa Hà Nội | Lớp IT4613 `[Mã lớp]` | GVHD: `[Tên GVHD]` | Tháng 12/2026
- *Speaker note:* Xin chào thầy/cô và các bạn, nhóm chúng em trình bày đồ án hệ thống gợi ý điểm đến tiếp theo tại New York, nâng cấp từ phiên bản v1 lên v2 dựa trên bài giảng IT4613 và các nghiên cứu Next-POI gần đây.

---

### Slide 2: Phân công công việc & Tổng quan nâng cấp v1 $\rightarrow$ v2
- **Bảng phân công:** `[Thành viên 1..4]` -- `[MSSV]` -- Nhiệm vụ (Data/Leakage, Graph/Flow, STSASRec+/CoSeRec, LTR/Audits/Web) -- `% đóng góp` -- Đánh giá.
- **Tóm tắt nâng cấp cốt lõi:**
  - `archive/v1-baseline` (8 mô hình): `ltr_lgbm` v1 đạt `NDCG@10 = 0.1641`.
  - `feat/recsys-v2-upgrades` (12 mô hình): **`ltr_lgbm` v2 đạt `NDCG@10 = 0.2500` (+52,4%)**, Stage-1 recall `46,34% -> 60,81%`, phục vụ CPU `< 150 ms`.
- *Speaker note:* Chúng em bảo toàn nguyên bản v1 trên nhánh `archive/v1-baseline` để đối chứng công bằng trước khi triển khai toàn bộ nâng cấp v2 trên nhánh mới.

---

### Slide 3: Bài toán Next-POI & Năm câu hỏi nghiên cứu (RQ1--RQ5)
- **Ý tưởng cốt lõi:** Dự đoán địa điểm kế tiếp $p_{t+1}$ từ chuỗi $S = ((p_1,\tau_1),\dots,(p_t,\tau_t))$ dưới ràng buộc bán kính $R_{\max}$, danh mục $\mathcal{C}_{\text{pref}}$, giờ $h_{\text{next}}$ và đa dạng $\lambda_{\text{MMR}}$ trên **full-ranking 39.113 POI**.
- **5 Câu hỏi nghiên cứu:**
  - **RQ1:** Mô hình `v2` có vượt trội có ý nghĩa thống kê và ổn định qua đa seed?
  - **RQ2:** Tín hiệu ngữ cảnh và nguồn truy hồi nào quyết định hiệu năng?
  - **RQ3:** Xử lý ra sao lỗi tụt `Recall@1` của Hybrid, chuỗi ngắn ở `CL4SRec`, nghẽn Manhattan ở Stage-1 và mất cân bằng `gBCE`?
  - **RQ4:** Hiệu năng theo lát cắt, Head/Mid/Tail, IPS/SNIPS, Fairness JSD và 4.608 cold-item?
  - **RQ5:** Hệ thống CPU `< 150 ms` có hỗ trợ TreeSHAP, Switching Hybrid, Constraint Relaxation và Dynamic Critiquing?
- *Speaker note:* Khác với gợi ý phim tĩnh, Next-POI chịu ràng buộc chặt bởi không gian địa lý và chuỗi thời gian hành trình.

---

### Slide 4: Dữ liệu Massive-STEPS NYC & Phát hiện từ EDA
- **Thống kê splits (`tabular`):** Train `190,740` check-in (`64,428` trails, `6,917` users, `39,113` POIs, `569` categories); Val `9,204` (`9,18%` OOV); Test `18,409` (`8,89%` OOV = `4,608` POI mới).
- **4 phát hiện chi phối thiết kế:** Mật độ tương tác **0,048%**; **58,6%** test trails chỉ có độ dài 2; **75,5%** tập trung tại Manhattan; **7,2%** thiếu đồng thời tọa độ và tên.
- **Hình minh họa:** `trajectory_length_dist.png`, `top_categories.png`.
- *Speaker note:* Dữ liệu thưa 0,048% và 58,6% chuỗi độ dài 2 giải thích vì sao các mô hình chỉ dựa vào tuần tự thuần rất dễ suy giảm nếu thiếu tín hiệu chuyển tiếp và PIF.

---

### Slide 5: Chống rò rỉ dữ liệu & Kiến trúc tổng thể Hai giai đoạn (v2)
- **Chống rò rỉ (Anti-Leakage):** Chia split cố định theo chuẩn bài báo; từ điển ($0=\text{PAD}, 1=\text{OOV}$) và `BallTree` Haversine chỉ dựng trên `train`; điền khuyết tất định qua tọa độ cấp thành phố; `tests/test_data_integrity.py` kiểm tra tự động.
- **Sơ đồ 2 giai đoạn v2:**
  - **Stage-1 Đa nguồn (5 kênh):** Nearest-150 Haversine + Local Pop 5 km + `TransitionGraph` + Union (`STSASRec+`, `CoSeRec`, `LightGCL`, `SASRec`, `CF-BPR`) + User `PIF` $\rightarrow$ **Stage-1 Val Recall: `46,34% -> 60,81%`**.
  - **Stage-2 & Post-Processing:** `LightGBM LambdaRank` (30 đặc trưng) + `TreeSHAP` + `Switching Hybrid` + `Constraint Relaxation` + `Dynamic Critiquing` + `MMR`.
- *Speaker note:* Sửa nút thắt Stage-1 bằng cách giữ cứng Nearest-150 theo Haversine thực thay vì cắt Top-400 theo độ phổ biến toàn thành phố đã tăng trần thu hồi thêm +31,2%.

---

### Slide 6: Mô hình Truy hồi mới (1) -- TransitionGraph + PIF + Time-Slot
- **Ý tưởng (Bài giảng Ch. 6.2.3 & GETNext + STAN):** Phạt độ phổ biến hai đầu trên đồ thị chuyển tiếp có hướng kết hợp thói quen ghé lại cá nhân (`PIF`).
- **Cơ chế:**
  - Trọng số cạnh $u \to v$: $\text{count}(u \to v) / (\text{out}(u)^{0,5} \cdot \text{in}(v)^{0,35})$, giữ Top-200 CSR.
  - Bảng chuyển tiếp danh mục theo 6 khung giờ 4 tiếng, `user_centroids` và `poi_time_pop`.
- **Kết quả Test:** Đạt **`NDCG@10 = 0.2021`**, `Recall@10 = 0.3068`, `Recall@1 = 0.1141`, vượt mọi mô hình đơn lẻ trước đó.
- *Speaker note:* `TransitionGraph` chạy hoàn toàn trên CPU nhưng đạt `NDCG@10 = 0.2021` nhờ nắm bắt chính xác chuyển tiếp ngắn hạn và PIF.

---

### Slide 7: Mô hình Truy hồi mới (2) -- LightGCL (SVD Graph Contrastive CF)
- **Ý tưởng (Bài giảng Ch. 3.2.5 & Ch. 10.5.2):** Bù đắp độ thưa ma trận `0,048%` bằng lan truyền đồ thị 2 lớp LightGCN đối chiếu với nhánh SVD rút gọn ($q = 16$).
- **Hiệu chỉnh cân bằng Loss:** Dùng **16 mẫu âm BPR** mỗi cạnh dương + `cl_weight = 0.02` (tránh nhánh InfoNCE lấn át BPR), peak VRAM `222,67 MB`.
- **Kết quả Test:** `NDCG@10 = 0.0590` (**+29,1%** vs `cf_bpr` `0.0457`, $p_{\text{Holm}} = 2.53\times 10^{-20}$); đặc biệt **Tail Recall@10 = `0.1129`** (gấp **11,7 lần** `cf_bpr`).
- *Speaker note:* `LightGCL` không chỉ cải thiện lọc cộng tác tổng thể mà còn tăng gấp 11,7 lần khả năng tìm ra POI đuôi dài.

---

### Slide 8: Mô hình Tuần tự v2 -- STSASRecPlus (TiSASRec + STAN + LSTUR + ROTAN + LA-Softmax)
- **Ý tưởng (Bài giảng Ch. 6.5.7 & Ch. 9.5 + KDD'24 / NeurIPS'24):** Kết hợp thiên lệch khoảng cách không gian--thời gian từng cặp vào Attention, hợp nhất user embedding dài hạn (`user_dropout=0.2`), xoay 2D theo giờ mục tiêu và Content Gate quy nạp.
- **Điều chỉnh Loss thực nghiệm:** Chuyển từ `gBCE` tổng 64 mẫu âm (`val_NDCG@10 = 0.0806`) sang **Logit-Adjusted Sampled Softmax ($\tau_{la}=0.10$) + 15% GPU Geo-Hard Negatives** (`val_NDCG@10 = 0.1184`, VRAM `260,42 MB`).
- **Kết quả Test:** **`NDCG@10 = 0.1205`** (+33,7% vs `SASRec` v1 `0.0901`, $p_{\text{Holm}} = 3.34\times 10^{-75}$), `Recall@1` tăng 2,6 lần (`0.0259 -> 0.0671`).
- *Speaker note:* Thay `gBCE` mất cân bằng gradient bằng `LA-Softmax` + 15% mẫu âm khó địa lý giúp `STSASRecPlus` nhảy vọt +33,7% NDCG@10.

---

### Slide 9: Mô hình Tương phản v2 -- CoSeRec (Thích ứng độ dài trên ItemCF-IUF)
- **Ý tưởng (Bài giảng Ch. 10.4 & Ch. 10.1.3):** Sửa lỗi `CL4SRec` phá hủy `58,6%` chuỗi ngắn bằng tăng cường có thông tin và bảo toàn chuỗi ngắn.
- **Cơ chế:**
  - Bảng 8 láng giềng tương đồng dựa trên **ItemCF-IUF** ($1/\log(1+|I_u|)$) + khoảng cách + danh mục.
  - Chuỗi ngắn ($\text{len} \le 3$): chỉ dùng *Insert*, *Substitute* và *SimCSE dropout view* (cấm *Crop/Reorder*).
- **Kết quả Test:** **`NDCG@10 = 0.1080`** (**+21,3%** vs `CL4SRec` v1 `0.0890`, $p_{\text{Holm}} = 4.69\times 10^{-32}$), `Recall@1` tăng +135% (`0.0253 -> 0.0595`).
- *Speaker note:* Kết quả khẳng định lý thuyết Chương 10.4 của bài giảng về tác hại của biến đổi ngẫu nhiên trên chuỗi ngắn.

---

### Slide 10: Stage-2 Tái xếp hạng -- LightGBM LambdaRank v2 (30 Đặc trưng)
- **Nâng cấp:** Mở rộng từ 18 lên **30 đặc trưng** (`st_plus`, `coserec`, `lightgcl`, `transition_graph`, `PIF`, `user_cat_ratio`, `poi_time_slot_pop`, `dist_to_user_centroid_km`). Huấn luyện trên `validation` với `early_stopping=50`, hội tụ ở cây `47`.
- **Top Gain Drivers:** `user_poi_pif_log` (`51,54%`), `lightgcl_rank_inv` (`11,01%`), `dist_km` (`5,21%`), `st_plus_rank_inv` (`5,20%`), `coserec_rank_inv` (`3,60%`), `user_cat_ratio` (`3,00%`).
- *Speaker note:* Cây xếp hạng khai thác tốt cả tín hiệu cá nhân hóa dài hạn (`PIF`) lẫn biểu diễn đồ thị và tuần tự sâu.

---

### Slide 11: Kết quả Benchmark Chính -- 12 Mô hình (Full Ranking 39.113 POIs)
- **Bảng tóm tắt (18,409 trails):**
  - `popularity`: `R@1=0.0138`, `R@10=0.0648`, `NDCG@10=0.0355`
  - `lightgcl` (v2): `R@1=0.0144`, `R@10=0.1251`, `NDCG@10=0.0590`
  - `sequential` (v1): `R@1=0.0259`, `R@10=0.1626`, `NDCG@10=0.0901`
  - `coserec` (v2): `R@1=0.0595`, `R@10=0.1649`, `NDCG@10=0.1080`
  - `st_sasrec_plus` (v2): `R@1=0.0671`, `R@10=0.1821`, `NDCG@10=0.1205`
  - `transition_graph` (v2): `R@1=0.1141`, `R@10=0.3068`, `NDCG@10=0.2021`
  - `ltr_lgbm` v1 (snapshot): `R@1=0.0881`, `R@10=0.2539`, `NDCG@10=0.1641`, `Cov@10=0.4520`
  - **`ltr_lgbm` v2:** **`R@1=0.1578`, `R@10=0.3555`, `NDCG@10=0.2500`, `MRR@10=0.2170`, `Cov@10=0.6023`**
- **Hình minh họa:** `benchmark_comparison.png`.
- *Speaker note:* Mô hình tổng hợp `ltr_lgbm` v2 dẫn đầu tuyệt đối trên mọi thước đo độ chính xác và đạt độ phủ danh mục 60,23%.

---

### Slide 12: Đối chứng v1 $\rightarrow$ v2, Ý nghĩa thống kê & Độ ổn định 3 Seed
- **Mức tăng `ltr_lgbm` v2 vs v1:** `Recall@1 +79,1%`, `Recall@10 +40,0%`, `NDCG@10 +52,4%`, `MRR@10 +59,4%`, `Coverage@10 +33,2%`.
- **5,000-resample Paired Bootstrap & Holm-Wilcoxon (`NDCG@10`):** Mọi cặp nâng cấp v2 đều đạt ý nghĩa thống kê chặt ($p_{\text{Holm}} \le 2.53\times 10^{-20}$; `ltr_lgbm` v2 vs v1: `+0.0859`, CI `[+0.0819, +0.0901]`, $p_{\text{Holm}} < 10^{-100}$).
- **Ổn định 3 Seed (42, 43, 44):** `ltr_lgbm` v2 đạt `NDCG@10 = 0.2510 ± 0.0059`, `Recall@10 = 0.3561 ± 0.0048`.
- **Hình minh họa:** `v1_vs_v2_comparison.png`.
- *Speaker note:* Mọi bước nhảy ở từng tầng (CF, Sequential, Contrastive, Stage-2) đều vượt ngưỡng kiểm định thống kê với khoảng tin cậy hẹp.

---

### Slide 13: Ablation & Các kết quả thực nghiệm trung thực (RQ2, RQ3)
- **Ablation Hybrid & SASRec:** Bỏ `sequential` khiến Hybrid rơi từ `0.1006 -> 0.0728`; bỏ `content` nhích lên `0.1043`. Ở `SASRec`, ngữ cảnh đầy đủ đẩy `Recall@1` +35,6% (`0.0259` vs `0.0191`) trong khi `id_only` giữ `Recall@10 = 0.1720`.
- **Kết quả âm cần ghi nhận:** `gBCE` tổng 64 mẫu âm gây lệch gradient (`val_NDCG@10 = 0.0806`), `CL4SRec` v1 thua `SASRec` v1 (`0.0890` vs `0.0901`). Phân tích lỗi này trực tiếp dẫn tới `LA-Softmax` và `CoSeRec`.
- **Hình minh họa:** `ablation_chart.png`.
- *Speaker note:* Việc báo cáo trung thực các thử nghiệm chưa đạt ở bước đầu giúp minh bạch quá trình tối ưu hệ thống.

---

### Slide 14: Hiệu năng theo Lát cắt -- Giải quyết dứt điểm "Nghẽn Manhattan"
- **Lát cắt địa lý & độ dài chuỗi (`ltr_lgbm` v1 $\rightarrow$ v2 `NDCG@10`):**
  - `manhattan` (`13,891` queries): `0.1448 ->` **`0.2259` (+56,0%)**; `Recall@1`: `0.0772 -> 0.1417`.
  - `short_trail` (`10,798`): `0.1579 -> 0.2381` (+50,8%).
  - `medium_trail` (`5,595`): `0.1619 -> 0.2518` (+55,5%).
  - `long_trail` (`2,016`): `0.2031 -> 0.3087` (`R@10 = 0.4355`).
  - `outer_boroughs` (`4,518`): `0.2233 -> 0.3240` (+45,1%).
- **Hình minh họa:** `slice_performance.png`.
- *Speaker note:* Việc giữ cứng Nearest-150 theo Haversine ở Stage-1 đã giải quyết triệt để nút thắt tại Manhattan.

---

### Slide 15: Phân rã Head / Mid / Tail & Đánh giá Phản thực tế IPS / SNIPS
- **Head / Mid / Tail (`ltr_lgbm` v2 `NDCG@10` / `R@10`):** Head (`12,351`) `0.3189 / 0.4430`; Mid (`2,872`) `0.1911 / 0.2939` (`7.3x` `SASRec` v1); Tail (`1,550`) `0.0735 / 0.1477`.
- **Đóng góp chống thiên lệch của `LightGCL`:** `Tail R@10 = 0.1129`, gấp **11,7 lần** `cf_bpr` (`0.0097`).
- **Ước lượng không thiên lệch `SNIPS_NDCG@10`:** `ltr_lgbm` v2 dẫn đầu **`0.2078`** (`SNIPS_R@10 = 0.3078`), `transition_graph = 0.1616`, `st_sasrec_plus = 0.0805` (vs `SASRec` v1 `0.0565`).
- **Hình minh họa:** `head_mid_tail_chart.png`.
- *Speaker note:* Dưới góc độ đánh giá phản thực tế IPS/SNIPS lẫn nhóm đuôi dài, cải thiện của hệ thống v2 đều giữ vững biên độ lớn.

---

### Slide 16: Beyond-Accuracy, Kiểm toán Công bằng & Cold-Item (4.608 POIs)
- **Beyond-Accuracy:** `ltr_lgbm` v2 giảm `Top1Pct_Pop_Share` từ `38,78% ->` **`31,03%`** (`st_sasrec_plus` từ `50,66% -> 33,74%`), nâng `LongTail_Ratio` lên **`20,87%`**, `Novelty@10 = 13.03`, `Coverage@10 = 0.6023`.
- **Fairness Audit:** Sai lệch lộ diện Manhattan `0.0114` (`76,59%` vs GT `75,46%`); phủ `490/569` danh mục (`Cat_JSD = 0.0114`; `st_sasrec_plus` thấp nhất `0.0098`).
- **Inductive Cold-Item (`1,636` trails / `4,608` POI mới):** `spatial_only` `NDCG@10 = 0.1220`, `st_plus_inductive_spatial = 0.1188` (`Cov@10 = 0.9201`, vượt `inductive_content_spatial` v1 `0.0969`).
- **Hình minh họa:** `accuracy_vs_novelty.png`.
- *Speaker note:* Hệ thống đạt đồng thời tăng độ chính xác và mở rộng độ phủ, giảm tập trung vào nhóm top 1% địa điểm.

---

### Slide 17: Kiến trúc Hệ thống Phục vụ CPU (`< 150 ms`) & Chức năng Nâng cao
- **Pipeline Online (FastAPI CPU + React/Leaflet):**
  - Pre-cache embedding matrix & vector hóa MMR $\rightarrow$ toàn bộ 12 mô hình phục vụ **`< 150 ms`**.
  - **Switching Hybrid (`routing_mode`):** `ltr_v2_full`, `switching_cold_trail`, `switching_cold_gps`.
  - **Explainability (`TreeSHAP`):** Gọi `pred_contrib=True` trên Top-$K$ cuối (`< 1 ms`), hiển thị 3 yếu tố quyết định.
  - **Constraint Relaxation & Dynamic Critiquing:** Tự động nới lỏng khi rỗng kèm `Repair Proposal`; chỉnh hạng trực tiếp qua `Closer`, `More Novel`, `Diff Category`, `Similar Vibe`, `Dismiss`.
- *Speaker note:* Phần backend chỉ sử dụng CPU nhưng giữ trọn năng lực giải thích TreeSHAP và tinh chỉnh tương tác thời gian thực.

---

### Slide 18: Kịch bản Demo Trực quan trên Bản đồ NYC
1. **Returning Tourist Mode:** Chọn hành trình test tại Manhattan, bật `Ground-Truth Next POI`, đối chiếu `ltr_lgbm` v2 với `popularity` và `SASRec`, mở popup `Scores` xem **TreeSHAP Top Drivers**.
2. **Cold-Start & Dynamic Critiquing:** Chuyển sang `Cold-Start Tourist`, chấm điểm trên bản đồ Leaflet hoặc tìm địa điểm (có địa chỉ phụ và nút `Locate`), bấm `More Novel` / `Diff Category` để xem xếp hạng thay đổi tức thì.
3. **Constraint Relaxation:** Chọn bán kính `0.5 km` cùng danh mục hiếm để quan sát thông báo `Repair Proposal` nới bán kính tự động.
- *Speaker note:* Em xin phép chuyển sang phần trình diễn trực tiếp trên ứng dụng web kết nối API FastAPI chạy tại localhost.

---

### Slide 19: Khó khăn Kỹ thuật -- Nguyên nhân -- Giải pháp
- **Stage-1 recall thấp tại Manhattan (`46,34%`):** Cắt Top-400 trong `15 km` theo `global_pop` $\rightarrow$ Đổi sang hợp 5 nguồn giữ cứng **Nearest-150 Haversine** (`60,81%`).
- **`gBCE` hội tụ chậm (`0.0806`):** 64 hạng tử `softplus(neg)` gây lệch gradient 255:1 $\rightarrow$ Chuyển sang **LA-Softmax ($\tau_{la}=0.10$) + 15% Geo-Hard Negatives** (`0.1205`).
- **`CL4SRec` suy giảm chuỗi ngắn:** Phép *Crop/Mask* phá chuỗi độ dài 2 $\rightarrow$ Đổi sang **`CoSeRec`** (*Insert/Substitute* ItemCF-IUF + *SimCSE*).
- **Cold-start API `155,35 ms`:** Lặp `.cpu().numpy()` và vòng scalar MMR $\rightarrow$ Cache matrix khởi động + vector hóa MMR (`15/15 pytest PASSED < 150 ms`).
- *Speaker note:* Toàn bộ bài học kỹ thuật đều được kiểm chứng định lượng qua log huấn luyện và bộ 15 unit/API tests.

---

### Slide 20: Phân định nguồn gốc, Hạn chế và Hướng phát triển
- **Phân định nguồn gốc (Attribution):** Tái sử dụng dữ liệu công khai `Massive-STEPS-New-York` và các thư viện (`PyTorch`, `implicit`, `LightGBM`, `FastAPI`, `React`, `Leaflet`); nhóm tự thiết kế pipeline chống rò rỉ, 12 mô hình, bộ kiểm toán thống kê/IPS/Fairness, API CPU và giao diện bản đồ.
- **Hạn chế:** Tập `cold_user` offline (`n = 11`) không đủ ngữ cảnh lịch sử; chưa mô hình hóa siêu đồ thị liên phiên (`STHGCN`) và văn bản review.
- **Hướng phát triển:** Bổ sung `STHGCN`, biểu diễn văn bản đánh giá POI và hỏi sở thích chủ động khi người dùng mới đăng nhập.
- *Speaker note:* Những hạn chế nêu trên định hướng rõ ràng cho việc mở rộng mô hình đồ thị siêu cạnh ở giai đoạn tiếp theo.

---

### Slide 21: Kết luận
- Hoàn thiện hệ thống Next-POI **12 mô hình** bám sát lý thuyết IT4613 và nghiên cứu 2020--2025.
- Nâng hiệu năng đầu bảng `ltr_lgbm` từ `NDCG@10 = 0.1641` (v1) lên **`0.2500` (v2, +52,4%)**, `Recall@10 = 0.3555`, `Coverage@10 = 0.6023`, `Manhattan +56,0%` ($p_{\text{Holm}} < 10^{-100}$).
- Triển khai thực tế trên CPU `< 150 ms` với **TreeSHAP**, **Switching Hybrid**, **Constraint Relaxation**, và **Dynamic Critiquing**; toàn bộ `15/15` kiểm thử đạt chuẩn.
- *Speaker note:* Cảm ơn thầy/cô và các bạn đã lắng nghe; nhóm em sẵn sàng trả lời câu hỏi và trình diễn trực tiếp trên hệ thống.

---

### Slide Dự phòng 1 (Q&A): Bảng chi tiết 12 mô hình & Định nghĩa độ đo
- Chứa toàn bộ 13 hàng so sánh (`12 mô hình` + `ltr_lgbm v1`) kèm công thức `NDCG@10`, `SNIPS_NDCG@10`, `Coverage@10`, `ILD@10`, và `Category_Exposure_JSD`.
- *Speaker note:* Dùng khi hội đồng hỏi chi tiết từng con số giữa các phiên bản mô hình.

### Slide Dự phòng 2 (Q&A): Kết quả chi tiết Head/Mid/Tail & Case Studies (`case_studies.json`)
- Bảng đầy đủ Head (`12,351`), Mid (`2,872`), Tail (`1,550`) cùng ví dụ đối chứng thành công (`2013_1024340`: `JP Bridal`) và thất bại (`2013_1014086`: `Industry Bar` quanh Times Square).
- *Speaker note:* Dùng khi giải thích hành vi mô hình trên nhóm địa điểm ít phổ biến và phân tích lỗi thực tế.

### Slide Dự phòng 3 (Q&A): Tài nguyên GPU & Quản lý nhánh Git
- Bảng Peak VRAM (`lightgcl`: `222.67 MB`, `st_sasrec_plus`: `260.42 MB`, `coserec`: `508.98 MB` trên RTX 3060 6 GB) và lệnh tái lập nhanh trên `archive/v1-baseline` và `feat/recsys-v2-upgrades`.
- *Speaker note:* Dùng khi trao đổi về giới hạn phần cứng và khả năng tái lập kết quả nghiên cứu.
