# HỆ THỐNG GỢI Ý ĐỊA ĐIỂM DU LỊCH TIẾP THEO THEO NGỮ CẢNH TẠI NEW YORK (NEXT-POI RECOMMENDER SYSTEM)

**Trường Công nghệ Thông tin và Truyền thông -- Đại học Bách khoa Hà Nội (HUST -- SoICT)**  
**Học phần:** IT4613 -- Hệ Gợi Ý (Recommender Systems) | **Mã lớp:** `[Điền mã lớp]`  
**Giảng viên hướng dẫn:** `[Điền tên GVHD]`  
**Nhóm thực hiện:** `[Điền họ tên & MSSV thành viên]`  
**Nhánh mã nguồn đối chiếu:** `archive/v1-baseline` (v1) và `feat/recsys-v2-upgrades` (v2)  
**Thời gian hoàn thành:** Tháng 12 năm 2026

---

## Tóm tắt (Abstract)

Bài toán Next-POI recommendation trong du lịch đô thị đòi hỏi mô hình hóa đồng thời chuỗi chuyển tiếp hành vi, ngữ nghĩa danh mục, tương tác người dùng--địa điểm, và ràng buộc khoảng cách địa lý dưới giới hạn nghiêm ngặt về phần cứng huấn luyện và độ trễ phục vụ. Trên bộ dữ liệu chuẩn `CRUISEResearchGroup/Massive-STEPS-New-York` (`tabular`, `272,368` check-in, `92,041` hành trình, `39,113` POI huấn luyện), đồ án này thiết kế, triển khai và đánh giá hệ thống Next-POI hoàn chỉnh qua hai giai đoạn phát triển (`v1` và `v2`) dưới chuẩn giao diện thống nhất `BaseRecommender` và giao thức **full-ranking** trên toàn bộ danh mục (không dùng negative sampling khi đánh giá).

Hệ thống v2 mở rộng từ 8 mô hình nền tảng (Popularity, BPR-MF, Content-Based, SASRec, CL4SRec, Weighted Hybrid, Hybrid RRF, LightGBM LambdaRank v1) lên **12 mô hình**, bổ sung `TransitionGraph` (đồ thị chuyển tiếp toàn cục phạt độ phổ biến + PIF + khung giờ), `LightGCL` (Graph Contrastive Learning dùng SVD rút gọn), `STSASRecPlus` (attention thiên lệch khoảng cách--thời gian từng cặp, hợp nhất long-term user, xoay vector theo giờ mục tiêu, Content Gate, Geo-Hard Negatives và Logit-Adjusted Sampled Softmax), `CoSeRec` (tăng cường thích ứng độ dài dựa trên ItemCF-IUF + địa lý), cùng bộ tái xếp hạng Stage-2 `ltr_lgbm` v2 (hợp 5 nguồn Stage-1 và 30 đặc trưng). Trên tập `test` gồm `18,409` hành trình, **`ltr_lgbm` v2 đạt Recall@1 = 0.1578 (+79.1% so với v1), Recall@10 = 0.3555 (+40.0%), NDCG@10 = 0.2500 (+52.4%), MRR@10 = 0.2170 (+59.4%), và Coverage@10 = 0.6023** ($p_{\text{Holm}} < 10^{-100}$). Tại lát cắt `manhattan`, `NDCG@10` tăng từ `0.1448` lên `0.2259` (+56.0%). Toàn bộ 12 mô hình được triển khai hoàn toàn trên CPU qua FastAPI với độ trễ p95 `< 150 ms` cùng giao diện React + Leaflet tích hợp giải thích TreeSHAP, Switching Hybrid, Constraint Relaxation và Dynamic Critiquing.

**Từ khóa:** Next-POI Recommendation, Spatio-Temporal Self-Attention, Graph Contrastive Learning, Two-Stage Learning-to-Rank, TreeSHAP, IPS/SNIPS, Cold-Start, Full-Ranking.

---

## Bảng phân công công việc và Danh mục ký hiệu

| STT | Thành viên | MSSV | Nhiệm vụ chính | Tỷ lệ đóng góp | Đánh giá nhóm |
| --- | --- | --- | --- | --- | --- |
| 1 | `[Họ tên 1]` | `[MSSV]` | EDA, Preprocessing, Chống rò rỉ, Test Suite | `[...%]` | `[...]` |
| 2 | `[Họ tên 2]` | `[MSSV]` | Mô hình Cổ điển, TransitionGraph, LightGCL | `[...%]` | `[...]` |
| 3 | `[Họ tên 3]` | `[MSSV]` | STSASRec+, CoSeRec, Ablation & Stage-2 LTR | `[...%]` | `[...]` |
| 4 | `[Họ tên 4]` | `[MSSV]` | Kiểm toán thống kê, FastAPI Backend & React UI | `[...%]` | `[...]` |

**Danh mục thuật ngữ viết tắt giữ nguyên tiếng Anh:** Next-POI (Point-of-Interest kế tiếp), CF (Collaborative Filtering), BPR-MF (Bayesian Personalized Ranking Matrix Factorization), PIF (Personalized Item Frequency), OOV (Out-of-Vocabulary), ILD (Intra-List Diversity), IPS/SNIPS (Inverse Propensity Scoring / Self-Normalized IPS), JSD (Jensen-Shannon Divergence), LTR (Learning-to-Rank), MMR (Maximal Marginal Relevance), TreeSHAP (Tree SHapley Additive exPlanations).

---

## Chương 1. Giới thiệu bài toán

### 1.1 Động lực nghiên cứu
Khác với gợi ý phim hoặc thương mại điện tử tĩnh, bài toán Next-POI trong du lịch đô thị chịu đồng thời ba ràng buộc đặc thù:
1. **Động học tuần tự gắn ngữ cảnh:** Check-in tạo thành hành trình có thứ tự thời gian (ví dụ: tham quan bảo tàng rồi ghé quán cà phê gần đó). Hành vi phụ thuộc mạnh vào khung giờ trong ngày và khoảng cách thời gian giữa các điểm dừng.
2. **Ràng buộc vật lý theo không gian:** Một địa điểm rất nổi tiếng nhưng cách vị trí hiện tại 10 km không phù hợp với khách du lịch đang tìm điểm dừng đi bộ trong bán kính `1.5 km`.
3. **Vấn đề cold-start và độ thưa cực lớn:** Hệ thống thực tế liên tục gặp khách vãng lai chưa có tài khoản (`cold_user`) và các địa điểm mới khai trương vắng mặt trong ma trận tương tác lịch sử (`cold_item`, chiếm `8.89%` mục tiêu tập `test`).

### 1.2 Phát biểu bài toán (Problem Formulation)
Cho tập người dùng $\mathcal{U}$ và tập địa điểm $\mathcal{V}$, mỗi POI $v \in \mathcal{V}$ gắn với danh mục $c_v$, tọa độ WGS84 $(\text{lat}_v, \text{lon}_v)$, tên và địa chỉ. Với hành trình đã qua đến bước $t$:
$$S = \big((p_1, \tau_1), (p_2, \tau_2), \dots, (p_t, \tau_t)\big), \quad p_i \in \mathcal{V}$$
cùng định danh người dùng $u \in \mathcal{U} \cup \{\text{cold-start}\}$, thời điểm truy vấn dự kiến $h_{\text{next}}$, và các ràng buộc kiến thức (bán kính tối đa $R_{\max}$, danh mục ưu tiên $\mathcal{C}_{\text{pref}}$, tham số đa dạng $\lambda_{\text{MMR}} \in [0, 1]$), mục tiêu là tính điểm và xếp hạng toàn bộ danh mục $\mathcal{V}$ (hoặc tập thỏa mãn ràng buộc khi phục vụ online) để dự đoán địa điểm $p_{t+1}$.

### 1.3 Năm câu hỏi nghiên cứu (RQ1--RQ5)
- **RQ1 (Tiến bộ mô hình & Ý nghĩa thống kê):** Các mô hình nâng cấp theo bài giảng IT4613 (`LightGCL`, `TransitionGraph`, `STSASRecPlus`, `CoSeRec`, `ltr_lgbm` v2) có đạt mức tăng có ý nghĩa thống kê trên giao thức full-ranking `39,113` POI và ổn định qua nhiều seed so với phiên bản `v1` không?
- **RQ2 (Phân rã thành phần — Ablation):** Các đặc trưng ngữ cảnh (danh mục, thời gian tuần hoàn, delta) và từng nguồn truy hồi (PIF, LightGCL, TransitionGraph, STSASRec+) đóng góp thế nào trong cấu trúc tuần tự và Stage-2?
- **RQ3 (Khắc phục nút thắt v1 & Điều chỉnh thực nghiệm):** Làm thế nào để khắc phục tình trạng `Recall@1` thấp của Weighted Hybrid, hiện tượng `CL4SRec` phá hủy chuỗi ngắn, trần thu hồi Stage-1 thấp (`46.34%`) tại Manhattan, và mất cân bằng gradient của `gBCE`?
- **RQ4 (Đánh giá theo lát cắt, Cold-Start & Kiểm toán Beyond-Accuracy):** Hệ thống hoạt động ra sao trên từng độ dài chuỗi, Manhattan so với ngoại thành, các nhóm Head/Mid/Tail, ước lượng phản thực tế IPS/SNIPS, độ công bằng địa lý--danh mục (JSD), và `4,608` POI chưa từng thấy?
- **RQ5 (Triển khai thực tế & Tính giải thích):** Hệ thống có thể phục vụ đồng thời 12 mô hình trên CPU dưới `150 ms` kèm giải thích TreeSHAP, Switching Hybrid, Constraint Relaxation và Dynamic Critiquing hay không?

---

## Chương 2. Cơ sở lý thuyết và Công trình liên quan

Hệ thống v2 được thiết kế bằng cách ánh xạ trực tiếp lý thuyết bài giảng IT4613 (*TS. Ngô Văn Linh, ĐHBK Hà Nội*) và các công trình Next-POI / RecSys giai đoạn 2020--2025:

1. **Lọc cộng tác & Đồ thị (Chương 2, 3, 10.5.2 bài giảng):** Bên cạnh chuẩn `BPR-MF` (tối ưu cặp $\ln \sigma(\hat{x}_{ui} - \hat{x}_{uj})$), **LightGCL** (Cai et al., ICLR 2023; Chương 10.5.2 tr. 178) kết hợp lan truyền đồ thị 2 lớp chuẩn **LightGCN** với nhánh tương phản toàn cục sinh từ phân rã SVD rút gọn ($A' = U_q \Sigma_q V_q^\top$, $q = 16$). Thiết kế này giúp lọc nhiễu tương tác thưa và giảm thiên lệch độ phổ biến.
2. **Đồ thị chuyển tiếp & Tần suất cá nhân (Chương 6.2.3):** Dựa trên độ tương đồng có điều kiện phạt độ phổ biến (tr. 102) và **GETNext** (SIGIR 2022), ma trận chuyển tiếp có hướng chuẩn hóa $\text{freq}(u \to v) / (\text{out}(u)^\alpha \cdot \text{in}(v)^\beta)$ nắm bắt dòng chảy không gian toàn thành phố. Kết hợp cùng **PIF** từ **STAN** (WWW 2021) giúp nắm bắt hành vi quay lại địa điểm quen.
3. **Mô hình tuần tự theo ngữ cảnh & Học tương phản (Chương 6, 9, 10):**
   - **TiSASRec** (Li et al., WSDM 2020; Chương 6.5.7 tr. 117) và **STAN** (WWW 2021) đưa khoảng cách địa lý $\Delta d_{m,n}$ và khoảng thời gian $\Delta t_{m,n}$ giữa mọi cặp bước vào trọng số self-attention.
   - **LSTUR** (Chương 9.5 tr. 156) kết hợp biểu diễn người dùng dài hạn với trạng thái chuỗi ngắn hạn.
   - **ROTAN** (KDD 2024) truyền cảm hứng phép xoay 2 chiều vector truy vấn theo khung giờ mục tiêu.
   - **GeoSAN** (KDD 2020) và **LoTNext** (NeurIPS 2024) gợi ý lấy mẫu âm khó theo địa lý (Geo-Hard Negatives) kết hợp điều chỉnh logit theo xác suất tiên nghiệm ($\tau_{la}\log \pi_i$) để giảm thiên lệch về nhóm Head.
   - **CoSeRec** (ICDE 2022; Chương 10.4 tr. 172) và **SimCSE / ECL-SR** (Chương 10.1.3 & 10.5.1 tr. 176) thay thế các phép cắt/đảo ngẫu nhiên của `CL4SRec` trên chuỗi ngắn bằng phép **Insert / Substitute dựa trên ItemCF-IUF** và **SimCSE dropout view**.
4. **Hệ gợi ý lai, Tri thức & Đánh giá đa chiều (Chương 1, 5, 7, 8):** Hệ thống sử dụng **Cascade Hybrid** hai giai đoạn (Chương 7.5.2 tr. 128), **Switching Hybrid** theo ngữ cảnh cold-start (Chương 7.4.4 tr. 127), **Constraint Relaxation & Repair Proposals** (Chương 5.5.2 tr. 95), **Dynamic Critiquing & Rocchio** (Chương 4.2.3 & 5.6 tr. 96), và kiểm toán phản thực tế **IPS/SNIPS**, **Head/Mid/Tail**, **Fairness JSD** (Chương 1.1.1 tr. 16--18).

### Định nghĩa độ đo đánh giá
- **Độ chính xác xếp hạng (`K = 1, 5, 10`):** `Recall@K` (tỷ lệ truy vấn có đúng POI đích trong Top-$K$), `NDCG@K` (có trọng số vị trí $1/\log_2(\text{rank}+1)$), `MRR@10`, và `in_vocab Recall@10` (chỉ tính trên 91.11% mục tiêu có mặt trong tập `train`).
- **Ngoài độ chính xác (Beyond-Accuracy):** `Coverage@10` (tỷ lệ POI trong catalog được gợi ý), `Novelty@10` ($\mathbb{E}[-\log_2 p(v)]$), `ILD@10` (tỷ lệ khác danh mục theo cặp trong Top-10), `Top1Pct_Pop_Share` (tỷ trọng gợi ý rơi vào top 1% POI phổ biến nhất), và `LongTail_Ratio` (tỷ trọng rơi vào 80% POI ít phổ biến).
- **Đánh giá phản thực tế & Công bằng:** Với propensity $p_i = \text{clip}((\text{pop}_i / \max \text{pop})^{0.5}, 0.01, 1.0)$ và trọng số $w_q = 1/p_{i_q}$, tính `SNIPS_NDCG@10` $= \frac{\sum w_q \cdot \text{NDCG@10}_q}{\sum w_q}$. Độ lệch phân bố địa lý/danh mục so với ground-truth đo bằng Jensen-Shannon Divergence (`JSD`, nhỏ hơn là công bằng hơn).

---

## Chương 3. Dữ liệu, Phân tích Khám phá (EDA) và Chống rò rỉ dữ liệu

### 3.1 Phân chia dữ liệu chuẩn
Hệ thống sử dụng nguyên vẹn ba tập chia chính thức `train`, `validation`, `test` của `CRUISEResearchGroup/Massive-STEPS-New-York` (chỉ giữ hành trình có độ dài $\ge 2$).

| Tập dữ liệu | Số Check-in | Số Trails ($\ge 2$) | Số Users | Số POIs | Số Danh mục | Tỷ lệ OOV Target |
| --- | --- | --- | --- | --- | --- | --- |
| `train` | 190,740 | 64,428 | 6,917 | 39,113 | 569 | 0.00% |
| `validation` | 27,201 | 9,204 | 3,874 | 13,306 | 464 | 9.18% |
| `test` | 54,427 | 18,409 | 6,227 | 20,416 | 502 | 8.89% |

### 3.2 Phát hiện chính từ EDA
1. **Độ thưa cực cao:** Chỉ có `129,137` cặp User--POI duy nhất trên ma trận `6,917 x 39,113`, tương ứng mật độ **0.048%**.
2. **Thiên lệch chuỗi ngắn:** `58.6%` tập `test` (`10,798 / 18,409` trails) có độ dài 2 (chỉ có 1 điểm lịch sử trước mục tiêu), chỉ `10.95%` (`2,016` trails) có từ 5 điểm trở lên.
3. **Tập trung không gian tại Manhattan:** `75.5%` điểm cuối lịch sử (`13,891` trails) tập trung tại Manhattan; `24.5%` (`4,518` trails) ở các quận ngoại thành.
4. **Dữ liệu khuyết đồng thời:** Khoảng `7.2%` check-in (`13,806` train; `2,017` val; `4,011` test) khuyết đồng thời `latitude`, `longitude` và `name`, nhưng `venue_city_latitude`, `venue_city_longitude`, `venue_category` và `venue_city` khuyết `0` dòng.

![Phân bố độ dài hành trình và Top danh mục](../../artifacts/eda/trajectory_length_dist.png)
![Top danh mục phổ biến](../../artifacts/eda/top_categories.png)
![Bản đồ mật độ check-in tại New York](../../artifacts/eda/spatial_heatmap.png)

### 3.3 Quy trình tiền xử lý và Chống rò rỉ dữ liệu
- **Điền khuyết tất định (`_impute_missing`):** Thay tọa độ khuyết bằng tọa độ cấp thành phố, gán nhãn `has_exact_coords`, và sinh tên dự phòng từ danh mục + thành phố + `venue_id`.
- **Ánh xạ chỉ từ tập `train`:** `0 = PAD`, `1 = OOV`; mọi POI mới ở `validation` (`9.18%`) và `test` (`8.89%`) được ánh xạ về `1`. Không sử dụng thông tin `test` trong từ điển hay trọng số mô hình.
- **Đặc trưng nhân quả và chỉ mục không gian:** Chuẩn hóa giờ/thứ thành 4 giá trị tuần hoàn (`sin/cos`), delta khoảng cách--thời gian tính nhân quả từ bước trước, và dựng `BallTree` theo hệ đo `haversine` trên đúng `39,113` POI tập `train`. Tập `validation` được dùng tách biệt để early stopping và huấn luyện `ltr_lgbm`; tập `test` chỉ đánh giá một lần cuối cùng. Toàn bộ bất biến không rò rỉ được kiểm chứng tự động qua `tests/test_data_integrity.py`.

---

## Chương 4. Phương pháp và Kiến trúc hệ thống

### 4.1 Kiến trúc tổng thể hai giai đoạn (v2)
Hệ thống v2 tổ chức theo mô hình công nghiệp **Multi-Source Retrieval (Stage 1) -> 30-Feature LambdaRank + TreeSHAP (Stage 2) -> Knowledge-Based Post-Processing (Switching + Relaxation + Critiquing + MMR)**:
- **Giai đoạn 1 (Truy hồi đa nguồn):** Khắc phục lỗi cũ của v1 (vốn lấy `15 km` rồi cắt Top-400 thuần theo `global_pop` khiến Manhattan bị nghẽn và chỉ đạt `46.34%` candidate recall). Phiên bản v2 hợp nhất 5 kênh bổ trợ: (1) **Nearest-150 thực tế** theo Haversine; (2) Top-150 phổ biến cục bộ trong `5 km`; (3) Top-100 điểm chuyển tiếp từ `TransitionGraph`; (4) Hợp Top-80 `STSASRecPlus`, Top-60 `CoSeRec`, Top-60 `LightGCL`, Top-60 `SASRec`, Top-40 `CF-BPR`; (5) Top-50 lịch sử cá nhân `PIF`. Nhờ đó, **trần thu hồi Stage-1 trên validation tăng từ `46.34%` lên `60.81%`**.

### 4.2 Thiết kế các mô hình mới ở v2
1. **`TransitionGraphRecommender` (`src/models/transition_graph.py`):**
   - Ma trận chuyển tiếp `POI -> POI` chuẩn hóa phạt độ phổ biến nguồn/đích ($\alpha = 0.5, \beta = 0.35$) lưu ở dạng CSR tối ưu tra cứu O(log deg).
   - Xác suất chuyển tiếp danh mục theo 6 khung giờ 4 tiếng `P(c_{t+1} | c_t, time_bin)`, tần suất ghé lại cá nhân `PIF`, trọng tâm hoạt động của user (`user_centroids`), và độ phổ biến theo khung giờ.
2. **`LightGCLRecommender` (`src/models/lightgcl.py`):**
   - Dựng ma trận chuẩn hóa đối xứng $A_{\text{norm}} = D_u^{-1/2} R D_i^{-1/2}$ trên `129,137` cạnh tương tác, thực hiện 2 lớp lan truyền LightGCN song song với nhánh SVD rút gọn ($q = 16$).
   - **Hiệu chỉnh cân bằng Loss:** Dùng **16 mẫu âm BPR** mỗi cạnh dương kết hợp `cl_weight = 0.02` (trung bình InfoNCE của user và item), tránh để nhánh tương phản lấn át BPR; peak VRAM `222.67 MB`.
3. **`STSASRecPlusRecommender` (`src/models/st_sasrec_plus.py`):**
   - **Pairwise Spatio-Temporal Attention Bias:** Cộng trực tiếp embedding xô khoảng cách Haversine (16 mức log) và xô chênh lệch thời gian (16 mức log) giữa mọi cặp $(m, n)$ vào attention logits trước causal mask.
   - **LSTUR Long-Term User Fusion:** Hợp nhất có cổng (sigmoid gate) giữa vector chuỗi ngắn hạn và `user_emb` (với `user_dropout = 0.2` để giữ khả năng tổng quát cho cold-user).
   - **ROTAN Time-Rotation:** Ánh xạ ngữ cảnh thời điểm đích qua MLP thành góc quay $\theta \in [-\pi, \pi]$ xoay từng cặp chiều vector truy vấn.
   - **Content Gate quy nạp:** `item_e = id_e + gate * meta_e` cho warm POI và thuần `meta_e(cat, lat, lon)` cho cold POI.
   - **Điều chỉnh hàm mất mát thực nghiệm:** Thử nghiệm ban đầu dùng `gBCE` tổng 64 mẫu âm gây mất cân bằng gradient 255:1 (`val_NDCG@10 = 0.0806`). Chuyển sang **Sampled Softmax Cross-Entropy với Logit Adjustment ($\tau_{la} = 0.10$) và 15% GPU Geo-Hard Negatives** giúp đẩy `val_NDCG@10` lên **`0.1184`** (peak VRAM `260.42 MB`).
4. **`CoSeRecRecommender` (`src/models/coserec.py`):**
   - Xây dựng bảng 8 POI tương đồng gần nhất theo không gian + đồng xuất hiện **ItemCF-IUF** (`1 / log(1 + |I_u|)`) + đồng danh mục.
   - Áp dụng **tăng cường thích ứng độ dài**: chuỗi ngắn (`len <= 3`) chỉ dùng *Insert* (50%/45%), *Substitute* (30%), và *SimCSE dropout view*, loại bỏ hoàn toàn *Crop/Reorder* trên chuỗi ngắn; chuỗi dài (`len >= 4`) dùng đồng đều cả 5 phép biến đổi.
5. **`ltr_lgbm` v2 (`src/models/reranker_ltr.py`):**
   - Mở rộng từ 18 lên **30 đặc trưng** (`st_plus`, `coserec`, `lightgcl`, `transition_graph` PIF/time-slot/centroid, cộng các điểm/nghịch đảo hạng từ v1). Huấn luyện `LightGBM LambdaRank` (75%/25% tập `validation`, `early_stopping=50`, dừng tại cây thứ `47`).
   - Tỷ trọng gain hàng đầu trên validation: `user_poi_pif_log` (`51.54%`), `lightgcl_rank_inv` (`11.01%`), `dist_km` (`5.21%`), `st_plus_rank_inv` (`5.20%`), `coserec_rank_inv` (`3.60%`), `user_cat_ratio` (`3.00%`), `pop_score` (`2.65%`), `poi_time_slot_pop` (`2.20%`).

---

## Chương 5. Thực nghiệm, Kết quả và Thảo luận

### 5.1 Bảng kết quả chính trên toàn bộ tập Test (`18,409` trails, Full Ranking `39,113` POIs)

| Mô hình | Recall@1 $\uparrow$ | Recall@5 $\uparrow$ | Recall@10 $\uparrow$ | NDCG@5 $\uparrow$ | NDCG@10 $\uparrow$ | MRR@10 $\uparrow$ | Coverage@10 $\uparrow$ | In-Voc R@10 $\uparrow$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `popularity` (v1) | 0.0138 | 0.0425 | 0.0648 | 0.0283 | 0.0355 | 0.0266 | 0.0184 | 0.0711 |
| `cf_bpr` (v1) | 0.0169 | 0.0545 | 0.0859 | 0.0356 | 0.0457 | 0.0335 | 0.2135 | 0.0943 |
| `content_based` (v1) | 0.0022 | 0.0183 | 0.0294 | 0.0106 | 0.0142 | 0.0095 | **0.8190** | 0.0323 |
| `lightgcl` (v2 mới) | 0.0144 | 0.0681 | 0.1251 | 0.0409 | 0.0590 | 0.0393 | 0.3940 | 0.1373 |
| `sequential` (`SASRec` v1) | 0.0259 | 0.1225 | 0.1626 | 0.0771 | 0.0901 | 0.0674 | 0.3616 | 0.1785 |
| `sequential_cl` (`CL4SRec` v1) | 0.0253 | 0.1225 | 0.1600 | 0.0768 | 0.0890 | 0.0666 | 0.3537 | 0.1756 |
| `coserec` (v2 mới) | 0.0595 | 0.1313 | 0.1649 | 0.0971 | 0.1080 | 0.0903 | 0.4193 | 0.1809 |
| `st_sasrec_plus` (v2 mới) | 0.0671 | 0.1461 | 0.1821 | 0.1088 | 0.1205 | 0.1012 | 0.4132 | 0.1998 |
| `hybrid` (Weighted v1) | 0.0121 | 0.1467 | 0.1989 | 0.0836 | 0.1006 | 0.0697 | 0.4297 | 0.2183 |
| `hybrid_rrf` (v1) | 0.0148 | 0.1334 | 0.1740 | 0.0781 | 0.0913 | 0.0652 | 0.3729 | 0.1910 |
| `transition_graph` (v2 mới) | <u>0.1141</u> | <u>0.2460</u> | <u>0.3068</u> | <u>0.1825</u> | <u>0.2021</u> | <u>0.1696</u> | 0.5540 | <u>0.3367</u> |
| `ltr_lgbm` v1 *(snapshot)* | 0.0881 | 0.2022 | 0.2539 | 0.1473 | 0.1641 | 0.1361 | 0.4520 | 0.2787 |
| **`ltr_lgbm` v2 (Tốt nhất)** | **0.1578** | **0.2951** | **0.3555** | **0.2305** | **0.2500** | **0.2170** | <u>0.6023</u> | **0.3902** |

![So sánh benchmark 12 mô hình](../../artifacts/benchmark_comparison.png)
![Đối chiếu trực tiếp v1 vs v2](../../artifacts/experiments/v1_vs_v2_comparison.png)

### 5.2 Kiểm định ý nghĩa thống kê và Độ ổn định đa seed (RQ1)
Sử dụng 5,000-resample Paired Bootstrap (khoảng tin cậy 95%) kết hợp kiểm định Wilcoxon hiệu chỉnh Holm-Bonferroni trên `18,409` hành trình `test`:
- `ltr_lgbm` v2 vs `ltr_lgbm` v1: chênh lệch `NDCG@10 = +0.0859`, CI `[+0.0819, +0.0901]`, `p_holm < 1e-100`.
- `ltr_lgbm` v2 vs `st_sasrec_plus`: `+0.1295`, CI `[+0.1254, +0.1336]`, `p_holm < 1e-100`.
- `st_sasrec_plus` vs `sequential` (v1): `+0.0303` (`+33.7%`), CI `[+0.0273, +0.0335]`, `p_holm = 3.34e-75`.
- `coserec` vs `sequential_cl` (v1): `+0.0190` (`+21.3%`), CI `[+0.0160, +0.0221]`, `p_holm = 4.69e-32`.
- `lightgcl` vs `cf_bpr`: `+0.0134` (`+29.1%`), CI `[+0.0107, +0.0160]`, `p_holm = 2.53e-20`.
- `transition_graph` vs `popularity`: `+0.1666`, CI `[+0.1617, +0.1715]`, `p_holm < 1e-100`.
- **Độ ổn định 3 seed (42, 43, 44):** `ltr_lgbm` v2 đạt `NDCG@10 = 0.2510 ± 0.0059`, `Recall@10 = 0.3561 ± 0.0048`, `MRR@10 = 0.2182 ± 0.0063`, `Coverage@10 = 0.6064 ± 0.0049` (so với `ltr_lgbm` v1: `0.1638 ± 0.0013`).

### 5.3 Phân tích Ablation và các phát hiện trung thực (RQ2, RQ3)
- **Ablation trên Hybrid v1:** Bỏ `sequential` làm `NDCG@10` rơi từ `0.1006` xuống `0.0728`; bỏ `cf` rơi xuống `0.0869`. Đáng chú ý, bỏ `content` (`hybrid_no_content`) lại đạt `NDCG@10 = 0.1043` (cao hơn `hybrid_full`), do TF-IDF tên--danh mục tạo nhiễu cục bộ khi trộn tuyến tính min-max thô, và phép chuẩn hóa min-max theo từng truy vấn làm `Hybrid` bị tụt `Recall@1` (`0.0121` so với `SASRec` `0.0259`).
- **Ablation trên `SASRec` v1:** Đầy đủ ngữ cảnh (`sasrec_full`) đạt `Recall@1 = 0.0259` (+35.6% so với `sasrec_id_only` `0.0191`), nhưng `id_only` lại đạt `Recall@10 = 0.1720` cao hơn (`0.1626`). Các mô hình `SASRec+` và `LTR` v2 tận dụng cả hai lợi thế này thay vì ép đánh đổi trên một vector duy nhất.
- **Kết quả âm cần ghi nhận:** Khi triển khai `st_sasrec_plus` với `gBCE` trên tổng 64 mẫu âm và 50% geo-hard negatives, độ chính xác chỉ đạt `val_NDCG@10 = 0.0806`; đồng thời `CL4SRec` v1 (`0.0890`) thua nhẹ `SASRec` v1 (`0.0901`). Cả hai chỉ được khắc phục sau khi phân tích nguyên nhân gốc và chuyển sang `LA-Softmax` + `CoSeRec`.

![Kết quả Ablation của Hybrid và SASRec](../../artifacts/experiments/ablation_chart.png)

### 5.4 Phân tích theo Lát cắt, Head/Mid/Tail, IPS/SNIPS, Fairness và Cold-Item (RQ4)
- **Theo lát cắt hành trình & địa lý (`slice_evaluation.csv`):**
  - `manhattan` (`13,891` queries): `ltr_lgbm` tăng từ `0.1448` (v1) lên **`0.2259` (v2)** (`+56.0%`), `Recall@1` từ `0.0772` lên **`0.1417`**.
  - `short_trail` (`10,798` queries): `0.1579 -> 0.2381` (`+50.8%`); `medium_trail` (`5,595`): `0.1619 -> 0.2518` (`+55.5%`); `long_trail` (`2,016`): `0.2031 -> 0.3087` (`+52.0%`, `Recall@10 = 0.4355`); `outer_boroughs` (`4,518`): `0.2233 -> 0.3240` (`+45.1%`).
  - Lát cắt `cold_user` (`11` trails không đủ lịch sử/tài khoản trong tập `test`): chỉ `popularity` (`0.0324`) và `lightgcl` (`0.0287`) ghi nhận điểm dương ở `Recall@10 = 0.0909`; khi không có lịch sử chuỗi lẫn `user_idx`, `ltr_lgbm` offline đạt `0.0000` (giới hạn thực tế thúc đẩy cơ chế Switching Hybrid ở Demo).
- **Phân rã Head / Mid / Tail (`head_mid_tail.csv`):**
  - `ltr_lgbm` v2 đạt `NDCG@10 = 0.3189` ở Head (`12,351`), `0.1911` ở Mid (`2,872`), và `0.0735` (`Recall@10 = 0.1477`) ở Tail (`1,550`).
  - `lightgcl` đạt `Tail Recall@10 = 0.1129`, cao gấp **11.7 lần** `cf_bpr` (`0.0097`), minh chứng khả năng giải phóng thiên lệch phổ biến của nhánh SVD graph contrastive learning.
- **Beyond-Accuracy & Counterfactual IPS/SNIPS (`beyond_accuracy.csv`, `ips_evaluation.csv`):**
  - `ltr_lgbm` v2 nâng `Coverage@10` từ `0.4520 -> 0.6023`, `Novelty@10` từ `12.51 -> 13.03`, `LongTail_Ratio` từ `12.83% -> 20.87%`, và giảm `Top1Pct_Pop_Share` từ `38.78% -> 31.03%` (riêng `st_sasrec_plus` giảm chỉ số này từ `50.66%` ở `SASRec` xuống `33.74%`).
  - Trên thước đo phản thực tế hiệu chỉnh thiên lệch lộ diện, `ltr_lgbm` v2 dẫn đầu với **`SNIPS_NDCG@10 = 0.2078`** (`SNIPS_Recall@10 = 0.3078`), `st_sasrec_plus` đạt `0.0805` (so với `sequential` v1 `0.0565`).
- **Kiểm toán Công bằng & Cold-Item (`fairness_audit.csv`, `cold_item_results.csv`):**
  - So với tỷ lệ thực tế tại Manhattan (`75.46%`), `ltr_lgbm` v2 gợi ý `76.59%` (`Geo_Exposure_Gap = 0.0114`), đạt `Category_Exposure_JSD = 0.0114` và phủ `490/569` danh mục; `st_sasrec_plus` đạt mức cân bằng danh mục tốt nhất (`JSD = 0.0098`).
  - Trên `1,636` truy vấn cold-item với `4,608` POI mới, `spatial_only` đạt `NDCG@10 = 0.1220` (`R@10 = 0.2176`), trong khi `st_plus_inductive_spatial` đạt `NDCG@10 = 0.1188` (`R@10 = 0.2097`, vượt `inductive_content_spatial` v1 `0.0969`) với độ phủ POI mới cao nhất `Coverage@10 = 0.9201`.

![Hiệu năng theo lát cắt hành trình và địa lý](../../artifacts/experiments/slice_performance.png)
![Phân rã Head Mid Tail](../../artifacts/experiments/head_mid_tail_chart.png)
![Đánh đổi Accuracy và Novelty](../../artifacts/experiments/accuracy_vs_novelty.png)

### 5.5 Phân tích Case Study định tính (`case_studies.json`)
- **Trường hợp thành công (`trail_id = 2013_1024340`, `user_id = 42877`):** Sau chuỗi đường cao tốc--ăn uống--tiệm bánh (`Natalie Bakery`) tại Brooklyn, `popularity` gợi ý các điểm nổi tiếng xa như Chinatown hay Cầu Brooklyn, `sequential` lặp lại chính `Natalie Bakery`, còn **`ltr_lgbm` xếp đúng địa điểm đích `JP Bridal Wedding Gowns` ở hạng #1**.
- **Trường hợp thất bại (`trail_id = 2013_1014086`, `user_id = 42445`):** Sau quán Pizza--Cửa hàng--`Kashkaval Cheese Market` (Wine Bar), đích thực tế là `Industry Bar` (Gay Bar), nhưng `ltr_lgbm` dự đoán `Saatchi & Saatchi` / `Shake Shack` / `Times Square`. Nguyên nhân: sự chuyển đổi sang phân khúc bar đặc thù ở Midtown bị lấn át bởi mật độ dày đặc các địa điểm thương mại nổi tiếng quanh Times Square trong tập ứng viên.

---

## Chương 6. Hệ thống thử nghiệm (Web Prototype)

Hệ thống được tách rõ pha huấn luyện GPU (RTX 3060, peak VRAM tối đa `508.98 MB` với `coserec`) và pha phục vụ hoàn toàn trên CPU qua **FastAPI + React/Leaflet**:
1. **Định tuyến `Switching Hybrid` (`routing_mode`):** Khi người dùng không có lịch sử lẫn `user_idx` (`switching_cold_gps`), API tự động kích hoạt nhánh thuần không gian + độ phổ biến theo khung giờ; khi có chuỗi điểm dừng nhưng là khách mới (`switching_cold_trail`), kích hoạt đầy đủ nhánh quy nạp của `STSASRec+`, `CoSeRec`, `TransitionGraph` trong `ltr_lgbm`.
2. **Giải thích trực quan bằng `TreeSHAP`:** Với Top-$K$ kết quả cuối của `ltr_lgbm`, backend gọi `ranker.predict(feat[top_rel], pred_contrib=True)` (`< 1 ms`), trả về 3 yếu tố đóng góp lớn nhất (`top_factors`) hiển thị ngay trong cửa sổ `Scores`.
3. **Nới lỏng ràng buộc & Đề xuất sửa chữa (`Constraint Relaxation`):** Khi người dùng chọn bán kính hẹp + danh mục hiếm dẫn tới tập kết quả rỗng, hệ thống tự động nới bán kính (tối đa `15 km`) hoặc nới bộ lọc danh mục và hiển thị biểu ngữ `Repair Proposal`.
4. **Phản hồi tinh chỉnh động (`Dynamic Critiquing` & `Rocchio`):** Người dùng có thể tương tác trực tiếp trong popup `Scores` qua các nút `Closer`, `More Novel`, `Diff Category`, `Similar Vibe`, hoặc `Dismiss` để loại bỏ POI không ưng ý và tái xếp hạng tức thì.
5. **Hiệu năng kiểm chứng:** Toàn bộ `15/15` test (`tests/test_api.py`, `tests/test_data_integrity.py`, `tests/test_models.py`) chạy thành công trong `21.36s`, xác nhận cả 12 mô hình phục vụ trên CPU `< 150 ms` và frontend build sạch (`vite build`: 78 modules, `2.34s`).

---

## Chương 7. Khó khăn, Đóng góp, Hạn chế và Hướng phát triển

### 7.1 Bảng tổng hợp Khó khăn -- Nguyên nhân -- Giải pháp

| Khó khăn gặp phải | Nguyên nhân gốc rễ | Giải pháp đã triển khai |
| --- | --- | --- |
| Nghẽn tập ứng viên Manhattan ở v1 | Stage-1 lấy bán kính `15 km` rồi cắt Top-400 theo `global_pop` | Đổi sang hợp 5 nguồn, trong đó giữ cứng **Nearest-150 theo Haversine** (`stage1_recall: 0.4634 -> 0.6081`) |
| `STSASRecPlus` hội tụ chậm với `gBCE` (`0.0806`) | Tổng 64 hạng tử `softplus(neg)` gây mất cân bằng gradient 255:1 | Chuyển sang **Logit-Adjusted Sampled Softmax** ($\tau_{la}=0.10$) + 15% Geo-Hard Negatives (`NDCG@10 -> 0.1205`) |
| `CL4SRec` suy giảm trên chuỗi ngắn | Phép *Crop / Mask* phá hỏng chuỗi độ dài 2 (`58.6%` tập test) | Nâng lên `CoSeRec` với *Insert / Substitute* từ ItemCF-IUF và *SimCSE dropout view* |
| Độ trễ Cold-Start API vượt `150 ms` (`155.35 ms`) | Lặp lại `.detach().cpu().numpy()` trên 39,113 embeddings và vòng lặp scalar MMR | Pre-cache embedding matrix lúc khởi động và vector hóa hoàn toàn MMR + tái sử dụng vector truy vấn |

### 7.2 Phân định nguồn gốc thành phần (Attribution)
- **Thành phần tái sử dụng:** Bộ dữ liệu công khai `CRUISEResearchGroup/Massive-STEPS-New-York` (`tabular`) và các thư viện nền (`PyTorch`, `implicit`, `LightGBM`, `scikit-learn BallTree`, `FastAPI`, `React`, `Leaflet`).
- **Thành phần nhóm tự xây dựng:** Toàn bộ pipeline EDA/tiền xử lý chống rò rỉ, 12 mô hình dưới chuẩn `BaseRecommender`, bộ tăng cường GPU vector hóa cho `CL4SRec`/`CoSeRec`, bộ đánh giá full-ranking + kiểm định thống kê + Head/Mid/Tail + IPS/SNIPS + Fairness Audit, API phục vụ CPU (`TreeSHAP`, `Switching Hybrid`, `Constraint Relaxation`, `Dynamic Critiquing`), giao diện bản đồ tương tác, và bộ 15 unit/API tests.

### 7.3 Hạn chế và Hướng phát triển
- **Hạn chế hiện tại:** Nhánh `cold_user` chỉ có 11 mẫu ở tập `test` với ngữ cảnh hạn chế nên chưa cải thiện được độ đo offline trên đúng 11 truy vấn này; mô hình chưa khai thác đồ thị siêu cạnh (hypergraph đa phiên như `STHGCN`) và chưa dùng văn bản review chi tiết.
- **Hướng phát triển:** Bổ sung mạng hypergraph không gian--thời gian (`STHGCN`), học liên kết đa nhiệm cho chuỗi đánh giá dài--ngắn, và thử nghiệm cơ chế thu thập sở thích chủ động (active onboarding) cho người dùng mới.

---

## Tài liệu tham khảo

1. Ngô Văn Linh. *Bài giảng học phần Hệ Gợi Ý (IT4613)*. Trường CNTT&TT, Đại học Bách khoa Hà Nội.
2. Kang, W.-C., & McAuley, J. (2018). Self-Attentive Sequential Recommendation (`SASRec`). *IEEE ICDM*.
3. Rendle, S., et al. (2009). BPR: Bayesian Personalized Ranking from Implicit Feedback. *UAI*.
4. He, X., et al. (2020). LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. *ACM SIGIR*.
5. Li, J., Wang, Y., & McAuley, J. (2020). Time Interval Aware Self-Attention for Sequential Recommendation (`TiSASRec`). *ACM WSDM*.
6. Lian, D., et al. (2020). Geography-Aware Sequential Location Recommendation (`GeoSAN`). *ACM KDD*.
7. Luo, Y., Liu, Q., & Liu, Z. (2021). STAN: Spatio-Temporal Attention Network for Next Location Recommendation. *TheWebConf (WWW)*.
8. Yang, S., Liu, J., & Zhao, K. (2022). GETNext: Trajectory Flow Map Enhanced Transformer for Next POI Recommendation. *ACM SIGIR*.
9. Liu, Z., et al. (2021/2022). Contrastive Learning for Sequential Recommendation (`CL4SRec` & `CoSeRec`). *IEEE ICDE*.
10. Cai, X., et al. (2023). LightGCL: Simple Yet Effective Graph Contrastive Learning for Recommendation. *ICLR*.
11. Petrov, A., & Macdonald, C. (2023). gSASRec: Reducing Overconfidence in Sequential Recommendation Trained with Negative Sampling. *ACM RecSys*.
12. Feng, S., et al. (2024). ROTAN: A Rotation-based Temporal Attention Network for Time-Specific Next POI Recommendation. *ACM KDD*.
13. Xu, X., et al. (2024). Taming the Long Tail in Human Mobility Prediction (`LoTNext`). *NeurIPS*.
14. CRUISEResearchGroup (2025). Massive-STEPS: Massive Semantic Trajectories for Understanding POI Check-ins (`arXiv:2505.11239`).

---

## Phụ lục: Lệnh tái lập kết quả và quản lý nhánh Git

```powershell
# Chuyển sang nhánh lưu trữ bản v1 gốc
git checkout archive/v1-baseline

# Chuyển sang nhánh v2 nâng cấp hiện tại
git checkout feat/recsys-v2-upgrades

# Huấn luyện toàn bộ mô hình, chạy benchmark 12 mô hình & kiểm toán, và chạy pytest
.venv\Scripts\python.exe -m src.train --model all
.venv\Scripts\python.exe -m src.evaluation.run_experiments
.venv\Scripts\python.exe -m src.evaluation.statistical_audit
.venv\Scripts\python.exe -m pytest tests/ -v
```
