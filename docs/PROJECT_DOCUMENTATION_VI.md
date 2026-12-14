# Tài liệu Kỹ thuật Dự án: Hệ thống Gợi ý Địa điểm Du lịch Tiếp theo theo Ngữ cảnh tại New York (VI)

**Bối cảnh học phần:** HUST IT4613 (Hệ gợi ý / Recommender Systems)  
**Bài toán:** Gợi ý điểm đến du lịch tiếp theo (Context-Aware Next-POI Recommendation) tại thành phố New York  
**Bộ dữ liệu:** `CRUISEResearchGroup/Massive-STEPS-New-York` (cấu hình `tabular`)

---

## 1. Tổng quan Dự án & Mục tiêu Học thuật

Dự án xây dựng một hệ thống gợi ý hoàn chỉnh từ đầu đến cuối (end-to-end) cho đồ án môn học **IT4613 - Hệ gợi ý (Đại học Bách khoa Hà Nội)**. Khác với bài toán gợi ý tĩnh truyền thống (như gợi ý phim hay sản phẩm dựa trên ma trận đánh giá), bài toán **gợi ý địa điểm du lịch tiếp theo (Next-POI)** mang tính **tuần tự (sequential), không gian - thời gian (spatio-temporal) và phụ thuộc ràng buộc thực tế (knowledge-based constraints)**: địa điểm du khách muốn ghé thăm tiếp theo phụ thuộc mạnh vào nơi họ vừa đi qua, khoảng cách di chuyển chấp nhận được, khung giờ trong ngày và mạch trải nghiệm của chuyến đi (ví dụ: thăm bảo tàng xong sẽ tìm quán cà phê hoặc nhà hàng gần đó).

Dự án đáp ứng đầy đủ 3 nhóm sản phẩm yêu cầu:
1. **Mã nguồn mô-đun hóa, tái lập được (`src/`):** Tự động tải dữ liệu, phân tích EDA, tiền xử lý chống rò rỉ dữ liệu (zero leakage), cài đặt 6 mô hình đại diện cho toàn bộ các trường phái chính trong IT4613 và khung đánh giá full-ranking.
2. **Benchmark định lượng (`artifacts/`):** Bảng và biểu đồ so sánh cả 6 mô hình theo `Recall@1/5/10`, `NDCG@5/10`, `MRR@10`, `Coverage@10`, `in_vocab_Recall@10`, mức VRAM đỉnh và thời gian chạy.
3. **Ứng dụng Web Demo tương tác (`app/`):** Backend FastAPI chạy thuần CPU (`< 150 ms`/request) kết hợp giao diện React + Leaflet (OpenStreetMap) chia đôi màn hình, hỗ trợ cả kịch bản **Returning Tourist** (du khách cũ) và **Cold-Start Tourist** (du khách mới hoàn toàn).

---

## 2. Phát biểu Bài toán & Các Thách thức Cốt lõi

### 2.1 Phát biểu Toán học
Gọi $\mathcal{U}$ là tập người dùng và $\mathcal{V}$ là tập các địa điểm (POI) tại New York. Mỗi địa điểm $v \in \mathcal{V}$ đi kèm siêu dữ liệu $(c_v, \text{lat}_v, \text{lon}_v, \text{name}_v, \text{addr}_v)$ gồm danh mục Foursquare $c_v$ và tọa độ WGS84.

Cho chuỗi hành trình theo thứ tự thời gian tới bước $t$:
$$S = \big((p_1, \tau_1), (p_2, \tau_2), \dots, (p_t, \tau_t)\big), \quad p_i \in \mathcal{V}$$
cùng mã người dùng tùy chọn $u \in \mathcal{U} \cup \{\text{cold-start}\}$ và các **ràng buộc ngữ cảnh thời gian thực**:
- Bán kính di chuyển tối đa $R_{\max}$ (km) tính từ vị trí neo hiện tại $(\text{lat}_{\text{cur}}, \text{lon}_{\text{cur}})$
- Tập danh mục ưu tiên $\mathcal{C}_{\text{pref}}$
- Giờ trong ngày $h \in \{0, \dots, 23\}$

Hệ thống cần xếp hạng tập ứng viên $v \in \mathcal{V}$ để trả về danh sách Top-$K$ địa điểm có xác suất trở thành điểm dừng tiếp theo $p_{t+1}$ cao nhất.

### 2.2 Những Thách thức Kỹ thuật & Mô hình hóa
1. **Độ thưa dữ liệu rất cao:** Tập huấn luyện có `39,113` POI và `6,917` người dùng với `129,137` cặp tương tác duy nhất, mật độ ma trận chỉ khoảng `0.048%`.
2. **Địa điểm chưa từng xuất hiện (OOV / Cold-Item):** Theo chia tập chuẩn, `9.51%` check-in của tập `validation` (`9.18%` mục tiêu cuối chuỗi) và `9.28%` check-in của tập `test` (`8.89%` mục tiêu cuối chuỗi) là những POI chưa từng xuất hiện trong `train`. Hệ thống phải xử lý OOV an toàn và không làm rò rỉ nhãn tập test.
3. **Du khách mới (Cold-Start Tourist):** Người dùng lần đầu mở web demo không có lịch sử trong tập train nên không thể dựa vào embedding người dùng của Collaborative Filtering.
4. **Dữ liệu gốc bị khuyết thông tin:** Kết quả EDA cho thấy khoảng `7.2%` bản ghi (`13,806` dòng train, `2,017` validation, `4,011` test) thiếu đồng thời `latitude`, `longitude`, `name`, và khoảng `12.5%` thiếu `address`.
5. **Giới hạn phần cứng & độ trễ phục vụ:** Các mô hình deep learning phải huấn luyện gọn trong **6 GB VRAM** (RTX 3060 Laptop GPU) với không gian đầu ra `39,113` lớp, trong khi API phục vụ live demo phải chạy thuần **CPU** với độ trễ **`< 150 ms`**.

---

## 3. Dữ liệu, Phân tích EDA & Lý do Thiết kế Tiền xử lý

### 3.1 Cấu trúc Tập Dữ liệu Chuẩn (`CRUISEResearchGroup/Massive-STEPS-New-York`)
Hệ thống nạp cấu hình `tabular` (dữ liệu bảng check-in có cấu trúc, không dùng cấu hình `default` dạng prompt cho LLM) và tôn trọng nguyên vẹn 3 tập chuẩn (`src/data/download_eda.py`):

| Tập dữ liệu | Số check-in | Số chuỗi hợp lệ (`len >= 2`) | Số User duy nhất | Số POI duy nhất | Tỷ lệ mục tiêu OOV |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 190,740 | 64,428 | 6,917 | 39,113 | 0.00% |
| `validation` | 27,201 | 9,204 | 3,874 | 13,306 | 9.18% |
| `test` | 54,427 | 18,409 | 6,227 | 20,416 | 8.89% |

### 3.2 Lý do Thiết kế trong `src/data/preprocess.py`
- **Ánh xạ ID chỉ fit trên tập `train`:** `user2idx`, `poi2idx`, `cat2idx` chỉ được xây dựng từ tập `train` (chỉ số `0` dành cho `PAD`, chỉ số `1` dành cho `OOV`, thực thể đã biết bắt đầu từ `2`: `num_users = 6,919`, `num_pois = 39,115`, `num_cats = 571`). Mọi user/POI lạ ở `validation` và `test` được ánh xạ về `1`, đảm bảo tuyệt đối không rò rỉ dữ liệu.
- **Điền khuyết xác định (Deterministic Imputation):** Qua EDA, 4 cột `venue_city_latitude`, `venue_city_longitude`, `venue_category` và `venue_city` có **0 giá trị thiếu** trên cả 3 tập. Do đó, `latitude`/`longitude` bị thiếu được điền bằng tọa độ trung tâm khu vực (`venue_city_*`), `name` bị thiếu được điền theo mẫu `"{venue_category} ({venue_city}) #{venue_id}"`, và `address` bị thiếu được điền bằng `venue_city`. Khi tổng hợp `poi_metadata.parquet` (`39,113` POI), các bản ghi có tọa độ chính xác (`has_exact_coords=True`) luôn được ưu tiên giữ lại.
- **Đặc trưng Thời gian Tuần hoàn & Bước nhảy Không gian:**
  - Sắp xếp check-in theo thời gian tăng dần trong từng `trail_id`.
  - Mã hóa giờ trong ngày ($h + m/60$) và thứ trong tuần ($0..6$) bằng cặp $(\sin, \cos)$ để giữ tính liên tục qua mốc nửa đêm (`23:59` gần `00:01`).
  - Tính khoảng cách Haversine giữa 2 bước liên tiếp (`delta_dist_km`) và chênh lệch thời gian (`delta_time_min`, chặn trong `[0, 10080]`), sau đó lấy $\log(1 + x)$ trong `NextPOIDataset` để ổn định gradient mạng neural.
- **Chỉ mục Không gian `BallTree` (`src/utils/geo.py`):** Xây dựng sẵn `BallTree` theo metric Haversine cho toàn bộ `39,113` POI train (`poi_balltree.pkl`), giúp truy vấn bán kính chỉ mất dưới 1 ms.

---

## 4. Các Trường phái Gợi ý & Kỹ thuật Cài đặt

Tất cả 6 mô hình đều kế thừa lớp trừu tượng `BaseRecommender` (`src/models/base.py`) với các phương thức thống nhất: `fit()`, `predict_topk()`, `score_candidates()`, `save()`, `load()`.

### 4.1 Global + Distance-Aware Local Popularity (`src/models/popularity.py`, CPU)
- **Kỹ thuật:** Chuẩn hóa mức độ phổ biến $g(v) = \frac{\log(1 + \text{pop}(v))}{\max_{v'} \log(1 + \text{pop}(v'))}$ trên tập train và kết hợp hệ số suy giảm theo khoảng cách trong bán kính $R = 3.0\text{ km}$ truy vấn qua `BallTree`:
  $$s_{\text{pop}}(q, v) = (1 - w_{\text{loc}}) g(v) + w_{\text{loc}} \cdot \mathbb{I}[d(q, v) \le R] \cdot \exp\!\left(-\frac{d(q, v)}{R}\right) g(v), \quad w_{\text{loc}} = 0.6.$$
- **Ý nghĩa:** Làm mốc so sánh (baseline) không cá nhân hóa có xét vị trí địa lý, đồng thời minh họa rõ hiện tượng thiên vị độ phổ biến (độ phủ danh mục rất thấp).

### 4.2 Lọc Cộng tác BPR-MF (`src/models/cf_bpr.py`, CPU)
- **Kỹ thuật:** Huấn luyện Bayesian Personalized Ranking Matrix Factorization (`implicit.cpu.bpr.BayesianPersonalizedRanking`, `factors=64`, `lr=0.05`, `reg=0.01`, `iterations=50`) trên ma trận thưa nhị phân `(6919 x 39115)`.
- **Xử lý Cold-Start (Fold-in):** Khi người dùng chưa có trong `train` (`user_idx < 2`), vector người dùng được tổng hợp tức thời bằng trung bình `item_factors` của các POI đã biết trong chuỗi hiện tại (`poi_seq`), hoặc vector người dùng trung bình nếu chuỗi rỗng.
- **Ý nghĩa:** Nắm bắt sở thích dài hạn giữa người dùng và địa điểm, nhưng chưa xét thứ tự bước đi và khoảng cách tức thời.

### 4.3 Gợi ý Dựa trên Nội dung TF-IDF + Không gian (`src/models/content_based.py`, CPU)
- **Kỹ thuật:** Tạo biểu diễn `TfidfVectorizer` 4,096 chiều (1-gram và 2-gram, `sublinear_tf=True`) từ `"category + name"` của `39,113` POI. Hồ sơ truy vấn của chuỗi độ dài $L$ được gộp có trọng số suy giảm theo thời gian gần đây $0.7^{L - 1 - i}$ (chuẩn hóa L2), rồi kết hợp độ tương đồng cosine với độ gần địa lý ($\sigma = 2.0\text{ km}$):
  $$s_{\text{cnt}}(q, v) = 0.6 \cdot \cos(\mathbf{u}_{\text{tfidf}}, \mathbf{v}_{\text{tfidf}}) + 0.4 \cdot \exp\!\left(-\frac{d(q, v)}{\sigma}\right).$$
- **Ý nghĩa:** Không cần `user_id`, đạt độ phủ danh mục cao nhất (`Coverage@10 = 81.9%`), nhưng nếu đứng một mình thì độ chính xác chưa cao do thiếu tín hiệu chuyển tiếp và độ phổ biến thực tế.

### 4.4 Spatial-Temporal SASRec (`src/models/sequential.py`, CUDA GPU)
- **Kiến trúc:** Mạng Transformer nhân quả (2 lớp, 2 attention head, `embed_dim=64`, `max_seq_len=50`, `dropout=0.2`) với cơ chế căn lề padding bên trái (left-padding). Đầu vào tại mỗi bước kết hợp 5 thành phần:
  $$\mathbf{x}_t = \text{LN}\Big(\text{Drop}\big(\mathbf{e}^{\text{poi}}_{p_t} + 0.5\,\mathbf{e}^{\text{cat}}_{c_t} + 0.25\,W_{\tau}\mathbf{f}^{\text{time}}_t + 0.25\,W_{\delta}\mathbf{f}^{\text{delta}}_t + \mathbf{e}^{\text{pos}}_t\big)\Big)$$
- **Kỹ thuật tối ưu cho GPU 6 GB VRAM & Mixed Precision:**
  - **AMP + Tích lũy Gradient:** Dùng `torch.amp.autocast("cuda")` và `torch.amp.GradScaler("cuda")` với `batch_size=128`, `grad_accum_steps=2` (batch hiệu dụng `256`).
  - **Causal Mask an toàn với Padding:** Ở các hàng padding bên trái, mọi khóa trước đó đều bị che, dễ gây ra hàng toàn `-inf` tạo `NaN` trong `softmax` fp16. Giải pháp là giữ lại ô đường chéo `(j == i)` không bị che khi tính attention, tính `softmax` ở `float32`, và nhân `0` vào output của vị trí padding sau mỗi block.
  - **Sampled Softmax với 64 mẫu âm:** Thay vì tính softmax đầy đủ trên `39,113` lớp khi train, mỗi đích hợp lệ (`targets >= 2`) được đối chiếu với `64` mẫu âm lấy mẫu ngẫu nhiên (`CrossEntropyLoss`). Nhờ đó đỉnh VRAM chỉ chiếm **`130.59 MB`**.

### 4.5 Học Tương phản cho Chuỗi -- CL4SRec (`src/models/sequential_cl.py`, CUDA GPU)
- **Kỹ thuật:** Mở rộng `SpatialTemporalSASRec` bằng một đầu chiếu MLP 2 lớp và hàm mất mát tương phản đối xứng NT-Xent ($\lambda_{\text{cl}} = 0.1$, $\tau = 0.2$) trên hai góc nhìn tăng cường (augmented views) của cùng một hành trình:
  $$\mathcal{L} = \mathcal{L}_{\text{rec}} + \lambda_{\text{cl}} \cdot \frac{1}{2}\Big(\text{CE}\big(\tfrac{Z_1 Z_2^\top}{\tau}, \mathbf{I}\big) + \text{CE}\big(\tfrac{Z_2 Z_1^\top}{\tau}, \mathbf{I}\big)\Big).$$
- **Tăng cường chuỗi vector hóa trên GPU:** Cả 3 phép tăng cường (`crop` tỷ lệ `0.6`, `mask` tỷ lệ `0.2`, và `reorder` cục bộ bằng nhiễu Gaussian trên chỉ số vị trí) được viết hoàn toàn bằng phép toán tensor song song (`gather`/`where`) trên GPU -- loại bỏ vòng lặp Python theo từng mẫu và triệt tiêu nghẽn đồng bộ CPU-GPU. Đỉnh VRAM chỉ **`219.53 MB`**.

### 4.6 Bộ Tái xếp hạng Lai theo Ngữ cảnh (`src/models/hybrid.py`, CPU)
- **Cơ chế 2 giai đoạn Retrieve-and-Rerank:**
  1. **Truy xuất ứng viên:** Dùng `BallTree` lấy tối đa `500` POI phổ biến nhất trong bán kính `15.0 km`, hợp với Top-100 từ mô hình tuần tự và Top-50 từ CF-BPR (khi `strict_constraints=True` trên web API thì áp dụng cứng ràng buộc `max_distance_km` và `categories`).
  2. **Chuẩn hóa & Hợp nhất:** Chuẩn hóa min-max theo từng truy vấn cho các điểm `sequential`, `content`, `cf` để đưa về cùng thang `[0, 1]`, kết hợp điểm gần địa lý $\exp(-d/\sigma)$ với bộ trọng số tối ưu trên `2,000` chuỗi của tập `validation`:
     $$s_{\text{hybrid}}(q, v) = 0.65\,\hat{s}_{\text{seq}} + 0.05\,\hat{s}_{\text{cnt}} + 0.15\,\hat{s}_{\text{cf}} + 0.15\,s_{\text{spatial}}.$$

---

## 5. Phương pháp Đánh giá & Phân tích Kết quả Benchmark

### 5.1 Giao thức Full-Ranking (`src/evaluation/metrics.py`)
Thay vì lấy mẫu 100 ứng viên (vốn dễ làm thổi phồng điểm số), **cả 6 mô hình đều được đánh giá bằng xếp hạng đầy đủ (full-ranking) trên toàn bộ `39,113` POI** đối với toàn bộ `18,409` chuỗi của tập `test`. Các mục tiêu OOV (`target < 2`, chiếm `8.89%`) được tính là trượt trong các chỉ số tổng (`Recall@K`, `NDCG@K`), đồng thời hệ thống báo cáo thêm `in_vocab_Recall@10` để tách riêng chất lượng trên các POI đã biết.

### 5.2 Kết quả Benchmark trên Tập `test` (`18,409` chuỗi, `39,113` POI)

| Mô hình | Recall@1 | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | MRR@10 | Coverage@10 | in_vocab Recall@10 | Thời gian đánh giá |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `popularity` | 0.0138 | 0.0425 | 0.0648 | 0.0283 | 0.0355 | 0.0266 | 0.0184 | 0.0711 | 30.96s |
| `cf_bpr` | 0.0169 | 0.0545 | 0.0859 | 0.0356 | 0.0457 | 0.0335 | 0.2135 | 0.0943 | 4.60s |
| `content_based` | 0.0022 | 0.0183 | 0.0294 | 0.0106 | 0.0142 | 0.0095 | **0.8190** | 0.0323 | 60.97s |
| `sequential` (SASRec) | **0.0259** | 0.1225 | 0.1626 | 0.0771 | 0.0901 | 0.0674 | 0.3616 | 0.1785 | 2.51s |
| `sequential_cl` (CL4SRec) | 0.0253 | 0.1225 | 0.1600 | 0.0768 | 0.0890 | 0.0666 | 0.3537 | 0.1756 | 2.54s |
| `hybrid` | 0.0121 | **0.1467** | **0.1989** | **0.0836** | **0.1006** | **0.0697** | 0.4297 | **0.2183** | 47.45s |

### 5.3 Phân tích Chuyên sâu
1. **Mô hình tuần tự vượt trội gấp đôi CF-BPR:** `sequential` đạt `Recall@10 = 0.1626` và `NDCG@10 = 0.0901`, gần gấp đôi `cf_bpr` (`0.0859` / `0.0457`) và gấp `2.5` lần `popularity`, khẳng định thứ tự ghé thăm cùng bước nhảy không gian - thời gian là tín hiệu cốt lõi của bài toán Next-POI.
2. **Sức mạnh của `hybrid` ở Top-5 / Top-10 (`Recall@10 = 0.1989`, tăng `+22.3%` so với SASRec):** Việc lấy ứng viên lân cận bằng `BallTree` kết hợp sở thích cá nhân và độ gần địa lý giúp mở rộng đáng kể khả năng bắt đúng điểm đến ở vùng Top-10 (`in_vocab_Recall@10 = 0.2183`) đồng thời tăng độ phủ lên `42.97%`.
3. **Lý do `Recall@1` của `hybrid` (`0.0121`) thấp hơn `sequential` (`0.0259`):** Khi chuẩn hóa min-max theo từng truy vấn, các ứng viên gần hoặc có điểm CF cục bộ cao dễ bị đẩy lên mức `1.0`, đôi khi chen vào vị trí số 1 trước ứng viên tuần tự mạnh nhất dù vẫn kéo nhiều điểm đúng vào nhóm Top-2 đến Top-10. Sử dụng hợp nhất theo thứ hạng (như Reciprocal Rank Fusion) hoặc mô hình Learning-to-Rank sẽ giúp khắc phục điểm này.
4. **Hành vi của `CL4SRec` (`0.1600` so với `0.1626` của `SASRec`):** Phần lớn chuỗi du lịch trong Massive-STEPS rất ngắn (2-3 điểm check-in, tiền tố chỉ có 1-2 điểm). Với chuỗi quá ngắn, phép cắt (`crop`) hoặc che (`mask`) trong 15 epoch làm mất một tỷ lệ đáng kể thông tin trực tiếp, nên học tương phản thường phát huy rõ nhất khi chuỗi dài hơn hoặc số epoch huấn luyện lớn hơn.

---

## 6. Kiến trúc Hệ thống & Ứng dụng Web Prototype

### 6.1 Phân tách Thiết bị CPU / GPU
- **GPU (CUDA):** Chỉ dùng khi huấn luyện `sequential.py` và `sequential_cl.py`.
- **CPU:** Toàn bộ tiền xử lý, `BallTree`, các baseline cổ điển, `hybrid.py`, benchmark và **toàn bộ quá trình phục vụ live API của FastAPI** (`map_location="cpu"`, `model.eval()`, `torch.no_grad()`).

### 6.2 Backend FastAPI (`app/backend/`)
- `GET /health` -- Kiểm tra trạng thái, thiết bị (`cpu`), số POI đã lập chỉ mục (`39,113`) và danh sách 6 mô hình đã nạp.
- `GET /pois/search?q=&category=&limit=20` -- Tìm kiếm POI không phân biệt hoa thường, sắp xếp theo độ phổ biến.
- `GET /pois/nearby?lat=&lon=&radius_km=0.8&limit=8` -- Truy vấn `BallTree` tìm các POI thực tế gần tọa độ click trên bản đồ.
- `GET /pois/categories` -- Trả về danh sách `569` danh mục kèm số lượng POI.
- `GET /users/sample?limit=20` -- Trả về 20 hành trình thực tế ở Manhattan/NYC trong tập test kèm điểm ground-truth.
- `POST /recommend` -- Lọc cứng theo bán kính `max_distance_km`, danh mục `categories`, khung giờ `hour_of_day` và hệ số đa dạng `diversity_lambda` (MMR tham lam), phục vụ cả 8 mô hình (mặc định `ltr_lgbm`), trả về điểm chi tiết và giải thích dễ đọc trong **`< 150 ms`** trên CPU (nhờ warmup ngay khi khởi động trong `RecommenderService.__init__`).

### 6.3 Giao diện Web React + Leaflet (`app/frontend/`)
- **Chế độ Returning Tourist:** Chọn nhanh 1 trong 20 hành trình tập test, bật/tắt điểm đích thực tế (ghim xanh lá `GT`) và đổi qua lại cả 8 mô hình trực tiếp.
- **Chế độ Cold-Start Tourist:** Xây dựng hành trình 1-5 điểm tại NYC theo 2 cách thuận tiện:
  - **Thanh tìm kiếm:** Hiển thị tên địa điểm, danh mục, **dòng địa chỉ nhỏ màu dịu (`address`)**, nút **`Locate`** (bay bản đồ tới xem trước vị trí) và nút **`+ Add`**.
  - **Chọn trực tiếp trên bản đồ (`Map Pick: ON`):** Click bất kỳ điểm nào ở NYC để liệt kê 6 địa điểm thực tế gần nhất kèm nút `Locate`, `+ Add` hoặc `Anchor Only`, cùng nút `+ Add as Next Stop` ngay trong popup của các điểm gợi ý.
- **Bố cục gọn gàng, ít rối mắt:**
  - Bộ chọn `Model` (mặc định `2-Stage LightGBM LambdaRank`) đặt cạnh nút `Recommend`.
  - Mục **Filters & Constraints** (`Max Radius`, `Top-K`, `Time of Day`, `MMR Diversity`, `Category Filter`) có thể đóng/mở gọn gàng kèm thanh tóm tắt nhanh.
  - Thẻ gợi ý hiển thị gọn gàng với nút **`Scores`** mở hộp thoại popup chứa câu giải thích và 4 thanh điểm thành phần (`Sequential`, `Content`, `CF-BPR`, `Spatial`).

---

## 7. Hướng dẫn Cài đặt, Vận hành, Kiểm thử & Đóng gói

- **Cài đặt môi trường (Python 3.12 qua `uv` + Node.js):**
  ```powershell
  uv venv --python 3.12 .venv
  uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124
  uv pip install --python .venv\Scripts\python.exe -r requirements.txt
  cd app\frontend && npm install
  ```
- **Chạy lại quy trình dữ liệu, huấn luyện & kiểm định thống kê:**
  - Tải & EDA: `.venv\Scripts\python.exe -m src.data.download_eda --config configs/data.yaml`
  - Tiền xử lý: `.venv\Scripts\python.exe -m src.data.preprocess --config configs/data.yaml`
  - Train tất cả: `.venv\Scripts\python.exe -m src.train --model all`
  - Thực nghiệm LTR, RRF, Ablation, 3-Seed & Cold-Item: `.venv\Scripts\python.exe -m src.evaluation.run_experiments`
  - Kiểm định thống kê, Lát cắt & Beyond-Accuracy: `.venv\Scripts\python.exe -m src.evaluation.statistical_audit`
- **Khởi chạy & Tắt Web Demo (từ `d:\Repo\Recommender`):**
  - Terminal 1 (Backend): `.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000`
  - Terminal 2 (Frontend): `cd app\frontend && npm run dev` -> truy cập `http://127.0.0.1:5173`
  - Tắt server: nhấn `Ctrl + C` ở mỗi cửa sổ terminal (gõ `Y` nếu PowerShell hỏi).
- **Kiểm thử & Đóng gói nộp bài:**
  - Bộ test đầy đủ (`14/14 passed` gồm API `< 150 ms`, toàn vẹn dữ liệu & chống rò rỉ, mô hình & ablation): `.venv\Scripts\python.exe -m pytest tests/ -v`
  - Build giao diện: `cd app\frontend && npm run build`
  - Đóng gói mã nguồn: `.venv\Scripts\python.exe scripts/package_submission.py` -> xuất ra `artifacts/IT4613_NYC_POI_Recommender_Source.zip`

---

## 8. Kết quả Mở rộng (Phase 8-10) & Hướng Phát triển

1. **Bộ tái xếp hạng `ltr_lgbm` khắc phục triệt để điểm yếu `Recall@1`:** Sử dụng 18 đặc trưng sạch huấn luyện bằng `LGBMRanker` chỉ trên tập `validation`, đạt **`Recall@1 = 0,0881`**, **`Recall@10 = 0,2539`** (`0,2787` trên POI đã biết), **`NDCG@10 = 0,1641`** (`p_holm < 1e-100` so với `hybrid` `0,1006` và `SASRec` `0,0901`), độ đa dạng **`ILD@10 = 0,9343`**, ổn định cao qua 3 seed (`0,1638 +- 0,0013`).
2. **Ablation `Hybrid` & `SASRec`:** Bỏ `content` khỏi `hybrid` giúp `NDCG@10` tăng nhẹ (`0,1006 -> 0,1043`), trong khi bỏ `sequential` (`0,0728`) hay `cf` (`0,0869`) giảm mạnh. Trong `SASRec`, đặc trưng danh mục + thời gian + bước nhảy không gian tăng `Recall@1` thêm `+35,6%`.
3. **Lát cắt & Inductive Cold-Item:** Trên 4.608 POI chưa từng thấy (`1.636` truy vấn OOV), `spatial_only` đạt `Recall@10 = 0,2176` (gấp `89` lần ngẫu nhiên); trên chuỗi dài (`len >= 5`), `ltr_lgbm` đạt `NDCG@10 = 0,2031` (`Recall@10 = 0,3229`).
4. **Hướng phát triển tiếp theo:** Đưa bộ mã hóa Inductive cho POI mới mở trực tiếp vào luồng serving, tích hợp giờ mở cửa/thời tiết thực tế và mở rộng sang định tuyến lịch trình nhiều chặng cả ngày.
