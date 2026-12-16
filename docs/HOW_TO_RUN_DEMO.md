# Hướng dẫn Khởi tạo & Chạy Demo Web Prototype (Next-POI v2)

Tài liệu này hướng dẫn nhanh cách khởi chạy bản demo cục bộ trên CPU gồm **Backend FastAPI** (cổng `8000`) và **Frontend React + Leaflet** (cổng `5173`).

> Môi trường `.venv`, `app/frontend/node_modules` và toàn bộ 12 mô hình trong `artifacts/models/` đã có sẵn trên máy, nên **không cần cài lại hay train lại** khi chạy demo trực tiếp.

---

## 1. Mở 2 cửa sổ PowerShell

### Terminal 1 — Khởi chạy Backend FastAPI (CPU, cổng `8000`)

```powershell
cd d:\Repo\Recommender
.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Chờ vài giây để server nạp sẵn (`pre-cache`) embedding và chỉ mục `BallTree` cho tới khi thấy dòng thông báo `Application startup complete.` / `Uvicorn running on http://127.0.0.1:8000`.

### Terminal 2 — Khởi chạy Frontend React + Leaflet (cổng `5173`)

```powershell
cd d:\Repo\Recommender\app\frontend
npm run dev
```

---

## 2. Truy cập trên trình duyệt

- **Giao diện Demo chính:** http://127.0.0.1:5173
- **Tài liệu API (Swagger UI, tùy chọn kiểm tra backend):** http://127.0.0.1:8000/docs

---

## 3. Kịch bản Demo 5 bước (khớp Slide 24)

1. **Gợi ý hành trình thực (`ltr_lgbm` v2):** Chọn một hành trình mẫu từ tập `test` $\rightarrow$ chạy gợi ý Next-POI trên CPU ($< 150\text{ ms}$).
2. **Giải thích TreeSHAP:** Bấm nút **Scores** trên địa điểm được gợi ý để xem Top-3 lý do (`pred_contrib=True`) và đối chiếu điểm giữa 12 mô hình.
3. **Constraint Relaxation:** Đặt bộ lọc bán kính thật hẹp (`0.1 km`) $\rightarrow$ hệ thống tự động nới ràng buộc khi kết quả rỗng và hiển thị cảnh báo `repair_proposal`.
4. **Dynamic Critiquing:** Bấm các nút phản hồi nhanh (*Closer*, *More Novel*, *Diff Category*, *Similar Vibe*, *Dismiss*) để xem danh sách tái xếp hạng tức thời.
5. **Switching Hybrid (Cold-start):** Xóa hành trình hiện tại và chấm một điểm GPS mới trên bản đồ $\rightarrow$ hệ thống tự động chuyển tuyến gợi ý phù hợp (`switching_cold_gps` / `switching_cold_trail`).

---

## 4. Tắt hệ thống sau khi Demo xong

Bấm **`Ctrl + C`** tại cả 2 cửa sổ PowerShell (nếu PowerShell hỏi `Terminate batch job (Y/N)?`, nhập `Y` rồi nhấn `Enter`).

---

## 5. Kiểm thử nhanh & Cài trên máy mới (Tùy chọn)

- **Chạy kiểm thử tự động API & toàn vẹn dữ liệu (15 test):**
  ```powershell
  cd d:\Repo\Recommender
  .venv\Scripts\python.exe -m pytest tests/ -v
  ```
- **Nếu chuyển sang máy mới chưa có `.venv` / `node_modules`:** Xem hướng dẫn cài đặt đầy đủ trong [README.md](../README.md) và kịch bản thuyết trình chi tiết trong [DEMO_SCRIPT.md](DEMO_SCRIPT.md).
