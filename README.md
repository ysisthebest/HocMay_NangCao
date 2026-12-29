# CardioScreen 70K — Hệ thống Sàng lọc Nguy cơ Tim mạch bằng MLP

Đồ án kết thúc học phần **Học máy nâng cao** (Trường Đại học Điện Lực).

## 1. Tổng quan
- **Mô hình:** Mạng nơ-ron Perceptron nhiều lớp (MLP) kiến trúc `[13 → 16 → 8 → 1]` (`369` tham số), tự cài đặt bằng Python và NumPy (ReLU/He, Sigmoid/Xavier, BCE + L2, Mini-batch SGD & Adam, Early Stopping, Gradient Checking toàn bộ 369 tham số).
- **Dữ liệu:** Kaggle Cardiovascular Disease Dataset (`70.000` hồ sơ gốc → lọc `1.400` outlier y khoa còn `68.600` mẫu sạch). Đầu vào gồm 11 chỉ số sức khỏe & lối sống đời thực (tuổi, giới, chiều cao, cân nặng, huyết áp tâm thu/tâm trương, cholesterol, đường huyết, hút thuốc, rượu bia, vận động), tự động tạo thêm **BMI** và **Hiệu áp**.
- **Giao diện:** 5 màn hình riêng biệt (`Sàng lọc`, `Mô phỏng What-if`, `Khám & Lịch sử`, `Đánh giá mô hình`, `Dữ liệu 70K`), chạy **offline 100%** (Tailwind cục bộ), lưu hồ sơ & lịch sử bằng SQLite, hỗ trợ xuất CSV (UTF-8 BOM) và in phiếu A4.

## 2. Kết quả thực nghiệm chính
- **Gradient Checking (369 tham số, gồm W, b và L2):** `max_error = 1.30e-11` (`PASS`)
- **Tập Test (`2.250` ca, `θ = 0.50`):**
  - Perceptron đơn lớp (PLA): Accuracy `63.8%`, F1 `58.0%`, ROC-AUC `72.2%`
  - MLP 1 lớp ẩn `[13 → 8 → 1]`: Accuracy `73.0%`, F1 `71.7%`, ROC-AUC `79.6%`
  - **MLP 2 lớp ẩn `[13 → 16 → 8 → 1]` (Adam):** Accuracy **`73.9%`**, F1 **`72.5%`**, ROC-AUC **`80.4%`**, Brier Score `0.1795`, Ngưỡng Validation `0.45`
- **Stratified 5-Fold Cross-Validation (`10.000` mẫu):**
  - PLA: Acc `63.8% ± 6.2%`, AUC `68.9% ± 7.2%`
  - MLP 1 lớp ẩn: Acc `72.6% ± 0.6%`, AUC `79.2% ± 0.5%`
  - MLP 2 lớp ẩn (SGD): Acc `73.2% ± 1.1%`, AUC `79.4% ± 0.5%`
  - **MLP 2 lớp ẩn (Adam):** Acc **`73.5% ± 0.4%`**, AUC **`79.9% ± 0.4%`**

## 3. Cách chạy nhanh (Offline 100%)
1. Cài thư viện (chỉ cần lần đầu):
   ```powershell
   pip install -r requirements.txt
   ```
2. **Cách 1 (1-click):** Bấm đúp file `start.cmd` để tự bật server và mở trình duyệt tại `http://127.0.0.1:5000`.
3. **Cách 2 (Terminal):**
   ```powershell
   python app.py
   ```
4. **Chạy kiểm thử tự động:**
   ```powershell
   python -c "import tests.test_mlp_core as a, tests.test_api_store as b; [getattr(m,f)() for m in (a,b) for f in dir(m) if f.startswith('test_')]; print('ALL PASSED')"
   ```

## 4. Cấu trúc thư mục
- `app.py`: Backend Flask, API validation, tích hợp SQLite & Model Artifact.
- `core/mlp_model.py`: Lõi MLP, tiền xử lý 70K, Gradient Checking, 5-Fold CV, ROC-AUC, Brier Score, Cost threshold, `Gradient × Input`, EDA.
- `core/model_artifact.py`: Lưu/tải trọng số `.npz` và metadata `.json`.
- `core/patient_store.py`: Lưu hồ sơ, ghi chú bác sĩ, lịch sử khám bằng SQLite.
- `templates/index.html`, `static/`: Giao diện 5 màn hình offline.
- `tests/`: Bộ kiểm thử lõi ML và API/SQLite.
- `luu_do_thuat_toan_mlp.drawio`, `luu_do_luong_web.drawio`: Lưu đồ thuật toán và hệ thống.
- `BaoCao_TimMach70K_MLP.docx`: Báo cáo kết thúc học phần 3 chương.
