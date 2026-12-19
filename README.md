# Dự đoán Nguy cơ Bệnh Tim bằng Mạng Nơ-ron Perceptron Nhiều Lớp (MLP — NumPy Thuần)

Đồ án kết thúc học phần **Học máy nâng cao** — **Trường Đại học Điện lực (EPU)**  
*(Phiên bản đề tài cũ lưu trữ trên nhánh `kham-benh-tim(old)`)*

---

## 1. Tổng quan & Điểm nổi bật

- **Bài toán:** Phân loại nhị phân nguy cơ mắc bệnh tim (`1` = có nguy cơ, `0` = bình thường) dựa trên **13 chỉ số lâm sàng**: `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`.
- **Nguồn dữ liệu:**
  - **Trang web nguồn gốc (UCI Machine Learning Repository):** [Heart Disease Dataset — Cleveland Clinic Foundation](https://archive.ics.uci.edu/dataset/45/heart+disease)
  - **Link tải trực tiếp tệp dữ liệu gốc:** [`processed.cleveland.data`](https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data)
  - **Dữ liệu sử dụng:** Lọc các dòng thiếu giá trị (`?`) từ 303 bản ghi gốc thu được **`297` mẫu hoàn chỉnh** (`data/heart_disease_cleveland.csv`) kèm **`10` hồ sơ bệnh án mẫu** (`data/ho_so_kham_mau.csv`).
- **Lõi thuật toán 100% NumPy thuần (`core/mlp_model.py`):**
  - Chia dữ liệu phân tầng `70/15/15` + chuẩn hóa **Z-score fit trên tập Train** chống rò rỉ dữ liệu.
  - Kiến trúc **MLP 2 lớp ẩn `[13 → 16 → 8 → 1]` (`369` tham số)** dùng **ReLU (He init)** + **Sigmoid (Xavier init)** + **Binary Cross-Entropy (BCE)** + **Điều chuẩn L2 (`l2=0.005`)**.
  - Huấn luyện **Mini-batch SGD** (`batch_size=24`, `lr=0.02`, `epochs=180`) kết hợp **Early Stopping (`patience=35`)**.
  - Tích hợp **Gradient Checking** và **2 mô hình Baseline** (`Perceptron đơn tầng PLA` và `MLP 1 lớp ẩn`).

---

## 2. Cấu trúc thư mục `01_BanCu_DuDoanBenhTim/`

```text
01_BanCu_DuDoanBenhTim/
├── app.py                              # Server Flask & các REST API
├── core/
│   ├── __init__.py
│   └── mlp_model.py                    # Lõi MLP [13 -> 16 -> 8 -> 1], Baseline, Gradient Check
├── data/
│   ├── heart_disease_cleveland.csv     # 297 mẫu Cleveland sạch
│   └── ho_so_kham_mau.csv              # Hồ sơ khám mẫu phục vụ demo
├── templates/index.html                # Giao diện Web 2 Tab
├── static/
│   ├── style.css
│   └── main.js
├── luu_do_thuat_toan_mlp.drawio        # Lưu đồ thuật toán MLP
├── luu_do_luong_web.drawio             # Lưu đồ luồng hệ thống Web Demo
├── BaoCao_Danglam.docx                 # Báo cáo Word của phiên bản Bệnh tim
└── README.md
```

---

## 3. Cách chạy Web Demo

```bash
pip install numpy flask
python app.py
```

Mở trình duyệt tại **`http://127.0.0.1:5000`**:
- **Tab 1 — Sàng lọc bệnh nhân:** Chọn hồ sơ mẫu hoặc nhập/chỉnh 13 chỉ số lâm sàng, upload file CSV để sàng lọc hàng loạt.
- **Tab 2 — Đánh giá & Huấn luyện lại:** Xem đường cong Loss, Early Stopping, đối sánh Baseline, kéo thanh trượt ngưỡng quyết định và Retrain trực tiếp.
