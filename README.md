# Dự đoán Chất lượng Nước Uống An Toàn bằng Mạng MLP (NumPy Thuần)

Đồ án kết thúc học phần **Học máy nâng cao** — **Trường Đại học Điện lực (EPU)**  
**Khoa:** Điện toán & Công nghệ số Năng lượng | **Ngành:** Công nghệ Thông tin (`D18CNPM5`, Khóa 2023–2027)  
**Giảng viên hướng dẫn:** TS. Nguyễn Thị Thanh Tân

### Nhóm sinh viên thực hiện
- **Nguyễn Thanh Tịnh** (`23810310439`)
- **Nguyễn Hoàng Việt** (`23810310438`)
- **Ngô Xuân Trường** (`23810310345`)

---

## 1. Tổng quan & Điểm nổi bật

- **Bài toán:** Phân loại nhị phân mẫu nước đạt chuẩn uống được (`1`) hay không an toàn (`0`) dựa trên **9 chỉ số hóa lý**: `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`.
- **Dữ liệu & Nguồn tải:**
  - **Trang web nguồn gốc (Kaggle):** [Water Quality & Potability Dataset — Aditya Kadiwal](https://www.kaggle.com/datasets/adityakadiwal/water-potability)
  - **Link tải trực tiếp tệp CSV gốc (`3.276` mẫu):** [`water_potability.csv` (GitHub Raw Mirror)](https://raw.githubusercontent.com/Sarthak-1408/Water-Potability/main/water_potability.csv)
  - **Tiền xử lý trong đồ án:** Từ `3.276` mẫu gốc lọc bỏ các dòng khuyết giá trị ở `ph` (491 dòng), `Sulfate` (781 dòng), `Trihalomethanes` (162 dòng), thu được **`2.011` mẫu hoàn chỉnh** (`data/water_potability.csv`, gồm `1.200` không an toàn `59.7%` và `811` đạt chuẩn `40.3%`).
- **Lõi thuật toán 100% NumPy thuần (`core/mlp_model.py`):**
  - Chia phân tầng `70/15/15` (`1.408 Train / 301 Validation / 302 Test`) + **Z-score chỉ fit trên tập Train** chống rò rỉ dữ liệu.
  - Kiến trúc **MLP 2 lớp ẩn `[9 → 32 → 16 → 1]` (`865` tham số)** dùng **ReLU (He init)** + **Sigmoid (Xavier init)** + **BCE Loss** + **Điều chuẩn L2 (`0.002`)** + **Early Stopping (`patience=40`, dừng Epoch 81 chọn Best Epoch 41)**.
  - **Gradient Checking:** sai số cực đại **`5.42e-09` (< `1e-4`)**.
  - **So sánh Baseline tự cài đặt (302 mẫu Test, $\theta = 0.50$):**
    - Perceptron đơn tầng (PLA, `10` tham số): `40.4%` Accuracy (`FP = 180`).
    - MLP 1 lớp ẩn `[9 → 12 → 1]` (`133` tham số): `69.5%` Accuracy.
    - **MLP 2 lớp ẩn `[9 → 32 → 16 → 1]` (`865` tham số):** **`72.5%` Accuracy**, **`72.4%` Precision**, **`60.3%` F1-Score** (`FP = 24`).
    - Khi siết ngưỡng an toàn lên **$\theta = 0.65$**: số ca nước bẩn bị duyệt nhầm (`FP`) giảm gần 5 lần từ `24` xuống **`5` ca**, `Precision` tăng lên **`87.8%`**.

---

## 2. Cấu trúc thư mục `02_BanMoi_ChatLuongNuoc/`

```text
02_BanMoi_ChatLuongNuoc/
├── app.py                              # Server Flask & các REST API
├── core/
│   ├── __init__.py
│   └── mlp_model.py                    # Lõi MLP [9 -> 32 -> 16 -> 1], Baseline, Gradient Check, CSV
├── data/
│   ├── water_potability.csv            # 2.011 mẫu nước hoàn chỉnh (9 chỉ số + Potability)
│   └── mau_xet_nghiem_nuoc.csv         # 10 mẫu nước thực tế (MN-001..MN-010)
├── templates/index.html                # Giao diện Web 2 Tab
├── static/
│   ├── style.css
│   └── main.js
├── luu_do_thuat_toan_mlp.drawio        # Lưu đồ thuật toán MLP 2 Tab (nền trắng, chữ đen)
├── luu_do_luong_web.drawio             # Lưu đồ luồng hệ thống Web Demo (nền trắng, chữ đen)
├── BaoCao_ChatLuongNuoc_MLP.docx       # Báo cáo kết thúc học phần hoàn chỉnh
└── README.md
```

---

## 3. Cách chạy Web Demo

```bash
cd 02_BanMoi_ChatLuongNuoc
pip install numpy flask
python app.py
```

Mở trình duyệt tại **`http://127.0.0.1:5000`**:
- **Tab 1 — Kiểm định mẫu nước:** Chọn mẫu (`MN-001`..`MN-010`), sửa thử 9 chỉ số hóa lý xem cảnh báo vượt chuẩn WHO tức thời, hoặc Upload CSV để kiểm định hàng loạt.
- **Tab 2 — Đánh giá mô hình:** Xem đường cong Train/Val Loss, Best Checkpoint, Gradient Check, bảng Baseline, kéo thanh trượt ngưỡng an toàn $\theta$ và Huấn luyện lại (Retrain) trực tiếp.
