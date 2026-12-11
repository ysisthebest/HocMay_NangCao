# Dự đoán Nguy cơ Bệnh Tim bằng Mạng Nơ-ron Perceptron Nhiều Lớp (MLP)

Đồ án kết thúc học phần **Học máy nâng cao** — **Trường Đại học Điện lực (EPU)**  
**Khoa:** Điện toán & Công nghệ số Năng lượng | **Ngành:** Công nghệ Thông tin (`D18CNPM5`, Khóa 2023–2027)  
**Giảng viên hướng dẫn:** TS. Nguyễn Thị Thanh Tân

### Nhóm sinh viên thực hiện
| STT | Họ và tên | Mã sinh viên | Vai trò chính |
| :---: | :--- | :---: | :--- |
| 1 | **Nguyễn Thanh Tịnh** | `23810310439` | Lý thuyết MLP, lõi thuật toán NumPy (`core/mlp_model.py`), Backend Flask (`app.py`), tổng hợp báo cáo |
| 2 | **Nguyễn Hoàng Việt** | `23810310438` | Dữ liệu UCI Cleveland & hồ sơ mẫu, chia phân tầng 70/15/15, Z-score, Gradient Checking & 2 Baseline |
| 3 | **Ngô Xuân Trường** | `23810310345` | Giao diện Web Demo 2 Tab (`templates/`, `static/`), lưu đồ `.drawio`, thực nghiệm ngưỡng $\theta$ & biểu đồ |

---

## 1. Giới thiệu bài toán & Điểm nổi bật

Đề tài xây dựng hệ thống hỗ trợ **sàng lọc nguy cơ bệnh động mạch vành** từ **13 chỉ số lâm sàng và cận lâm sàng** của bệnh nhân dựa trên bộ dữ liệu y tế thực **UCI Heart Disease (Cleveland Clinic Foundation)** gồm **297 hồ sơ hoàn chỉnh**.

Toàn bộ lõi học máy được cài đặt **100% bằng NumPy thuần** (`core/mlp_model.py` — 328 dòng, không sử dụng PyTorch, TensorFlow hay scikit-learn), tích hợp vào một ứng dụng Web Demo bằng **Flask** với giao diện trực quan 2 Tab:

1. **Chia dữ liệu phân tầng 70% / 15% / 15% & chuẩn hóa chống rò rỉ dữ liệu:**  
   - Chia ngẫu nhiên phân tầng (`seed=42`) thành **208 Train / 44 Validation / 45 Test**.  
   - Tham số chuẩn hóa Z-score (`mean`, `std`) **chỉ tính trên tập Train** rồi mới áp dụng cho Validation, Test và dữ liệu dự đoán mới.
2. **Mạng MLP 2 lớp ẩn `[13 → 16 → 8 → 1]` (369 tham số):**  
   - Tầng ẩn 1 & 2 dùng **ReLU** kèm khởi tạo **He** ($\mathcal{N}(0, \sqrt{2/n_{in}})$); tầng ra dùng **Sigmoid** kèm khởi tạo **Xavier** ($\mathcal{N}(0, \sqrt{1/n_{in}})$).  
   - Huấn luyện bằng Mini-batch SGD (`batch_size=24`, `lr=0.02`), hàm mất mát **Binary Cross-Entropy (BCE)** kết hợp điều chuẩn **L2** (`l2=0.005`) và **Early Stopping** (`patience=35`).
3. **Kiểm chứng đạo hàm số (Gradient Checking):**  
   - Đối chiếu đạo hàm giải tích của Backpropagation với đạo hàm xấp xỉ sai phân hữu hạn hai phía ($\varepsilon = 10^{-5}$), đạt sai số cực đại **`5.35e-09` (< `1e-5`)**.
4. **Đối chiếu 2 mô hình Baseline tự cài đặt:**  
   - So sánh trực tiếp trên cùng tập Test với **Perceptron đơn tầng (PLA, 14 tham số)** và **MLP 1 lớp ẩn `[13 → 8 → 1]` (121 tham số)**.

---

## 2. Cấu trúc thư mục dự án

```text
BaoCaoKTHP/
├── app.py                              # Server Backend Flask & các REST API
├── core/
│   ├── __init__.py
│   └── mlp_model.py                    # Lõi MLP 100% NumPy (Forward, Backprop, Early Stopping, Baseline, CSV)
├── data/
│   ├── heart_disease_cleveland.csv     # Bộ dữ liệu UCI Cleveland đã làm sạch (297 hồ sơ, 13 đặc trưng + nhãn)
│   └── ho_so_kham_mau.csv              # 10 hồ sơ bệnh án mẫu dùng cho sàng lọc nhanh trên Web Demo
├── templates/
│   └── index.html                      # Giao diện Web 2 Tab (Sàng lọc bệnh nhân & Đánh giá mô hình)
├── static/
│   ├── style.css                       # Định dạng giao diện Web Demo
│   └── main.js                         # Xử lý sự kiện, gọi API, vẽ biểu đồ Loss & Ma trận nhầm lẫn
├── luu_do_thuat_toan_mlp.drawio        # Lưu đồ chi tiết thuật toán MLP trong core/mlp_model.py
├── luu_do_luong_web.drawio             # Lưu đồ luồng hoạt động hệ thống Web Demo Flask
├── BaoCao_Danglam.docx                 # Báo cáo kết thúc học phần đầy đủ (4 chương)
├── GiaiThich_ChiTiet_Demo_MLP.docx     # Tài liệu giải thích chi tiết phần Demo
└── GiaiThich_TungDong_mlp_model.md     # Tài liệu giải phẫu từng dòng code & hàm NumPy trong mlp_model.py
```

---

## 3. Tóm tắt kiến trúc & Kết quả thực nghiệm

### Kiến trúc mạng MLP `[13 → 16 → 8 → 1]`

| Tầng mạng | Kích thước | Hàm kích hoạt | Số trọng số (`W`) | Số bias (`b`) | Tổng tham số |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Input Layer | `13` | — | — | — | `0` |
| Hidden Layer 1 | `16` | ReLU | `16 × 13 = 208` | `16` | `224` |
| Hidden Layer 2 | `8` | ReLU | `8 × 16 = 128` | `8` | `136` |
| Output Layer | `1` | Sigmoid | `1 × 8 = 8` | `1` | `9` |
| **Tổng cộng** | | | **344** | **25** | **369** |

### Kết quả huấn luyện & Đối chiếu Baseline (Cấu hình mặc định)

Với cấu hình mặc định (`lr=0.02`, `epochs=180`, `batch_size=24`, `l2=0.005`, `patience=35`, `seed=42`):
- **Early Stopping:** dừng sớm tại **Epoch 158**, khôi phục trọng số tốt nhất tại **Best Checkpoint = Epoch 123**.
- **Gradient Checking:** `max_error = 5.35e-09` (**Đạt**).
- **So sánh trên tập Test (45 ca, ngưỡng $\theta = 0.50$):**

| Mô hình (100% NumPy) | Tham số | Accuracy | Precision | Recall | F1-Score | TP / FP / FN / TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Perceptron đơn tầng (PLA) | 14 | 71.1% | 64.3% | 85.7% | 73.5% | `18 / 10 / 3 / 14` |
| MLP 1 lớp ẩn `[13 → 8 → 1]` | 121 | 77.8% | 86.7% | 61.9% | 72.2% | `13 / 2 / 8 / 22` |
| **MLP 2 lớp ẩn `[13 → 16 → 8 → 1]` (Đề xuất)** | **369** | **75.6%** | **81.2%** | **61.9%** | **70.3%** | **`13 / 3 / 8 / 21`** |

> **Ghi chú y khoa:** Khi giảm ngưỡng quyết định $\theta$ từ `0.50` xuống `0.35` ngay trên thanh trượt ở Tab 2, số ca bỏ sót bệnh (`FN`) trên tập Test giảm từ `8` xuống `6`, Độ nhạy (`Recall`) tăng từ `61.9%` lên `71.4%` và `Accuracy` đạt `80.0%` trong khi `FP` giữ nguyên ở `3` ca.

---

## 4. Hướng dẫn cài đặt và chạy chương trình

### Yêu cầu môi trường
- **Python 3.10+** (đã kiểm thử trên Python 3.12)
- Thư viện cần thiết: **`numpy`**, **`flask`**

### Bước 1: Clone repository & cài thư viện
```bash
git clone https://github.com/ysisthebest/HocMay_NangCao.git
cd HocMay_NangCao
pip install numpy flask
```

### Bước 2: Chạy Web Demo Flask (Cách chính)
```bash
python app.py
```
Khi terminal hiển thị dòng:
```text
Đang khởi chạy Web Demo MLP tại: http://127.0.0.1:5000
```
Mở trình duyệt truy cập địa chỉ **`http://127.0.0.1:5000`** để sử dụng hệ thống.

### Bước 3: Chạy kiểm thử nhanh lõi NumPy (Không cần mở Web)
Nếu chỉ muốn kiểm tra phần huấn luyện, Gradient Checking và kết quả trên tập Test ngay trên terminal:
```bash
python -c "from core.mlp_model import huan_luyen_mo_hinh; m = huan_luyen_mo_hinh(); print('Split:', m['n_train'], m['n_val'], m['n_test'], '| Best epoch:', m['best_epoch'], '| GradCheck:', m['grad_check']); print(m['comparison'])"
```

---

## 5. Hướng dẫn sử dụng Web Demo & API

### Giao diện 2 Tab trên trình duyệt
1. **Tab 1 — Sàng lọc bệnh nhân:**
   - **Chọn nhanh hồ sơ bệnh án:** Chọn 1 trong 10 bệnh nhân có sẵn từ `data/ho_so_kham_mau.csv` (`BN-001` đến `BN-010`).
   - **Chỉnh sửa trực tiếp 13 chỉ số:** Mở bảng *"Xem / Chỉnh sửa thử 13 chỉ số xét nghiệm"* để thay đổi tuổi, huyết áp (`trestbps`), cholesterol (`chol`), số mạch vành hẹp (`ca`), độ chênh ST (`oldpeak`)... và xem xác suất dự đoán cập nhật tức thì kèm danh sách cảnh báo lâm sàng.
   - **Sàng lọc hàng loạt bằng CSV:** Tải file mẫu từ nút *"Tải mẫu"* (`/download_sample`) hoặc tải lên file `.csv` chứa nhiều bệnh nhân để hệ thống chấm điểm và tự động sắp xếp theo thứ tự nguy cơ từ cao xuống thấp.
2. **Tab 2 — Đánh giá mô hình:**
   - Kéo thanh trượt **ngưỡng quyết định $\theta$** để quan sát thay đổi tức thời của **Ma trận nhầm lẫn (`TP, FP, FN, TN`)**, `Accuracy`, `Precision`, `Recall`, `F1-Score`.
   - Quan sát đường cong **Train Loss & Validation Loss** (vị trí `Best Checkpoint` của Early Stopping), kết quả **Gradient Checking** và bảng so sánh **Baseline**.
   - **Huấn luyện lại (Retrain) trực tiếp:** Thay đổi tốc độ học `lr` (`0.001`–`0.5`) và số `epochs` (`20`–`300`) rồi bấm huấn luyện lại ngay trên web.

### Định dạng file CSV đầu vào khi upload
File CSV hỗ trợ mã hóa UTF-8 (có hoặc không có BOM) với 13 cột bắt buộc theo đúng thứ tự tên trường của UCI Cleveland (2 cột đầu `ma_bn`, `ho_ten` là tùy chọn để hiển thị):
```csv
ma_bn,ho_ten,age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal
BN-001,Nguyễn Văn An,67,1,4,160,286,0,2,108,1,1.5,2,3,3
```

### Danh sách Endpoint của Flask (`app.py`)
| Phương thức | Đường dẫn | Chức năng |
| :---: | :--- | :--- |
| `GET` | `/` | Render giao diện chính kèm danh sách hồ sơ mẫu và tóm tắt mô hình ban đầu |
| `GET` | `/download_sample` | Tải xuống file mẫu `data/ho_so_kham_mau.csv` |
| `POST` | `/api/predict` | Dự đoán xác suất bệnh tim và cảnh báo lâm sàng cho 1 hồ sơ JSON (`features`, `threshold`) |
| `POST` | `/api/predict_csv` | Nhận file CSV upload (hoặc dùng danh sách mặc định), chấm điểm và xếp hạng hàng loạt |
| `POST` | `/api/retrain` | Huấn luyện lại mô hình MLP với `lr`, `epochs`, `threshold` mới và trả về kết quả đánh giá |

---

## 6. Tài liệu đọc thêm trong Repo
- [**`GiaiThich_TungDong_mlp_model.md`**](./GiaiThich_TungDong_mlp_model.md) — Giải thích chi tiết từng dòng code và từng hàm NumPy trong `core/mlp_model.py`.
- [**`GiaiThich_ChiTiet_Demo_MLP.docx`**](./GiaiThich_ChiTiet_Demo_MLP.docx) — Tài liệu hướng dẫn hiểu nhanh phần Demo để phục vụ bảo vệ đồ án.
- [**`luu_do_thuat_toan_mlp.drawio`**](./luu_do_thuat_toan_mlp.drawio) & [**`luu_do_luong_web.drawio`**](./luu_do_luong_web.drawio) — Mở bằng [diagrams.net (draw.io)](https://app.diagrams.net/) để xem lưu đồ thuật toán và kiến trúc luồng web.
- [**`BaoCao_Danglam.docx`**](./BaoCao_Danglam.docx) — Báo cáo kết thúc học phần bản hoàn chỉnh.
