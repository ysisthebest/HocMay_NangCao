# MÔ HÌNH MẠNG NƠ-RON ĐA TẦNG (MLP) DỰ ĐOÁN BỆNH TIM
**Môn học:** Học máy nâng cao — Trường Đại học Điện Lực (Khoa CNTT)  
**Đặc điểm cốt lõi:** Tự cài đặt 100% thuật toán Tiền xử lý, Baseline Perceptron, Mạng MLP nhiều lớp, Backpropagation, Gradient Checking và Độ đo y tế bằng **Python & NumPy thuần** (không dùng thư viện học máy `scikit-learn` / `PyTorch` / `TensorFlow`).

---

## 1. Cấu trúc thư mục đồ án

```text
MLP_DuDoanBenhTim/
├── BaoCao_MLP_DuDoanBenhTim.docx   # Báo cáo Word hoàn chỉnh chuẩn mẫu ĐH Điện Lực (nhúng sẵn 8 hình & bảng)
├── BaoCao_MLP_DuDoanBenhTim.md     # Bản tóm tắt kết quả định dạng Markdown
├── Bo_Cau_Hoi_Van_Dap_MLP.md       # Bộ câu hỏi & đáp án bảo vệ vấn đáp bám sát slide bài giảng
├── data/
│   ├── processed.cleveland.data    # Dữ liệu gốc từ UCI Machine Learning Repository (303 ca)
│   └── heart_disease_cleveland.csv # File CSV chuẩn hóa tên cột (13 đặc trưng + nhãn target 0/1)
├── src/
│   ├── preprocessing.py            # Chia tập phân tầng Train/Val/Test, điền khuyết & Z-score chống rò rỉ dữ liệu
│   ├── mlp_numpy.py                # Lõi thuật toán MLPNumPy, Backpropagation, Early Stopping, Gradient Checking & Pocket PLA
│   └── metrics.py                  # Confusion Matrix, Precision, Recall, F1, ROC-AUC, tối ưu ngưỡng chi phí y tế
├── demo_xor_handcalc.py            # Kiểm chứng ví dụ tính tay mạng 2-2-1 trong slide & bài toán cổng XOR
├── train_and_evaluate.py           # Huấn luyện thực nghiệm, chạy 5 seeds, phân tích lỗi & xuất 8 biểu đồ PNG
├── app.py                          # Ứng dụng Web Demo tương tác trực quan (Flask - chạy 100% offline)
├── templates/index.html            # Giao diện Web 4 phân hệ
├── static/                         # CSS & JavaScript vẽ mạng nơ-ron SVG động + Canvas Learning Curve
├── assets/charts/                  # 8 sơ đồ & biểu đồ khoa học độ phân giải cao
└── models/                         # Trọng số checkpoint tốt nhất (.npz) và toàn bộ log thực nghiệm (.json)
```

---

## 2. Hướng dẫn chạy nhanh các thành phần

Mở Terminal / PowerShell và di chuyển vào thư mục đồ án:
```powershell
cd c:\xampp\htdocs\wordpress\wp-content\plugins\quanlicb\MLP_DuDoanBenhTim
```

### Bước 1: Kiểm chứng phép tính tay trên Slide bài giảng & Cổng XOR
```powershell
python demo_xor_handcalc.py
```
*(In ra đối chiếu từng con số $z^1, a^1, \hat{y}, L, \delta^2, \delta^1$ với Slide 77–88 của thầy và kiểm tra cổng XOR).*

### Bước 2: Huấn luyện lại toàn bộ thực nghiệm Bệnh tim & Xuất biểu đồ
```powershell
python train_and_evaluate.py
```

### Bước 3: Khởi chạy Web App Demo thuyết trình trên lớp
```powershell
python app.py
```
Sau đó mở trình duyệt truy cập: **`http://127.0.0.1:5000`**

---

## 3. Kịch bản thuyết trình Demo đạt điểm tối đa (5 phút)

1. **Phút 1 (Tab 1 - Chẩn đoán & Trực quan mạng nơ-ron):**
   - Bấm chọn **"Ca mẫu 2 (Có bệnh nặng)"** và **"Ca mẫu 4 (Khỏe mạnh)"**.
   - Chỉ vào sơ đồ mạng `13 → 16 → 8 → 1` phía bên phải: giải thích các nút màu xanh là nơ-ron ReLU đang kích hoạt ($a > 0$), các nút xám là nơ-ron bị khóa ($z \le 0 \Rightarrow a = 0$), và chỉ vào biểu đồ 6 chỉ số lâm sàng giải thích vì sao máy kết luận bệnh nhân có nguy cơ cao.
2. **Phút 2 (Tab 2 - Minh họa toán học Forward & Backprop từng bước):**
   - Chuyển sang Tab 2 để giảng viên thấy code không phải "hộp đen": chỉ rõ vector chuẩn hóa $x_{\text{norm}}$, giá trị $z, a$ từng tầng, tín hiệu sai số $\delta^{[3]} = \hat{y} - y$, và dòng cuối cùng **$\Delta L = L_{\text{sau}} - L_{\text{trước}} < 0$** chứng minh 1 bước cập nhật làm giảm Loss đúng lý thuyết.
3. **Phút 3 (Tab 3 - Ngưỡng cảnh báo Y tế & Live Training):**
   - Kéo thanh trượt **Ngưỡng $\theta$** từ `0.50` xuống `0.40`: chỉ vào ô **FN (Bỏ sót bệnh nhân)** giảm xuống và **Recall** tăng lên `85.7%`, giải thích ý nghĩa y tế.
   - Bên khung phải (**Phòng Lab Huấn luyện trực tiếp**): thử đổi tốc độ học $\eta$ thành `0.6` rồi bấm nút Huấn luyện để giảng viên thấy ngay đường Loss dao động mạnh trên đồ thị, sau đó đổi lại `0.02` để thấy đường cong hội tụ mượt kèm vạch xanh **Early Stopping**!
4. **Phút 4–5 (Tab 4 - So sánh Baseline & Phân tích lỗi):**
   - Mở bảng đối chiếu Baseline (chỉ ra vì sao *Majority Baseline* đạt Accuracy 53.3% nhưng Recall = 0%, và vì sao MLP 2 lớp ẩn vượt trội hơn mô hình 1 lớp) cùng bảng phân tích chi tiết từng ca dự đoán sai trên tập Test.
