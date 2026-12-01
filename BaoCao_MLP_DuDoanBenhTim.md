# BÁO CÁO KẾT THÚC HỌC PHẦN: HỌC MÁY NÂNG CAO
## ĐỀ TÀI: XÂY DỰNG MÔ HÌNH MẠNG NƠ-RON PERCEPTRON NHIỀU LỚP (MLP) TRONG BÀI TOÁN DỰ ĐOÁN BỆNH TIM

- **Trường**: Đại học Điện Lực – Khoa Công nghệ Thông tin
- **Sinh viên thực hiện**: Nguyễn Thanh Tịnh – 23810310439 (Lớp D18CNPM5)
- **Bộ dữ liệu**: UCI Heart Disease Cleveland (297 bệnh nhân, 13 chỉ số lâm sàng)
- **Kiến trúc đề xuất**: MLP `13 → 16 → 8 → 1` (369 tham số, ReLU lớp ẩn, Sigmoid đầu ra, cài đặt 100% bằng NumPy thuần)
- **Kiểm chứng đạo hàm số (Gradient Checking)**: Sai số tương đối cực đại `6.766e-07` (`PASSED = True`)

---

## TÓM TẮT KẾT QUẢ THỰC NGHIỆM CHÍNH TRÊN TẬP KIỂM THỬ (TEST)

| Mô hình (100% NumPy thuần) | Ngưỡng θ | Accuracy | Precision | Recall (Độ nhạy) | F1-Score | ROC-AUC | FN (Bỏ sót) | FP (Báo nhầm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 0: Dự đoán lớp đa số (Majority) | 0.50 | 54.5% | 0.0% | 0.0% | 0.0% | 0.500 | 20 | 0 |
| Baseline 1: Perceptron đơn tầng (Pocket PLA) | 0.50 | 72.7% | 72.2% | 65.0% | 68.4% | 0.858 | 7 | 5 |
| Baseline 2: Nơ-ron đơn Sigmoid [13→1] | 0.50 | 75.0% | 80.0% | 60.0% | 68.6% | 0.885 | 8 | 3 |
| MLP 1 lớp ẩn [13→8→1] (ReLU) | 0.50 | 75.0% | 80.0% | 60.0% | 68.6% | 0.850 | 8 | 3 |
| MLP 2 lớp ẩn [13→16→8→1] (θ = 0.50) | 0.50 | 77.3% | 77.8% | 70.0% | 73.7% | 0.879 | 6 | 4 |
| MLP 2 lớp ẩn [13→16→8→1] (θ = 0.25) | 0.25 | 75.0% | 71.4% | 75.0% | 73.2% | 0.879 | 5 | 6 |

- **Độ ổn định qua 5 seed ngẫu nhiên `[7, 21, 42, 84, 123]`**: Accuracy = `75.91% ± 1.11%`, ROC-AUC = `0.864 ± 0.008`.
- Toàn bộ nội dung lý thuyết 4 chương, công thức toán học, bảng tính tay 10 bước mạng 2–2–1, phân tích lỗi từng ca bệnh và 8 biểu đồ độ phân giải cao đã được trình bày đầy đủ và nhúng trực tiếp trong file Word **`BaoCao_MLP_DuDoanBenhTim.docx`**.
