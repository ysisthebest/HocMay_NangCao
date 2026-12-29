# GIẢI THÍCH THUẬT TOÁN & CÂU HỎI PHẢN BIỆN — SÀNG LỌC NGUY CƠ TIM MẠCH (MLP)

Tài liệu tóm tắt dễ hiểu toàn bộ lõi toán học trong `core/mlp_model.py` để ôn nhanh trước khi bảo vệ môn **Học máy nâng cao**.

---

## 1. Dữ liệu & Tiền xử lý (Tại sao phải làm sạch và chuẩn hóa?)

- **Nguồn dữ liệu:** Kaggle Cardiovascular Disease Dataset (`data/cardio_train.csv`), gốc có **70.000 hồ sơ**.
- **Lọc lỗi đo đạc (Outliers):** Loại **1.400 bản ghi** vô lý về mặt y khoa (huyết áp tâm thu $\le$ tâm trương, huyết áp âm hoặc quá 240 mmHg, chiều cao ngoài 120–220 cm, cân nặng ngoài 30–200 kg) -> còn **68.600 hồ sơ sạch** (50,5% không bệnh, 49,5% có bệnh — rất cân bằng, không cần sinh dữ liệu giả SMOTE).
- **Tạo đặc trưng (Feature Engineering):** Từ 11 chỉ số khám cơ bản, tự tính thêm 2 chỉ số y khoa có giá trị:
  1. `bmi` = cân nặng / (chiều cao tính bằng mét)²
  2. `pulse_pressure` (hiệu áp) = `ap_hi` − `ap_lo`
  -> Tổng cộng **13 đặc trưng đầu vào** đưa vào mạng MLP.
- **Chia phân tầng 70 / 15 / 15 (Stratified Split):** Lấy mẫu phân tầng 15.000 hồ sơ -> **10.500 Train / 2.250 Validation / 2.250 Test** (giữ nguyên tỷ lệ 0/1 ở cả 3 tập).
- **Chuẩn hóa Z-score chống rò rỉ dữ liệu:**
  $$x_{\text{norm}} = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
  - **Vì sao cần chuẩn hóa?** Huyết áp cỡ 120–180 còn hút thuốc chỉ là 0/1; không chuẩn hóa thì biến lớn sẽ áp đảo gradient.
  - **Vì sao chỉ tính $\mu, \sigma$ trên Train?** Nếu tính trên cả tập Test thì thông tin của tập kiểm thử bị lộ vào quá trình huấn luyện (Data Leakage), làm kết quả đánh giá thiếu khách quan.

---

## 2. Kiến trúc mạng MLP `[13 → 16 → 8 → 1]` (369 tham số)

| Lớp | Số nút | Hàm kích hoạt & Khởi tạo | Cách tính số tham số |
|---|---|---|---|
| Đầu vào | 13 | — | 0 |
| Lớp ẩn 1 | 16 | ReLU (khởi tạo **He**) | $13 \times 16 + 16 = 224$ |
| Lớp ẩn 2 | 8 | ReLU (khởi tạo **He**) | $16 \times 8 + 8 = 136$ |
| Đầu ra | 1 | Sigmoid (khởi tạo **Xavier**) | $8 \times 1 + 1 = 9$ |
| **Tổng** | **3 lớp trọng số** | **ReLU + Sigmoid** | **369 tham số** |

- **Vì sao dùng ReLU ở lớp ẩn?** Tính nhanh ($\max(0, z)$), đạo hàm bằng 1 ở miền dương nên giảm triệt tiêu đạo hàm (vanishing gradient).
- **Vì sao dùng Sigmoid ở lớp ra?** Ép đầu ra về khoảng $(0, 1)$ để đọc trực tiếp như **xác suất nguy cơ** (ví dụ `0,851` = `85,1%`).
- **Vì sao dùng khởi tạo He cho ReLU, Xavier cho Sigmoid?** Giữ phương sai tín hiệu ổn định ngay từ epoch đầu, tránh mạng bị bão hòa hoặc tắt nơ-ron.

---

## 3. Lan truyền thuận, Hàm mất mát BCE + L2 & Lan truyền ngược

1. **Lan truyền thuận (Forward):** Đi từng lớp $Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}$, rồi qua hàm kích hoạt $A^{[l]} = g^{[l]}(Z^{[l]})$.
2. **Hàm mất mát Binary Cross-Entropy (BCE) + Điều chuẩn L2:**
   - BCE phạt rất nặng khi mô hình tự tin đoán sai (ví dụ nhãn thật là 1 mà đoán 0,01).
   - **Điều chuẩn L2** (`l2 = 0,002`): cộng thêm $\lambda W^{[l]}$ vào đạo hàm trọng số để kìm các trọng số không phình quá to, giúp chống học vẹt (overfitting).
3. **Lan truyền ngược (Backpropagation):**
   - Nhờ cặp Sigmoid + BCE triệt tiêu mẫu số, sai số lớp ra rút gọn cực đẹp: $dZ^{[3]} = (A^{[3]} - Y) / m$ (tức là **dự đoán trừ thực tế**).
   - Truyền ngược lỗi về lớp 2 và lớp 1 theo quy tắc dây chuyền, nhân với đạo hàm ReLU (`Z > 0`).
   - **Lưu ý quan trọng:** Tính xong toàn bộ đạo hàm theo bộ trọng số cũ rồi mới cập nhật đồng thời cả 3 lớp.

---

## 4. Các kỹ thuật nâng cao trong bài

- **Mini-batch & Bộ tối ưu Adam vs SGD:**
  - Chia tập Train thành từng lô nhỏ (`batch_size = 128`) để cập nhật trọng số nhiều lần trong 1 epoch, hội tụ nhanh và mượt.
  - **Adam** lưu thêm trung bình trượt bậc 1 (quán tính) và bậc 2 (tự chỉnh bước học cho từng tham số) -> hội tụ nhanh và ổn định hơn SGD (`lr = 0,005`).
- **Dừng sớm (Early Stopping, `patience = 18`):** Sau mỗi epoch đo `val_loss` trên tập Validation. Nếu cải thiện (`val_loss < best_val - 1e-5`) thì lưu lại bộ trọng số tốt nhất. Hết 18 vòng không giảm thêm thì dừng (dừng ở epoch 47, khôi phục epoch 29).
- **Kiểm chứng đạo hàm số (Gradient Checking):** Nhích từng trọng số trong 369 tham số lên/xuống `eps = 1e-5` để tính đạo hàm số hai phía rồi so với đạo hàm giải tích từ Backprop. Sai số tối đa đạt **`1,30e-11`** (nhỏ hơn nhiều so với ngưỡng `1e-4`) -> chứng minh code lan truyền ngược viết đúng toán học 100%.
- **So sánh Baseline & 5-Fold Cross-Validation:**
  - Trên Test 2.250 ca ($\theta = 0,50$): **PLA** `63,8%` Acc / `72,2%` AUC -> **MLP 1 lớp** `73,0%` / `79,6%` -> **MLP 2 lớp Adam** `73,9%` / `80,4%`.
  - **5-Fold CV** (10.000 mẫu): MLP 2 lớp Adam đạt **`79,9% ± 0,4%` ROC-AUC** (độ lệch chuẩn cực nhỏ, rất ổn định).
- **Brier Score (`0,1795`):** Đo sai số bình phương trung bình giữa xác suất dự đoán và nhãn thật (càng nhỏ càng tốt, 0,25 là đoán mò 50/50).
- **Chọn ngưỡng theo chi phí FN/FP:** Trong y tế, bỏ sót ca bệnh (FN) nguy hiểm hơn báo nhầm (FP). Với tỷ lệ chi phí `FN:FP = 3:1`, mô hình quét ngưỡng trên tập Validation tìm ra ngưỡng tối ưu **`0,20`**. Áp lên tập Test giúp giảm số ca bỏ sót **FN từ 337 xuống chỉ còn 51 ca** (Recall nhảy từ `69,7%` lên `95,4%`).
- **Giải thích dự đoán (`Gradient × Input`):** Lấy đạo hàm của logit đầu ra $Z^{[3]}$ truyền ngược về 13 đầu vào rồi nhân với giá trị chuẩn hóa $x_{\text{norm}}$. Số **dương (đỏ)** là yếu tố kéo nguy cơ tăng, số **âm (xanh)** là yếu tố kéo nguy cơ giảm.

---

## 5. Bộ câu hỏi phản biện hay gặp & cách trả lời ngắn gọn

1. **Tại sao hút thuốc (`smoke`) lại có tương quan hơi âm (`-0,016`) trên tập dữ liệu này?**
   - *Trả lời:* Đây là đặc thù nổi tiếng của bộ dữ liệu Kaggle 70K do `smoke` là biến **tự khai báo**: người lớn tuổi hoặc đã phát bệnh thường đã bỏ thuốc trước khi đi khám, còn người khai hút thuốc lại có độ tuổi trung bình trẻ hơn (yếu tố gây nhiễu theo tuổi). Điều này chứng minh mô hình học máy chỉ học **tương quan thống kê**, không thay thế **nhân quả y khoa**; nên hệ thống có tách riêng hộp khuyến nghị y khoa (hễ `smoke = 1` vẫn luôn khuyên ngưng thuốc lá).

2. **Tại sao bộ dữ liệu có 68.600 mẫu sạch mà chỉ train trên 15.000 mẫu?**
   - *Trả lời:* EDA vẫn thống kê trên toàn bộ **68.600 mẫu sạch**. Khi huấn luyện MLP (và cho phép bấm *Huấn luyện lại* trực tiếp trên web), nhóm lấy mẫu phân tầng **15.000 hồ sơ** (10.500 Train / 2.250 Val / 2.250 Test) để mô hình chạy bằng NumPy thuần chỉ mất vài giây trên CPU mà vẫn giữ nguyên độ chính xác và AUC ~80,4% (tương đương chạy toàn bộ 68.600 mẫu).

3. **Ngưỡng $\theta$ ảnh hưởng vào đâu trong code?**
   - *Trả lời:* Ngưỡng $\theta$ **không làm thay đổi quá trình huấn luyện hay trọng số $W, b$**. Mô hình luôn tính ra xác suất $p \in (0, 1)$; ngưỡng $\theta$ chỉ dùng ở bước cuối để quyết định nhãn: nếu $p \ge \theta$ thì xếp **Ưu tiên khám**, ngược lại là **Nguy cơ thấp**.

4. **Khám rồi sao còn ghi "Ưu tiên khám"?**
   - *Trả lời:* Bước nhập 11 chỉ số ban đầu là **tiếp nhận sàng lọc ở quầy điều dưỡng** (cân, đo huyết áp, hỏi thói quen), **chưa gặp bác sĩ chuyên khoa**. "Ưu tiên khám" nghĩa là ưu tiên xếp lên đầu hàng chờ để vào gặp bác sĩ tim mạch khám trước.

5. **Tại sao không dùng luôn scikit-learn hay PyTorch mà tự viết bằng NumPy?**
   - *Trả lời:* Để nắm chắc bản chất toán học của môn **Học máy nâng cao** (từng phép nhân ma trận, đạo hàm lan truyền ngược, cập nhật Adam, kiểm chứng đạo hàm số) thay vì gọi hộp đen có sẵn.
