# KỊCH BẢN THUYẾT TRÌNH & THAO TÁC DEMO (4–5 PHÚT)

Mục tiêu: Trình bày **gọn, rõ luồng nghiệp vụ, đi thẳng vào trọng tâm môn Học máy nâng cao**, không lan man từng nút nhỏ.

---

## Chuẩn bị trước khi lên trình bày (30 giây)
1. Nhấp đúp `start.cmd` (hoặc chạy `python app.py` trong thư mục `03_BanCuoi_TimMach70K`).
2. Mở trình duyệt vào `http://127.0.0.1:5000`, phóng to toàn màn hình (`F11` nếu cần).
3. Kiểm tra danh sách có đúng 10 hồ sơ mẫu sạch, không có hồ sơ rác.

---

## PHẦN 1: GIỚI THIỆU BỐI CẢNH & ỨNG DỤNG THỰC TẾ (2 phút)

### Bước 1 — Màn hình `Sàng lọc` (Đang mở sẵn)
- **Thao tác:** Chỉ vào thanh trên cùng (tổng số hồ sơ, thanh kéo **Ngưỡng ưu tiên khám**) và bảng **Danh sách bệnh nhân** bên trái.
- **Lời nói:**
  > *"Thưa cô, đây là hệ thống hỗ trợ sàng lọc nguy cơ tim mạch của nhóm em, xây dựng bằng mô hình mạng nơ-ron MLP tự cài đặt bằng Python và NumPy trên 68.600 hồ sơ sạch từ Kaggle.*
  > *Trong thực tế phòng khám tuyến cơ sở, khi bệnh nhân đến tiếp đón, điều dưỡng đo nhanh các chỉ số cơ bản như chiều cao, cân nặng, huyết áp và nhập vào hệ thống (hoặc nạp file CSV cả đoàn khám). Phần mềm sẽ tự tính điểm nguy cơ và xếp người có nguy cơ cao lên đầu danh sách để bác sĩ ưu tiên gọi khám trước."*

### Bước 2 — Xem thông số & Giải thích mô hình (`Gradient × Input`)
- **Thao tác:** Bấm vào bệnh nhân đầu bảng **BN-004 (Phạm Quốc Dũng — 85,1%)** -> bấm nút **Xem thông số**.
- **Màn hình hiện:** Hộp thông số đầy đủ (BMI 30,4, HA 160/100, Cholesterol mức 3...) và biểu đồ **Các chỉ số tác động mạnh nhất**.
- **Lời nói:**
  > *"Ví dụ với ca BN-004 có điểm 85,1%. Để mô hình không bị coi là hộp đen, nhóm em cài đặt thêm giải thích **Gradient × Input**. Các cột màu đỏ như huyết áp tâm thu cao, cholesterol mức 3, BMI cao cho thấy rõ yếu tố nào đang kéo điểm nguy cơ tăng mạnh. Sau đó đóng hộp này lại."*
- **Thao tác:** Bấm **Đóng** modal.

### Bước 3 — Màn hình `Thử thay đổi chỉ số (What-if)`
- **Thao tác:** Bấm tab **Thử thay đổi chỉ số** trên menu trái -> kéo thanh trượt **Huyết áp tâm thu** từ `160` xuống `120 mmHg`, **Huyết áp tâm trương** xuống `80 mmHg`, **Cân nặng** xuống `75 kg`.
- **Màn hình hiện:** Khung bên phải hiện điểm giảm từ **85,1% xuống 64,4% (-20,7 điểm %)** kèm biểu đồ cột so sánh Trước/Sau.
- **Lời nói:**
  > *"Ở tab này, bác sĩ có thể mô phỏng trực tiếp để tư vấn bệnh nhân: ví dụ nếu kiểm soát huyết áp về 120/80 và giảm cân nặng, điểm nguy cơ giảm hơn 20 điểm phần trăm. Thao tác ở đây chỉ mô phỏng, không làm hỏng hồ sơ gốc."*

### Bước 4 — Lướt nhanh `Ghi chú và lịch sử` & `In phiếu A4`
- **Thao tác:** Bấm tab **Ghi chú và lịch sử** -> chỉ nhanh 3 phần: Ghi chú bác sĩ (trạng thái `Chờ khám / Đã khám / Tái khám`), Sửa 11 chỉ số gốc, và Bảng lịch sử sàng lọc lưu trong SQLite. Quay lại `Sàng lọc` bấm lướt **In phiếu A4** (hoặc nói có sẵn xuất CSV & in phiếu A4).
- **Lời nói:**
  > *"Hệ thống có dùng cơ sở dữ liệu nhẹ SQLite để lưu trạng thái ca khám, ghi chú bác sĩ, lịch sử các lần sàng lọc để theo dõi tiến triển, và hỗ trợ in phiếu A4 cũng như xuất CSV báo cáo hoàn toàn ngoại tuyến."*

---

## PHẦN 2: TRỌNG TÂM MÔN HỌC — ĐÁNH GIÁ MÔ HÌNH & DỮ LIỆU (2 phút)

### Bước 5 — Màn hình `Đánh giá mô hình`
- **Thao tác:** Bấm tab **Đánh giá mô hình**, cuộn chậm từ trên xuống dưới qua 4 khối:
  1. **Thanh tóm tắt & Bảng so sánh 3 mô hình:**
     > *"Về lõi thuật toán, kiến trúc đề xuất là MLP 2 lớp ẩn `[13 → 16 → 8 → 1]` với 369 tham số. Trước khi huấn luyện, nhóm kiểm chứng đạo hàm số trên toàn bộ 369 tham số đạt sai số `1,30e-11`, chứng minh code lan truyền ngược đúng. Trên tập Test 2.250 ca, MLP 2 lớp dùng Adam đạt `73,9%` Accuracy và `80,4%` ROC-AUC, vượt rõ mô hình tuyến tính PLA (`63,8%` Accuracy, `72,2%` AUC)."*
  2. **Đường cong Loss & Ma trận nhầm lẫn:**
     > *"Đồ thị Loss cho thấy cơ chế dừng sớm Early Stopping tự ngắt tại epoch 47 và khôi phục bộ trọng số tốt nhất ở epoch 29 để tránh quá khớp."*
  3. **Chọn ngưỡng theo chi phí FN/FP & Đường cong ROC:**
     - **Thao tác:** Chỉ vào hộp **Chọn ngưỡng ưu tiên khám theo chi phí** (đang đặt `FN = 3`, `FP = 1`, ra ngưỡng tối ưu `0,20`) -> có thể bấm **Áp dụng sang Sàng lọc** nếu cô muốn xem hiệu ứng đổi ngưỡng.
     > *"Vì trong y tế bỏ sót ca bệnh (FN) nguy hiểm hơn báo nhầm (FP), khi đặt chi phí FN gấp 3 lần FP, hệ thống tự quét trên tập Validation ra ngưỡng tối ưu `0,20`. Áp lên tập Test giúp giảm số ca bỏ sót từ 337 xuống chỉ còn 51 ca, đưa Recall lên `95,4%`."*
  4. **Kiểm định chéo 5-Fold Cross-Validation:**
     > *"Để chứng minh mô hình không ăn may theo một lần chia, nhóm chạy 5-Fold CV trên 10.000 mẫu: MLP 2 lớp Adam đạt trung bình `79,9% ± 0,4%` ROC-AUC, độ lệch chuẩn rất thấp."*

### Bước 6 — Màn hình `Dữ liệu huấn luyện` (30 giây chốt)
- **Thao tác:** Bấm tab **Dữ liệu huấn luyện**, chỉ nhanh 2 biểu đồ trên cùng (**Tương quan Pearson** và **Tỷ lệ mắc bệnh theo nhóm tuổi**).
- **Lời nói:**
  > *"Cuối cùng là phần khám phá dữ liệu trên 68.600 hồ sơ sạch sau khi lọc 1.400 bản ghi lỗi. Có thể thấy huyết áp tâm thu, huyết áp tâm trương, hiệu áp và tuổi là các yếu tố liên quan mạnh nhất; tỷ lệ mắc bệnh tăng đều từ `29,3%` ở nhóm dưới 45 tuổi lên `66,7%` ở nhóm từ 60 tuổi trở lên. Em xin kết thúc phần trình bày demo, rất mong nhận được góp ý của cô ạ!"*

---

## PHẦN 3: KỊCH BẢN TEST TRỰC TIẾP NẾU THẦY CÔ YÊU CẦU (Tùy chọn)

| Khi thầy cô muốn test... | Bạn thao tác ngay | Kết quả mong đợi |
|---|---|---|
| **1. Thêm bệnh nhân mới** | Màn `Sàng lọc` -> bấm **Thêm hồ sơ** -> nhập `BN-011`, tên bất kỳ, 62 tuổi, Nam, 168 cm, 88 kg, HA `165/100`, Chol mức 3, Đường mức 2, Có hút thuốc, Ít vận động -> **Lưu hồ sơ**. | Dự đoán điểm cao (~85%), xếp lên nhóm **Ưu tiên khám** và lưu vào SQLite. |
| **2. Kiểm tra bắt lỗi đầu vào** | Bấm **Thêm hồ sơ** -> nhập trùng mã `BN-001` (hoặc nhập HA ngược `90/110`, hoặc chiều cao `50`) -> bấm **Lưu hồ sơ**. | Báo lỗi tiếng Việt rõ ràng ngay dưới form, không bị crash app. |
| **3. Cảnh báo tuổi ngoài 30–65** | Thêm bệnh nhân `22` tuổi (hoặc sửa tuổi ở `Ghi chú và lịch sử`). | Hiện khung **cảnh báo màu vàng** báo dữ liệu nằm ngoài vùng huấn luyện 30–65 tuổi. |
| **4. Sửa chỉ số & so sánh lịch sử** | Vào `Ghi chú và lịch sử` -> sửa HA xuống `120/80` -> bấm **Lưu chỉ số và ghi lịch sử**. | Bảng lịch sử bên phải thêm dòng mới + hiện dòng **so sánh chênh lệch 2 lần gần nhất**. |
| **5. Chứng minh train thật** | Vào `Đánh giá mô hình` -> đổi Bộ tối ưu sang **SGD** (hoặc đổi Số epoch thành `50`) -> bấm **Huấn luyện lại**. | Sau vài giây, Loss, ROC và bảng so sánh tự cập nhật theo mô hình vừa huấn luyện. |
| **6. Dọn dữ liệu test** | Vào `Ghi chú và lịch sử` của `BN-011` -> bấm **Xóa hồ sơ này**. | Xóa sạch khỏi SQLite, danh sách quay về gọn đẹp. |
