# CẨM NANG TRẢ LỜI VẤN ĐÁP (VIVA Q&A) — ĐẠT ĐIỂM TỐI ĐA
## Đề tài: Xây dựng Mô hình Mạng Nơ-ron Đa tầng (MLP) Dự đoán Bệnh tim

> Tài liệu này tổng hợp **20 câu hỏi vấn đáp sát sườn nhất** được chắt lọc trực tiếp từ các câu hỏi cuối slide trong 4 bài giảng *Học máy nâng cao* của giảng viên, kèm câu trả lời ngắn gọn, đúng trọng tâm và dẫn chứng thẳng vào code + số liệu của bài làm.

---

### PHẦN 1: CÂU HỎI TỔNG QUÁT "60 GIÂY" (Slide 73 - PDF 1)

**Câu 1: Em hãy giải thích lại toàn bộ quy trình hoạt động và huấn luyện mạng MLP trong đề tài của mình trong 60 giây?**
- **Trả lời mẫu:**
  1. **Đầu vào & Tiền xử lý:** Hồ sơ 13 chỉ số lâm sàng của bệnh nhân (từ bộ UCI Cleveland 303 mẫu) được chia thành 3 tập Train (212) / Validation (46) / Test (45). Em điền khuyết và chuẩn hóa Z-score ($x_{\text{norm}} = \frac{x - \mu}{\sigma}$) **chỉ khớp (`fit`) trên tập Train** để chống rò rỉ dữ liệu.
  2. **Lan truyền thuận (Forward):** Đưa $x_{\text{norm}}$ qua mạng MLP `13 → 16 → 8 → 1` (tổng 369 tham số). Hai lớp ẩn dùng **ReLU** tạo đặc trưng phi tuyến, lớp đầu ra dùng **Sigmoid** xuất xác suất mắc bệnh $p = \hat{y} \in (0, 1)$.
  3. **Tính sai số (Loss):** So sánh xác suất $p$ với nhãn thật $y \in \{0, 1\}$ bằng hàm mất mát **Binary Cross-Entropy (BCE)** kèm điều chuẩn L2.
  4. **Lan truyền ngược (Backpropagation) & Cập nhật:** Áp dụng quy tắc đạo hàm chuỗi (Chain Rule) tính $\delta^{[3]} = \hat{y} - y$, truyền ngược về $\delta^{[2]}, \delta^{[1]}$ để lấy $\nabla W, \nabla b$, rồi cập nhật đồng thời trọng số ngược chiều gradient qua các mini-batch.
  5. **Đánh giá & Chống Overfitting:** Dùng tập Validation để **Early Stopping** (dừng sớm lưu checkpoint tốt nhất) và hạ ngưỡng cảnh báo y tế xuống $\theta = 0.40$ nhằm tối đa hóa **Recall (85.7%)**, hạn chế bỏ sót người có bệnh tim.

---

### PHẦN 2: BẢN CHẤT KIẾN TRÚC & TOÁN HỌC (Bám sát câu hỏi của thầy trên Slide)

**Câu 2: Vì sao Perceptron đơn tầng giải được AND, OR, NOT nhưng thất bại với XOR? Liên hệ gì tới bài toán bệnh tim?**
- **Trả lời:** Một Perceptron đơn $z = w^T x + b$ chỉ tạo được **một siêu phẳng (đường thẳng) phân tách tuyến tính duy nhất**. Với cổng XOR, hai điểm nhãn 1 là $(0,1)$ và $(1,0)$ nằm chéo nhau so với $(0,0)$ và $(1,1)$; chứng minh bằng phản chứng cho thấy điều kiện của 3 mẫu đầu ép $w_1 + w_2 + b > 0$, mâu thuẫn với mẫu $(1,1)$ cần $< 0$. Trong y khoa tim mạch, nguy cơ bệnh cũng mang tính **tương tác phi tuyến** (ví dụ: không đau ngực `cp=4` đi kèm chênh ST `oldpeak` cao mới nguy hiểm), nên bắt buộc phải có **tầng ẩn** để biến đổi không gian đặc trưng giúp phân tách được các ca bệnh phức tạp.

**Câu 3: Trong mạng `13 → 16 → 8 → 1` của em có mấy lớp có tham số? Em tính ra con số 369 tham số như thế nào?**
- **Trả lời:** Có **3 lớp có tham số** (Lớp đầu vào chỉ truyền dữ liệu, không có tham số):
  - Lớp ẩn 1 (`13 → 16`): $W^{[1]}$ cỡ $16 \times 13 = 208$ trọng số, $b^{[1]}$ cỡ $16 \times 1 = 16$ bias $\Rightarrow 224$ tham số.
  - Lớp ẩn 2 (`16 → 8`): $W^{[2]}$ cỡ $8 \times 16 = 128$ trọng số, $b^{[2]}$ cỡ $8 \times 1 = 8$ bias $\Rightarrow 136$ tham số.
  - Lớp ra (`8 → 1`): $W^{[3]}$ cỡ $1 \times 8 = 8$ trọng số, $b^{[3]}$ cỡ $1 \times 1 = 1$ bias $\Rightarrow 9$ tham số.
  - Tổng cộng: $224 + 136 + 9 = \mathbf{369}$ tham số (xem hàm `count_parameters()` trong `src/mlp_numpy.py`).

**Câu 4: Đại lượng $z$ và $a$ ở mỗi nơ-ron khác nhau thế nào? Nếu bỏ hàm kích hoạt phi tuyến (chỉ để $a = z$) thì mạng nhiều lớp có tác dụng gì không?**
- **Trả lời:**
  - $z = W a_{\text{trước}} + b$ là **tổng có trọng số tuyến tính** (pre-activation / logit), còn $a = f(z)$ là **đầu ra sau hàm kích hoạt phi tuyến** (và là đầu vào của lớp kế tiếp).
  - Nếu bỏ hàm phi tuyến, tích của nhiều phép biến đổi tuyến tính vẫn chỉ là **một phép biến đổi tuyến tính duy nhất**: $W^{[3]}(W^{[2]}(W^{[1]}x + b^{[1]}) + b^{[2]}) + b^{[3]} = W_{\text{gộp}} x + b_{\text{gộp}}$. Khi đó mạng sâu hoàn toàn suy biến về 1 lớp đơn và mất sạch khả năng học ranh giới phi tuyến!

**Câu 5: Tại sao em chọn ReLU ở 2 lớp ẩn mà lại chọn Sigmoid ở lớp đầu ra? Khi nào ReLU ngừng cập nhật?**
- **Trả lời:**
  - **Lớp đầu ra dùng Sigmoid** $\sigma(z) = \frac{1}{1+e^{-z}} \in (0, 1)$ vì bài toán là phân loại nhị phân cần đầu ra mang ý nghĩa **xác suất mắc bệnh tim** (khác với bài toán hồi quy điện năng dùng đầu ra tuyến tính).
  - **Lớp ẩn dùng ReLU** $\max(0, z)$ vì trên miền $z > 0$ đạo hàm của ReLU bằng $1$, không bị suy giảm khi nhân chuỗi qua nhiều tầng như Sigmoid ($\sigma'(z) \le 0.25$ gây *Vanishing Gradient* - biểu đồ Hình 4.2 trong báo cáo đã chứng minh Sigmoid lớp ẩn hội tụ chậm hơn hẳn).
  - **ReLU ngừng cập nhật (Dying ReLU)** khi một nơ-ron rơi vào vùng $z < 0$ với mọi mẫu dữ liệu, khiến $a = 0$ và đạo hàm $\text{ReLU}'(z) = 0 \Rightarrow$ gradient qua nơ-ron đó bằng $0$. Em khắc phục bằng khởi tạo He ($\mathcal{N}(0, \sqrt{2/n_{\text{in}}})$) và tốc độ học vừa phải $\eta = 0.02$.

**Câu 6: Hai dự đoán $p = 0.51$ và $p = 0.99$ khi dùng ngưỡng $0.5$ đều cho nhãn $\hat{y} = 1$, vậy Loss của chúng có bằng nhau không? Vì sao?**
- **Trả lời:** Không bằng nhau! Loss Binary Cross-Entropy được tính trực tiếp từ **xác suất mềm $p$** chứ không tính từ nhãn cứng $\hat{y}$. Với nhãn thật $y = 1$:
  - Tại $p = 0.99$: $L = -\ln(0.99) \approx 0.010$ (rất nhỏ vì dự đoán đúng và tự tin).
  - Tại $p = 0.51$: $L = -\ln(0.51) \approx 0.673$ (lớn hơn gấp 67 lần vì mô hình còn phân vân sát biên).
  - Nếu dự đoán tự tin nhưng sai ($y = 1$ mà $p = 0.1$), $L = -\ln(0.1) \approx 2.303$ phạt cực nặng!

**Câu 7: Tại sao ở lớp đầu ra, em viết được công thức rút gọn `delta[L] = A[L] - y_batch` ($\delta^{[L]} = \hat{y} - y$)? Mọi hàm loss đều viết vậy được không?**
- **Trả lời:** Công thức rút gọn $\delta^{[L]} = \frac{\partial L}{\partial z^{[L]}} = \hat{y} - y$ **chỉ đúng với đúng cặp Sigmoid ở đầu ra + hàm mất mát Binary Cross-Entropy**! Vì theo quy tắc dây chuyền:
  $$\frac{\partial L}{\partial z} = \frac{\partial L}{\partial p} \cdot \frac{\partial p}{\partial z} = \left(-\frac{y}{p} + \frac{1-y}{1-p}\right) \cdot p(1-p) = \frac{p - y}{p(1-p)} \cdot p(1-p) = p - y.$$
  Nếu đổi sang hàm mất mát MSE thì sẽ không triệt tiêu được $p(1-p)$ và không được dùng công thức này.

**Câu 8: Tại sao trong bước Forward phải lưu lại `Z[l]` và `A[l]`? Và tại sao trong bước Backward không được cập nhật `W[3]` ngay trước khi tính `delta[2]`?**
- **Trả lời:**
  - Phải lưu `Z[l]` và `A[l]` của bước Forward vì công thức đạo hàm ở bước Backward cần dùng lại chúng: `dW[l] = delta[l].T @ A[l-1] / B` cần `A[l-1]`, và `delta[l-1] = (delta[l] @ W[l]) * relu_prime(Z[l-1])` cần `Z[l-1]`.
  - Không được cập nhật `W[3]` trước khi tính `delta[2]` vì toàn bộ gradient $\nabla_\theta L$ đang được tính tại **cùng một điểm tham số hiện tại $\theta_{\text{cũ}}$**. Nếu sửa `W[3]` sớm thì `delta[2] = (delta[3] @ W[3]) * ...` sẽ dùng trọng số mới, làm sai lệch hoàn toàn đạo hàm theo quy tắc chuỗi!

**Câu 9: Làm sao em chắc chắn hàm `backward()` em tự code bằng NumPy không bị sai dấu hay sai chiều ma trận?**
- **Trả lời:** Em đã kiểm chứng bằng 2 cách độc lập:
  1. **Đối chiếu tính tay (`demo_xor_handcalc.py`):** Chạy đúng bộ số mạng 2–2–1 trong slide bài giảng (trang 77–88), kết quả $z^1, a^1, \hat{y}, L, \delta^2, \delta^1, W_{\text{mới}}$ trùng khớp 100% đến chữ số thập phân thứ 6.
  2. **Gradient Checking bằng sai phân hữu hạn (`gradient_check()` trong `src/mlp_numpy.py`):** Xấp xỉ đạo hàm số $g_{\text{num}} = \frac{L(\theta + \varepsilon) - L(\theta - \varepsilon)}{2\varepsilon}$ với $\varepsilon = 10^{-5}$ cho toàn bộ 369 tham số và đối chiếu với $g_{\text{bp}}$ của Backprop. Sai số tương đối cực đại chỉ là $3.68 \times 10^{-6} < 10^{-5}$ (và với hàm trơn đạt $6.05 \times 10^{-11}$).

---

### PHẦN 3: CODE NUMPY, THỰC NGHIỆM & Y TẾ (Ăn điểm 9 - 10)

**Câu 10: Trong code Python của em, toán tử `A @ W.T` khác gì `A * W`? Và khi dùng mini-batch cỡ $B$ thì khác gì 1 mẫu đơn?**
- **Trả lời:**
  - `@` là **nhân ma trận** (tích vô hướng hàng $\times$ cột), còn `*` là **nhân từng phần tử cùng vị trí** (Hadamard product $\odot$, em dùng `*` khi nhân `(delta[l] @ W[l]) * relu_prime(Z[l-1])`).
  - Khi chạy mini-batch cỡ $B = 24$, với 212 mẫu Train mỗi epoch sẽ có $\lceil 212 / 24 \rceil = 9$ lần cập nhật trọng số. Trong `backward()`, tích `delta[l].T @ A[l-1]` tự động cộng dồn gradient của $B$ mẫu nên ta chia cho `batch_size`, còn `db[l]` lấy trung bình theo trục mẫu `np.mean(delta[l], axis=0)`.

**Câu 11: Chuẩn hóa dữ liệu (Z-score) phải `fit` trên tập nào? Nếu `fit` trên toàn bộ 303 mẫu trước khi chia Train/Test thì bị lỗi gì?**
- **Trả lời:** Bắt buộc **chỉ `fit` ($\mu_{\text{train}}, \sigma_{\text{train}}$ và giá trị điền khuyết) trên tập Train**, sau đó dùng chính $\mu_{\text{train}}, \sigma_{\text{train}}$ đó để `transform` tập Validation và Test! Nếu tính trung bình và độ lệch chuẩn trên toàn bộ 303 mẫu rồi mới chia tập, thông tin phân phối của tập Test đã bị lọt vào quá trình huấn luyện — gọi là lỗi **Rò rỉ dữ liệu (Data Leakage)**, làm kết quả đánh giá ảo và thiếu trung thực.

**Câu 12: Làm sao em phát hiện và chống Overfitting trong bài của mình?**
- **Trả lời:** Em quan sát đồng thời **Train Loss** và **Validation Loss** qua từng epoch (Hình 4.1). Khi tắt điều chuẩn, từ sau Epoch 38, Train Loss vẫn giảm sâu về $0.03$ nhưng Validation Loss tăng ngược từ $0.29$ lên $0.81$ — đó là dấu hiệu rõ rệt của Overfitting. Để khắc phục, em kết hợp **3 biện pháp**: (1) Thiết kế mạng gọn 369 tham số vừa sức dữ liệu; (2) Điều chuẩn trọng số **L2 ($\lambda = 0.008$)**; và (3) **Early Stopping** lưu và khôi phục bộ trọng số tại đúng Epoch có Validation BCE Loss nhỏ nhất!

**Câu 13: Vì sao trong bài toán dự đoán bệnh tim, chỉ số Accuracy có thể gây hiểu nhầm và tại sao em lại chọn ngưỡng $\theta = 0.40$ thay vì $0.50$?**
- **Trả lời:**
  - Ví dụ ngay trên tập Test của bài: mô hình ngây thơ *Majority Baseline* luôn đoán tất cả mọi người "Không bệnh" vẫn đạt **Accuracy = 53.3%**, nhưng **Recall = 0%** (bỏ sót sạch 21/21 người bệnh tim)!
  - Trong sàng lọc tim mạch, lỗi **False Negative (FN - bỏ sót người có bệnh)** nguy hiểm đến tính mạng hơn rất nhiều so với **False Positive (FP - cảnh báo sớm để khám chuyên sâu)**. Khi hạ ngưỡng từ $\theta = 0.50$ xuống $\theta = 0.40$ (chọn trên tập Validation theo hàm chi phí $10 \cdot \text{FN} + 1 \cdot \text{FP}$), **Recall trên tập Test tăng từ 81.0% lên 85.7%**, F1 tăng lên **83.7%** và cứu thêm được bệnh nhân bị thiếu máu cơ tim thầm lặng mà ngưỡng 0.50 bỏ sót!

**Câu 14: Vì sao em phải chạy thử nghiệm trên 5 `seed` ngẫu nhiên khác nhau?**
- **Trả lời:** Vì hàm mất mát của mạng MLP nhiều lớp là **hàm không lồi (non-convex)** có nhiều điểm cực tiểu cục bộ và điểm yên ngựa, đồng thời thứ tự xáo trộn mini-batch cũng ngẫu nhiên. Chạy 1 seed duy nhất có thể ăn may. Em chạy 5 seeds độc lập `[7, 21, 42, 84, 123]` và báo cáo trung bình $\pm$ độ lệch chuẩn (`Accuracy = 80.89% ± 1.78%`, `ROC-AUC = 0.843 ± 0.032`) để chứng minh thuật toán hội tụ ổn định thực sự.

**Câu 15: Trong tập Test của em, những ca nào bị mô hình dự đoán sai và tại sao?**
- **Trả lời:** Tại ngưỡng $0.50$, có 7/45 ca lệch (4 FN và 3 FP - Bảng 4.3 báo cáo):
  - Các ca **FN (bỏ sót)** đều là các ca "bệnh mạch vành kín đáo": số mạch hẹp soi huỳnh quang `ca = 0` và xạ hình `thal = 3` (bình thường), khiến xác suất dự đoán chỉ ở mức $0.40 - 0.49$ (khi hạ ngưỡng y tế xuống $\theta = 0.40$ đã cứu được ngay ca biên!).
  - 3 ca **FP (báo nhầm)** là bệnh nhân lớn tuổi có nhịp tim gắng sức thấp hoặc ST chênh nhẹ giống triệu chứng thiếu máu cơ tim, nên việc mô hình bật cảnh báo sớm là an toàn về mặt lâm sàng.
