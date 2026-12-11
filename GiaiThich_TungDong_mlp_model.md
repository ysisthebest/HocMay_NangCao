# GIẢI THÍCH CHI TIẾT TỪNG DÒNG CODE & HÀM NUMPY TRONG `core/mlp_model.py`

> File này chứa **100% mã nguồn `core/mlp_model.py` (Dòng 1 → 328)** kèm giải thích chi tiết từng dòng, **giải thích rõ mọi hàm `np.*`, phương thức và ký hiệu toán học (`@`, `.T`, `axis=0`, `np.clip`, `np.log`, `np.where`...)** để bạn đọc đến đâu hiểu ngay đến đó.

---

## Từ điển nhanh: Các ký hiệu & hàm NumPy dùng trong file

| Ký hiệu / Hàm | Nghĩa là gì? (Ví dụ dễ hiểu) |
| :--- | :--- |
| **`A @ B`** | **Nhân ma trận** (Matrix Multiplication) trong Python/NumPy. Ví dụ: `(24, 13) @ (13, 16)` → ra ma trận `(24, 16)`. Khác với dấu `*` (nhân từng ô tương ứng với nhau). |
| **`W.T`** | **Chuyển vị ma trận** (Transpose — đổi hàng thành cột, cột thành hàng). Ví dụ: `W1` cỡ `(16, 13)` → `W1.T` cỡ `(13, 16)` để nhân khớp với `X` cỡ `(B, 13)`. |
| **`*` (giữa 2 mảng)** | **Nhân từng phần tử (Element-wise / tích Hadamard $\odot$)**. Ví dụ: `[2, 3] * [1, 0]` → `[2, 0]`. |
| **`axis=0`** | **Tính theo từng cột** (dọc từ trên xuống dưới). Ví dụ: bảng 207 dòng × 13 cột mà gọi `.mean(axis=0)` → ra đúng 13 số trung bình của 13 cột. |
| **`np.maximum(0.0, z)`** | So sánh từng ô của mảng `z` với `0.0` và lấy số lớn hơn. Ví dụ: `np.maximum(0, [-2, 5])` → `[0, 5]`. |
| **`np.clip(x, a, b)`** | **Kẹp giá trị** của `x` nằm gọn trong đoạn `[a, b]`: số nào `< a` bị nâng lên `a`, số nào `> b` bị hạ xuống `b` (tránh tràn số hoặc `log(0)`). |
| **`np.exp(x)`** | Tính hàm mũ tự nhiên $e^x$ ($e \approx 2.71828$) cho từng phần tử trong mảng. |
| **`np.log(x)`** | Tính **logarit tự nhiên $\ln(x)$** (cơ số $e$, không phải $\log_{10}$) cho từng phần tử. |
| **`np.mean(x)` / `x.mean()`** | Tính **giá trị trung bình cộng** các phần tử trong mảng. |
| **`np.sum(x)`** | Tính **tổng** các phần tử. Với mảng `True/False`, `True` tính là `1`, `False` tính là `0` → dùng để đếm số phần tử thỏa điều kiện. |
| **`np.sqrt(x)`** | Tính **căn bậc hai $\sqrt{x}$**. |
| **`np.zeros(n)`** | Tạo mảng gồm `n` số `0.0` (dùng khởi tạo bias `b1, b2, b3`). |
| **`np.where(điều_kiện)`** | Nếu truyền 1 tham số: trả về **vị trí (chỉ số dòng)** các phần tử thỏa điều kiện. Nếu truyền 3 tham số `np.where(dk, A, B)`: đúng thì lấy `A`, sai thì lấy `B`. |
| **`np.loadtxt(...)`** | Đọc thẳng file text/CSV toàn số thành mảng NumPy 2 chiều. |
| **`.reshape(-1)` / `.reshape(1, 13)`** | Đổi hình dáng (kích thước) mảng mà giữ nguyên dữ liệu. `-1` nghĩa là "tự tính chiều dài để trải phẳng thành mảng 1 chiều". |
| **`.astype(int)` / `.astype(float)`** | Ép kiểu toàn bộ phần tử trong mảng sang số nguyên (`0, 1`) hoặc số thực (`0.0, 1.0`). |
| **`.copy()`** | Tạo bản sao độc lập ở vùng nhớ mới (tránh sửa mảng này làm thay đổi mảng kia). |
| **`rng.normal(0, std, size)`** | Sinh mảng ngẫu nhiên cỡ `size` theo phân phối chuẩn (hình chuông) có trung bình `0` và độ lệch chuẩn `std`. |
| **`rng.shuffle(a)` / `rng.permutation(n)`** | `shuffle(a)` xáo trộn trực tiếp mảng `a`; `permutation(n)` tạo ra 1 mảng mới chứa các số từ `0` đến `n-1` đã xáo trộn ngẫu nhiên. |
| **`1e-8`, `1e-12`, `1e-5`** | Ký hiệu khoa học: $10^{-8} = 0.00000001$, $10^{-12}$, $10^{-5}$. Dùng làm số siêu nhỏ chống chia cho 0 hoặc bước nhiễu đạo hàm. |
| **`**dict`** | Giải nén (unpack) toàn bộ cặp `key: value` của 1 dictionary vào dictionary khác (dòng 236–238). |

---

## Phần 0: Khai báo thư viện & Đường dẫn dữ liệu (Dòng 1 – 23)

| Dòng | Mã lệnh gốc | Giải thích chi tiết |
| :---: | :--- | :--- |
| 1–8 | `""" LÕI THUẬT TOÁN MẠNG NƠ-RON ĐA TẦNG (MLP) ... """` | Chuỗi mô tả đầu file (docstring) tóm tắt 4 kỹ thuật chính có trong file: chia 70/15/15, mạng MLP `[13→16→8→1]`, Gradient Checking và so sánh 2 Baseline. |
| 10 | `import csv` | Thư viện chuẩn Python để đọc file bảng `.csv`. |
| 11 | `import io` | Thư viện chuẩn giúp biến chuỗi văn bản CSV tải từ trình duyệt thành luồng đọc như file (`io.StringIO`). |
| 12 | `import os` | Thư viện chuẩn xử lý đường dẫn file/thư mục. |
| 13 | `import numpy as np` | Nạp thư viện `numpy` và đặt tên gọi tắt là `np` — toàn bộ mạng MLP được tự viết 100% bằng `np`. |
| 15 | `BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))` | `__file__` là file hiện tại (`core/mlp_model.py`); `abspath` lấy đường dẫn đầy đủ; gọi `dirname` 2 lần để đi lùi ra thư mục gốc `BaoCaoKTHP`. |
| 16 | `TRAIN_CSV_PATH = os.path.join(BASE_DIR, "data", "heart_disease_cleveland.csv")` | `os.path.join` tự nối đường dẫn tới file 297 ca UCI dùng để huấn luyện và kiểm thử. |
| 17 | `SAMPLE_CSV_PATH = os.path.join(BASE_DIR, "data", "ho_so_kham_mau.csv")` | Đường dẫn tới file 10 hồ sơ bệnh án mẫu (`BN-001`..`BN-010`) dùng cho Demo. |
| 19–22 | `FEATURE_NAMES = ["age", "sex", ..., "thal"]` | Danh sách cố định đúng thứ tự 13 tên cột chỉ số đầu vào. |

---

## Phần 1: Các hàm toán học cốt lõi & Độ đo đánh giá (Dòng 25 – 76)

| Dòng | Mã lệnh gốc | Giải thích chi tiết (kèm hàm `np.*` & ký hiệu) |
| :---: | :--- | :--- |
| 28 | `def relu(z):` | Định nghĩa hàm kích hoạt phi tuyến **ReLU** dùng ở 2 lớp ẩn. |
| 29 | `    return np.maximum(0.0, z)` | `np.maximum(0.0, z)` lấy số lớn hơn giữa `0.0` và từng phần tử của `z` → số âm bị tắt về `0.0`, số dương giữ nguyên. |
| 32 | `def relu_grad(z):` | Định nghĩa **đạo hàm của ReLU** phục vụ Lan truyền ngược. |
| 33 | `    return (z > 0.0).astype(float)` | `(z > 0.0)` tạo mảng `True/False`; `.astype(float)` đổi `True → 1.0` (cho đạo hàm đi qua), `False → 0.0` (chặn đạo hàm). |
| 36 | `def sigmoid(z):` | Định nghĩa hàm kích hoạt **Sigmoid** ở lớp đầu ra. |
| 37 | `    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))` | `np.clip(z, -500, 500)` kẹp `z` trong `[-500, 500]` để `np.exp(-z)` ($e^{-z}$) không bị tràn bộ nhớ (overflow). Kết quả luôn nằm trong khoảng xác suất `(0, 1)`. |
| 40 | `def bce_loss(y_true, p_pred):` | Hàm mất mát **Binary Cross-Entropy (BCE)** đo độ đoán sai giữa xác suất `p_pred` và nhãn thật `y_true`. |
| 41 | `    p = np.clip(p_pred, 1e-12, 1.0 - 1e-12)` | `np.clip` kẹp `p` vào `[10^-12, 1 - 10^-12]` để không bao giờ tính `np.log(0)` gây lỗi `-∞ / NaN`. |
| 42 | `    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))` | `np.log` là logarit tự nhiên $\ln$; `*` nhân từng ô; `np.mean` lấy trung bình cộng trên tất cả các mẫu; `float(...)` ép từ kiểu NumPy về số thực Python chuẩn. |
| 45 | `def forward(X, W1, b1, W2, b2, W3, b3):` | Hàm **Lan truyền thuận (Forward Pass)** — đưa dữ liệu đi xuôi qua 3 tầng mạng. |
| 46 | `    """Lan truyền thuận qua mạng 2 lớp ẩn [13 -> 16 -> 8 -> 1]."""` | Chú thích hàm `forward`. |
| 47 | `    Z1 = X @ W1.T + b1;   A1 = relu(Z1)` | **Lớp ẩn 1**: `@` nhân ma trận `X` `(B, 13)` với chuyển vị `W1.T` `(13, 16)` → `(B, 16)`, rồi cộng broadcast bias `b1` `(16,)` vào từng dòng; sau đó qua `relu` được `A1`. |
| 48 | `    Z2 = A1 @ W2.T + b2;  A2 = relu(Z2)` | **Lớp ẩn 2**: `@` nhân ma trận `A1` `(B, 16)` với `W2.T` `(16, 8)` + `b2` → `Z2` `(B, 8)`, qua `relu` được `A2`. |
| 49 | `    Z3 = A2 @ W3.T + b3;  P  = sigmoid(Z3)` | **Lớp ra**: `@` nhân ma trận `A2` `(B, 8)` với `W3.T` `(8, 1)` + `b3` → `Z3` `(B, 1)`, qua `sigmoid` ra xác suất bệnh `P`. |
| 50 | `    return Z1, A1, Z2, A2, Z3, P` | Trả về tuple 6 ma trận (phần tử thứ 6 — chỉ số `[5]` — chính là `P`). |
| 53–54 | `def tinh_chi_so_danh_gia(y_true, p_pred, threshold=0.5):` | Hàm tính Ma trận nhầm lẫn và 4 độ đo tại ngưỡng `threshold` ($\theta$). |
| 55 | `    y_t = y_true.reshape(-1).astype(int)` | `.reshape(-1)` trải phẳng ma trận `(N, 1)` thành mảng 1 chiều `(N,)`; `.astype(int)` ép thành số nguyên `0/1`. |
| 56 | `    y_p = (p_pred.reshape(-1) >= threshold).astype(int)` | So sánh từng xác suất với `threshold` ra `True/False`, rồi `.astype(int)` đổi thành nhãn dự đoán `1/0`. |
| 58 | `    tp = int(np.sum((y_t == 1) & (y_p == 1)))` | Toán tử `&` kết hợp điều kiện từng phần tử ("thật = 1 VÀ đoán = 1"); `np.sum(...)` đếm số ô `True`; `int(...)` ép sang số nguyên Python → **TP**. |
| 59 | `    tn = int(np.sum((y_t == 0) & (y_p == 0)))` | Đếm **TN**: thật = 0 VÀ đoán = 0. |
| 60 | `    fp = int(np.sum((y_t == 0) & (y_p == 1)))` | Đếm **FP**: thật = 0 nhưng đoán nhầm = 1. |
| 61 | `    fn = int(np.sum((y_t == 1) & (y_p == 0)))` | Đếm **FN**: thật = 1 nhưng bỏ sót đoán = 0. |
| 63 | `    acc  = (tp + tn) / max(1, len(y_t))` | Tính **Accuracy** (`max(1, ...)` đảm bảo mẫu số không bao giờ bằng 0). |
| 64 | `    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0` | Tính **Precision** (tránh chia 0 nếu `tp + fp == 0`). |
| 65 | `    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0` | Tính **Recall (Độ nhạy)**. |
| 66 | `    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0` | Tính **F1-Score**. |
| 68–75 | `    return {"threshold": round(float(threshold), 2), ...}` | `round(x, 1)` làm tròn 1 chữ số thập phân sau khi nhân `100` để hiện `%` lên Web. |

---

## Phần 2: Chia dữ liệu phân tầng 70 / 15 / 15 & Chuẩn hóa Z-score (Dòng 78 – 105)

| Dòng | Mã lệnh gốc | Giải thích chi tiết (kèm hàm `np.*` & ký hiệu) |
| :---: | :--- | :--- |
| 81 | `def tai_va_chia_du_lieu(seed=42):` | Hàm đọc CSV, chia phân tầng 3 tập và chuẩn hóa Z-score. |
| 82 | `    data = np.loadtxt(TRAIN_CSV_PATH, delimiter=",", skiprows=1)` | `np.loadtxt` đọc file CSV tách cột bằng dấu phẩy `delimiter=","`, bỏ dòng tên cột đầu tiên `skiprows=1` → ra ma trận `(297, 14)`. |
| 83 | `    X_all, y_all = data[:, :13], data[:, 13:14]` | Cắt mảng (slicing): `[:, :13]` lấy mọi dòng và 13 cột đầu (`0..12`); `[:, 13:14]` lấy cột cuối cùng nhưng **giữ dạng 2 chiều `(297, 1)`** (nếu viết `data[:, 13]` sẽ bị tụt thành 1 chiều `(297,)`). |
| 85 | `    rng = np.random.default_rng(seed)` | Tạo đối tượng sinh số ngẫu nhiên mới của NumPy với hạt giống cố định `seed=42`. |
| 86 | `    tr_idx, va_idx, te_idx = [], [], []` | 3 danh sách chứa vị trí dòng của tập Train, Validation, Test. |
| 87 | `    for label in (0, 1):` | Duyệt riêng nhóm Khỏe (`0`) và nhóm Bệnh (`1`) để chia phân tầng đều tỷ lệ. |
| 88 | `        idx = np.where(y_all[:, 0] == label)[0]` | `np.where(điều_kiện)` trả về tuple chứa mảng chỉ số các dòng thỏa mãn; `[0]` lấy mảng chỉ số đó ra. |
| 89 | `        rng.shuffle(idx)` | `rng.shuffle` xáo trộn ngẫu nhiên thứ tự các chỉ số trong mảng `idx` ngay tại chỗ. |
| 90 | `        n1, n2 = int(round(len(idx) * 0.70)), int(round(len(idx) * 0.85))` | Tính 2 điểm cắt: 70% đầu → Train, 15% giữa (`70%..85%`) → Val, 15% cuối → Test. |
| 91 | `        tr_idx.extend(idx[:n1]); va_idx.extend(idx[n1:n2]); te_idx.extend(idx[n2:])` | `.extend(...)` nối thêm toàn bộ các chỉ số vừa cắt vào 3 danh sách. |
| 93–95 | `    X_tr_raw, y_tr = X_all[tr_idx], y_all[tr_idx] ...` | **Fancy indexing** của NumPy: truyền danh sách chỉ số `tr_idx` vào `X_all[...]` để trích đúng các dòng tương ứng cho Train (207), Val (45), Test (45). |
| 97 | `    mean = X_tr_raw.mean(axis=0)` | `.mean(axis=0)` tính trung bình **theo từng cột** (dọc theo 207 dòng) → ra mảng 13 số trung bình, **chỉ tính trên Train**. |
| 98 | `    std  = X_tr_raw.std(axis=0) + 1e-8` | `.std(axis=0)` tính độ lệch chuẩn **theo từng cột** trên Train; cộng `1e-8` ($10^{-8}$) chống lỗi chia cho 0 nếu có cột toàn số giống nhau. |
| 99–104 | `    return (X_tr_raw - mean) / std, y_tr, ...` | Phép trừ và chia **broadcasting** của NumPy: tự động lấy từng dòng trừ đi mảng 13 số `mean` rồi chia cho mảng 13 số `std` cho cả 3 tập. |

---

## Phần 3: Kiểm chứng đạo hàm số — Gradient Checking (Dòng 107 – 138)

| Dòng | Mã lệnh gốc | Giải thích chi tiết (kèm hàm `np.*` & ký hiệu) |
| :---: | :--- | :--- |
| 110–111 | `def kiem_tra_dao_ham(X_sample, y_sample, W1, b1, W2, b2, W3, b3, eps=1e-5):` | Kiểm chứng đạo hàm Backpropagation tự viết bằng bước nhiễu `eps = 1e-5` ($10^{-5}$). |
| 112 | `    B = len(X_sample)` | Số mẫu thử (`B = 16`). |
| 113 | `    Z1, A1, Z2, A2, Z3, P = forward(X_sample, W1, b1, W2, b2, W3, b3)` | Chạy Lan truyền thuận trên 16 mẫu thử. |
| 114–119 | `    dZ3 = P - y_sample; dW3_ana = (dZ3.T @ A2) / B ...` | Tính đạo hàm **giải tích** bằng công thức Backpropagation (`@` nhân ma trận, `.T` chuyển vị, `*` nhân từng ô với `relu_grad`). |
| 121 | `    max_err = 0.0` | Lưu sai số tương đối lớn nhất giữa đạo hàm số và đạo hàm Backprop. |
| 122 | `    for W, dW_ana in [(W1, dW1_ana), (W2, dW2_ana), (W3, dW3_ana)]:` | Lặp qua từng cặp `(ma trận trọng số, ma trận đạo hàm)` của 3 lớp. |
| 124–125 | `        flat = W.reshape(-1); flat_ana = dW_ana.reshape(-1)` | `.reshape(-1)` tạo góc nhìn (view) 1 chiều dùng chung bộ nhớ với `W`, nên sửa `flat[k]` là trực tiếp sửa phần tử đó trong `W`. |
| 126 | `        for k in range(min(12, len(flat))):` | Duyệt tối đa 12 phần tử đầu của mỗi lớp cho nhanh. |
| 127 | `            orig = flat[k]` | Lưu lại giá trị gốc của trọng số thứ `k`. |
| 128–129 | `            flat[k] = orig + eps; loss_plus = bce_loss(y_sample, forward(...)[5])` | Nhích trọng số lên `+eps`, gọi `forward(...)[5]` để lấy riêng xác suất `P`, rồi tính `loss_plus`. |
| 130–131 | `            flat[k] = orig - eps; loss_minus = bce_loss(y_sample, forward(...)[5])` | Nhích trọng số xuống `-eps` rồi tính `loss_minus`. |
| 132 | `            flat[k] = orig` | Trả trọng số về đúng giá trị ban đầu. |
| 133 | `            num = (loss_plus - loss_minus) / (2.0 * eps)` | Tính đạo hàm xấp xỉ số hai phía. |
| 134 | `            rel_err = abs(num - flat_ana[k]) / max(1e-8, abs(num) + abs(flat_ana[k]))` | `abs(...)` là trị tuyệt đối; công thức sai số tương đối chuẩn (chia `max(1e-8, ...)` để tránh chia 0 khi cả hai đạo hàm đều bằng 0). |
| 135 | `            max_err = max(max_err, float(rel_err))` | Giữ lại sai số lớn nhất. |
| 137 | `    return {"max_error": f"{max_err:.2e}", "passed": max_err < 1e-4}` | `:.2e` định dạng dạng khoa học (vd `5.35e-09`); đạt nếu nhỏ hơn `1e-4`. |

---

## Phần 4: Baseline đối chiếu & Huấn luyện mạng MLP chính (Dòng 140 – 251)

### 4A. Baseline 1 — Perceptron đơn tầng (`_train_baseline_perceptron`, Dòng 143 – 158)

| Dòng | Mã lệnh gốc | Giải thích chi tiết (kèm hàm `np.*` & ký hiệu) |
| :---: | :--- | :--- |
| 143–144 | `def _train_baseline_perceptron(X_tr, y_tr, X_te, y_te, epochs=100, lr=0.05):` | Tự cài đặt Pocket Perceptron (PLA) không có lớp ẩn để đối chứng. |
| 145 | `    w = np.zeros(X_tr.shape[1]); b = 0.0` | `X_tr.shape[1]` là số cột (`13`); `np.zeros(13)` tạo vector 13 số `0.0`. |
| 146 | `    best_w, best_b, best_acc = w.copy(), b, 0.0` | `w.copy()` tạo bản sao độc lập để lưu bộ trọng số tốt nhất trong "túi" (Pocket). |
| 147 | `    y_pm = np.where(y_tr[:, 0] == 1, 1.0, -1.0)` | `np.where(điều_kiện, giá_trị_đúng, giá_trị_sai)`: đổi nhãn `1 → +1.0` và `0 → -1.0` đúng chuẩn công thức PLA. |
| 148–149 | `    for _ in range(epochs): for xi, yi in zip(X_tr, y_pm):` | `zip(X_tr, y_pm)` ghép từng dòng đặc trưng `xi` với nhãn `yi` tương ứng để duyệt song song. |
| 150 | `            if yi * (np.dot(w, xi) + b) <= 0:` | `np.dot(w, xi)` là **tích vô hướng** $\sum w_j x_{ij}$. Nếu `yi * (...) <= 0` nghĩa là mẫu `xi` bị đoán sai phía. |
| 151–152 | `                w += lr * yi * xi; b += lr * yi` | Cập nhật thẳng `w` và `b` kéo đường phân cách về phía sửa lỗi cho mẫu `xi`. |
| 153 | `        acc = float(np.mean(((X_tr @ w + b) >= 0).astype(int) == y_tr[:, 0].astype(int)))` | `X_tr @ w + b` tính điểm cho cả 207 mẫu một lúc; `>= 0` đổi thành nhãn `0/1`; so `==` với nhãn thật rồi `np.mean(...)` ra tỷ lệ đoán đúng. |
| 154–155 | `        if acc > best_acc: best_acc, best_w, best_b = acc, w.copy(), b` | Nếu tốt hơn kỷ lục cũ thì sao lưu `w.copy()` vào Pocket. |
| 156–157 | `    probs = sigmoid(X_te @ best_w + best_b); return tinh_chi_so_danh_gia(...)` | Tính xác suất trên tập Test rồi trả về bảng độ đo đánh giá. |

### 4B. Baseline 2 — MLP 1 lớp ẩn `[13 → 8 → 1]` (`_train_baseline_mlp1`, Dòng 160 – 179)

| Dòng | Mã lệnh gốc | Giải thích chi tiết (kèm hàm `np.*` & ký hiệu) |
| :---: | :--- | :--- |
| 160–161 | `def _train_baseline_mlp1(X_tr, y_tr, X_te, y_te, epochs=120, lr=0.02, seed=42):` | Mạng MLP 1 lớp ẩn (`13 → 8 → 1`, 121 tham số) để so sánh độ sâu. |
| 162–164 | `    rng = ...; W1 = rng.normal(0, np.sqrt(2.0 / 13), (8, 13)); b1 = np.zeros(8) ...` | `rng.normal(0, std, size)` sinh ma trận trọng số ngẫu nhiên phân phối chuẩn; `np.sqrt` lấy căn bậc hai (chuẩn He cho `W1`, Xavier cho `W2`); `np.zeros` tạo bias toàn 0. |
| 165–169 | `    for _ in range(epochs): perm = rng.permutation(len(X_tr)) ...` | `rng.permutation(len(X_tr))` tạo dãy chỉ số `0..206` đã xáo trộn ngẫu nhiên để cắt thành từng lô 24 mẫu. |
| 170–176 | `            Z1 = Xb @ W1.T + b1 ... W1 -= lr * dW1 ...` | Lan truyền thuận (`@`, `.T`, `relu`, `sigmoid`) → Lan truyền ngược (`dZ2`, `dW2`, `dZ1`, `dW1`, `.mean(axis=0)`) → Cập nhật trọng số. |
| 177–178 | `    P_te = sigmoid(relu(X_te @ W1.T + b1) @ W2.T + b2); return ...` | Chạy Forward trên tập Test rồi trả về độ đo đánh giá. |

### 4C. Huấn luyện mạng MLP chính `[13 → 16 → 8 → 1]` (`huan_luyen_mo_hinh`, Dòng 181 – 250)

| Dòng | Mã lệnh gốc | Giải thích chi tiết (kèm hàm `np.*` & ký hiệu) |
| :---: | :--- | :--- |
| 181–182 | `def huan_luyen_mo_hinh(lr=0.02, epochs=180, batch_size=24, l2=0.005, patience=35, seed=42):` | Hàm huấn luyện chính của hệ thống (trả về toàn bộ mô hình, Loss, Grad Check và bảng so sánh Baseline). |
| 183 | `    X_tr, y_tr, X_va, y_va, X_te, y_te, mean, std, n_total = tai_va_chia_du_lieu(seed=seed)` | Gọi hàm chia 70/15/15 và nhận về 3 tập đã chuẩn hóa Z-score. |
| 185 | `    rng = np.random.default_rng(seed)` | Bộ sinh số ngẫu nhiên cố định `seed`. |
| 186 | `    W1 = rng.normal(0.0, np.sqrt(2.0 / 13), (16, 13));  b1 = np.zeros(16)` | `rng.normal` + `np.sqrt(2/13)` (He init) sinh ma trận `W1` cỡ `(16, 13)`; `np.zeros(16)` tạo `b1` cỡ `(16,)` → 224 tham số. |
| 187 | `    W2 = rng.normal(0.0, np.sqrt(2.0 / 16), (8, 16));   b2 = np.zeros(8)` | He init sinh `W2` cỡ `(8, 16)` và `b2` cỡ `(8,)` → 136 tham số. |
| 188 | `    W3 = rng.normal(0.0, np.sqrt(1.0 / 8),  (1, 8));    b3 = np.zeros(1)` | Xavier init (`np.sqrt(1/8)`) sinh `W3` cỡ `(1, 8)` và `b3` cỡ `(1,)` → 9 tham số. Tổng = **369 tham số**. |
| 190 | `    grad_check = kiem_tra_dao_ham(X_tr[:16], y_tr[:16], W1, b1, W2, b2, W3, b3)` | Lấy 16 mẫu đầu (`[:16]`) chạy Gradient Checking ngay trước khi huấn luyện. |
| 192 | `    train_losses, val_losses = [], []` | Hai danh sách ghi lại Loss sau mỗi Epoch để vẽ biểu đồ. |
| 193 | `    best_val, best_epoch, wait = float("inf"), 1, 0` | `float("inf")` là dương vô cực ($+\infty$) để vòng đầu tiên luôn nhỏ hơn `best_val`; `wait` đếm số vòng liên tiếp không giảm. |
| 194 | `    best_weights = (W1.copy(), b1.copy(), W2.copy(), b2.copy(), W3.copy(), b3.copy())` | `.copy()` chụp lại toàn bộ 6 mảng trọng số độc lập để khôi phục sau khi Early Stopping kích hoạt. |
| 196 | `    for ep in range(1, epochs + 1):` | Vòng lặp Epoch từ `1` đến `180`. |
| 197 | `        perm = rng.permutation(len(X_tr))` | `rng.permutation(207)` xáo trộn ngẫu nhiên thứ tự toàn bộ mẫu Train đầu mỗi Epoch. |
| 198 | `        for i in range(0, len(X_tr), batch_size):` | Nhảy từng bước `24` (`0, 24, 48, ...`) để chia lô Mini-batch. |
| 199–200 | `            Xb, yb = X_tr[perm[i : i + batch_size]], ...; B = len(Xb)` | Cắt 1 lô `B` mẫu (`B = 24`, lô cuối có thể nhỏ hơn 24). |
| 202 | `            Z1, A1, Z2, A2, Z3, P = forward(Xb, W1, b1, W2, b2, W3, b3)` | **Forward**: Đoán xuôi và lưu lại `Z1, A1, Z2, A2, Z3, P`. |
| 203 | `            dZ3 = P - yb` | **Backprop Lớp 3**: Độ lệch lớp ra `(B, 1)` (công thức rút gọn của Sigmoid + BCE). |
| 204 | `            dW3 = (dZ3.T @ A2) / B + l2 * W3;  db3 = dZ3.mean(axis=0)` | `dZ3.T @ A2` nhân `(1, B) @ (B, 8) → (1, 8)`, chia `B` lấy trung bình lô, cộng phạt `+ l2 * W3`; `dZ3.mean(axis=0)` lấy trung bình theo cột ra `(1,)`. |
| 205 | `            dZ2 = (dZ3 @ W3) * relu_grad(Z2)` | **Backprop Lớp 2**: `@` chiếu lỗi ngược `(B, 1) @ (1, 8) → (B, 8)`; `*` nhân từng ô với đạo hàm `relu_grad(Z2)` (tắt lỗi ở nơ-ron `Z2 <= 0`). |
| 206 | `            dW2 = (dZ2.T @ A1) / B + l2 * W2;  db2 = dZ2.mean(axis=0)` | `(8, B) @ (B, 16) → (8, 16)` chia `B` + phạt L2; `db2` cỡ `(8,)`. |
| 207 | `            dZ1 = (dZ2 @ W2) * relu_grad(Z1)` | **Backprop Lớp 1**: `(B, 8) @ (8, 16) → (B, 16)` nhân từng ô `*` với `relu_grad(Z1)`. |
| 208 | `            dW1 = (dZ1.T @ Xb) / B + l2 * W1;  db1 = dZ1.mean(axis=0)` | `(16, B) @ (B, 13) → (16, 13)` chia `B` + phạt L2; `db1` cỡ `(16,)`. |
| 210–212 | `            W1 -= lr * dW1; b1 -= lr * db1 ... W3 -= lr * dW3; b3 -= lr * db3` | Toán tử `-=` cập nhật trực tiếp toàn bộ 369 tham số ngược hướng đạo hàm với tốc độ học `lr`. |
| 214–217 | `        tr_loss = bce_loss(...); va_loss = bce_loss(...); append(round(..., 4))` | Gọi `forward(...)[5]` lấy xác suất `P` cho cả tập Train và Val, tính BCE Loss và làm tròn 4 số lẻ. |
| 220–222 | `        if va_loss < best_val - 1e-5: best_val, best_epoch, wait = ...; best_weights = ...` | Nếu Val Loss giảm thực sự (hơn ngưỡng `1e-5`) thì lưu kỷ lục mới, reset `wait = 0` và `.copy()` bộ trọng số mới. |
| 223–226 | `        else: wait += 1; if wait >= patience: break` | Không cải thiện thì tăng `wait`; đủ `35` vòng liên tiếp thì `break` dừng sớm vòng lặp chống học vẹt. |
| 228 | `    W1, b1, W2, b2, W3, b3 = best_weights` | Khôi phục bộ trọng số tốt nhất đã lưu ở `best_epoch`. |
| 229 | `    P_test = forward(X_te, W1, b1, W2, b2, W3, b3)[5]` | Đánh giá 1 lần cuối trên tập Test (45 ca). |
| 231–233 | `    m_pla = ...; m_mlp1 = ...; m_mlp2 = ...` | Huấn luyện 2 Baseline và lấy bảng độ đo của cả 3 mô hình. |
| 235–239 | `    comparison = [{"name": ..., "params": 14, **m_pla}, ...]` | `**m_pla` giải nén toàn bộ các khóa (`accuracy`, `precision`, `recall`, `f1`, `FN`...) vào dictionary của từng dòng bảng so sánh. |
| 241–250 | `    return {"W1": W1, ..., "comparison": comparison}` | Trả về toàn bộ gói kết quả cho `app.py`. |

---

## Phần 5: Dự đoán 1 bệnh nhân, Cảnh báo lâm sàng & Sàng lọc CSV (Dòng 253 – 328)

| Dòng | Mã lệnh gốc | Giải thích chi tiết (kèm hàm `np.*` & ký hiệu) |
| :---: | :--- | :--- |
| 256–275 | `def phan_tich_canh_bao(features): ... return notes[:4]` | Kiểm tra 7 mốc nguy cơ tim mạch (`ca`, `cp`, `trestbps`, `chol`, `oldpeak`, `exang`, `thal`) và trả về tối đa 4 dòng cảnh báo (`notes[:4]`). |
| 278 | `def du_doan_1_nguoi(model, features_dict, threshold=0.5):` | Hàm dự đoán cho 1 người cụ thể tại ngưỡng `threshold`. |
| 279 | `    x_13 = [float(features_dict[k]) for k in FEATURE_NAMES]` | List comprehension: rút đúng 13 số thực theo đúng thứ tự chuẩn của `FEATURE_NAMES`. |
| 280 | `    x_norm = (np.array(x_13, dtype=float).reshape(1, 13) - model["mean"]) / model["std"]` | `np.array(..., dtype=float)` đổi list thành mảng NumPy số thực; `.reshape(1, 13)` ép thành ma trận 1 dòng × 13 cột để nhân khớp với `W1.T`; sau đó chuẩn hóa Z-score bằng `mean, std` của Train. |
| 281–283 | `    _, A1, _, A2, Z3, P = forward(x_norm, ...)` | Chạy Forward; dấu gạch dưới `_` nghĩa là bỏ qua các giá trị `Z1, Z2` không cần dùng. |
| 284–285 | `    prob = float(P[0, 0]); label = 1 if prob >= threshold else 0` | `P[0, 0]` lấy con số duy nhất trong ma trận `(1, 1)`; so với `threshold` để chốt `1` hay `0`. |
| 287–297 | `    return {..., "active_h1": int(np.sum(A1[0] > 0)), ...}` | `A1[0] > 0` kiểm tra nơ-ron nào đang bật ở lớp ẩn 1; `np.sum(...)` đếm số nơ-ron bật; gói toàn bộ thành dictionary trả về cho API. |
| 300–303 | `def doc_danh_sach_benh_an(csv_text=None): ...` | Mở file mẫu bằng `encoding="utf-8-sig"` (tự xử lý BOM tiếng Việt nếu lưu từ Excel). |
| 304–311 | `    reader = csv.DictReader(io.StringIO(csv_text.strip())) ...` | `io.StringIO` biến chuỗi text thành đối tượng giống file; `csv.DictReader` đọc từng dòng thành dict theo tên cột; `.strip()` cắt khoảng trắng thừa; `f"BN-{idx:03d}"` tự đánh mã `BN-001, BN-002...` nếu file CSV thiếu cột mã. |
| 314–326 | `def sang_loc_hang_loat(model, patients, threshold=0.5): ...` | Lặp qua toàn bộ bệnh nhân trong danh sách, gọi `du_doan_1_nguoi` cho từng người và lưu kết quả vào `results`. |
| 327 | `    results.sort(key=lambda item: item["probability_pct"], reverse=True)` | `.sort(..., reverse=True)` sắp xếp danh sách giảm dần theo xác suất `probability_pct` (bệnh nhân nguy cơ cao nhất lên đầu). |
| 328 | `    return results` | Trả về bảng danh sách đã xếp hạng để hiển thị trên Web Demo. |
