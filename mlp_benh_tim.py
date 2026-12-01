"""
MẠNG NƠ-RON ĐA TẦNG (MLP) DỰ ĐOÁN BỆNH TIM — PHIÊN BẢN TỐI GIẢN NHẤT (100% NUMPY)
Luồng: 13 con số -> Chuẩn hóa -> Lớp ẩn 1 (16 ReLU) -> Lớp ẩn 2 (8 ReLU) -> Lớp ra (1 Sigmoid) -> 0/1
"""

import os
import numpy as np

# ==============================================================================
# 1. ĐỌC DỮ LIỆU ĐẦY ĐỦ (297 NGƯỜI × 13 CHỈ SỐ) & CHIA 80% TRAIN / 20% TEST
# ==============================================================================
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "heart_disease_cleveland.csv")
data = np.loadtxt(CSV_PATH, delimiter=",", skiprows=1)

X_all = data[:, :13]            # 13 con số đầu vào
y_all = data[:, 13:14]          # Nhãn thật: 0 (Khỏe) hoặc 1 (Có bệnh)

# Xáo trộn ngẫu nhiên và chia 80% để học (Train) - 20% để thi (Test)
rng = np.random.default_rng(42)
idx = rng.permutation(len(X_all))
split = int(len(X_all) * 0.8)

X_train, y_train = X_all[idx[:split]], y_all[idx[:split]]
X_test,  y_test  = X_all[idx[split:]], y_all[idx[split:]]

# Chuẩn hóa Z-score: đưa 13 con số về cùng thang đo quanh 0 (tính trên tập Train)
mean = X_train.mean(axis=0)
std  = X_train.std(axis=0) + 1e-8

X_train = (X_train - mean) / std
X_test  = (X_test  - mean) / std


# ==============================================================================
# 2. CÁC HÀM TOÁN HỌC CỦA MẠNG MLP [13 -> 16 -> 8 -> 1]
# ==============================================================================
def relu(z):
    return np.maximum(0.0, z)                    # Âm -> 0, Dương -> giữ nguyên

def relu_grad(z):
    return (z > 0.0).astype(float)               # Đạo hàm ReLU: 1 nếu z > 0, ngược lại 0

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))   # Ép về xác suất (0, 1)

def forward(X, W1, b1, W2, b2, W3, b3):
    """LAN TRUYỀN THUẬN: Biến 13 con số đầu vào thành xác suất bệnh P."""
    Z1 = X @ W1.T + b1;   A1 = relu(Z1)          # Lớp ẩn 1 (16 nơ-ron)
    Z2 = A1 @ W2.T + b2;  A2 = relu(Z2)          # Lớp ẩn 2 (8 nơ-ron)
    Z3 = A2 @ W3.T + b3;  P  = sigmoid(Z3)       # Lớp ra   (1 nơ-ron -> xác suất)
    return Z1, A1, Z2, A2, Z3, P


# ==============================================================================
# 3. HUẤN LUYỆN MẠNG BẰNG LAN TRUYỀN NGƯỢC (BACKPROPAGATION)
# ==============================================================================
W1 = rng.normal(0, np.sqrt(2 / 13), (16, 13));  b1 = np.zeros(16)
W2 = rng.normal(0, np.sqrt(2 / 16), (8, 16));   b2 = np.zeros(8)
W3 = rng.normal(0, np.sqrt(1 / 8),  (1, 8));    b3 = np.zeros(1)

lr = 0.02
batch_size = 24
epochs = 120

for epoch in range(epochs):
    perm = rng.permutation(len(X_train))
    for i in range(0, len(X_train), batch_size):
        Xb = X_train[perm[i : i + batch_size]]
        yb = y_train[perm[i : i + batch_size]]
        B = len(Xb)

        # Bước 1: Đoán xuôi (Forward)
        Z1, A1, Z2, A2, Z3, P = forward(Xb, W1, b1, W2, b2, W3, b3)

        # Bước 2: Truyền lỗi ngược từ Lớp 3 -> Lớp 2 -> Lớp 1 (Backpropagation)
        dZ3 = P - yb
        dW3 = (dZ3.T @ A2) / B;  db3 = dZ3.mean(axis=0)

        dZ2 = (dZ3 @ W3) * relu_grad(Z2)
        dW2 = (dZ2.T @ A1) / B;  db2 = dZ2.mean(axis=0)

        dZ1 = (dZ2 @ W2) * relu_grad(Z1)
        dW1 = (dZ1.T @ Xb) / B;  db1 = dZ1.mean(axis=0)

        # Bước 3: Cập nhật trọng số ngược hướng đạo hàm
        W1 -= lr * dW1;  b1 -= lr * db1
        W2 -= lr * dW2;  b2 -= lr * db2
        W3 -= lr * dW3;  b3 -= lr * db3


# ==============================================================================
# 4. KIỂM TRA ĐỘ CHÍNH XÁC TRÊN TẬP TEST (60 CA CHƯA TỪNG THẤY)
# ==============================================================================
_, _, _, _, _, P_test = forward(X_test, W1, b1, W2, b2, W3, b3)
y_pred = (P_test >= 0.5).astype(int)
accuracy = np.mean(y_pred == y_test.astype(int))
print(f"Độ chính xác trên tập Test ({len(y_test)} ca): {accuracy * 100:.1f}%")


# ==============================================================================
# 5. DỰ ĐOÁN TRỰC TIẾP: TỪ 13 CON SỐ -> KẾT QUẢ CUỐI CÙNG
# ==============================================================================
def du_doan(x_13_so, mo_ta=""):
    x_norm = (np.array(x_13_so, dtype=float).reshape(1, 13) - mean) / std
    Z1, A1, Z2, A2, Z3, P = forward(x_norm, W1, b1, W2, b2, W3, b3)
    p = float(P[0, 0])
    ket_luan = "CÓ NGUY CƠ BỆNH TIM (1)" if p >= 0.5 else "KHỎE MẠNH (0)"

    print(f"\n--- {mo_ta} ---")
    print(f"13 số đầu vào : {x_13_so}")
    print(f"Xác suất bệnh : {p * 100:.1f}%  =>  KẾT QUẢ: {ket_luan}")


du_doan([67, 1, 4, 160, 286, 0, 2, 108, 1, 1.5, 2, 3, 3], "Ca thử 1 (Thực tế: Có bệnh tim)")
du_doan([41, 0, 2, 130, 204, 0, 2, 172, 0, 1.4, 1, 0, 3], "Ca thử 2 (Thực tế: Khỏe mạnh)")
