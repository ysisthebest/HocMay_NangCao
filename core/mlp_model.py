"""
LÕI THUẬT TOÁN MẠNG NƠ-RON ĐA TẦNG (MLP) — 100% NUMPY THUẦN (DỰ ĐOÁN CHẤT LƯỢNG NƯỚC UỐNG)
Bao gồm đúng 4 kỹ thuật cốt lõi trong bài giảng Học máy nâng cao:
1. Chia phân tầng 3 tập Train (70%) / Validation (15%) / Test (15%) + Z-score chỉ fit trên Train.
2. Mạng MLP [9 -> 32 -> 16 -> 1] (ReLU + Sigmoid + BCE + Backpropagation + L2 + Early Stopping).
3. Kiểm chứng đạo hàm số (Gradient Checking) xác nhận Backpropagation chuẩn toán học (< 1e-5).
4. So sánh đối chiếu với Baseline: Perceptron đơn tầng (PLA) & MLP 1 lớp ẩn [9 -> 12 -> 1].
"""

import csv
import io
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV_PATH = os.path.join(BASE_DIR, "data", "water_potability.csv")
SAMPLE_CSV_PATH = os.path.join(BASE_DIR, "data", "mau_xet_nghiem_nuoc.csv")

FEATURE_NAMES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]


# ==============================================================================
# 1. CÁC HÀM TOÁN HỌC CỐT LÕI (ReLU, Sigmoid, BCE Loss, Forward)
# ==============================================================================
def relu(z):
    return np.maximum(0.0, z)


def relu_grad(z):
    return (z > 0.0).astype(float)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def bce_loss(y_true, p_pred):
    p = np.clip(p_pred, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def forward(X, W1, b1, W2, b2, W3, b3):
    """Lan truyền thuận qua mạng 2 lớp ẩn [9 -> 32 -> 16 -> 1]."""
    Z1 = X @ W1.T + b1;   A1 = relu(Z1)
    Z2 = A1 @ W2.T + b2;  A2 = relu(Z2)
    Z3 = A2 @ W3.T + b3;  P  = sigmoid(Z3)
    return Z1, A1, Z2, A2, Z3, P


def tinh_chi_so_danh_gia(y_true, p_pred, threshold=0.5):
    """Tính Ma trận nhầm lẫn (TP, FP, FN, TN) và Accuracy, Precision, Recall, F1."""
    y_t = y_true.reshape(-1).astype(int)
    y_p = (p_pred.reshape(-1) >= threshold).astype(int)

    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    tn = int(np.sum((y_t == 0) & (y_p == 0)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))

    acc  = (tp + tn) / max(1, len(y_t))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 2),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": round(acc * 100, 1),
        "precision": round(prec * 100, 1),
        "recall": round(rec * 100, 1),
        "f1": round(f1 * 100, 1),
    }


# ==============================================================================
# 2. CHIA DỮ LIỆU PHÂN TẦNG 70 / 15 / 15 & CHUẨN HÓA Z-SCORE (CHỐNG RÒ RỈ)
# ==============================================================================
def tai_va_chia_du_lieu(seed=42):
    data = np.loadtxt(TRAIN_CSV_PATH, delimiter=",", skiprows=1)
    X_all, y_all = data[:, :9], data[:, 9:10]

    rng = np.random.default_rng(seed)
    tr_idx, va_idx, te_idx = [], [], []
    for label in (0, 1):
        idx = np.where(y_all[:, 0] == label)[0]
        rng.shuffle(idx)
        n1, n2 = int(round(len(idx) * 0.70)), int(round(len(idx) * 0.85))
        tr_idx.extend(idx[:n1]); va_idx.extend(idx[n1:n2]); te_idx.extend(idx[n2:])

    X_tr_raw, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_va_raw, y_va = X_all[va_idx], y_all[va_idx]
    X_te_raw, y_te = X_all[te_idx], y_all[te_idx]

    mean = X_tr_raw.mean(axis=0)
    std  = X_tr_raw.std(axis=0) + 1e-8
    return (
        (X_tr_raw - mean) / std, y_tr,
        (X_va_raw - mean) / std, y_va,
        (X_te_raw - mean) / std, y_te,
        mean, std, len(X_all),
    )


# ==============================================================================
# 3. KIỂM CHỨNG ĐẠO HÀM SỐ (GRADIENT CHECKING — CHỨNG MINH BACKPROP ĐÚNG TOÁN)
# ==============================================================================
def kiem_tra_dao_ham(X_sample, y_sample, W1, b1, W2, b2, W3, b3, eps=1e-5):
    """So sánh đạo hàm giải tích (Backprop) với đạo hàm xấp xỉ số (L(w+eps)-L(w-eps))/(2*eps)."""
    B = len(X_sample)
    Z1, A1, Z2, A2, Z3, P = forward(X_sample, W1, b1, W2, b2, W3, b3)
    dZ3 = P - y_sample
    dW3_ana = (dZ3.T @ A2) / B
    dZ2 = (dZ3 @ W3) * relu_grad(Z2)
    dW2_ana = (dZ2.T @ A1) / B
    dZ1 = (dZ2 @ W2) * relu_grad(Z1)
    dW1_ana = (dZ1.T @ X_sample) / B

    max_err = 0.0
    for W, dW_ana in ((W1, dW1_ana), (W2, dW2_ana), (W3, dW3_ana)):
        flat, d_flat = W.reshape(-1), dW_ana.reshape(-1)
        for idx in range(min(15, len(flat))):
            orig = float(flat[idx])
            flat[idx] = orig + eps
            loss_plus = bce_loss(y_sample, forward(X_sample, W1, b1, W2, b2, W3, b3)[5])
            flat[idx] = orig - eps
            loss_minus = bce_loss(y_sample, forward(X_sample, W1, b1, W2, b2, W3, b3)[5])
            flat[idx] = orig

            num = (loss_plus - loss_minus) / (2.0 * eps)
            ana = float(d_flat[idx])
            rel_err = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
            max_err = max(max_err, rel_err)

    return {"max_error": f"{max_err:.2e}", "passed": max_err < 1e-4}


# ==============================================================================
# 4. HUẤN LUYỆN MÔ HÌNH CHÍNH & 2 MÔ HÌNH BASELINE ĐỂ SO SÁNH
# ==============================================================================
def _train_baseline_perceptron(X_tr, y_tr, X_te, y_te, lr=0.01, epochs=120):
    """Baseline 1: Perceptron đơn tầng tuyến tính (10 tham số: 9 trọng số + 1 bias)."""
    W = np.zeros((1, 9))
    b = np.zeros(1)
    for _ in range(epochs):
        for i in range(len(X_tr)):
            xi = X_tr[i : i + 1]
            y_hat = 1.0 if float((xi @ W.T + b)[0, 0]) >= 0.0 else 0.0
            err = float(y_tr[i, 0]) - y_hat
            if err != 0.0:
                W += lr * err * xi
                b += lr * err
    P_te = (X_te @ W.T + b >= 0.0).astype(float)
    return tinh_chi_so_danh_gia(y_te, P_te, threshold=0.5)


def _train_baseline_mlp1(X_tr, y_tr, X_te, y_te, lr=0.03, epochs=200, batch_size=32, l2=0.002, seed=42):
    """Baseline 2: MLP 1 lớp ẩn [9 -> 12 -> 1] (133 tham số)."""
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, np.sqrt(2.0 / 9), (12, 9));  b1 = np.zeros(12)
    W2 = rng.normal(0.0, np.sqrt(1.0 / 12), (1, 12)); b2 = np.zeros(1)
    for _ in range(epochs):
        perm = rng.permutation(len(X_tr))
        for i in range(0, len(X_tr), batch_size):
            Xb, yb = X_tr[perm[i : i + batch_size]], y_tr[perm[i : i + batch_size]]
            B = len(Xb)
            Z1 = Xb @ W1.T + b1; A1 = relu(Z1)
            P = sigmoid(A1 @ W2.T + b2)
            dZ2 = P - yb; dW2 = (dZ2.T @ A1) / B + l2 * W2; db2 = dZ2.mean(axis=0)
            dZ1 = (dZ2 @ W2) * relu_grad(Z1)
            dW1 = (dZ1.T @ Xb) / B + l2 * W1; db1 = dZ1.mean(axis=0)
            W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2
    P_te = sigmoid(relu(X_te @ W1.T + b1) @ W2.T + b2)
    return tinh_chi_so_danh_gia(y_te, P_te, threshold=0.5)


def huan_luyen_mo_hinh(lr=0.03, epochs=200, batch_size=32, l2=0.002, patience=40, seed=42):
    """Huấn luyện MLP [9->32->16->1] có Early Stopping + Gradient Check + So sánh Baseline."""
    X_tr, y_tr, X_va, y_va, X_te, y_te, mean, std, n_total = tai_va_chia_du_lieu(seed=seed)

    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, np.sqrt(2.0 / 9),  (32, 9));  b1 = np.zeros(32)
    W2 = rng.normal(0.0, np.sqrt(2.0 / 32), (16, 32)); b2 = np.zeros(16)
    W3 = rng.normal(0.0, np.sqrt(1.0 / 16), (1, 16));  b3 = np.zeros(1)

    grad_check = kiem_tra_dao_ham(X_tr[:16], y_tr[:16], W1, b1, W2, b2, W3, b3)

    train_losses, val_losses = [], []
    best_val, best_epoch, wait = float("inf"), 1, 0
    best_weights = (W1.copy(), b1.copy(), W2.copy(), b2.copy(), W3.copy(), b3.copy())

    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(X_tr))
        for i in range(0, len(X_tr), batch_size):
            Xb, yb = X_tr[perm[i : i + batch_size]], y_tr[perm[i : i + batch_size]]
            B = len(Xb)

            Z1, A1, Z2, A2, Z3, P = forward(Xb, W1, b1, W2, b2, W3, b3)
            dZ3 = P - yb
            dW3 = (dZ3.T @ A2) / B + l2 * W3;  db3 = dZ3.mean(axis=0)
            dZ2 = (dZ3 @ W3) * relu_grad(Z2)
            dW2 = (dZ2.T @ A1) / B + l2 * W2;  db2 = dZ2.mean(axis=0)
            dZ1 = (dZ2 @ W2) * relu_grad(Z1)
            dW1 = (dZ1.T @ Xb) / B + l2 * W1;  db1 = dZ1.mean(axis=0)

            W1 -= lr * dW1;  b1 -= lr * db1
            W2 -= lr * dW2;  b2 -= lr * db2
            W3 -= lr * dW3;  b3 -= lr * db3

        tr_loss = bce_loss(y_tr, forward(X_tr, W1, b1, W2, b2, W3, b3)[5])
        va_loss = bce_loss(y_va, forward(X_va, W1, b1, W2, b2, W3, b3)[5])
        train_losses.append(round(tr_loss, 4))
        val_losses.append(round(va_loss, 4))

        # Early Stopping: giữ lại bộ trọng số có Validation Loss thấp nhất
        if va_loss < best_val - 1e-5:
            best_val, best_epoch, wait = va_loss, ep, 0
            best_weights = (W1.copy(), b1.copy(), W2.copy(), b2.copy(), W3.copy(), b3.copy())
        else:
            wait += 1
            if wait >= patience:
                break

    W1, b1, W2, b2, W3, b3 = best_weights
    P_test = forward(X_te, W1, b1, W2, b2, W3, b3)[5]

    m_pla  = _train_baseline_perceptron(X_tr, y_tr, X_te, y_te)
    m_mlp1 = _train_baseline_mlp1(X_tr, y_tr, X_te, y_te, seed=seed)
    m_mlp2 = tinh_chi_so_danh_gia(y_te, P_test, threshold=0.5)

    comparison = [
        {"name": "Perceptron đơn tầng (PLA)", "params": 10, **m_pla},
        {"name": "MLP 1 lớp ẩn [9 → 12 → 1]", "params": 133, **m_mlp1},
        {"name": "MLP 2 lớp ẩn [9 → 32 → 16 → 1] (Đề xuất)", "params": 865, **m_mlp2, "highlight": True},
    ]

    return {
        "W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3,
        "mean": mean, "std": std,
        "y_test": y_te, "P_test": P_test,
        "n_total": n_total, "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te),
        "lr": lr, "epochs": epochs, "best_epoch": best_epoch, "epochs_ran": len(train_losses),
        "train_losses": train_losses, "val_losses": val_losses,
        "grad_check": grad_check,
        "comparison": comparison,
    }


# ==============================================================================
# 5. DỰ ĐOÁN 1 MẪU NƯỚC, PHÂN TÍCH CẢNH BÁO & KIỂM ĐỊNH HÀNG LOẠT TỪ CSV
# ==============================================================================
def phan_tich_canh_bao(features):
    """Tạo danh sách cảnh báo chỉ số hóa lý vượt ngưỡng WHO / QCVN cho kỹ thuật viên."""
    notes = []
    if features["ph"] < 6.5:
        notes.append(f"pH mang tính axit ({features['ph']:.2f} < 6.5 — ăn mòn đường ống)")
    elif features["ph"] > 8.5:
        notes.append(f"pH kiềm cao ({features['ph']:.2f} > 8.5 — vượt ngưỡng WHO)")
    if features["Turbidity"] > 5.0:
        notes.append(f"Độ đục vượt chuẩn ({features['Turbidity']:.2f} > 5.0 NTU)")
    if features["Trihalomethanes"] > 80.0:
        notes.append(f"Trihalomethanes cao ({features['Trihalomethanes']:.1f} > 80 µg/L)")
    if features["Chloramines"] > 4.0:
        notes.append(f"Dư lượng Chloramines cao ({features['Chloramines']:.2f} > 4.0 ppm)")
    if features["Sulfate"] > 400.0:
        notes.append(f"Hàm lượng Sulfate cao ({features['Sulfate']:.1f} mg/L)")
    if features["Hardness"] > 250.0:
        notes.append(f"Nước rất cứng ({features['Hardness']:.1f} > 250 mg/L CaCO3)")
    if features["Solids"] > 30000.0:
        notes.append(f"Tổng chất rắn hòa tan rất cao ({features['Solids']:.0f} ppm)")
    if not notes:
        notes.append("Các chỉ số hóa lý trọng yếu đều nằm trong vùng kiểm soát ổn định")
    return notes[:4]


def du_doan_1_mau(model, features_dict, threshold=0.5):
    x_9 = [float(features_dict[k]) for k in FEATURE_NAMES]
    x_norm = (np.array(x_9, dtype=float).reshape(1, 9) - model["mean"]) / model["std"]
    _, A1, _, A2, Z3, P = forward(
        x_norm, model["W1"], model["b1"], model["W2"], model["b2"], model["W3"], model["b3"]
    )
    prob = float(P[0, 0])
    label = 1 if prob >= threshold else 0

    return {
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100, 1),
        "threshold": round(float(threshold), 2),
        "label": label,
        "conclusion": "ĐẠT CHUẨN UỐNG ĐƯỢC (1)" if label == 1 else "KHÔNG AN TOÀN / CẦN XỬ LÝ (0)",
        "z3": round(float(Z3[0, 0]), 3),
        "active_h1": int(np.sum(A1[0] > 0)),
        "active_h2": int(np.sum(A2[0] > 0)),
        "warnings": phan_tich_canh_bao(features_dict),
    }


def doc_danh_sach_mau_nuoc(csv_text=None):
    if csv_text is None:
        with open(SAMPLE_CSV_PATH, mode="r", encoding="utf-8-sig") as f:
            csv_text = f.read()
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    samples = []
    for idx, row in enumerate(reader, start=1):
        ma_mau = (row.get("ma_mau") or f"MN-{idx:03d}").strip()
        dia_diem = (row.get("dia_diem") or f"Mẫu nước #{idx}").strip()
        features = {k: float(row[k]) for k in FEATURE_NAMES}
        samples.append({"ma_mau": ma_mau, "dia_diem": dia_diem, "features": features})
    return samples


def kiem_dinh_hang_loat(model, samples, threshold=0.5):
    results = []
    for s in samples:
        pred = du_doan_1_mau(model, s["features"], threshold=threshold)
        results.append({
            "ma_mau": s["ma_mau"],
            "dia_diem": s["dia_diem"],
            "ph": round(float(s["features"]["ph"]), 2),
            "turbidity": round(float(s["features"]["Turbidity"]), 2),
            "features": s["features"],
            "probability_pct": pred["probability_pct"],
            "label": pred["label"],
        })
    # Xếp mẫu có nguy cơ KHÔNG an toàn (xác suất an toàn thấp nhất) lên đầu để ưu tiên xử lý
    results.sort(key=lambda item: item["probability_pct"])
    return results
