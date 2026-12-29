"""
Lõi mô hình Mạng nơ-ron Perceptron nhiều lớp (MLP) dự đoán nguy cơ tim mạch
Dữ liệu: Kaggle Cardiovascular Disease Dataset (70.000 hồ sơ gốc)
Kiến trúc: [13 -> 16 (ReLU) -> 8 (ReLU) -> 1 (Sigmoid)] (369 tham số)
"""

import csv
import io
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV_PATH = os.path.join(BASE_DIR, "data", "cardio_train.csv")
SAMPLE_CSV_PATH = os.path.join(BASE_DIR, "data", "ho_so_kham_mau.csv")

RAW_INPUT_NAMES = [
    "age_years", "gender", "height", "weight",
    "ap_hi", "ap_lo", "cholesterol", "gluc",
    "smoke", "alco", "active",
]

FEATURE_NAMES = [
    "age_years", "gender", "height", "weight", "bmi",
    "ap_hi", "ap_lo", "pulse_pressure",
    "cholesterol", "gluc", "smoke", "alco", "active",
]

FEATURE_META = {
    "age_years":      {"label": "Tuổi",                   "unit": "năm",   "type": "continuous"},
    "gender":         {"label": "Giới tính",              "unit": "0/1",   "type": "categorical", "labels": {0: "Nữ", 1: "Nam"}},
    "height":         {"label": "Chiều cao",              "unit": "cm",    "type": "continuous"},
    "weight":         {"label": "Cân nặng",               "unit": "kg",    "type": "continuous"},
    "bmi":            {"label": "Chỉ số BMI",             "unit": "kg/m²", "type": "continuous"},
    "ap_hi":          {"label": "Huyết áp tâm thu",       "unit": "mmHg",  "type": "continuous"},
    "ap_lo":          {"label": "Huyết áp tâm trương",    "unit": "mmHg",  "type": "continuous"},
    "pulse_pressure": {"label": "Hiệu áp (Thu − Trương)", "unit": "mmHg",  "type": "continuous"},
    "cholesterol":    {"label": "Cholesterol",            "unit": "mức",   "type": "categorical", "labels": {1: "Bình thường", 2: "Cao", 3: "Rất cao"}},
    "gluc":           {"label": "Đường huyết",            "unit": "mức",   "type": "categorical", "labels": {1: "Bình thường", 2: "Cao", 3: "Rất cao"}},
    "smoke":          {"label": "Hút thuốc lá",           "unit": "0/1",   "type": "categorical", "labels": {0: "Không", 1: "Có"}},
    "alco":           {"label": "Uống rượu bia",          "unit": "0/1",   "type": "categorical", "labels": {0: "Không", 1: "Có"}},
    "active":         {"label": "Vận động thể chất",      "unit": "0/1",   "type": "categorical", "labels": {0: "Ít vận động", 1: "Thường xuyên"}},
}


def tinh_dac_trung_day_du(raw):
    h = float(raw["height"])
    w = float(raw["weight"])
    ap_hi = float(raw["ap_hi"])
    ap_lo = float(raw["ap_lo"])
    bmi = round(w / ((h / 100.0) ** 2), 2)
    pp = round(ap_hi - ap_lo, 1)
    return {
        "age_years": round(float(raw["age_years"]), 1),
        "gender": int(round(float(raw["gender"]))),
        "height": round(h, 1),
        "weight": round(w, 1),
        "bmi": bmi,
        "ap_hi": round(ap_hi, 1),
        "ap_lo": round(ap_lo, 1),
        "pulse_pressure": pp,
        "cholesterol": int(round(float(raw["cholesterol"]))),
        "gluc": int(round(float(raw["gluc"]))),
        "smoke": int(round(float(raw["smoke"]))),
        "alco": int(round(float(raw["alco"]))),
        "active": int(round(float(raw["active"]))),
    }


def relu(z):
    return np.maximum(0.0, z)


def relu_grad(z):
    return (z > 0.0).astype(float)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def bce_loss(y_true, y_pred):
    p = np.clip(y_pred, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def brier_score(y_true, p_pred):
    y_t = y_true.reshape(-1).astype(float)
    p = p_pred.reshape(-1).astype(float)
    return float(np.mean((p - y_t) ** 2))


def forward(X, W1, b1, W2, b2, W3, b3):
    Z1 = X @ W1.T + b1
    A1 = relu(Z1)
    Z2 = A1 @ W2.T + b2
    A2 = relu(Z2)
    Z3 = A2 @ W3.T + b3
    P = sigmoid(Z3)
    return Z1, A1, Z2, A2, Z3, P


def _doc_va_lam_sach_70k(csv_path=TRAIN_CSV_PATH):
    X_list, y_list = [], []
    n_raw = 0
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        header = f.readline()
        sep = ";" if ";" in header else ","
        f.seek(0)
        for row in csv.DictReader(f, delimiter=sep):
            n_raw += 1
            age_y = float(row["age"]) / 365.25
            gender_bin = 1.0 if int(float(row["gender"])) == 2 else 0.0
            h = float(row["height"])
            w = float(row["weight"])
            ap_hi = float(row["ap_hi"])
            ap_lo = float(row["ap_lo"])
            if not (18.0 <= age_y <= 100.0 and 120.0 <= h <= 220.0 and 30.0 <= w <= 200.0):
                continue
            if not (70.0 <= ap_hi <= 240.0 and 40.0 <= ap_lo <= 160.0 and ap_hi > ap_lo):
                continue
            bmi = w / ((h / 100.0) ** 2)
            if not (12.0 <= bmi <= 65.0):
                continue
            pp = ap_hi - ap_lo
            X_list.append([
                age_y, gender_bin, h, w, bmi,
                ap_hi, ap_lo, pp,
                float(row["cholesterol"]), float(row["gluc"]),
                float(row["smoke"]), float(row["alco"]), float(row["active"]),
            ])
            y_list.append([float(row["cardio"])])

    X_all = np.array(X_list, dtype=float)
    y_all = np.array(y_list, dtype=float)
    return X_all, y_all, n_raw, len(X_all), n_raw - len(X_all)


def tai_va_chia_du_lieu(csv_path=TRAIN_CSV_PATH, sample_size=15000, seed=42):
    X_full, y_full, n_raw, n_clean, n_removed = _doc_va_lam_sach_70k(csv_path)
    rng = np.random.default_rng(seed)

    if sample_size and sample_size < len(X_full):
        idx0 = np.where(y_full[:, 0] == 0)[0]
        idx1 = np.where(y_full[:, 0] == 1)[0]
        rng.shuffle(idx0)
        rng.shuffle(idx1)
        n0 = int(round(sample_size * len(idx0) / len(X_full)))
        n1 = sample_size - n0
        sel = np.concatenate([idx0[:n0], idx1[:n1]])
        rng.shuffle(sel)
        X, y = X_full[sel], y_full[sel]
    else:
        X, y = X_full, y_full

    idx0 = np.where(y[:, 0] == 0)[0]
    idx1 = np.where(y[:, 0] == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)

    def _split_one(idxs):
        n = len(idxs)
        n_tr = int(round(n * 0.70))
        n_va = int(round(n * 0.15))
        return idxs[:n_tr], idxs[n_tr:n_tr + n_va], idxs[n_tr + n_va:]

    tr0, va0, te0 = _split_one(idx0)
    tr1, va1, te1 = _split_one(idx1)
    tr = np.concatenate([tr0, tr1])
    va = np.concatenate([va0, va1])
    te = np.concatenate([te0, te1])
    rng.shuffle(tr)
    rng.shuffle(va)
    rng.shuffle(te)

    mean = X[tr].mean(axis=0)
    std = np.where(X[tr].std(axis=0) == 0, 1.0, X[tr].std(axis=0))
    X_tr = (X[tr] - mean) / std
    X_va = (X[va] - mean) / std
    X_te = (X[te] - mean) / std

    meta_counts = {"n_raw": n_raw, "n_clean": n_clean, "n_removed": n_removed, "n_used": len(X)}
    return X_tr, y[tr], X_va, y[va], X_te, y[te], mean, std, meta_counts


def tinh_roc_auc(y_true, p_pred):
    y_t = y_true.reshape(-1).astype(int)
    p = p_pred.reshape(-1).astype(float)
    n_pos = int(np.sum(y_t == 1))
    n_neg = int(np.sum(y_t == 0))
    if n_pos == 0 or n_neg == 0:
        return {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "auc": 0.5}

    order = np.argsort(-p)
    y_sorted = y_t[order]
    p_sorted = p[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    distinct = np.where(np.diff(p_sorted))[0]
    idxs = np.r_[distinct, len(y_sorted) - 1]
    fpr_all = np.r_[0.0, fps[idxs] / n_neg]
    tpr_all = np.r_[0.0, tps[idxs] / n_pos]
    auc = float(np.trapezoid(tpr_all, fpr_all)) if hasattr(np, "trapezoid") else float(np.trapz(tpr_all, fpr_all))

    if len(fpr_all) > 85:
        pick = np.linspace(0, len(fpr_all) - 1, 85).astype(int)
        fpr_plot = [round(float(fpr_all[i]), 4) for i in pick]
        tpr_plot = [round(float(tpr_all[i]), 4) for i in pick]
    else:
        fpr_plot = [round(float(v), 4) for v in fpr_all]
        tpr_plot = [round(float(v), 4) for v in tpr_all]
    return {"fpr": fpr_plot, "tpr": tpr_plot, "auc": round(auc, 4)}


def tinh_chi_so_danh_gia(y_true, p_pred, threshold=0.5):
    y_t = y_true.reshape(-1).astype(int)
    y_p = (p_pred.reshape(-1) >= threshold).astype(int)
    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))
    tn = int(np.sum((y_t == 0) & (y_p == 0)))
    acc = (tp + tn) / max(1, len(y_t))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    roc = tinh_roc_auc(y_true, p_pred)
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": round(acc * 100, 1),
        "precision": round(prec * 100, 1),
        "recall": round(rec * 100, 1),
        "f1": round(f1 * 100, 1),
        "auc": round(roc["auc"] * 100, 1),
        "auc_raw": roc["auc"],
    }


def chon_nguong_validation(y_val, p_val):
    best_th = 0.50
    best_score = (-1.0, -1.0)
    for th in np.round(np.arange(0.20, 0.81, 0.05), 2):
        m = tinh_chi_so_danh_gia(y_val, p_val, threshold=float(th))
        score = (m["f1"], m["recall"])
        if score > best_score:
            best_score = score
            best_th = float(th)
    return round(best_th, 2)


def chon_nguong_chi_phi(y_val, p_val, cost_fn=3.0, cost_fp=1.0):
    y_t = y_val.reshape(-1).astype(int)
    p = p_val.reshape(-1).astype(float)
    best_th = 0.50
    best_cost = float("inf")
    for th in np.round(np.arange(0.05, 0.96, 0.05), 2):
        y_p = (p >= th).astype(int)
        fn = int(np.sum((y_t == 1) & (y_p == 0)))
        fp = int(np.sum((y_t == 0) & (y_p == 1)))
        cost = (cost_fn * fn + cost_fp * fp) / max(1, len(y_t))
        if cost < best_cost:
            best_cost = float(cost)
            best_th = float(th)
    return {"threshold": round(best_th, 2), "expected_cost": round(best_cost, 4), "cost_fn": cost_fn, "cost_fp": cost_fp}


def kiem_tra_dao_ham(X_sub, y_sub, W1, b1, W2, b2, W3, b3, l2=0.002, eps=1e-5):
    rng_b = np.random.default_rng(7)
    W1 = W1.copy(); b1 = b1.copy() + rng_b.normal(0.0, 0.05, b1.shape)
    W2 = W2.copy(); b2 = b2.copy() + rng_b.normal(0.0, 0.05, b2.shape)
    W3 = W3.copy(); b3 = b3.copy() + rng_b.normal(0.0, 0.05, b3.shape)

    m = X_sub.shape[0]
    Z1, A1, Z2, A2, _, P = forward(X_sub, W1, b1, W2, b2, W3, b3)
    dZ3 = (P - y_sub) / m
    dW3 = dZ3.T @ A2 + l2 * W3
    db3 = np.sum(dZ3, axis=0)
    dZ2 = (dZ3 @ W3) * relu_grad(Z2)
    dW2 = dZ2.T @ A1 + l2 * W2
    db2 = np.sum(dZ2, axis=0)
    dZ1 = (dZ2 @ W2) * relu_grad(Z1)
    dW1 = dZ1.T @ X_sub + l2 * W1
    db1 = np.sum(dZ1, axis=0)

    def _loss():
        _, _, _, _, _, pp = forward(X_sub, W1, b1, W2, b2, W3, b3)
        reg = 0.5 * l2 * (np.sum(W1 ** 2) + np.sum(W2 ** 2) + np.sum(W3 ** 2))
        return bce_loss(y_sub, pp) + float(reg)

    max_err = 0.0
    checked = 0
    for param, grad in [(W1, dW1), (b1, db1), (W2, dW2), (b2, db2), (W3, dW3), (b3, db3)]:
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            old = float(param[idx])
            param[idx] = old + eps
            lp = _loss()
            param[idx] = old - eps
            lm = _loss()
            param[idx] = old
            num = (lp - lm) / (2.0 * eps)
            ana = float(grad[idx])
            err = abs(ana - num) / max(1.0, abs(ana), abs(num))
            if err > max_err:
                max_err = err
            checked += 1
            it.iternext()
    return {"max_error": f"{max_err:.2e}", "passed": max_err < 1e-4, "checked_params": checked}


def _train_baseline_perceptron(X_tr, y_tr, X_te, epochs=40, lr=0.01, seed=42):
    rng = np.random.default_rng(seed)
    w = np.zeros(X_tr.shape[1])
    b = 0.0
    y_pm = np.where(y_tr.reshape(-1) == 1, 1.0, -1.0)
    for _ in range(epochs):
        perm = rng.permutation(len(X_tr))
        for i in perm:
            if y_pm[i] * (np.dot(w, X_tr[i]) + b) <= 0:
                w += lr * y_pm[i] * X_tr[i]
                b += lr * y_pm[i]
    return sigmoid((X_te @ w + b).reshape(-1, 1))


def _train_baseline_mlp1(X_tr, y_tr, X_va, y_va, X_te, epochs=60, lr=0.02, batch_size=128, l2=0.002, seed=42):
    rng = np.random.default_rng(seed)
    n_in, h = X_tr.shape[1], 8
    W1 = rng.normal(0.0, np.sqrt(2.0 / n_in), (h, n_in))
    b1 = np.zeros(h)
    W2 = rng.normal(0.0, np.sqrt(1.0 / h), (1, h))
    b2 = np.zeros(1)
    best_val, best_w = float("inf"), None

    for _ in range(epochs):
        perm = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), batch_size):
            idx = perm[s:s + batch_size]
            Xb, yb = X_tr[idx], y_tr[idx]
            Z1 = Xb @ W1.T + b1
            A1 = relu(Z1)
            P = sigmoid(A1 @ W2.T + b2)
            m = len(Xb)
            dZ2 = (P - yb) / m
            dW2 = dZ2.T @ A1 + l2 * W2
            db2 = np.sum(dZ2, axis=0)
            dZ1 = (dZ2 @ W2) * relu_grad(Z1)
            dW1 = dZ1.T @ Xb + l2 * W1
            db1 = np.sum(dZ1, axis=0)
            W2 -= lr * dW2; b2 -= lr * db2
            W1 -= lr * dW1; b1 -= lr * db1
        P_va = sigmoid(relu(X_va @ W1.T + b1) @ W2.T + b2)
        vl = bce_loss(y_va, P_va)
        if vl < best_val:
            best_val = vl
            best_w = (W1.copy(), b1.copy(), W2.copy(), b2.copy())

    W1, b1, W2, b2 = best_w
    return sigmoid(relu(X_te @ W1.T + b1) @ W2.T + b2)


def _fit_mlp2(X_tr, y_tr, X_va, y_va, lr=0.01, epochs=80, batch_size=128, l2=0.002, patience=18, optimizer="adam", seed=42):
    rng = np.random.default_rng(seed)
    n_in = X_tr.shape[1]
    W1 = rng.normal(0.0, np.sqrt(2.0 / n_in), (16, n_in))
    b1 = np.zeros(16)
    W2 = rng.normal(0.0, np.sqrt(2.0 / 16), (8, 16))
    b2 = np.zeros(8)
    W3 = rng.normal(0.0, np.sqrt(1.0 / 8), (1, 8))
    b3 = np.zeros(1)

    opt = str(optimizer).lower().strip()
    if opt not in ("sgd", "adam"):
        opt = "adam"

    params = [W1, b1, W2, b2, W3, b3]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    beta1, beta2, eps_adam, step_t = 0.9, 0.999, 1e-8, 0

    train_losses, val_losses = [], []
    best_val, best_epoch, wait = float("inf"), 1, 0
    best_weights = [p.copy() for p in params]

    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), batch_size):
            idx = perm[s:s + batch_size]
            Xb, yb = X_tr[idx], y_tr[idx]
            Z1, A1, Z2, A2, _, P = forward(Xb, W1, b1, W2, b2, W3, b3)
            m = len(Xb)
            dZ3 = (P - yb) / m
            dW3 = dZ3.T @ A2 + l2 * W3
            db3 = np.sum(dZ3, axis=0)
            dZ2 = (dZ3 @ W3) * relu_grad(Z2)
            dW2 = dZ2.T @ A1 + l2 * W2
            db2 = np.sum(dZ2, axis=0)
            dZ1 = (dZ2 @ W2) * relu_grad(Z1)
            dW1 = dZ1.T @ Xb + l2 * W1
            db1 = np.sum(dZ1, axis=0)

            grads = [dW1, db1, dW2, db2, dW3, db3]
            if opt == "adam":
                step_t += 1
                bc1 = 1.0 - beta1 ** step_t
                bc2 = 1.0 - beta2 ** step_t
                for i in range(6):
                    m_adam[i] = beta1 * m_adam[i] + (1.0 - beta1) * grads[i]
                    v_adam[i] = beta2 * v_adam[i] + (1.0 - beta2) * (grads[i] ** 2)
                    m_hat = m_adam[i] / bc1
                    v_hat = v_adam[i] / bc2
                    params[i] -= lr * m_hat / (np.sqrt(v_hat) + eps_adam)
            else:
                for i in range(6):
                    params[i] -= lr * grads[i]

        tr_loss = bce_loss(y_tr, forward(X_tr, W1, b1, W2, b2, W3, b3)[-1])
        va_loss = bce_loss(y_va, forward(X_va, W1, b1, W2, b2, W3, b3)[-1])
        train_losses.append(round(tr_loss, 4))
        val_losses.append(round(va_loss, 4))

        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best_epoch = ep
            wait = 0
            best_weights = [p.copy() for p in params]
        else:
            wait += 1
            if wait >= patience:
                break

    W1, b1, W2, b2, W3, b3 = best_weights
    return W1, b1, W2, b2, W3, b3, train_losses, val_losses, best_epoch


def huan_luyen_mo_hinh(lr=0.005, epochs=80, batch_size=128, l2=0.002, patience=18, optimizer="adam", sample_size=15000, seed=42):
    X_tr, y_tr, X_va, y_va, X_te, y_te, mean, std, counts = tai_va_chia_du_lieu(sample_size=sample_size, seed=seed)

    rng_g = np.random.default_rng(seed)
    gW1 = rng_g.normal(0.0, np.sqrt(2.0 / 13), (16, 13))
    gb1 = np.zeros(16)
    gW2 = rng_g.normal(0.0, np.sqrt(2.0 / 16), (8, 16))
    gb2 = np.zeros(8)
    gW3 = rng_g.normal(0.0, np.sqrt(1.0 / 8), (1, 8))
    gb3 = np.zeros(1)
    grad_check = kiem_tra_dao_ham(X_tr[:16], y_tr[:16], gW1, gb1, gW2, gb2, gW3, gb3, l2=l2)

    opt = str(optimizer).lower().strip()
    if opt not in ("sgd", "adam"):
        opt = "adam"

    W1, b1, W2, b2, W3, b3, train_losses, val_losses, best_epoch = _fit_mlp2(
        X_tr, y_tr, X_va, y_va, lr=lr, epochs=epochs, batch_size=batch_size,
        l2=l2, patience=patience, optimizer=opt, seed=seed,
    )

    P_va = forward(X_va, W1, b1, W2, b2, W3, b3)[-1]
    P_te = forward(X_te, W1, b1, W2, b2, W3, b3)[-1]
    val_best_threshold = chon_nguong_validation(y_va, P_va)

    P_pla = _train_baseline_perceptron(X_tr, y_tr, X_te, seed=seed)
    P_mlp1 = _train_baseline_mlp1(X_tr, y_tr, X_va, y_va, X_te, seed=seed)

    opt_label = "Adam" if opt == "adam" else "SGD"
    comparison = [
        {"name": "Perceptron đơn lớp (PLA)", "params": 14, **tinh_chi_so_danh_gia(y_te, P_pla, 0.5)},
        {"name": "MLP 1 lớp ẩn [13 → 8 → 1]", "params": 121, **tinh_chi_so_danh_gia(y_te, P_mlp1, 0.5)},
        {"name": f"MLP 2 lớp ẩn [13 → 16 → 8 → 1] ({opt_label})", "params": 369, **tinh_chi_so_danh_gia(y_te, P_te, 0.5), "highlight": True},
    ]
    roc_curves = {
        "pla": tinh_roc_auc(y_te, P_pla),
        "mlp1": tinh_roc_auc(y_te, P_mlp1),
        "mlp2": tinh_roc_auc(y_te, P_te),
    }

    return {
        "W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3,
        "mean": mean, "std": std,
        "y_val": y_va, "P_val": P_va,
        "y_test": y_te, "P_test": P_te,
        "n_raw": counts["n_raw"], "n_clean": counts["n_clean"], "n_removed": counts["n_removed"],
        "n_total": counts["n_used"], "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te),
        "lr": lr, "epochs": epochs, "optimizer": opt,
        "best_epoch": best_epoch, "epochs_ran": len(train_losses),
        "val_best_threshold": val_best_threshold,
        "train_losses": train_losses, "val_losses": val_losses,
        "grad_check": grad_check,
        "comparison": comparison,
        "roc_curves": roc_curves,
    }


def chay_kfold_cv(k=5, sample_size=10000, seed=42):
    X_full, y_full, _, _, _ = _doc_va_lam_sach_70k(TRAIN_CSV_PATH)
    rng = np.random.default_rng(seed)

    idx0_all = np.where(y_full[:, 0] == 0)[0]
    idx1_all = np.where(y_full[:, 0] == 1)[0]
    rng.shuffle(idx0_all)
    rng.shuffle(idx1_all)
    n0 = sample_size // 2
    n1 = sample_size - n0
    sel = np.concatenate([idx0_all[:n0], idx1_all[:n1]])
    rng.shuffle(sel)
    X, y = X_full[sel], y_full[sel]

    idx0 = np.where(y[:, 0] == 0)[0]
    idx1 = np.where(y[:, 0] == 1)[0]
    rng.shuffle(idx0)
    rng.shuffle(idx1)
    f0 = np.array_split(idx0, k)
    f1 = np.array_split(idx1, k)
    folds = [np.concatenate([f0[i], f1[i]]) for i in range(k)]

    keys = ["pla", "mlp1", "mlp2_sgd", "mlp2_adam"]
    scores = {m: {"acc": [], "f1": [], "auc": []} for m in keys}

    for fold_idx in range(k):
        te = folds[fold_idx]
        tr_all = np.concatenate([folds[j] for j in range(k) if j != fold_idx])
        rng.shuffle(tr_all)
        n_va = max(200, int(round(len(tr_all) * 0.15)))
        va, tr = tr_all[:n_va], tr_all[n_va:]

        mean = X[tr].mean(axis=0)
        std = np.where(X[tr].std(axis=0) == 0, 1.0, X[tr].std(axis=0))
        X_tr, y_tr = (X[tr] - mean) / std, y[tr]
        X_va, y_va = (X[va] - mean) / std, y[va]
        X_te, y_te = (X[te] - mean) / std, y[te]

        P_pla = _train_baseline_perceptron(X_tr, y_tr, X_te, epochs=25, seed=seed + fold_idx)
        P_m1 = _train_baseline_mlp1(X_tr, y_tr, X_va, y_va, X_te, epochs=45, seed=seed + fold_idx)
        w_s = _fit_mlp2(X_tr, y_tr, X_va, y_va, lr=0.02, epochs=60, patience=14, optimizer="sgd", seed=seed + fold_idx)
        P_s = forward(X_te, *w_s[:6])[-1]
        w_a = _fit_mlp2(X_tr, y_tr, X_va, y_va, lr=0.005, epochs=60, patience=14, optimizer="adam", seed=seed + fold_idx)
        P_a = forward(X_te, *w_a[:6])[-1]

        for name, P in [("pla", P_pla), ("mlp1", P_m1), ("mlp2_sgd", P_s), ("mlp2_adam", P_a)]:
            m = tinh_chi_so_danh_gia(y_te, P, 0.5)
            scores[name]["acc"].append(m["accuracy"])
            scores[name]["f1"].append(m["f1"])
            scores[name]["auc"].append(m["auc"])

    labels = {
        "pla": "Perceptron đơn lớp (PLA)",
        "mlp1": "MLP 1 lớp ẩn [13 → 8 → 1]",
        "mlp2_sgd": "MLP 2 lớp ẩn (SGD)",
        "mlp2_adam": "MLP 2 lớp ẩn (Adam)",
    }
    summary = []
    for key in keys:
        summary.append({
            "key": key, "name": labels[key], "highlight": key == "mlp2_adam",
            "acc_mean": round(float(np.mean(scores[key]["acc"])), 1),
            "acc_std": round(float(np.std(scores[key]["acc"])), 1),
            "f1_mean": round(float(np.mean(scores[key]["f1"])), 1),
            "f1_std": round(float(np.std(scores[key]["f1"])), 1),
            "auc_mean": round(float(np.mean(scores[key]["auc"])), 1),
            "auc_std": round(float(np.std(scores[key]["auc"])), 1),
        })
    return {"k": k, "n_samples": sample_size, "summary": summary}


def giai_thich_gradient_x_input(model, x_norm, raw_full):
    Z1, _, Z2, _, _, _ = forward(x_norm, model["W1"], model["b1"], model["W2"], model["b2"], model["W3"], model["b3"])
    dZ2 = model["W3"] * relu_grad(Z2)
    dZ1 = (dZ2 @ model["W2"]) * relu_grad(Z1)
    dX = dZ1 @ model["W1"]
    scores = (dX * x_norm)[0]
    items = []
    for i, code in enumerate(FEATURE_NAMES):
        items.append({
            "code": code, "label": FEATURE_META[code]["label"],
            "raw_val": raw_full[code], "score": round(float(scores[i]), 3),
        })
    items.sort(key=lambda it: abs(it["score"]), reverse=True)
    return items


def du_doan_1_nguoi(model, raw_features, threshold=0.5):
    full = tinh_dac_trung_day_du(raw_features)
    x_raw = np.array([[full[k] for k in FEATURE_NAMES]], dtype=float)
    x_norm = (x_raw - model["mean"]) / model["std"]
    _, _, _, _, Z3, P = forward(x_norm, model["W1"], model["b1"], model["W2"], model["b2"], model["W3"], model["b3"])
    prob = float(P[0, 0])
    label = 1 if prob >= threshold else 0
    return {
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100, 1),
        "threshold": round(float(threshold), 2),
        "label": label,
        "conclusion": "Nguy cơ cao" if label == 1 else "Bình thường",
        "z3": round(float(Z3[0, 0]), 3),
        "computed": {"bmi": full["bmi"], "pulse_pressure": full["pulse_pressure"]},
        "contributions": giai_thich_gradient_x_input(model, x_norm, full),
    }


def doc_danh_sach_benh_an(csv_text=None):
    stream = io.StringIO(csv_text) if csv_text is not None else open(SAMPLE_CSV_PATH, "r", encoding="utf-8-sig")
    patients = []
    try:
        for row in csv.DictReader(stream):
            feats = {k: float(row[k]) for k in RAW_INPUT_NAMES}
            patients.append({
                "ma_bn": row.get("ma_bn", "").strip() or f"BN-{len(patients) + 1:03d}",
                "ho_ten": row.get("ho_ten", "").strip() or f"Bệnh nhân {len(patients) + 1}",
                "features": feats,
            })
    finally:
        if csv_text is None:
            stream.close()
    return patients


def phan_tich_du_lieu_eda(csv_path=TRAIN_CSV_PATH, scatter_limit=500):
    X, y_col, n_raw, n_clean, n_removed = _doc_va_lam_sach_70k(csv_path)
    y = y_col.reshape(-1)
    n_total = len(y)
    n0 = int(np.sum(y == 0))
    n1 = int(np.sum(y == 1))

    feature_stats, correlations, distributions = [], [], {}
    for i, code in enumerate(FEATURE_NAMES):
        col = X[:, i]
        c0, c1 = col[y == 0], col[y == 1]
        meta = FEATURE_META[code]
        corr = float(np.corrcoef(col, y)[0, 1]) if np.std(col) > 0 else 0.0
        feature_stats.append({
            "code": code, "label": meta["label"], "unit": meta["unit"], "type": meta["type"],
            "min": round(float(np.min(col)), 1), "max": round(float(np.max(col)), 1),
            "mean": round(float(np.mean(col)), 2), "std": round(float(np.std(col)), 2),
            "mean_0": round(float(np.mean(c0)), 2), "mean_1": round(float(np.mean(c1)), 2),
            "corr": round(corr, 3),
        })
        correlations.append({"code": code, "label": meta["label"], "corr": round(corr, 3)})

        if meta["type"] == "categorical":
            vals = sorted(set(int(v) for v in col))
            lbl_map = meta.get("labels", {})
            distributions[code] = {
                "type": "categorical",
                "bins": [lbl_map.get(v, str(v)) for v in vals],
                "count_0": [int(np.sum(c0 == v)) for v in vals],
                "count_1": [int(np.sum(c1 == v)) for v in vals],
            }
        else:
            edges = np.linspace(float(np.min(col)), float(np.max(col)), 9)
            h0, _ = np.histogram(c0, bins=edges)
            h1, _ = np.histogram(c1, bins=edges)
            distributions[code] = {
                "type": "continuous",
                "bins": [f"{edges[j]:.0f}-{edges[j + 1]:.0f}" for j in range(len(edges) - 1)],
                "count_0": [int(v) for v in h0],
                "count_1": [int(v) for v in h1],
            }

    correlations.sort(key=lambda item: abs(item["corr"]), reverse=True)
    rng = np.random.default_rng(42)
    pick = rng.choice(n_total, size=min(scatter_limit, n_total), replace=False)
    scatter = {code: [round(float(v), 2) for v in X[pick, i]] for i, code in enumerate(FEATURE_NAMES)}
    scatter["y"] = [int(v) for v in y[pick]]

    # Tỷ lệ mắc bệnh tim theo nhóm tuổi trên toàn bộ 68.600 mẫu sạch
    ages = X[:, 0]
    age_bins = [
        ("< 45", ages < 45),
        ("45 - 49", (ages >= 45) & (ages < 50)),
        ("50 - 54", (ages >= 50) & (ages < 55)),
        ("55 - 59", (ages >= 55) & (ages < 60)),
        ("≥ 60", ages >= 60),
    ]
    age_group_rates = []
    for lbl, mask in age_bins:
        cnt = int(np.sum(mask))
        pos = int(np.sum((y == 1) & mask))
        rate = round(pos * 100.0 / max(1, cnt), 1)
        age_group_rates.append({"group": lbl, "total": cnt, "positive": pos, "rate": rate})

    return {
        "n_raw": n_raw, "n_removed": n_removed, "n_total": n_total, "n_features": len(FEATURE_NAMES),
        "n_class_0": n0, "n_class_1": n1,
        "pct_class_0": round(n0 * 100 / n_total, 1), "pct_class_1": round(n1 * 100 / n_total, 1),
        "feature_stats": feature_stats, "correlations": correlations,
        "distributions": distributions, "scatter": scatter,
        "age_group_rates": age_group_rates,
    }
