"""
Module cài đặt Mạng Nơ-ron Perceptron Nhiều Lớp (MLP) & Thuật toán Lan truyền ngược (Backpropagation)
100% bằng NumPy thuần — bám sát ký hiệu toán học trong bộ slide Học máy nâng cao:

Quy ước kích thước (Slide 11, 77, 89):
- Mạng có L lớp có tham số: kích thước [n_0, n_1, ..., n_L] (ví dụ: [13, 16, 8, 1]).
- Tại mỗi lớp l (l = 1..L):
    W[l] có kích thước (n_l, n_{l-1}) — mỗi hàng ứng với một nơ-ron của lớp l.
    b[l] có kích thước (n_l,)         — mỗi phần tử là độ lệch (bias) của một nơ-ron lớp l.
- Lan truyền thuận (Forward pass) với mini-batch A[0] = X_batch kích thước (B, n_0):
    Z[l] = A[l-1] @ W[l].T + b[l]
    A[l] = f_l(Z[l])
- Hàm mất mát Binary Cross-Entropy (BCE) ở đầu ra nhị phân Sigmoid (Slide 21):
    L = -1/B * sum( y * ln(p) + (1 - y) * ln(1 - p) ) + (lambda / 2) * sum(||W[l]||_F^2)
- Lan truyền ngược (Backward pass - Slide 36, 83-89):
    delta[L] = A[L] - y_batch                                 (với cặp Sigmoid + BCE)
    dW[l]    = (delta[l].T @ A[l-1]) / B + lambda * W[l]
    db[l]    = mean(delta[l], axis=0)
    delta[l-1] = (delta[l] @ W[l]) * f'_{l-1}(Z[l-1])
- Cập nhật đồng thời tất cả tham số từ gradient cũ (Slide 43, 87):
    W[l] <- W[l] - eta * dW[l]
    b[l] <- b[l] - eta * db[l]
"""

from typing import Dict, List, Optional, Tuple
import copy
import numpy as np


# ============================================================================
# 1. CÁC HÀM KÍCH HOẠT PHI TUYẾN & ĐẠO HÀM (Slide 14 - 16)
# ============================================================================

def sigmoid(z: np.ndarray) -> np.ndarray:
    """Hàm Sigmoid ổn định số học: sigma(z) = 1 / (1 + exp(-z)), đầu ra thuộc (0, 1)."""
    z_safe = np.clip(z, -500.0, 500.0)
    return np.where(
        z_safe >= 0,
        1.0 / (1.0 + np.exp(-z_safe)),
        np.exp(z_safe) / (1.0 + np.exp(z_safe)),
    )


def sigmoid_prime(z: np.ndarray, a: Optional[np.ndarray] = None) -> np.ndarray:
    """Đạo hàm Sigmoid: sigma'(z) = sigma(z) * (1 - sigma(z))."""
    s = sigmoid(z) if a is None else a
    return s * (1.0 - s)


def relu(z: np.ndarray) -> np.ndarray:
    """Hàm ReLU: max(0, z)."""
    return np.maximum(0.0, z)


def relu_prime(z: np.ndarray, a: Optional[np.ndarray] = None) -> np.ndarray:
    """Đạo hàm ReLU (quy ước đạo hàm con bằng 0 tại z = 0 - Slide 16)."""
    return (z > 0.0).astype(np.float64)


def tanh_act(z: np.ndarray) -> np.ndarray:
    """Hàm Tanh: đầu ra nằm trong (-1, 1)."""
    return np.tanh(z)


def tanh_prime(z: np.ndarray, a: Optional[np.ndarray] = None) -> np.ndarray:
    """Đạo hàm Tanh: 1 - tanh^2(z)."""
    t = np.tanh(z) if a is None else a
    return 1.0 - t * t


ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_prime),
    "relu": (relu, relu_prime),
    "tanh": (tanh_act, tanh_prime),
}


# ============================================================================
# 2. MÔ HÌNH BASELINE 1: PERCEPTRON ĐƠN TẦNG - POCKET PLA (Bài 2 - Slide 111-112)
# ============================================================================

class PocketPerceptronNumPy:
    """
    Baseline Perceptron đơn tầng dùng hàm bước step(z) và thuật toán Pocket PLA (Slide 111-112, Bài 2).
    Vì dữ liệu bệnh tim thực tế có nhiễu và không phân tách tuyến tính hoàn hảo 100%,
    PLA thuần sẽ dao động; Pocket Algorithm lưu lại bộ trọng số có số mẫu phân loại đúng cao nhất
    trên tập Train vào 'túi' (pocket).
    """

    def __init__(self, lr: float = 0.05, max_epochs: int = 200, seed: int = 42) -> None:
        self.lr = lr
        self.max_epochs = max_epochs
        self.seed = seed
        self.w: np.ndarray = np.array([])
        self.b: float = 0.0
        self.history_mistakes: List[int] = []

    @staticmethod
    def step(z: np.ndarray) -> np.ndarray:
        return (z >= 0.0).astype(int)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PocketPerceptronNumPy":
        rng = np.random.default_rng(self.seed)
        n_samples, n_features = X.shape
        w_curr = np.zeros(n_features, dtype=np.float64)
        b_curr = 0.0

        best_w = w_curr.copy()
        best_b = b_curr
        best_correct = int(np.sum(self.step(X @ w_curr + b_curr) == y))
        self.history_mistakes = [n_samples - best_correct]

        for _ in range(self.max_epochs):
            perm = rng.permutation(n_samples)
            updates = 0
            for i in perm:
                xi = X[i]
                yi = int(y[i])
                pred = 1 if (float(np.dot(w_curr, xi) + b_curr) >= 0.0) else 0
                err = yi - pred  # Sai số có dấu e = y - y_hat (Slide 14-15, Bài Perceptron)
                if err != 0:
                    w_curr = w_curr + self.lr * err * xi
                    b_curr = b_curr + self.lr * err
                    updates += 1
                    # Kiểm tra và cất vào Pocket nếu tốt hơn kỷ lục cũ
                    curr_correct = int(np.sum(self.step(X @ w_curr + b_curr) == y))
                    if curr_correct > best_correct:
                        best_correct = curr_correct
                        best_w = w_curr.copy()
                        best_b = b_curr
            self.history_mistakes.append(n_samples - best_correct)
            if updates == 0:
                break

        self.w = best_w
        self.b = best_b
        return self

    def decision_score(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Chuyển khoảng cách tới siêu phẳng qua Sigmoid để vẽ ROC đối chiếu."""
        return sigmoid(self.decision_score(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.step(self.decision_score(X))


# ============================================================================
# 3. MÔ HÌNH CHÍNH: MẠNG NƠ-RON ĐA TẦNG (MLP) CÀI ĐẶT BẰNG NUMPY THUẦN
# ============================================================================

class MLPNumPy:
    """
    Mạng Perceptron Nhiều Lớp (Multi-Layer Perceptron) cài đặt từ đầu bằng NumPy.
    Hỗ trợ kiến trúc tùy ý [n_0, n_1, ..., n_L], ví dụ:
    - [13, 1]         : Nơ-ron đơn Sigmoid + BCE (không có lớp ẩn - ranh giới tuyến tính)
    - [13, 8, 1]      : MLP 1 lớp ẩn
    - [13, 16, 8, 1]  : MLP 2 lớp ẩn (kiến trúc đề xuất chính cho bài toán Dự đoán bệnh tim)
    """

    def __init__(
        self,
        layer_sizes: List[int],
        hidden_activation: str = "relu",
        lr: float = 0.01,
        l2_lambda: float = 0.001,
        seed: int = 42,
        init_mode: str = "auto",
    ) -> None:
        assert len(layer_sizes) >= 2, "Cần ít nhất lớp vào và lớp ra!"
        assert layer_sizes[-1] == 1, "Bài toán phân loại nhị phân có 1 nơ-ron Sigmoid ở đầu ra!"
        assert hidden_activation in ACTIVATIONS, f"Hàm kích hoạt không hợp lệ: {hidden_activation}"

        self.layer_sizes = list(layer_sizes)
        self.num_layers = len(layer_sizes) - 1  # Số lớp có tham số L
        self.hidden_activation = hidden_activation
        self.lr = lr
        self.l2_lambda = l2_lambda
        self.seed = seed
        self.init_mode = init_mode

        # Đánh chỉ số từ 1..L theo đúng ký hiệu W^1, W^2, ..., W^L trong slide (phần tử 0 bỏ trống)
        self.W: List[Optional[np.ndarray]] = [None] * (self.num_layers + 1)
        self.b: List[Optional[np.ndarray]] = [None] * (self.num_layers + 1)
        self._initialize_parameters()

        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }
        self.best_epoch: int = 0
        self.best_val_loss: float = float("inf")

    def _initialize_parameters(self) -> None:
        """
        Khởi tạo trọng số ngẫu nhiên nhỏ (Slide 46, 66):
        - He initialization cho ReLU: N(0, sqrt(2 / fan_in)) giúp tránh tắt gradient.
        - Xavier initialization cho Sigmoid/Tanh: N(0, sqrt(1 / fan_in)) tránh bão hòa vùng dẹt.
        """
        rng = np.random.default_rng(self.seed)
        for l in range(1, self.num_layers + 1):
            n_in = self.layer_sizes[l - 1]
            n_out = self.layer_sizes[l]
            act_name = "sigmoid" if l == self.num_layers else self.hidden_activation

            if self.init_mode == "he" or (self.init_mode == "auto" and act_name == "relu"):
                scale = np.sqrt(2.0 / n_in)
            else:
                scale = np.sqrt(1.0 / n_in)

            self.W[l] = rng.normal(0.0, scale, size=(n_out, n_in)).astype(np.float64)
            self.b[l] = np.zeros(n_out, dtype=np.float64)

    def count_parameters(self) -> Dict:
        """Đếm số lượng tham số từng lớp và toàn mạng (theo mẫu bài tập Slide 11 & Slide 70)."""
        details = []
        total = 0
        for l in range(1, self.num_layers + 1):
            w_shape = self.W[l].shape
            b_shape = self.b[l].shape
            n_w = int(np.prod(w_shape))
            n_b = int(np.prod(b_shape))
            act_name = "Sigmoid" if l == self.num_layers else self.hidden_activation.upper()
            layer_type = "Lớp đầu ra (Output)" if l == self.num_layers else f"Lớp ẩn {l} (Hidden {l})"
            details.append({
                "layer_index": l,
                "layer_name": layer_type,
                "activation": act_name,
                "W_shape": f"{w_shape[0]} x {w_shape[1]}",
                "b_shape": f"{b_shape[0]} x 1",
                "num_weights": n_w,
                "num_biases": n_b,
                "subtotal": n_w + n_b,
            })
            total += n_w + n_b
        return {"layers": details, "total_params": total}

    def _get_activation(self, l: int):
        if l == self.num_layers:
            return ACTIVATIONS["sigmoid"]
        return ACTIVATIONS[self.hidden_activation]

    def forward(self, X: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Lan truyền thuận qua toàn mạng (Slide 18, 89).
        Lưu lại toàn bộ Z[l] và A[l] để phục vụ bước lan truyền ngược (Slide 26, 79).
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        Z: List[Optional[np.ndarray]] = [None] * (self.num_layers + 1)
        A: List[Optional[np.ndarray]] = [None] * (self.num_layers + 1)
        A[0] = X.astype(np.float64)

        for l in range(1, self.num_layers + 1):
            act_fn, _ = self._get_activation(l)
            Z[l] = A[l - 1] @ self.W[l].T + self.b[l]
            A[l] = act_fn(Z[l])

        return Z, A

    def compute_loss(self, y_true: np.ndarray, Z_out: np.ndarray, include_l2: bool = True) -> float:
        """
        Tính hàm mất mát Binary Cross-Entropy (kèm điều chuẩn L2 nếu include_l2=True và l2_lambda > 0).
        Sử dụng công thức tương đương đại số trên logit z:
            max(z, 0) - z*y + ln(1 + exp(-|z|)) == -[y*ln(sigma(z)) + (1-y)*ln(1-sigma(z))]
        giúp tuyệt đối không tràn số hay sinh NaN khi |z| lớn (khắc phục Tình huống B - Slide 95).
        """
        y_col = y_true.reshape(-1, 1).astype(np.float64)
        z = Z_out.reshape(-1, 1)
        bce_per_sample = np.maximum(z, 0.0) - z * y_col + np.log1p(np.exp(-np.abs(z)))
        bce = float(np.mean(bce_per_sample))

        l2_cost = 0.0
        if include_l2 and self.l2_lambda > 0.0:
            for l in range(1, self.num_layers + 1):
                l2_cost += 0.5 * self.l2_lambda * float(np.sum(self.W[l] ** 2))
        return bce + l2_cost

    def backward(
        self,
        y_true: np.ndarray,
        Z: List[np.ndarray],
        A: List[np.ndarray],
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """
        Thuật toán Lan truyền ngược (Backpropagation) tổng quát theo Quy tắc dây chuyền (Slide 36, 82-89).
        Trả về (dW, db, delta) của tất cả các lớp l = 1..L.
        """
        batch_size = A[0].shape[0]
        y_col = y_true.reshape(batch_size, 1).astype(np.float64)

        dW: List[Optional[np.ndarray]] = [None] * (self.num_layers + 1)
        db: List[Optional[np.ndarray]] = [None] * (self.num_layers + 1)
        delta: List[Optional[np.ndarray]] = [None] * (self.num_layers + 1)

        # Bước 1: Tín hiệu sai số ở lớp đầu ra với cặp Sigmoid + BCE (Slide 30, 83): delta^L = y_hat - y
        delta[self.num_layers] = A[self.num_layers] - y_col

        # Bước 2: Truyền ngược từ lớp L về lớp 1 (Slide 89)
        for l in range(self.num_layers, 0, -1):
            dW[l] = (delta[l].T @ A[l - 1]) / batch_size
            if self.l2_lambda > 0.0:
                dW[l] = dW[l] + self.l2_lambda * self.W[l]
            db[l] = np.mean(delta[l], axis=0)

            if l > 1:
                _, act_prime = self._get_activation(l - 1)
                delta[l - 1] = (delta[l] @ self.W[l]) * act_prime(Z[l - 1], A[l - 1])

        return dW, db, delta

    def update_parameters(self, dW: List[np.ndarray], db: List[np.ndarray], lr: Optional[float] = None) -> None:
        """Cập nhật đồng thời tất cả tham số theo Gradient Descent (Slide 43, 87)."""
        eta = self.lr if lr is None else lr
        for l in range(1, self.num_layers + 1):
            self.W[l] = self.W[l] - eta * dW[l]
            self.b[l] = self.b[l] - eta * db[l]

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 300,
        batch_size: int = 32,
        early_stopping_patience: Optional[int] = 35,
    ) -> "MLPNumPy":
        """
        Chu trình 10 bước huấn luyện mạng MLP với Mini-batch SGD & Early Stopping (Slide 49, 51, 71, 75).
        Lưu checkpoint có Validation Loss nhỏ nhất để chống Overfitting.
        """
        rng = np.random.default_rng(self.seed)
        n_train = X_train.shape[0]
        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

        best_W = copy.deepcopy(self.W)
        best_b = copy.deepcopy(self.b)
        self.best_val_loss = float("inf")
        self.best_epoch = 1
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n_train)
            X_shuf = X_train[perm]
            y_shuf = y_train[perm]

            for start in range(0, n_train, batch_size):
                end = start + batch_size
                X_batch = X_shuf[start:end]
                y_batch = y_shuf[start:end]

                Z, A = self.forward(X_batch)
                dW, db, _ = self.backward(y_batch, Z, A)
                self.update_parameters(dW, db)

            # Ghi nhận BCE thuần (include_l2=False) cuối mỗi epoch để so sánh công bằng với Validation
            Z_tr, A_tr = self.forward(X_train)
            tr_loss = self.compute_loss(y_train, Z_tr[self.num_layers], include_l2=False)
            tr_acc = float(np.mean((A_tr[self.num_layers].reshape(-1) >= 0.5).astype(int) == y_train))
            self.history["train_loss"].append(tr_loss)
            self.history["train_acc"].append(tr_acc)

            if X_val is not None and y_val is not None:
                Z_va, A_va = self.forward(X_val)
                va_loss = self.compute_loss(y_val, Z_va[self.num_layers], include_l2=False)
                va_acc = float(np.mean((A_va[self.num_layers].reshape(-1) >= 0.5).astype(int) == y_val))
                self.history["val_loss"].append(va_loss)
                self.history["val_acc"].append(va_acc)

                if va_loss < self.best_val_loss - 1e-6:
                    self.best_val_loss = va_loss
                    self.best_epoch = epoch
                    best_W = copy.deepcopy(self.W)
                    best_b = copy.deepcopy(self.b)
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if early_stopping_patience is not None and patience_counter >= early_stopping_patience:
                        break

        # Khôi phục bộ trọng số tốt nhất tại checkpoint Validation Loss cực tiểu
        if X_val is not None and y_val is not None and early_stopping_patience is not None:
            self.W = best_W
            self.b = best_b

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        _, A = self.forward(X)
        return A[self.num_layers].reshape(-1)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def gradient_check(self, X_sample: np.ndarray, y_sample: np.ndarray, eps: float = 1e-5) -> Dict:
        """
        Kiểm chứng đạo hàm Backpropagation bằng sai phân hữu hạn trung tâm (Slide 74, 90):
            g_num = [L(theta + eps) - L(theta - eps)] / (2 * eps)
            rel_error = |g_num - g_bp| / max(1e-8, |g_num| + |g_bp|)
        """
        Z, A = self.forward(X_sample)
        dW_bp, db_bp, _ = self.backward(y_sample, Z, A)

        max_rel_err = 0.0
        checked_items = []

        for l in range(1, self.num_layers + 1):
            # Kiểm tra toàn bộ phần tử W[l]
            it = np.nditer(self.W[l], flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                orig = self.W[l][idx]

                self.W[l][idx] = orig + eps
                Z_plus, _ = self.forward(X_sample)
                loss_plus = self.compute_loss(y_sample, Z_plus[self.num_layers])

                self.W[l][idx] = orig - eps
                Z_minus, _ = self.forward(X_sample)
                loss_minus = self.compute_loss(y_sample, Z_minus[self.num_layers])

                self.W[l][idx] = orig  # Khôi phục

                g_num = (loss_plus - loss_minus) / (2.0 * eps)
                g_bp = float(dW_bp[l][idx])
                rel_err = abs(g_num - g_bp) / max(1e-8, abs(g_num) + abs(g_bp))
                max_rel_err = max(max_rel_err, rel_err)

                if len(checked_items) < 8:
                    checked_items.append({
                        "param": f"W[{l}][{idx[0]},{idx[1]}]",
                        "g_backprop": g_bp,
                        "g_numerical": float(g_num),
                        "rel_error": float(rel_err),
                    })
                it.iternext()

            # Kiểm tra toàn bộ phần tử b[l]
            for i in range(len(self.b[l])):
                orig = self.b[l][i]

                self.b[l][i] = orig + eps
                Z_plus, _ = self.forward(X_sample)
                loss_plus = self.compute_loss(y_sample, Z_plus[self.num_layers])

                self.b[l][i] = orig - eps
                Z_minus, _ = self.forward(X_sample)
                loss_minus = self.compute_loss(y_sample, Z_minus[self.num_layers])

                self.b[l][i] = orig

                g_num = (loss_plus - loss_minus) / (2.0 * eps)
                g_bp = float(db_bp[l][i])
                rel_err = abs(g_num - g_bp) / max(1e-8, abs(g_num) + abs(g_bp))
                max_rel_err = max(max_rel_err, rel_err)

        return {
            "epsilon": eps,
            "max_relative_error": float(max_rel_err),
            "passed": bool(max_rel_err < 1e-5),
            "sample_comparisons": checked_items,
        }

    def trace_single_sample_step(self, x_single: np.ndarray, y_single: int, demo_lr: float = 0.05) -> Dict:
        """
        Thực hiện và ghi nhật ký chi tiết 1 lượt Forward -> Loss -> Backward -> Cập nhật -> Kiểm tra lại Loss
        trên đúng 1 mẫu bệnh nhân (không làm thay đổi trọng số gốc của mô hình đã huấn luyện).
        Phục vụ minh họa trực quan đúng theo phong cách Slide 77 - 88 của bài giảng!
        """
        model_copy = copy.deepcopy(self)
        model_copy.l2_lambda = 0.0  # Tắt L2 để đối chiếu BCE thuần khiết như công thức tính tay
        x_2d = x_single.reshape(1, -1)
        y_arr = np.array([y_single], dtype=np.int64)

        Z_before, A_before = model_copy.forward(x_2d)
        p_before = float(A_before[model_copy.num_layers][0, 0])
        loss_before = model_copy.compute_loss(y_arr, Z_before[model_copy.num_layers])

        dW, db, delta = model_copy.backward(y_arr, Z_before, A_before)
        model_copy.update_parameters(dW, db, lr=demo_lr)

        Z_after, A_after = model_copy.forward(x_2d)
        p_after = float(A_after[model_copy.num_layers][0, 0])
        loss_after = model_copy.compute_loss(y_arr, Z_after[model_copy.num_layers])

        layers_trace = []
        for l in range(1, model_copy.num_layers + 1):
            layers_trace.append({
                "layer": l,
                "activation": "sigmoid" if l == model_copy.num_layers else model_copy.hidden_activation,
                "z": Z_before[l][0].tolist(),
                "a": A_before[l][0].tolist(),
                "delta": delta[l][0].tolist(),
                "db": db[l].tolist(),
                "dW_norm": float(np.linalg.norm(dW[l])),
                "dW_preview": dW[l][: min(4, dW[l].shape[0]), : min(5, dW[l].shape[1])].tolist(),
            })

        return {
            "y_true": int(y_single),
            "demo_lr": float(demo_lr),
            "p_before": p_before,
            "loss_before": loss_before,
            "output_delta": float(delta[model_copy.num_layers][0, 0]),
            "p_after": p_after,
            "loss_after": loss_after,
            "delta_loss": float(loss_after - loss_before),
            "layers": layers_trace,
        }
