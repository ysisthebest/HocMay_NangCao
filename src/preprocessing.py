"""
Module tiền xử lý dữ liệu bằng Python & NumPy thuần (không dùng scikit-learn).
Tuân thủ nghiêm ngặt nguyên tắc chống rò rỉ dữ liệu (Data Leakage - Slide 51):
- Chia tập dữ liệu theo tỷ lệ phân tầng (Stratified Split): Train (70%) / Validation (15%) / Test (15%).
- Giá trị điền khuyết (Mode/Median) và tham số chuẩn hóa Z-score (mean, std) CHỈ được tính (fit) trên tập Train,
  sau đó áp dụng (transform) sang tập Validation và Test.
"""

import csv
from typing import Dict, List, Tuple
import numpy as np

FEATURE_NAMES: List[str] = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

FEATURE_METADATA: List[Dict[str, str]] = [
    {"code": "age", "name": "Tuổi (Age)", "unit": "năm", "type": "Liên tục", "desc": "Tuổi của bệnh nhân (29 - 77)"},
    {"code": "sex", "name": "Giới tính (Sex)", "unit": "0/1", "type": "Nhị phân", "desc": "1 = Nam, 0 = Nữ"},
    {"code": "cp", "name": "Loại đau ngực (Chest Pain)", "unit": "1-4", "type": "Phân loại", "desc": "1: Đau thắt ngực điển hình, 2: Không điển hình, 3: Đau không do tim, 4: Không triệu chứng"},
    {"code": "trestbps", "name": "Huyết áp tâm thu lúc nghỉ", "unit": "mmHg", "type": "Liên tục", "desc": "Huyết áp đo khi nhập viện nghỉ ngơi (94 - 200 mmHg)"},
    {"code": "chol", "name": "Cholesterol huyết thanh", "unit": "mg/dl", "type": "Liên tục", "desc": "Nồng độ cholesterol toàn phần trong máu (126 - 564 mg/dl)"},
    {"code": "fbs", "name": "Đường huyết lúc đói > 120 mg/dl", "unit": "0/1", "type": "Nhị phân", "desc": "1 = Đúng (> 120 mg/dl), 0 = Sai (<= 120 mg/dl)"},
    {"code": "restecg", "name": "Điện tâm đồ lúc nghỉ (Rest ECG)", "unit": "0-2", "type": "Phân loại", "desc": "0: Bình thường, 1: Bất thường sóng ST-T, 2: Phì đại thất trái"},
    {"code": "thalach", "name": "Nhịp tim tối đa đạt được", "unit": "bpm", "type": "Liên tục", "desc": "Nhịp tim cao nhất trong nghiệm pháp gắng sức (71 - 202 nhịp/phút)"},
    {"code": "exang", "name": "Đau thắt ngực khi gắng sức", "unit": "0/1", "type": "Nhị phân", "desc": "1 = Có xuất hiện cơn đau khi tập gắng sức, 0 = Không"},
    {"code": "oldpeak", "name": "Độ chênh xuống đoạn ST (Oldpeak)", "unit": "mm", "type": "Liên tục", "desc": "Mức chênh xuống đoạn ST khi gắng sức so với lúc nghỉ (0.0 - 6.2)"},
    {"code": "slope", "name": "Độ dốc đỉnh đoạn ST gắng sức", "unit": "1-3", "type": "Phân loại", "desc": "1: Dốc lên (Upsloping), 2: Đi ngang (Flat), 3: Dốc xuống (Downsloping)"},
    {"code": "ca", "name": "Số mạch vành chính bị hẹp (CA)", "unit": "0-3", "type": "Rời rạc", "desc": "Số mạch máu lớn (0 - 3) quan sát thấy qua soi huỳnh quang"},
    {"code": "thal", "name": " Xạ hình tưới máu cơ tim (Thal)", "unit": "3,6,7", "type": "Phân loại", "desc": "3: Bình thường, 6: Khiếm khuyết cố định, 7: Khiếm khuyết có hồi phục"},
]


def load_heart_csv(csv_path: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Đọc file CSV dữ liệu bệnh tim bằng thư viện chuẩn `csv` + `numpy`.
    Các ô khuyết '?' được chuyển thành `np.nan` để xử lý sau khi chia tập.
    """
    rows_x = []
    rows_y = []
    missing_counts = {col: 0 for col in FEATURE_NAMES}
    missing_row_indices = []

    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            x_vals = []
            has_missing = False
            for col in FEATURE_NAMES:
                raw_val = row[col].strip()
                if raw_val in ("?", "", "NA", "nan", "NaN"):
                    x_vals.append(np.nan)
                    missing_counts[col] += 1
                    has_missing = True
                else:
                    x_vals.append(float(raw_val))
            if has_missing:
                missing_row_indices.append(idx)
            rows_x.append(x_vals)
            rows_y.append(int(float(row["target"])))

    X = np.array(rows_x, dtype=np.float64)
    y = np.array(rows_y, dtype=np.int64)
    info = {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_positive": int(np.sum(y == 1)),
        "n_negative": int(np.sum(y == 0)),
        "missing_counts": missing_counts,
        "n_missing_rows": len(missing_row_indices),
        "missing_row_indices": missing_row_indices,
    }
    return X, y, info


def stratified_train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Chia dữ liệu thành 3 tập Train / Validation / Test theo phương pháp phân tầng (Stratified)
    bằng NumPy thuần, đảm bảo tỷ lệ bệnh nhân Có bệnh (1) / Không bệnh (0) đồng đều ở cả 3 tập.
    """
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        n_cls = len(cls_indices)
        n_train = int(round(n_cls * train_ratio))
        n_val = int(round(n_cls * val_ratio))

        train_idx.extend(cls_indices[:n_train])
        val_idx.extend(cls_indices[n_train : n_train + n_val])
        test_idx.extend(cls_indices[n_train + n_val :])

    train_idx = np.array(train_idx, dtype=np.int64)
    val_idx = np.array(val_idx, dtype=np.int64)
    test_idx = np.array(test_idx, dtype=np.int64)

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return {
        "X_train_raw": X[train_idx].copy(),
        "y_train": y[train_idx].copy(),
        "train_idx": train_idx,
        "X_val_raw": X[val_idx].copy(),
        "y_val": y[val_idx].copy(),
        "val_idx": val_idx,
        "X_test_raw": X[test_idx].copy(),
        "y_test": y[test_idx].copy(),
        "test_idx": test_idx,
    }


class TabularPreprocessorNumPy:
    """
    Bộ tiền xử lý dữ liệu bảng bằng NumPy thuần:
    1. Điền giá trị khuyết (Imputation): dùng giá trị xuất hiện nhiều nhất (mode) cho biến rời rạc
       hoặc trung vị (median) tính CHỈ trên tập Train.
    2. Chuẩn hóa Z-score (Standardization): x_norm = (x - mean_train) / std_train.
       Giúp các đặc trưng khác thang đo (như chol ~ 250 mg/dl và oldpeak ~ 1.0 mm) về cùng phân phối
       trung bình 0, độ lệch chuẩn 1 để tránh hiện tượng dao động hoặc bão hòa gradient (Slide 46, 51).
    """

    def __init__(self) -> None:
        self.impute_values_: np.ndarray = np.array([])
        self.mean_: np.ndarray = np.array([])
        self.std_: np.ndarray = np.array([])
        self.is_fitted_: bool = False

    def fit(self, X_train: np.ndarray) -> "TabularPreprocessorNumPy":
        n_features = X_train.shape[1]
        self.impute_values_ = np.zeros(n_features, dtype=np.float64)

        # Chỉ tính giá trị điền khuyết trên tập Train
        X_filled = X_train.copy()
        for j in range(n_features):
            col_valid = X_train[~np.isnan(X_train[:, j]), j]
            unique_vals, counts = np.unique(col_valid, return_counts=True)
            # Với biến rời rạc ít giá trị (như ca, thal), dùng mode; biến liên tục dùng median
            if len(unique_vals) <= 10:
                fill_val = unique_vals[np.argmax(counts)]
            else:
                fill_val = float(np.median(col_valid))
            self.impute_values_[j] = fill_val
            nan_mask = np.isnan(X_filled[:, j])
            X_filled[nan_mask, j] = fill_val

        # Chỉ tính trung bình và độ lệch chuẩn trên tập Train
        self.mean_ = np.mean(X_filled, axis=0)
        self.std_ = np.std(X_filled, axis=0)
        self.std_[self.std_ < 1e-12] = 1.0
        self.is_fitted_ = True
        return self

    def impute_only(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted_, "Phải gọi fit(X_train) trước khi transform!"
        X_out = X.copy().astype(np.float64)
        for j in range(X_out.shape[1]):
            nan_mask = np.isnan(X_out[:, j])
            if np.any(nan_mask):
                X_out[nan_mask, j] = self.impute_values_[j]
        return X_out

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_filled = self.impute_only(X)
        return (X_filled - self.mean_) / self.std_

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)
