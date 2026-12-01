"""
Module tự cài đặt các độ đo đánh giá phân loại nhị phân & phân tích ngưỡng y tế bằng NumPy thuần.
Bám sát Slide 57-64 và Slide 93:
- Confusion Matrix: TP, FP, FN, TN
- Precision, Recall (Độ nhạy - đặc biệt quan trọng trong chẩn đoán bệnh tim để không bỏ sót bệnh nhân),
  Specificity (Độ đặc hiệu), F1-score, Accuracy, ROC-AUC.
- Phân tích ngưỡng quyết định (Decision Threshold) dựa trên chi phí sai lầm y tế (Cost of FN vs FP).
"""

from typing import Dict, List
import numpy as np


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    y_t = y_true.reshape(-1).astype(int)
    y_p = y_pred.reshape(-1).astype(int)
    tp = int(np.sum((y_t == 1) & (y_p == 1)))
    fp = int(np.sum((y_t == 0) & (y_p == 1)))
    fn = int(np.sum((y_t == 1) & (y_p == 0)))
    tn = int(np.sum((y_t == 0) & (y_p == 0)))
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}


def compute_roc_curve_and_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Dict:
    """Tính đường cong ROC (FPR, TPR) và diện tích dưới đường cong AUC bằng quy tắc hình thang."""
    y_t = y_true.reshape(-1).astype(int)
    probs = y_prob.reshape(-1).astype(float)

    # Khi quét ngưỡng từ cao xuống thấp (1.01 -> 0.0), cả FPR và TPR đều đơn điệu không giảm!
    thresholds = np.concatenate(([1.01], np.unique(probs)[::-1], [-0.01]))
    P = max(1, int(np.sum(y_t == 1)))
    N = max(1, int(np.sum(y_t == 0)))

    tpr_list = []
    fpr_list = []
    for thr in thresholds:
        pred = (probs >= thr).astype(int)
        tp = np.sum((y_t == 1) & (pred == 1))
        fp = np.sum((y_t == 0) & (pred == 1))
        tpr_list.append(float(tp / P))
        fpr_list.append(float(fp / N))

    fpr_sorted = np.array(fpr_list)
    tpr_sorted = np.array(tpr_list)
    # Tích phân hình thang bằng NumPy thuần
    auc = float(np.sum(0.5 * (tpr_sorted[1:] + tpr_sorted[:-1]) * (fpr_sorted[1:] - fpr_sorted[:-1])))
    return {
        "fpr": fpr_sorted.tolist(),
        "tpr": tpr_sorted.tolist(),
        "auc": auc,
    }


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
) -> Dict:
    """
    Tính đầy đủ các chỉ số đánh giá tại một ngưỡng phân loại `threshold`.
    Mặc định trong y tế giả định chi phí bỏ sót bệnh nhân (FN) gấp 5 lần cảnh báo nhầm (FP).
    """
    y_t = y_true.reshape(-1).astype(int)
    probs = y_prob.reshape(-1).astype(float)
    y_pred = (probs >= threshold).astype(int)

    cm = compute_confusion_matrix(y_t, y_pred)
    tp, fp, fn, tn = cm["TP"], cm["FP"], cm["FN"], cm["TN"]
    total = max(1, tp + fp + fn + tn)

    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Binary cross-entropy trên tập đánh giá
    p_clip = np.clip(probs, 1e-12, 1.0 - 1e-12)
    bce_loss = float(-np.mean(y_t * np.log(p_clip) + (1 - y_t) * np.log(1.0 - p_clip)))

    roc_data = compute_roc_curve_and_auc(y_t, probs)
    medical_cost = float(cost_fn * fn + cost_fp * fp)

    return {
        "threshold": float(threshold),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "bce_loss": bce_loss,
        "roc_auc": roc_data["auc"],
        "medical_cost": medical_cost,
    }


def sweep_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: List[float] = None,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
) -> List[Dict]:
    """Khảo sát sự thay đổi TP, FP, FN, TN, Precision, Recall, F1 và Chi phí khi thay đổi ngưỡng."""
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.arange(0.20, 0.81, 0.05)]
    results = []
    for thr in thresholds:
        results.append(evaluate_binary_predictions(y_true, y_prob, threshold=thr, cost_fn=cost_fn, cost_fp=cost_fp))
    return results
