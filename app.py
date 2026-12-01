"""
Ứng dụng Web Demo tương tác (Flask) cho đề tài:
"XÂY DỰNG MÔ HÌNH MẠNG NƠ-RON PERCEPTRON NHIỀU LỚP (MLP) TRONG BÀI TOÁN DỰ ĐOÁN BỆNH TIM"

Tính năng nổi bật phục vụ thuyết trình & bảo vệ vấn đáp:
1. Chẩn đoán trực tiếp ca bệnh (nhập 13 chỉ số lâm sàng hoặc chọn nhanh ca bệnh thực tế từ UCI).
2. Trực quan hóa mạng nơ-ron [13 -> 16 -> 8 -> 1] động (hiển thị giá trị chuẩn hóa x_norm, z^[l], a^[l] của từng nơ-ron
   và giải thích yếu tố lâm sàng nào làm tăng/giảm nguy cơ bệnh tim của ca đang xét).
3. Minh họa từng bước toán học Lan truyền thuận & Lan truyền ngược (Forward -> BCE Loss -> Delta -> Cập nhật -> Kiểm tra Loss giảm)
   đúng theo phong cách slide bài giảng.
4. Thanh trượt Ngưỡng quyết định (Threshold) thời gian thực để quan sát sự thay đổi TP, FP, FN, TN, Precision, Recall, F1 & Chi phí y tế.
5. Phòng thí nghiệm Huấn luyện trực tiếp (Live Training Lab): cho phép giảng viên yêu cầu đổi tốc độ học, hàm kích hoạt,
   cấu trúc lớp ẩn hoặc seed và huấn luyện lại mạng MLP bằng NumPy ngay trên giao diện trong < 1 giây!
"""

import json
import os
from flask import Flask, jsonify, render_template, request, send_from_directory
import numpy as np

from src.preprocessing import (
    FEATURE_METADATA,
    FEATURE_NAMES,
    TabularPreprocessorNumPy,
    load_heart_csv,
    stratified_train_val_test_split,
)
from src.mlp_numpy import MLPNumPy
from src.metrics import evaluate_binary_predictions

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
CHARTS_DIR = os.path.join(BASE_DIR, "assets", "charts")
DATA_CSV = os.path.join(BASE_DIR, "data", "heart_disease_cleveland.csv")

app = Flask(__name__, template_folder="templates", static_folder="static")


def load_saved_artifacts():
    """Nạp mô hình MLP đã huấn luyện tốt nhất và kết quả thực nghiệm."""
    npz_path = os.path.join(MODELS_DIR, "mlp_heart_model.npz")
    json_path = os.path.join(MODELS_DIR, "experiment_results.json")

    if not (os.path.exists(npz_path) and os.path.exists(json_path)):
        from train_and_evaluate import run_all_experiments
        run_all_experiments()

    data = np.load(npz_path)
    with open(json_path, "r", encoding="utf-8") as f:
        exp_summary = json.load(f)

    mlp = MLPNumPy(layer_sizes=[13, 16, 8, 1], hidden_activation="relu", lr=0.02, l2_lambda=0.002, seed=42)
    mlp.W[1], mlp.b[1] = data["W1"], data["b1"]
    mlp.W[2], mlp.b[2] = data["W2"], data["b2"]
    mlp.W[3], mlp.b[3] = data["W3"], data["b3"]

    # Tải sẵn tập Train/Val/Test để phục vụ tính năng huấn luyện lại trực tiếp trên Web
    X_raw, y_all, _ = load_heart_csv(DATA_CSV)
    splits = stratified_train_val_test_split(X_raw, y_all, train_ratio=0.70, val_ratio=0.15, seed=42)
    prep = TabularPreprocessorNumPy().fit(splits["X_train_raw"])

    return {
        "mlp": mlp,
        "impute_values": data["impute_values"],
        "scaler_mean": data["scaler_mean"],
        "scaler_std": data["scaler_std"],
        "X_train": prep.transform(splits["X_train_raw"]),
        "y_train": splits["y_train"],
        "X_val": prep.transform(splits["X_val_raw"]),
        "y_val": splits["y_val"],
        "X_test": data["X_test"],
        "y_test": data["y_test"],
        "test_probs": data["test_probs"],
        "optimal_threshold": float(data["optimal_threshold"][0]),
        "exp_summary": exp_summary,
    }


STATE = load_saved_artifacts()


def compute_local_feature_contributions(mlp: MLPNumPy, x_norm: np.ndarray) -> list:
    """Tính mức đóng góp cục bộ của từng chỉ số lâm sàng trên bệnh nhân đang xét."""
    x_2d = x_norm.reshape(1, -1)
    Z, A = mlp.forward(x_2d)
    p = A[mlp.num_layers]
    delta_curr = p * (1.0 - p)
    for l in range(mlp.num_layers, 1, -1):
        _, act_prime = mlp._get_activation(l - 1)
        delta_curr = (delta_curr @ mlp.W[l]) * act_prime(Z[l - 1], A[l - 1])
    grad_x = (delta_curr @ mlp.W[1])[0]  # d(y_hat)/d(x_norm)
    effects = x_norm * grad_x

    items = []
    for j, code in enumerate(FEATURE_NAMES):
        items.append({
            "code": code,
            "name": FEATURE_METADATA[j]["name"],
            "x_norm": float(x_norm[j]),
            "grad": float(grad_x[j]),
            "effect": float(effects[j]),
        })
    items.sort(key=lambda d: abs(d["effect"]), reverse=True)
    return items


@app.route("/")
def index():
    return render_template(
        "index.html",
        features=FEATURE_METADATA,
        summary=STATE["exp_summary"],
        optimal_threshold=STATE["optimal_threshold"],
    )


@app.route("/charts/<path:filename>")
def serve_chart(filename: str):
    return send_from_directory(CHARTS_DIR, filename)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True) or {}
    feat_in = payload.get("features", {})
    threshold = float(payload.get("threshold", STATE["optimal_threshold"]))
    assumed_label = int(payload.get("assumed_label", 1))
    demo_lr = float(payload.get("demo_lr", 0.05))

    x_raw = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
    for j, code in enumerate(FEATURE_NAMES):
        val = feat_in.get(code, STATE["impute_values"][j])
        try:
            x_raw[j] = float(val)
        except (TypeError, ValueError):
            x_raw[j] = float(STATE["impute_values"][j])

    x_norm = (x_raw - STATE["scaler_mean"]) / STATE["scaler_std"]
    mlp: MLPNumPy = STATE["mlp"]
    Z, A = mlp.forward(x_norm)
    prob = float(A[3][0, 0])
    pred = int(prob >= threshold)

    if prob < 0.30:
        risk_level = "Nguy cơ Thấp"
        risk_badge = "low"
        advice = "Các chỉ số lâm sàng hiện nằm trong vùng an toàn. Duy trì lối sống lành mạnh và khám sức khỏe định kỳ."
    elif prob < 0.65:
        risk_level = "Nguy cơ Trung bình - Cần theo dõi"
        risk_badge = "medium"
        advice = "Mô hình phát hiện một số dấu hiệu bất thường. Khuyến nghị làm thêm siêu âm tim và nghiệm pháp gắng sức."
    else:
        risk_level = "Nguy cơ Cao - Cảnh báo lâm sàng"
        risk_badge = "high"
        advice = "Xác suất tổn thương mạch vành cao. Cần thăm khám chuyên khoa Tim mạch sớm để chẩn đoán xác định."

    contributions = compute_local_feature_contributions(mlp, x_norm)
    backprop_trace = mlp.trace_single_sample_step(x_norm, y_single=assumed_label, demo_lr=demo_lr)

    return jsonify({
        "x_raw": {FEATURE_NAMES[j]: float(x_raw[j]) for j in range(13)},
        "x_norm": {FEATURE_NAMES[j]: float(np.round(x_norm[j], 4)) for j in range(13)},
        "x_norm_list": np.round(x_norm, 4).tolist(),
        "z1": np.round(Z[1][0], 4).tolist(),
        "a1": np.round(A[1][0], 4).tolist(),
        "z2": np.round(Z[2][0], 4).tolist(),
        "a2": np.round(A[2][0], 4).tolist(),
        "z3": float(np.round(Z[3][0, 0], 4)),
        "probability": prob,
        "threshold": threshold,
        "prediction": pred,
        "risk_level": risk_level,
        "risk_badge": risk_badge,
        "advice": advice,
        "top_contributions": contributions[:6],
        "backprop_trace": backprop_trace,
    })


@app.route("/api/threshold_eval", methods=["POST"])
def api_threshold_eval():
    payload = request.get_json(force=True) or {}
    threshold = float(payload.get("threshold", 0.50))
    cost_fn = float(payload.get("cost_fn", 10.0))
    cost_fp = float(payload.get("cost_fp", 1.0))

    ev = evaluate_binary_predictions(
        STATE["y_test"],
        STATE["test_probs"],
        threshold=threshold,
        cost_fn=cost_fn,
        cost_fp=cost_fp,
    )
    return jsonify(ev)


@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    """Huấn luyện trực tiếp một cấu hình MLP bằng NumPy thuần theo thông số người dùng chọn."""
    payload = request.get_json(force=True) or {}
    hidden_str = str(payload.get("hidden_layers", "16,8")).strip()
    hidden_dims = [max(1, min(128, int(x.strip()))) for x in hidden_str.split(",") if x.strip().isdigit()]
    if not hidden_dims:
        hidden_dims = [16, 8]

    activation = str(payload.get("activation", "relu")).lower()
    if activation not in ("relu", "tanh", "sigmoid"):
        activation = "relu"
    lr = max(0.0001, min(2.0, float(payload.get("lr", 0.02))))
    l2_lambda = max(0.0, min(0.1, float(payload.get("l2_lambda", 0.002))))
    epochs = max(10, min(500, int(payload.get("epochs", 200))))
    batch_size = max(4, min(212, int(payload.get("batch_size", 24))))
    use_es = bool(payload.get("early_stopping", True))
    seed = int(payload.get("seed", 42))

    layer_sizes = [13] + hidden_dims + [1]
    custom_mlp = MLPNumPy(
        layer_sizes=layer_sizes,
        hidden_activation=activation,
        lr=lr,
        l2_lambda=l2_lambda,
        seed=seed,
    )
    custom_mlp.fit(
        STATE["X_train"],
        STATE["y_train"],
        STATE["X_val"],
        STATE["y_val"],
        epochs=epochs,
        batch_size=batch_size,
        early_stopping_patience=40 if use_es else None,
    )

    test_probs = custom_mlp.predict_proba(STATE["X_test"])
    ev_test = evaluate_binary_predictions(STATE["y_test"], test_probs, threshold=0.50)
    grad_chk = custom_mlp.gradient_check(STATE["X_train"][:4], STATE["y_train"][:4], eps=1e-5)

    return jsonify({
        "layer_sizes": layer_sizes,
        "param_info": custom_mlp.count_parameters(),
        "best_epoch": custom_mlp.best_epoch,
        "epochs_ran": len(custom_mlp.history["train_loss"]),
        "train_loss": [round(v, 4) for v in custom_mlp.history["train_loss"]],
        "val_loss": [round(v, 4) for v in custom_mlp.history["val_loss"]],
        "test_metrics": ev_test,
        "grad_check_error": grad_chk["max_relative_error"],
    })


if __name__ == "__main__":
    print("Khởi động Web App Demo Dự đoán Bệnh tim bằng MLP (NumPy thuần) tại: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
