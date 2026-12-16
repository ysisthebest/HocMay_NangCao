"""
BACKEND WEB DEMO (FLASK) — HỆ THỐNG KIỂM ĐỊNH CHẤT LƯỢNG NƯỚC UỐNG BẰNG MẠNG MLP
Chạy bằng lệnh: python app.py  ->  Mở trình duyệt tại http://127.0.0.1:5000
"""

from flask import Flask, jsonify, render_template, request, send_file
from core.mlp_model import (
    SAMPLE_CSV_PATH,
    doc_danh_sach_mau_nuoc,
    du_doan_1_mau,
    huan_luyen_mo_hinh,
    kiem_dinh_hang_loat,
    tinh_chi_so_danh_gia,
)

app = Flask(__name__)

# Huấn luyện mô hình MLP mặc định ngay khi khởi động (< 1 giây)
MODEL = huan_luyen_mo_hinh(lr=0.03, epochs=200, batch_size=32, l2=0.002, patience=40, seed=42)
DEFAULT_SAMPLES = doc_danh_sach_mau_nuoc()


def _tom_tat_mo_hinh(threshold=0.5):
    return {
        "n_total": MODEL["n_total"],
        "n_train": MODEL["n_train"],
        "n_val": MODEL["n_val"],
        "n_test": MODEL["n_test"],
        "lr": MODEL["lr"],
        "epochs": MODEL["epochs"],
        "best_epoch": MODEL["best_epoch"],
        "epochs_ran": MODEL["epochs_ran"],
        "train_losses": MODEL["train_losses"],
        "val_losses": MODEL["val_losses"],
        "grad_check": MODEL["grad_check"],
        "comparison": MODEL["comparison"],
        "metrics": tinh_chi_so_danh_gia(MODEL["y_test"], MODEL["P_test"], threshold=threshold),
    }


@app.route("/")
def index():
    return render_template("index.html", samples=DEFAULT_SAMPLES, summary=_tom_tat_mo_hinh(0.5))


@app.route("/download_sample")
def download_sample():
    return send_file(SAMPLE_CSV_PATH, as_attachment=True, download_name="mau_xet_nghiem_nuoc.csv")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True)
    threshold = float(payload.get("threshold", 0.5))
    result = du_doan_1_mau(MODEL, payload["features"], threshold=threshold)
    result["test_metrics"] = tinh_chi_so_danh_gia(MODEL["y_test"], MODEL["P_test"], threshold=threshold)
    return jsonify(result)


@app.route("/api/predict_csv", methods=["POST"])
def api_predict_csv():
    threshold = float(request.form.get("threshold", 0.5))
    file = request.files.get("file")
    try:
        if file and file.filename:
            samples = doc_danh_sach_mau_nuoc(file.read().decode("utf-8-sig"))
        else:
            samples = DEFAULT_SAMPLES

        ranked = kiem_dinh_hang_loat(MODEL, samples, threshold=threshold)
        n_safe = sum(1 for r in ranked if r["label"] == 1)
        return jsonify({
            "ok": True,
            "total": len(ranked),
            "safe_count": n_safe,
            "unsafe_count": len(ranked) - n_safe,
            "results": ranked,
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": f"File CSV không hợp lệ: {exc}"}), 400


@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    global MODEL
    payload = request.get_json(force=True)
    lr = max(0.001, min(0.5, float(payload.get("lr", 0.03))))
    epochs = max(20, min(300, int(payload.get("epochs", 200))))
    threshold = float(payload.get("threshold", 0.5))

    MODEL = huan_luyen_mo_hinh(lr=lr, epochs=epochs, batch_size=32, l2=0.002, patience=40, seed=42)
    return jsonify(_tom_tat_mo_hinh(threshold=threshold))


if __name__ == "__main__":
    print("Đang khởi chạy Web Demo MLP Chất lượng Nước tại: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
