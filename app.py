"""
BACKEND WEB DEMO (FLASK) — HỆ THỐNG SÀNG LỌC BỆNH TIM BẰNG MẠNG MLP
Chạy bằng lệnh: python app.py  ->  Mở trình duyệt tại http://127.0.0.1:5000
"""

from flask import Flask, jsonify, render_template, request, send_file
from core.mlp_model import (
    SAMPLE_CSV_PATH,
    chay_kfold_cv,
    doc_danh_sach_benh_an,
    du_doan_1_nguoi,
    huan_luyen_mo_hinh,
    phan_tich_du_lieu_eda,
    sang_loc_hang_loat,
    tinh_chi_so_danh_gia,
)

app = Flask(__name__)

# Huấn luyện mô hình MLP mặc định ngay khi khởi động (< 0.3 giây)
MODEL = huan_luyen_mo_hinh(lr=0.02, epochs=180, batch_size=24, l2=0.005, patience=35, seed=42)
DEFAULT_PATIENTS = doc_danh_sach_benh_an()
EDA_DATA = phan_tich_du_lieu_eda()


def _tom_tat_mo_hinh(threshold=0.5):
    return {
        "n_total": MODEL["n_total"],
        "n_train": MODEL["n_train"],
        "n_val": MODEL["n_val"],
        "n_test": MODEL["n_test"],
        "lr": MODEL["lr"],
        "epochs": MODEL["epochs"],
        "optimizer": MODEL["optimizer"],
        "best_epoch": MODEL["best_epoch"],
        "epochs_ran": MODEL["epochs_ran"],
        "train_losses": MODEL["train_losses"],
        "val_losses": MODEL["val_losses"],
        "grad_check": MODEL["grad_check"],
        "comparison": MODEL["comparison"],
        "roc_curves": MODEL["roc_curves"],
        "metrics": tinh_chi_so_danh_gia(MODEL["y_test"], MODEL["P_test"], threshold=threshold),
    }


@app.route("/")
def index():
    return render_template("index.html", patients=DEFAULT_PATIENTS, summary=_tom_tat_mo_hinh(0.5), eda=EDA_DATA)


@app.route("/api/eda")
def api_eda():
    return jsonify(EDA_DATA)


@app.route("/download_sample")
def download_sample():
    return send_file(SAMPLE_CSV_PATH, as_attachment=True, download_name="ho_so_kham_mau.csv")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True)
    threshold = float(payload.get("threshold", 0.5))
    result = du_doan_1_nguoi(MODEL, payload["features"], threshold=threshold)
    result["test_metrics"] = tinh_chi_so_danh_gia(MODEL["y_test"], MODEL["P_test"], threshold=threshold)
    return jsonify(result)


@app.route("/api/predict_csv", methods=["POST"])
def api_predict_csv():
    threshold = float(request.form.get("threshold", 0.5))
    file = request.files.get("file")
    try:
        if file and file.filename:
            patients = doc_danh_sach_benh_an(file.read().decode("utf-8-sig"))
        else:
            patients = DEFAULT_PATIENTS

        ranked = sang_loc_hang_loat(MODEL, patients, threshold=threshold)
        n_high = sum(1 for r in ranked if r["label"] == 1)
        return jsonify({
            "ok": True,
            "total": len(ranked),
            "high_risk_count": n_high,
            "safe_count": len(ranked) - n_high,
            "results": ranked,
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": f"File CSV không hợp lệ: {exc}"}), 400


@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    global MODEL
    payload = request.get_json(force=True)
    lr = max(0.0005, min(0.5, float(payload.get("lr", 0.02))))
    epochs = max(20, min(300, int(payload.get("epochs", 180))))
    optimizer = str(payload.get("optimizer", "sgd")).lower()
    threshold = float(payload.get("threshold", 0.5))

    MODEL = huan_luyen_mo_hinh(
        lr=lr, epochs=epochs, batch_size=24, l2=0.005, patience=35, optimizer=optimizer, seed=42
    )
    return jsonify(_tom_tat_mo_hinh(threshold=threshold))


@app.route("/api/kfold", methods=["POST"])
def api_kfold():
    return jsonify(chay_kfold_cv(k=5, seed=42))


if __name__ == "__main__":
    print("Đang khởi chạy Web Demo MLP tại: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
