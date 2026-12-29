"""
Backend Flask — Hệ thống Sàng lọc Nguy cơ Tim mạch Thực tế (MLP + Kaggle 70K)
Chạy: python app.py  ->  http://127.0.0.1:5000
"""

import csv
import io
import json
import math
import os
from datetime import datetime

import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file

from core.mlp_model import (
    BASE_DIR, RAW_INPUT_NAMES, SAMPLE_CSV_PATH, brier_score, chay_kfold_cv,
    chon_nguong_chi_phi, doc_danh_sach_benh_an, du_doan_1_nguoi,
    huan_luyen_mo_hinh, phan_tich_du_lieu_eda, tinh_chi_so_danh_gia,
)
from core.model_artifact import SCHEMA_VERSION, load_model_artifact, save_model_artifact
from core.patient_store import (
    ESC_LEVELS, ICD10_OPTIONS, NOTE_TEMPLATES, VALID_STATUSES,
    add_screening_record, add_vitals_record, bulk_import_patients, delete_patient,
    get_clinical_record, get_patient, get_patient_history, get_vitals_history,
    init_db, kiem_tra_canh_bao_tuoi, list_patients, phan_tang_nguy_co,
    phan_tich_khuyen_nghi, save_clinical_record, update_patient_clinical, upsert_patient,
)

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True

ARTIFACT_DIR = os.path.join(BASE_DIR, "data", "artifacts")
EXTRA_PATH = os.path.join(ARTIFACT_DIR, "eval_arrays.npz")
KFOLD_CACHE_PATH = os.path.join(ARTIFACT_DIR, "kfold_cache.json")


def _persist_full_model(model, is_retrain=False):
    prev_history = []
    meta_path = os.path.join(ARTIFACT_DIR, "metadata.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                prev_history = json.load(f).get("training_history", [])
        except Exception:
            prev_history = []

    brier = round(brier_score(model["y_test"], model["P_test"]), 4)
    test_m = tinh_chi_so_danh_gia(model["y_test"], model["P_test"], threshold=0.5)
    version = f"v{len(prev_history) + 1}"
    record = {
        "version": version, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "optimizer": model["optimizer"], "lr": float(model["lr"]), "epochs": int(model["epochs"]),
        "best_epoch": int(model["best_epoch"]), "epochs_ran": int(model["epochs_ran"]),
        "accuracy": test_m["accuracy"], "f1": test_m["f1"], "auc": test_m["auc"],
        "brier": brier, "val_threshold": float(model["val_best_threshold"]),
    }
    history = prev_history + [record]
    config = {
        "lr": float(model["lr"]), "epochs": int(model["epochs"]), "optimizer": model["optimizer"],
        "best_epoch": int(model["best_epoch"]), "epochs_ran": int(model["epochs_ran"]),
        "n_raw": int(model["n_raw"]), "n_clean": int(model["n_clean"]), "n_removed": int(model["n_removed"]),
        "n_total": int(model["n_total"]), "n_train": int(model["n_train"]),
        "n_val": int(model["n_val"]), "n_test": int(model["n_test"]), "version": version,
    }
    metrics = {
        **test_m, "brier_score": brier, "grad_check": model["grad_check"],
        "comparison": model["comparison"], "roc_curves": model["roc_curves"],
        "train_losses": model["train_losses"], "val_losses": model["val_losses"],
    }
    save_model_artifact(model, ARTIFACT_DIR, config=config, metrics=metrics, threshold=model["val_best_threshold"], history=history)
    np.savez(EXTRA_PATH, y_val=model["y_val"], P_val=model["P_val"], y_test=model["y_test"], P_test=model["P_test"])

    model["brier_score"] = brier
    model["model_version"] = version
    model["training_history"] = history
    model["loaded_from_artifact"] = not is_retrain
    return model


def _load_or_init_model():
    try:
        loaded = load_model_artifact(ARTIFACT_DIR)
        if loaded and os.path.exists(EXTRA_PATH):
            meta = loaded["metadata"]
            cfg, met = meta.get("config", {}), meta.get("metrics", {})
            if "comparison" in met and "roc_curves" in met and "train_losses" in met:
                with np.load(EXTRA_PATH) as arr:
                    y_val, P_val, y_test, P_test = arr["y_val"], arr["P_val"], arr["y_test"], arr["P_test"]
                return {
                    "W1": loaded["W1"], "b1": loaded["b1"], "W2": loaded["W2"], "b2": loaded["b2"],
                    "W3": loaded["W3"], "b3": loaded["b3"], "mean": loaded["mean"], "std": loaded["std"],
                    "y_val": y_val, "P_val": P_val, "y_test": y_test, "P_test": P_test,
                    "n_raw": cfg["n_raw"], "n_clean": cfg["n_clean"], "n_removed": cfg["n_removed"],
                    "n_total": cfg["n_total"], "n_train": cfg["n_train"], "n_val": cfg["n_val"], "n_test": cfg["n_test"],
                    "lr": cfg["lr"], "epochs": cfg["epochs"], "optimizer": cfg["optimizer"],
                    "best_epoch": cfg["best_epoch"], "epochs_ran": cfg["epochs_ran"],
                    "val_best_threshold": loaded["threshold"],
                    "train_losses": met["train_losses"], "val_losses": met["val_losses"],
                    "grad_check": met["grad_check"], "comparison": met["comparison"], "roc_curves": met["roc_curves"],
                    "brier_score": met.get("brier_score", round(brier_score(y_test, P_test), 4)),
                    "model_version": cfg.get("version", "v1"),
                    "training_history": meta.get("training_history", []),
                    "loaded_from_artifact": True,
                }
    except Exception:
        pass
    model = huan_luyen_mo_hinh(lr=0.005, epochs=80, batch_size=128, l2=0.002, patience=18, optimizer="adam", sample_size=15000, seed=42)
    return _persist_full_model(model, is_retrain=False)


def _load_or_run_kfold():
    if os.path.exists(KFOLD_CACHE_PATH):
        try:
            with open(KFOLD_CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    data = chay_kfold_cv(k=5, sample_size=10000, seed=42)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    with open(KFOLD_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


init_db(seed_if_empty=True)
MODEL = _load_or_init_model()
EDA_DATA = phan_tich_du_lieu_eda()
KFOLD_DATA = _load_or_run_kfold()

SUMMARY_KEYS = (
    "n_raw", "n_clean", "n_removed", "n_total", "n_train", "n_val", "n_test",
    "lr", "epochs", "optimizer", "best_epoch", "epochs_ran",
    "val_best_threshold", "train_losses", "val_losses",
    "grad_check", "comparison", "roc_curves",
    "brier_score", "model_version", "training_history", "loaded_from_artifact",
)


def _doc_so(val, ten, lo, hi):
    try:
        x = float(val)
    except (TypeError, ValueError):
        raise ValueError(f"Trường '{ten}' phải là số hợp lệ.")
    if not math.isfinite(x) or x < lo or x > hi:
        raise ValueError(f"Trường '{ten}' phải nằm trong khoảng [{lo}, {hi}].")
    return x


def _kiem_tra_features(raw):
    if not isinstance(raw, dict):
        raise ValueError("Dữ liệu 'features' không hợp lệ.")
    bounds = {
        "age_years": (18, 100), "gender": (0, 1),
        "height": (120, 220), "weight": (30, 200),
        "ap_hi": (70, 240), "ap_lo": (40, 160),
        "cholesterol": (1, 3), "gluc": (1, 3),
        "smoke": (0, 1), "alco": (0, 1), "active": (0, 1),
    }
    clean = {}
    for k in RAW_INPUT_NAMES:
        if k not in raw:
            raise ValueError(f"Thiếu chỉ số bắt buộc: '{k}'.")
        lo, hi = bounds[k]
        clean[k] = _doc_so(raw[k], k, lo, hi)
    if clean["ap_hi"] <= clean["ap_lo"]:
        raise ValueError("Huyết áp tâm thu (ap_hi) phải lớn hơn huyết áp tâm trương (ap_lo).")
    return clean


def _score_patient(patient, threshold=0.5):
    pred = du_doan_1_nguoi(MODEL, patient["features"], threshold=threshold)
    prob_pct = pred["probability_pct"]
    tier, tier_label = phan_tang_nguy_co(prob_pct, threshold)
    return {
        **patient, "prob": prob_pct, "label": pred["label"], "conclusion": pred["conclusion"],
        "risk_tier": tier, "risk_label": tier_label, "computed": pred["computed"],
        "age_warning": kiem_tra_canh_bao_tuoi(patient["features"]["age_years"]),
        "recommendations": phan_tich_khuyen_nghi(patient["features"]),
        "contributions": pred["contributions"], "threshold": pred["threshold"],
    }


def _tom_tat_mo_hinh(threshold=0.5):
    out = {k: MODEL[k] for k in SUMMARY_KEYS}
    out["metrics"] = tinh_chi_so_danh_gia(MODEL["y_test"], MODEL["P_test"], threshold=threshold)
    out["schema_version"] = SCHEMA_VERSION
    return out


def _tinh_cost_curve(y_val, p_val, cost_fn, cost_fp):
    y_t = y_val.reshape(-1).astype(int)
    p = p_val.reshape(-1).astype(float)
    n = max(1, len(y_t))
    points = []
    for th in np.round(np.arange(0.05, 0.96, 0.05), 2):
        y_p = (p >= th).astype(int)
        fn = int(np.sum((y_t == 1) & (y_p == 0)))
        fp = int(np.sum((y_t == 0) & (y_p == 1)))
        points.append({"threshold": float(th), "cost": round(float((cost_fn * fn + cost_fp * fp) / n), 4), "fn": fn, "fp": fp})
    return points


@app.route("/")
def index():
    scored = [_score_patient(p, threshold=0.5) for p in list_patients()]
    scored.sort(key=lambda r: r["prob"], reverse=True)
    return render_template(
        "index.html", patients=scored, summary=_tom_tat_mo_hinh(0.5),
        eda=EDA_DATA, kfold=KFOLD_DATA, statuses=VALID_STATUSES,
        note_templates=NOTE_TEMPLATES, icd10_options=ICD10_OPTIONS, esc_levels=ESC_LEVELS,
    )


@app.route("/logo.png")
def serve_logo():
    logo_path = os.path.join(BASE_DIR, "data", "logo.png")
    if os.path.exists(logo_path):
        return send_file(logo_path, mimetype="image/png")
    return ("", 404)


@app.route("/download_sample")
def download_sample():
    return send_file(SAMPLE_CSV_PATH, as_attachment=True, download_name="ho_so_kham_mau.csv")


@app.route("/api/patients", methods=["GET"])
def api_list_patients():
    try:
        threshold = _doc_so(request.args.get("threshold", 0.5), "threshold", 0.05, 0.95)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    scored = [_score_patient(p, threshold=threshold) for p in list_patients()]
    scored.sort(key=lambda r: r["prob"], reverse=True)
    return jsonify({"ok": True, "patients": scored})


@app.route("/api/patients", methods=["POST"])
def api_save_patient():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Payload JSON không hợp lệ."}), 400
    try:
        features = _kiem_tra_features(payload.get("features"))
        threshold = _doc_so(payload.get("threshold", 0.5), "threshold", 0.05, 0.95)
        saved = upsert_patient(
            str(payload.get("id", "")).strip(), str(payload.get("name", "")).strip(),
            features, status=payload.get("status"), action_plan=payload.get("action_plan"), note=payload.get("note"),
        )
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    scored = _score_patient(saved, threshold=threshold)
    add_screening_record(scored["id"], scored["prob"], scored["label"], scored["risk_tier"], threshold, MODEL["model_version"])
    return jsonify({"ok": True, "patient": scored, "history": get_patient_history(scored["id"])})


@app.route("/api/patients/<patient_id>", methods=["DELETE"])
def api_delete_patient(patient_id):
    if not delete_patient(patient_id):
        return jsonify({"ok": False, "error": f"Không tìm thấy hồ sơ '{patient_id}'."}), 404
    return jsonify({"ok": True, "deleted_id": patient_id})


@app.route("/api/patients/<patient_id>/clinical", methods=["POST"])
def api_update_clinical(patient_id):
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Payload JSON không hợp lệ."}), 400
    try:
        updated = update_patient_clinical(
            patient_id, str(payload.get("status", "Chờ khám")).strip(),
            str(payload.get("action_plan", "")).strip(), str(payload.get("note", "")).strip(),
        )
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except KeyError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 404
    return jsonify({"ok": True, "patient": updated})


@app.route("/api/patients/<patient_id>/history", methods=["GET"])
def api_patient_history(patient_id):
    return jsonify({
        "ok": True,
        "history": get_patient_history(patient_id),
        "vitals": get_vitals_history(patient_id),
        "clinical_record": get_clinical_record(patient_id),
    })


@app.route("/api/patients/<patient_id>/vitals", methods=["POST"])
def api_add_vitals(patient_id):
    if not get_patient(patient_id):
        return jsonify({"ok": False, "error": f"Không tìm thấy hồ sơ '{patient_id}'."}), 404
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Payload JSON không hợp lệ."}), 400
    try:
        ap_hi = _doc_so(payload.get("ap_hi"), "ap_hi", 70, 260)
        ap_lo = _doc_so(payload.get("ap_lo"), "ap_lo", 40, 170)
        if ap_hi <= ap_lo:
            raise ValueError("Huyết áp tâm thu phải lớn hơn huyết áp tâm trương.")
        weight = _doc_so(payload.get("weight"), "weight", 30, 200)
        height = _doc_so(payload.get("height"), "height", 120, 220)
        opt = lambda k, lo, hi: None if payload.get(k) in (None, "") else _doc_so(payload.get(k), k, lo, hi)
        clean = {
            "ap_hi": ap_hi, "ap_lo": ap_lo, "weight": weight, "height": height,
            "heart_rate": opt("heart_rate", 30, 220),
            "temp": opt("temp", 34.0, 42.5),
            "spo2": opt("spo2", 50, 100),
            "resp_rate": opt("resp_rate", 6, 60),
            "waist": opt("waist", 40, 200),
        }
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    vitals = add_vitals_record(patient_id, clean)
    return jsonify({"ok": True, "vitals": vitals})


@app.route("/api/patients/<patient_id>/record", methods=["POST"])
def api_save_clinical_record(patient_id):
    if not get_patient(patient_id):
        return jsonify({"ok": False, "error": f"Không tìm thấy hồ sơ '{patient_id}'."}), 404
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Payload JSON không hợp lệ."}), 400
    rec = save_clinical_record(patient_id, payload)
    return jsonify({"ok": True, "clinical_record": rec})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Payload JSON không hợp lệ."}), 400
    try:
        threshold = _doc_so(payload.get("threshold", 0.5), "threshold", 0.05, 0.95)
        features = _kiem_tra_features(payload.get("features"))
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    result = du_doan_1_nguoi(MODEL, features, threshold=threshold)
    prob_pct = result["probability_pct"]
    tier, tier_label = phan_tang_nguy_co(prob_pct, threshold)
    result.update({
        "prob": prob_pct, "risk_tier": tier, "risk_label": tier_label,
        "age_warning": kiem_tra_canh_bao_tuoi(features["age_years"]),
        "recommendations": phan_tich_khuyen_nghi(features), "ok": True,
        "model_version": MODEL["model_version"],
        "test_metrics": tinh_chi_so_danh_gia(MODEL["y_test"], MODEL["P_test"], threshold=threshold),
    })
    pid = str(payload.get("patient_id", "")).strip()
    if payload.get("save_history") and pid and get_patient(pid):
        add_screening_record(pid, prob_pct, result["label"], tier, threshold, MODEL["model_version"])
        result["history"] = get_patient_history(pid)
    return jsonify(result)


@app.route("/api/predict_whatif", methods=["POST"])
def api_predict_whatif():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Payload JSON không hợp lệ."}), 400
    try:
        threshold = _doc_so(payload.get("threshold", 0.5), "threshold", 0.05, 0.95)
        base_features = _kiem_tra_features(payload.get("base_features"))
        sim_features = _kiem_tra_features(payload.get("sim_features"))
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    base_res = du_doan_1_nguoi(MODEL, base_features, threshold=threshold)
    sim_res = du_doan_1_nguoi(MODEL, sim_features, threshold=threshold)
    base_prob, sim_prob = base_res["probability_pct"], sim_res["probability_pct"]
    base_tier, base_tier_lbl = phan_tang_nguy_co(base_prob, threshold)
    sim_tier, sim_tier_lbl = phan_tang_nguy_co(sim_prob, threshold)
    return jsonify({
        "ok": True, "base_prob": base_prob, "sim_prob": sim_prob,
        "delta": round(sim_prob - base_prob, 1), "sim_bmi": sim_res["computed"]["bmi"],
        "base_tier": base_tier, "base_tier_label": base_tier_lbl,
        "sim_tier": sim_tier, "sim_tier_label": sim_tier_lbl,
    })


@app.route("/api/predict_csv", methods=["POST"])
def api_predict_csv():
    try:
        threshold = _doc_so(request.form.get("threshold", 0.5), "threshold", 0.05, 0.95)
        file = request.files.get("file")
        if file and file.filename:
            imported = doc_danh_sach_benh_an(file.read().decode("utf-8-sig"))
            if not imported:
                raise ValueError("File CSV trống.")
            for p in imported:
                p["features"] = _kiem_tra_features(p["features"])
            bulk_import_patients(imported)
        else:
            bulk_import_patients(doc_danh_sach_benh_an())

        ranked = [_score_patient(p, threshold=threshold) for p in list_patients()]
        ranked.sort(key=lambda r: r["prob"], reverse=True)
        return jsonify({"ok": True, "total": len(ranked), "high_risk_count": sum(1 for r in ranked if r["label"] == 1), "results": ranked})
    except Exception as exc:
        return jsonify({"ok": False, "error": f"File CSV không hợp lệ: {exc}"}), 400


@app.route("/api/export_csv", methods=["GET"])
def api_export_csv():
    try:
        threshold = _doc_so(request.args.get("threshold", 0.5), "threshold", 0.05, 0.95)
    except ValueError:
        threshold = 0.5
    patients = [_score_patient(p, threshold=threshold) for p in list_patients()]
    patients.sort(key=lambda r: r["prob"], reverse=True)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Mã BN", "Họ tên", "Tuổi", "Giới tính", "BMI", "Huyết áp", "Xác suất (%)", "Ngưỡng θ", "Mức nguy cơ", "Kết luận", "Trạng thái khám", "Hướng xử lý", "Dấu hiệu chính", "Ghi chú bác sĩ"])
    for r in patients:
        f = r["features"]
        writer.writerow([
            r["id"], r["name"], int(f["age_years"]), "Nam" if int(f["gender"]) == 1 else "Nữ",
            r["computed"]["bmi"], f"{int(f['ap_hi'])}/{int(f['ap_lo'])}",
            r["prob"], f"{threshold:.2f}", r["risk_label"], r["conclusion"],
            r["status"], r["action_plan"], "; ".join(it["flag"] for it in r["recommendations"]), r["note"],
        ])
    fname = f"ket_qua_sang_loc_tim_mach_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    return Response(buf.getvalue().encode("utf-8-sig"), mimetype="text/csv; charset=utf-8", headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.route("/api/cost_threshold", methods=["POST"])
def api_cost_threshold():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Payload JSON không hợp lệ."}), 400
    try:
        cost_fn = _doc_so(payload.get("cost_fn", 3.0), "cost_fn", 0.1, 100.0)
        cost_fp = _doc_so(payload.get("cost_fp", 1.0), "cost_fp", 0.1, 100.0)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    res = chon_nguong_chi_phi(MODEL["y_val"], MODEL["P_val"], cost_fn=cost_fn, cost_fp=cost_fp)
    curve = _tinh_cost_curve(MODEL["y_val"], MODEL["P_val"], cost_fn, cost_fp)
    test_m = tinh_chi_so_danh_gia(MODEL["y_test"], MODEL["P_test"], threshold=res["threshold"])
    return jsonify({"ok": True, **res, "curve": curve, "test_metrics": test_m})


@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    global MODEL
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Payload JSON không hợp lệ."}), 400
    try:
        lr = _doc_so(payload.get("lr", 0.005), "lr", 0.0005, 0.5)
        epochs = int(round(_doc_so(payload.get("epochs", 80), "epochs", 15, 200)))
        optimizer = str(payload.get("optimizer", "adam")).lower().strip()
        if optimizer not in ("sgd", "adam"):
            raise ValueError("Optimizer chỉ nhận 'sgd' hoặc 'adam'.")
        threshold = _doc_so(payload.get("threshold", 0.5), "threshold", 0.05, 0.95)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    new_model = huan_luyen_mo_hinh(lr=lr, epochs=epochs, batch_size=128, l2=0.002, patience=18, optimizer=optimizer, sample_size=15000, seed=42)
    MODEL = _persist_full_model(new_model, is_retrain=True)
    out = _tom_tat_mo_hinh(threshold=threshold)
    out["ok"] = True
    return jsonify(out)


@app.route("/api/kfold", methods=["POST"])
def api_kfold():
    global KFOLD_DATA
    KFOLD_DATA = chay_kfold_cv(k=5, sample_size=10000, seed=42)
    with open(KFOLD_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(KFOLD_DATA, f, ensure_ascii=False, indent=2)
    return jsonify(KFOLD_DATA)


if __name__ == "__main__":
    print("Đang khởi chạy hệ thống tại: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
