"""Kiểm thử API Flask và SQLite patient_store."""

import app as app_mod


def test_routes_and_patient_crud():
    client = app_mod.app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/static/style.css").status_code == 200

    res = client.get("/api/patients?threshold=0.5")
    assert res.status_code == 200
    pts = res.get_json()["patients"]
    assert len(pts) >= 10
    f0 = pts[0]["features"]

    # Check age out-of-range warning (A6)
    young_res = client.post("/api/predict", json={"features": {**f0, "age_years": 22}, "threshold": 0.5})
    assert young_res.status_code == 200 and "30 đến 65" in young_res.get_json()["age_warning"]

    # Add + update clinical + history + delete
    add_res = client.post("/api/patients", json={"id": "BN-TST", "name": "Test User", "features": f0, "threshold": 0.5})
    assert add_res.status_code == 200 and len(add_res.get_json()["history"]) >= 1

    cl_res = client.post("/api/patients/BN-TST/clinical", json={"status": "Hoàn tất hồ sơ", "action_plan": "Tái khám", "note": "OK"})
    assert cl_res.status_code == 200 and cl_res.get_json()["patient"]["status"] == "Hoàn tất hồ sơ"

    vt_res = client.post("/api/patients/BN-TST/vitals", json={"ap_hi": 185, "ap_lo": 122, "heart_rate": 115, "temp": 38.2, "spo2": 92, "resp_rate": 24, "weight": 72, "height": 170, "waist": 90})
    assert vt_res.status_code == 200 and len(vt_res.get_json()["vitals"][0]["alerts"]) >= 4

    rec_res = client.post("/api/patients/BN-TST/record", json={"chief_complaint": "Đau ngực", "icd_code": "I10", "esc_risk": "Rất cao", "red_flags": ["Đau ngực cấp"], "followup_date": "2027-01-15"})
    assert rec_res.status_code == 200 and rec_res.get_json()["clinical_record"]["icd_code"] == "I10"
    assert "Đau ngực cấp" in rec_res.get_json()["clinical_record"]["red_flags"]

    hist_res = client.get("/api/patients/BN-TST/history")
    assert hist_res.status_code == 200 and len(hist_res.get_json()["vitals"]) >= 1 and hist_res.get_json()["clinical_record"]["followup_date"] == "2027-01-15"

    assert client.get("/logo.png").status_code in (200, 404)

    wi_res = client.post("/api/predict_whatif", json={"base_features": f0, "sim_features": {**f0, "ap_hi": 120, "ap_lo": 80, "smoke": 0, "active": 1}, "threshold": 0.5})
    assert wi_res.status_code == 200 and "delta" in wi_res.get_json()

    ct_res = client.post("/api/cost_threshold", json={"cost_fn": 3, "cost_fp": 1})
    assert ct_res.status_code == 200 and len(ct_res.get_json()["curve"]) == 19

    csv_res = client.get("/api/export_csv?threshold=0.5")
    assert csv_res.status_code == 200 and csv_res.data.startswith(b"\xef\xbb\xbf")

    bad_res = client.post("/api/predict", json={"features": {**f0, "ap_hi": 80, "ap_lo": 95}, "threshold": 0.5})
    assert bad_res.status_code == 400

    del_res = client.delete("/api/patients/BN-TST")
    assert del_res.status_code == 200
