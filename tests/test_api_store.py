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

    # Check age out-of-range warning
    young_res = client.post("/api/predict", json={"features": {**f0, "age_years": 22}, "threshold": 0.5})
    assert young_res.status_code == 200 and "30 đến 65" in young_res.get_json()["age_warning"]

    # Add + duplicate check + update clinical + history + delete
    add_res = client.post("/api/patients", json={"id": "BN-TST", "name": "Test User", "features": f0, "threshold": 0.5, "is_new": True})
    assert add_res.status_code == 200 and len(add_res.get_json()["history"]) >= 1

    dup_res = client.post("/api/patients", json={"id": "BN-TST", "name": "Test User", "features": f0, "threshold": 0.5, "is_new": True})
    assert dup_res.status_code == 400 and "đã tồn tại" in dup_res.get_json()["error"]

    bad_h = client.post("/api/predict", json={"features": {**f0, "height": 50}, "threshold": 0.5})
    assert bad_h.status_code == 400 and "Chiều cao" in bad_h.get_json()["error"]

    cl_res = client.post("/api/patients/BN-TST/clinical", json={"status": "Đã khám", "action_plan": "Tái khám", "note": "OK"})
    assert cl_res.status_code == 200 and cl_res.get_json()["patient"]["status"] == "Đã khám"

    hist_res = client.get("/api/patients/BN-TST/history")
    assert hist_res.status_code == 200 and len(hist_res.get_json()["history"]) >= 1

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
