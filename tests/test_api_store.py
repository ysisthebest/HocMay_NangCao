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

    cl_res = client.post("/api/patients/BN-TST/clinical", json={"status": "Đã khám", "action_plan": "Tái khám", "note": "OK"})
    assert cl_res.status_code == 200 and cl_res.get_json()["patient"]["status"] == "Đã khám"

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
