import tempfile
import numpy as np

from core.mlp_model import (
    bce_loss, brier_score, chon_nguong_chi_phi, forward,
    kiem_tra_dao_ham, relu, sigmoid, tai_va_chia_du_lieu,
    tinh_chi_so_danh_gia, tinh_dac_trung_day_du, tinh_roc_auc,
)
from core.model_artifact import load_model_artifact, save_model_artifact


def test_feature_engineering_bmi_and_pulse_pressure():
    raw = {
        "age_years": 50, "gender": 1, "height": 170, "weight": 85,
        "ap_hi": 140, "ap_lo": 90, "cholesterol": 2, "gluc": 1,
        "smoke": 0, "alco": 0, "active": 1,
    }
    full = tinh_dac_trung_day_du(raw)
    assert abs(full["bmi"] - 29.41) < 0.05
    assert full["pulse_pressure"] == 50.0


def test_relu_sigmoid_bce():
    assert relu(np.array([-2.0, 0.0, 3.0])).tolist() == [0.0, 0.0, 3.0]
    assert abs(sigmoid(np.array([0.0]))[0] - 0.5) < 1e-6
    assert bce_loss(np.array([[0.0], [1.0]]), np.array([[0.1], [0.9]])) > 0.0


def test_split_and_outlier_cleaning():
    X_tr, y_tr, X_va, y_va, X_te, y_te, mean, std, counts = tai_va_chia_du_lieu(sample_size=2000, seed=42)
    assert counts["n_raw"] == 70000
    assert counts["n_clean"] == 68600
    assert counts["n_removed"] == 1400
    assert len(X_tr) + len(X_va) + len(X_te) == 2000
    assert X_tr.shape[1] == 13


def test_gradient_check_369_params():
    X_tr, y_tr, _, _, _, _, _, _, _ = tai_va_chia_du_lieu(sample_size=500, seed=42)
    rng = np.random.default_rng(42)
    W1 = rng.normal(0.0, np.sqrt(2.0 / 13), (16, 13)); b1 = np.zeros(16)
    W2 = rng.normal(0.0, np.sqrt(2.0 / 16), (8, 16)); b2 = np.zeros(8)
    W3 = rng.normal(0.0, np.sqrt(1.0 / 8), (1, 8)); b3 = np.zeros(1)
    res = kiem_tra_dao_ham(X_tr[:16], y_tr[:16], W1, b1, W2, b2, W3, b3, l2=0.002)
    assert res["passed"] is True
    assert res["checked_params"] == 369


def test_metrics_brier_cost_artifact():
    y = np.array([[0.0], [0.0], [1.0], [1.0]])
    p = np.array([[0.1], [0.3], [0.7], [0.9]])
    m = tinh_chi_so_danh_gia(y, p, 0.5)
    assert m["TP"] == 2 and m["TN"] == 2
    assert tinh_roc_auc(y, p)["auc"] == 1.0
    assert 0.0 <= brier_score(y, p) <= 1.0
    ct = chon_nguong_chi_phi(y, p, cost_fn=3.0, cost_fp=1.0)
    assert 0.05 <= ct["threshold"] <= 0.95

    model = {
        "W1": np.zeros((16, 13)), "b1": np.zeros(16),
        "W2": np.zeros((8, 16)), "b2": np.zeros(8),
        "W3": np.zeros((1, 8)), "b3": np.zeros(1),
        "mean": np.zeros(13), "std": np.ones(13),
    }
    with tempfile.TemporaryDirectory() as tmp:
        save_model_artifact(model, tmp, threshold=0.45)
        loaded = load_model_artifact(tmp)
    assert loaded is not None and loaded["threshold"] == 0.45
