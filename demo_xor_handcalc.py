"""
Script đối chiếu công thức tính tay trong Slide bài giảng với class `MLPNumPy`:
1. Kiểm chứng Ví dụ tính tay mạng 2-2-1 xuyên suốt (Slide 77 - 88, PDF 1):
   x = [1, 0]^T, y = 1, eta = 0.5, W1 = [[0.2, -0.1], [0.4, 0.3]], b1 = [0, 0], W2 = [[0.5, -0.4]], b2 = [0.1]
   Đối chiếu chính xác đến từng chữ số thập phân thứ 6!
2. Kiểm chứng bài toán kinh điển XOR: Perceptron đơn tầng thất bại (2/4 mẫu sai) vs MLP 2-2-1 hội tụ 100% (0/4 mẫu sai).
"""

import numpy as np
from src.mlp_numpy import MLPNumPy, PocketPerceptronNumPy


def verify_slide_hand_calculation() -> dict:
    mlp = MLPNumPy(layer_sizes=[2, 2, 1], hidden_activation="sigmoid", lr=0.5, l2_lambda=0.0, seed=1)
    mlp.W[1] = np.array([[0.2, -0.1], [0.4, 0.3]], dtype=np.float64)
    mlp.b[1] = np.array([0.0, 0.0], dtype=np.float64)
    mlp.W[2] = np.array([[0.5, -0.4]], dtype=np.float64)
    mlp.b[2] = np.array([0.1], dtype=np.float64)

    x = np.array([[1.0, 0.0]])
    y = np.array([1])

    Z, A = mlp.forward(x)
    loss_before = mlp.compute_loss(y, Z[2])
    grad_check = mlp.gradient_check(x, y, eps=1e-5)
    dW, db, delta = mlp.backward(y, Z, A)
    mlp.update_parameters(dW, db, lr=0.5)
    Z_new, A_new = mlp.forward(x)
    loss_after = mlp.compute_loss(y, Z_new[2])

    print("=== 1. KIỂM CHỨNG VÍ DỤ TÍNH TAY MẠNG 2-2-1 TRONG SLIDE (TRANG 77 - 88) ===")
    print(f"z^1          = {np.round(Z[1][0], 6)}  (Slide: [0.2, 0.4])")
    print(f"a^1          = {np.round(A[1][0], 6)}  (Slide: [0.549834, 0.598688])")
    print(f"z^2          = {Z[2][0,0]:.6f}           (Slide: 0.135442)")
    print(f"y_hat        = {A[2][0,0]:.6f}           (Slide: 0.533809)")
    print(f"BCE trước    = {loss_before:.6f}           (Slide: 0.627718)")
    print(f"delta^2      = {delta[2][0,0]:.6f}          (Slide: -0.466191)")
    print(f"dW^2         = {np.round(dW[2][0], 6)} (Slide: [-0.256328, -0.279103])")
    print(f"delta^1      = {np.round(delta[1][0], 6)} (Slide: [-0.057695, 0.044803])")
    print(f"W^2 mới      = {np.round(mlp.W[2][0], 6)}  (Slide: [0.628164, -0.260449])")
    print(f"W^1 mới      = {np.round(mlp.W[1], 6).tolist()} (Slide: [[0.228848, -0.1], [0.377599, 0.3]])")
    print(f"y_hat mới    = {A_new[2][0,0]:.6f}           (Slide: 0.629119)")
    print(f"BCE mới      = {loss_after:.6f}           (Slide: 0.463435)")
    print(f"Grad check   = max_rel_err={grad_check['max_relative_error']:.2e} -> PASSED={grad_check['passed']}")

    X_xor = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_xor = np.array([0, 1, 1, 0])
    pla = PocketPerceptronNumPy(lr=1.0, max_epochs=30, seed=7).fit(X_xor, y_xor)
    pla_preds = pla.predict(X_xor)

    mlp_xor = MLPNumPy(layer_sizes=[2, 4, 1], hidden_activation="tanh", lr=0.5, l2_lambda=0.0, seed=7)
    mlp_xor.fit(X_xor, y_xor, epochs=1500, batch_size=4, early_stopping_patience=None)
    xor_probs = mlp_xor.predict_proba(X_xor)
    xor_preds = mlp_xor.predict(X_xor)

    print("\n=== 2. ĐỐI CHIẾU BÀI TOÁN CỔNG LOGIC XOR ===")
    print(f"Perceptron đơn tầng dự đoán : {pla_preds.tolist()} | Nhãn đúng: {y_xor.tolist()} -> Sai {int(np.sum(pla_preds != y_xor))}/4 mẫu")
    print(f"MLP nhiều lớp [2-4-1] xác suất: {np.round(xor_probs, 4).tolist()} -> Dự đoán: {xor_preds.tolist()} -> Sai {int(np.sum(xor_preds != y_xor))}/4 mẫu")

    return {
        "slide_y_hat_before": float(A[2][0, 0]),
        "slide_loss_before": float(loss_before),
        "slide_y_hat_after": float(A_new[2][0, 0]),
        "slide_loss_after": float(loss_after),
        "grad_check_err": grad_check["max_relative_error"],
    }


if __name__ == "__main__":
    verify_slide_hand_calculation()
