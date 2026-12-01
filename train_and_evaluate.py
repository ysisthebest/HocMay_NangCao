"""
Script chính chạy toàn bộ quy trình thực nghiệm cho đề tài:
"XÂY DỰNG MÔ HÌNH MẠNG NƠ-RON PERCEPTRON NHIỀU LỚP (MLP) TRONG BÀI TOÁN DỰ ĐOÁN BỆNH TIM"

Toàn bộ thuật toán (Tiền xử lý, Baseline Perceptron, Mạng MLP, Backpropagation, Đánh giá)
đều tự cài đặt 100% bằng Python & NumPy thuần (không dùng thư viện học máy).
Chỉ sử dụng `matplotlib` để vẽ các sơ đồ và biểu đồ trực quan phục vụ Báo cáo & Web Demo.
"""

import json
import os
from typing import Dict, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

from src.preprocessing import (
    FEATURE_NAMES,
    FEATURE_METADATA,
    TabularPreprocessorNumPy,
    load_heart_csv,
    stratified_train_val_test_split,
)
from src.mlp_numpy import MLPNumPy, PocketPerceptronNumPy
from src.metrics import (
    compute_roc_curve_and_auc,
    evaluate_binary_predictions,
    sweep_thresholds,
)

# Thiết lập font tiếng Việt rõ nét trên Windows (Arial / Segoe UI / DejaVu Sans)
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE_DIR, "data", "heart_disease_cleveland.csv")
CHARTS_DIR = os.path.join(BASE_DIR, "assets", "charts")
MODELS_DIR = os.path.join(BASE_DIR, "models")


def draw_mlp_architecture_diagram(save_path: str) -> None:
    """Vẽ sơ đồ kiến trúc mạng MLP 13 -> 16 -> 8 -> 1 kèm chú thích toán học."""
    fig, ax = plt.subplots(figsize=(12, 6.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    ax.text(
        6.0, 6.65,
        "SƠ ĐỒ KIẾN TRÚC MẠNG MLP DỰ ĐOÁN BỆNH TIM (13 → 16 → 8 → 1)",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#0f2942"
    )
    ax.text(
        6.0, 6.28,
        "Tổng số lớp có tham số: 3 lớp  |  Tổng số tham số học được: 224 + 136 + 9 = 369 tham số",
        ha="center", va="center", fontsize=10.5, color="#3b5978"
    )

    layer_x = [1.5, 4.7, 7.8, 10.5]
    # Số nút vẽ đại diện (có dấu ... ở giữa cho các lớp nhiều nút)
    input_labels = ["x₁ (age)", "x₂ (sex)", "x₃ (cp)", "x₄ (trestbps)", "...", "x₁₂ (ca)", "x₁₃ (thal)"]
    h1_labels = ["h₁⁽¹⁾", "h₂⁽¹⁾", "h₃⁽¹⁾", "...", "h₁₅⁽¹⁾", "h₁₆⁽¹⁾"]
    h2_labels = ["h₁⁽²⁾", "h₂⁽²⁾", "...", "h₇⁽²⁾", "h₈⁽²⁾"]
    out_labels = ["ŷ = p"]

    def get_y_positions(n_items: int, y_min: float = 1.15, y_max: float = 5.45):
        if n_items == 1:
            return [0.5 * (y_min + y_max)]
        return list(np.linspace(y_max, y_min, n_items))

    pos_in = get_y_positions(len(input_labels))
    pos_h1 = get_y_positions(len(h1_labels), 1.35, 5.25)
    pos_h2 = get_y_positions(len(h2_labels), 1.65, 4.95)
    pos_out = get_y_positions(len(out_labels))

    all_layers = [
        (layer_x[0], pos_in, input_labels, "#dbeafe", "#1d4ed8", "Lớp đầu vào\n(13 đặc trưng chuẩn hóa)"),
        (layer_x[1], pos_h1, h1_labels, "#dcfce7", "#15803d", "Lớp ẩn 1\n(16 nơ-ron • ReLU)"),
        (layer_x[2], pos_h2, h2_labels, "#fef3c7", "#b45309", "Lớp ẩn 2\n(8 nơ-ron • ReLU)"),
        (layer_x[3], pos_out, out_labels, "#fee2e2", "#b91c1c", "Lớp đầu ra\n(1 nơ-ron • Sigmoid)"),
    ]

    # Vẽ các kết nối giữa các lớp
    for idx in range(len(all_layers) - 1):
        x1, ys1, lbl1, _, _, _ = all_layers[idx]
        x2, ys2, lbl2, _, _, _ = all_layers[idx + 1]
        for y1, t1 in zip(ys1, lbl1):
            if t1 == "...":
                continue
            for y2, t2 in zip(ys2, lbl2):
                if t2 == "...":
                    continue
                ax.plot([x1 + 0.30, x2 - 0.30], [y1, y2], color="#94a3b8", lw=0.7, alpha=0.55, zorder=1)

    # Vẽ các nơ-ron
    for x_coord, y_list, labels, face_c, edge_c, bottom_title in all_layers:
        for y_coord, text in zip(y_list, labels):
            if text == "...":
                ax.text(x_coord, y_coord, "• • •", ha="center", va="center", fontsize=11, fontweight="bold", color="#475569", rotation=90)
            else:
                circle = Circle((x_coord, y_coord), 0.29, facecolor=face_c, edgecolor=edge_c, lw=1.6, zorder=3)
                ax.add_patch(circle)
                fontsize = 6.8 if len(text) > 10 else (8.0 if len(text) > 5 else 9.5)
                ax.text(x_coord, y_coord, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", color="#0f172a", zorder=4)
        ax.text(x_coord, 0.48, bottom_title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=edge_c)

    # Hộp chú thích ma trận trọng số giữa các lớp
    weight_boxes = [
        (3.1, 5.68, "W⁽¹⁾: 16×13, b⁽¹⁾: 16×1\nz⁽¹⁾ = W⁽¹⁾x + b⁽¹⁾"),
        (6.25, 5.68, "W⁽²⁾: 8×16, b⁽²⁾: 8×1\nz⁽²⁾ = W⁽²⁾a⁽¹⁾ + b⁽²⁾"),
        (9.15, 5.68, "W⁽³⁾: 1×8, b⁽³⁾: 1×1\nŷ = σ(W⁽³⁾a⁽²⁾ + b⁽³⁾)"),
    ]
    for bx, by, btxt in weight_boxes:
        box = FancyBboxPatch(
            (bx - 1.15, by - 0.34), 2.30, 0.68,
            boxstyle="round,pad=0.06,rounding_size=0.1",
            facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.1, zorder=5
        )
        ax.add_patch(box)
        ax.text(bx, by, btxt, ha="center", va="center", fontsize=8.5, color="#1e293b", zorder=6)

    ax.annotate(
        "ŷ ≥ θ → Có nguy cơ bệnh tim (1)\nŷ < θ → Không bệnh (0)",
        xy=(10.82, 3.30), xytext=(11.35, 4.35),
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff1f2", edgecolor="#fda4af"),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4),
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def draw_data_distribution(X_filled: np.ndarray, y: np.ndarray, save_path: str) -> None:
    """Biểu đồ phân bố lớp nhãn và tương quan Pearson của 13 đặc trưng với bệnh tim."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1, 1.65]})

    counts = [int(np.sum(y == 0)), int(np.sum(y == 1))]
    labels = ["Không bệnh (y = 0)", "Có bệnh tim (y = 1)"]
    colors = ["#2563eb", "#dc2626"]
    bars = ax1.bar(labels, counts, color=colors, width=0.52, edgecolor="#1e293b", linewidth=1.0)
    for bar, cnt in zip(bars, counts):
        pct = cnt / len(y) * 100
        ax1.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
            f"{cnt} ca ({pct:.1f}%)", ha="center", va="bottom", fontweight="bold", fontsize=10
        )
    ax1.set_ylim(0, max(counts) * 1.18)
    ax1.set_ylabel("Số lượng bệnh nhân")
    ax1.set_title("Phân bố nhãn trên tập UCI Cleveland (N = 303)", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Tương quan từng đặc trưng với nhãn y
    corrs = []
    for j in range(X_filled.shape[1]):
        xj = X_filled[:, j]
        c = np.corrcoef(xj, y)[0, 1]
        corrs.append(float(c))
    order = np.argsort(np.abs(corrs))
    sorted_names = [FEATURE_NAMES[i] for i in order]
    sorted_corrs = [corrs[i] for i in order]
    bar_colors = ["#dc2626" if v >= 0 else "#0284c7" for v in sorted_corrs]

    ax2.barh(sorted_names, sorted_corrs, color=bar_colors, edgecolor="#1e293b", height=0.68)
    ax2.axvline(0, color="#334155", lw=1.0)
    ax2.set_xlim(-0.55, 0.62)
    ax2.set_xlabel("Hệ số tương quan tuyến tính Pearson với nhãn Bệnh tim (r)")
    ax2.set_title("Mức độ tương quan đơn biến của 13 chỉ số lâm sàng", fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for idx_b, val in enumerate(sorted_corrs):
        offset = 0.015 if val >= 0 else -0.015
        ha = "left" if val >= 0 else "right"
        ax2.text(val + offset, idx_b, f"{val:+.2f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_learning_curves(
    mlp_es: MLPNumPy,
    mlp_overfit: MLPNumPy,
    save_path: str,
) -> None:
    """Vẽ đường cong học tập (Loss & Accuracy) và minh họa Early Stopping chống Overfitting."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    ep_full = np.arange(1, len(mlp_overfit.history["train_loss"]) + 1)
    ax1.plot(ep_full, mlp_overfit.history["train_loss"], label="Train Loss (không dừng sớm)", color="#2563eb", lw=2.0)
    ax1.plot(ep_full, mlp_overfit.history["val_loss"], label="Validation Loss", color="#dc2626", lw=2.0)
    best_ep = int(np.argmin(mlp_overfit.history["val_loss"]) + 1)
    best_val = float(np.min(mlp_overfit.history["val_loss"]))
    ax1.axvline(best_ep, color="#16a34a", linestyle="--", lw=1.8, label=f"Checkpoint tối ưu (Epoch {best_ep})")
    ax1.scatter([best_ep], [best_val], color="#16a34a", s=70, zorder=5)
    ax1.annotate(
        f"Early Stopping\nVal Loss = {best_val:.4f}",
        xy=(best_ep, best_val),
        xytext=(best_ep + 35, best_val + 0.14),
        fontsize=9, fontweight="bold", color="#15803d",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f0fdf4", edgecolor="#86efac"),
        arrowprops=dict(arrowstyle="->", color="#16a34a", lw=1.3),
    )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Binary Cross-Entropy Loss")
    ax1.set_title("Đường cong Loss & Phát hiện Overfitting (Slide 71)", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.8)
    ax1.grid(True, linestyle="--", alpha=0.35)

    ep_es = np.arange(1, len(mlp_es.history["train_acc"]) + 1)
    ax2.plot(ep_es, np.array(mlp_es.history["train_acc"]) * 100, label="Train Accuracy (%)", color="#2563eb", lw=2.0)
    ax2.plot(ep_es, np.array(mlp_es.history["val_acc"]) * 100, label="Validation Accuracy (%)", color="#ea580c", lw=2.0)
    ax2.axvline(mlp_es.best_epoch, color="#16a34a", linestyle="--", lw=1.8, label=f"Best Checkpoint (Epoch {mlp_es.best_epoch})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Độ chính xác (%)")
    ax2.set_ylim(50, 100)
    ax2.set_title("Độ chính xác Train / Validation trong quá trình học", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.8)
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_lr_and_activation_study(lr_histories: dict, act_histories: dict, save_path: str) -> None:
    """Khảo sát Learning Rate (Slide 45) và Hàm kích hoạt lớp ẩn (Slide 14-16, 46)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    lr_styles = [
        ("0.001", "η = 0.001 (Quá nhỏ - học chậm)", "#64748b", "--"),
        ("0.02", "η = 0.02 (Phù hợp - hội tụ mượt)", "#16a34a", "-"),
        ("0.6", "η = 0.60 (Quá lớn - dao động mạnh)", "#dc2626", "-"),
    ]
    for key, label, col, ls in lr_styles:
        vals = lr_histories[key]
        ax1.plot(range(1, len(vals) + 1), vals, label=label, color=col, linestyle=ls, lw=1.9)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train BCE Loss")
    ax1.set_title("Ảnh hưởng của Tốc độ học η tới sự hội tụ (Slide 45)", fontweight="bold")
    ax1.legend(fontsize=8.8)
    ax1.grid(True, linestyle="--", alpha=0.35)

    act_styles = [
        ("relu", "ReLU lớp ẩn (hội tụ nhanh, tránh tắt gradient)", "#2563eb"),
        ("tanh", "Tanh lớp ẩn (đối xứng qua 0)", "#d97706"),
        ("sigmoid", "Sigmoid lớp ẩn (dễ bão hòa, học chậm hơn)", "#9333ea"),
    ]
    for key, label, col in act_styles:
        vals = act_histories[key]
        ax2.plot(range(1, len(vals) + 1), vals, label=label, color=col, lw=2.0)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation BCE Loss")
    ax2.set_title("So sánh Hàm kích hoạt Lớp ẩn trên tập Validation", fontweight="bold")
    ax2.legend(fontsize=8.8)
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_confusion_matrices(eval_05: dict, eval_opt: dict, save_path: str) -> None:
    """Vẽ đối chiếu 2 Ma trận nhầm lẫn trên tập Test: ngưỡng 0.50 vs ngưỡng y tế tối ưu."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    configs = [
        (axes[0], eval_05, f"Ngưỡng mặc định θ = {eval_05['threshold']:.2f}\n(Recall = {eval_05['recall']*100:.1f}%, FN = {eval_05['FN']} ca bỏ sót)"),
        (axes[1], eval_opt, f"Ngưỡng sàng lọc y tế θ = {eval_opt['threshold']:.2f}\n(Recall = {eval_opt['recall']*100:.1f}%, FN = {eval_opt['FN']} ca bỏ sót)"),
    ]

    for ax, ev, title in configs:
        mat = np.array([[ev["TN"], ev["FP"]], [ev["FN"], ev["TP"]]])
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(25, mat.max()))
        cell_names = [["TN (Đúng âm)", "FP (Báo nhầm)"], ["FN (Bỏ sót bệnh!)", "TP (Đúng bệnh)"]]
        for r in range(2):
            for c in range(2):
                val = mat[r, c]
                txt_color = "white" if val > mat.max() * 0.58 else "#0f172a"
                if r == 1 and c == 0:
                    txt_color = "#b91c1c" if val <= mat.max() * 0.58 else "white"
                ax.text(
                    c, r, f"{val}\n{cell_names[r][c]}",
                    ha="center", va="center", fontsize=10.5, fontweight="bold", color=txt_color
                )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Dự đoán: Khỏe (0)", "Dự đoán: Bệnh (1)"], fontweight="bold")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Thực tế: Khỏe (0)", "Thực tế: Bệnh (1)"], fontweight="bold")
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)

    plt.suptitle("So sánh Confusion Matrix trên tập Test theo Ngưỡng quyết định (Slide 58-64)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_roc_and_threshold_sweep(roc_dict: dict, sweep_list: list, opt_thr: float, save_path: str) -> None:
    """Vẽ đường cong ROC đa mô hình và đồ thị đánh đổi Precision-Recall-Chi phí theo ngưỡng."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))

    for name, rdata, col, ls in roc_dict:
        ax1.plot(rdata["fpr"], rdata["tpr"], label=f"{name} (AUC = {rdata['auc']:.3f})", color=col, linestyle=ls, lw=2.1)
    ax1.plot([0, 1], [0, 1], color="#94a3b8", linestyle=":", lw=1.5, label="Ngẫu nhiên (AUC = 0.500)")
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Recall / Độ nhạy)")
    ax1.set_title("Đường cong ROC trên tập Kiểm thử (Test)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.8)
    ax1.grid(True, linestyle="--", alpha=0.35)

    thrs = [d["threshold"] for d in sweep_list]
    recalls = [d["recall"] * 100 for d in sweep_list]
    precs = [d["precision"] * 100 for d in sweep_list]
    f1s = [d["f1"] * 100 for d in sweep_list]
    costs = [d["medical_cost"] for d in sweep_list]

    ax2.plot(thrs, recalls, "o-", label="Recall - Độ nhạy (%)", color="#dc2626", lw=2.0, markersize=4)
    ax2.plot(thrs, precs, "s-", label="Precision - Độ chuẩn xác (%)", color="#2563eb", lw=1.8, markersize=4)
    ax2.plot(thrs, f1s, "^-", label="F1-Score (%)", color="#16a34a", lw=1.8, markersize=4)
    ax2.axvline(opt_thr, color="#b45309", linestyle="--", lw=1.8, label=f"Ngưỡng y tế chọn θ = {opt_thr:.2f}")

    ax2_cost = ax2.twinx()
    ax2_cost.plot(thrs, costs, "d--", color="#7c3aed", lw=1.6, markersize=4, label="Chi phí (10·FN + 1·FP)")
    ax2_cost.set_ylabel("Tổng chi phí sai lầm y tế (10·FN + 1·FP)", color="#7c3aed")
    ax2_cost.tick_params(axis="y", labelcolor="#7c3aed")

    ax2.set_xlabel("Ngưỡng phân loại θ (Threshold)")
    ax2.set_ylabel("Chỉ số hiệu năng (%)")
    ax2.set_ylim(45, 103)
    ax2.set_title("Phân tích chọn Ngưỡng cảnh báo Bệnh tim (Slide 62)", fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.3)
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_baseline_comparison(comparison_rows: list, save_path: str) -> None:
    """Biểu đồ so sánh các mô hình Baseline tự code với MLP 2 lớp ẩn."""
    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    names = [r["short_name"] for r in comparison_rows]
    acc = [r["accuracy"] * 100 for r in comparison_rows]
    rec = [r["recall"] * 100 for r in comparison_rows]
    f1 = [r["f1"] * 100 for r in comparison_rows]

    x = np.arange(len(names))
    w = 0.25
    b1 = ax.bar(x - w, acc, width=w, label="Accuracy (%)", color="#3b82f6", edgecolor="#1e293b")
    b2 = ax.bar(x, rec, width=w, label="Recall - Phát hiện bệnh (%)", color="#ef4444", edgecolor="#1e293b")
    b3 = ax.bar(x + w, f1, width=w, label="F1-Score (%)", color="#10b981", edgecolor="#1e293b")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontweight="bold", fontsize=9.2)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Điểm số (%)")
    ax.set_title("So sánh Mô hình MLP đề xuất với các Baseline tự cài đặt trên tập Test", fontweight="bold")
    ax.legend(loc="upper left", ncol=3, fontsize=9.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def compute_and_draw_feature_importance(mlp: MLPNumPy, X_all_norm: np.ndarray, save_path: str) -> List[Dict]:
    """
    Tính độ nhạy trung bình của đầu ra dự đoán theo từng đặc trưng đầu vào bằng đạo hàm chuỗi:
        Importance_j = mean_i | d(y_hat_i) / d(x_{i,j}) |
    Minh họa khả năng giải thích mô hình (Explainable AI - Slide 27, Bài 1).
    """
    Z, A = mlp.forward(X_all_norm)
    # Đạo hàm của p = A[L] theo Z[L] là p * (1 - p)
    d_out = A[mlp.num_layers] * (1.0 - A[mlp.num_layers])
    delta_curr = d_out
    for l in range(mlp.num_layers, 1, -1):
        _, act_prime = mlp._get_activation(l - 1)
        delta_curr = (delta_curr @ mlp.W[l]) * act_prime(Z[l - 1], A[l - 1])
    grad_input = delta_curr @ mlp.W[1]  # Kích thước (N, 13)

    mean_abs_grad = np.mean(np.abs(grad_input), axis=0)
    norm_imp = mean_abs_grad / np.sum(mean_abs_grad) * 100.0

    order = np.argsort(norm_imp)
    fig, ax = plt.subplots(figsize=(10.2, 4.9))
    sorted_labels = [f"{FEATURE_NAMES[i]} ({FEATURE_METADATA[i]['name'].split('(')[0].strip()})" for i in order]
    sorted_vals = [float(norm_imp[i]) for i in order]

    bars = ax.barh(sorted_labels, sorted_vals, color="#0f766e", edgecolor="#134e4a", height=0.68)
    for bar, v in zip(bars, sorted_vals):
        ax.text(v + 0.25, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.8, fontweight="bold")

    ax.set_xlim(0, max(sorted_vals) * 1.18)
    ax.set_xlabel("Tỷ trọng ảnh hưởng trung bình |∂ŷ / ∂xⱼ| (%)")
    ax.set_title("Mức độ đóng góp của 13 chỉ số lâm sàng trong mạng MLP (Gradient Sensitivity)", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    ranking = []
    for idx in np.argsort(norm_imp)[::-1]:
        ranking.append({
            "feature": FEATURE_NAMES[idx],
            "vi_name": FEATURE_METADATA[idx]["name"],
            "importance_pct": float(norm_imp[idx]),
        })
    return ranking


def run_all_experiments() -> dict:
    os.makedirs(CHARTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("1. Đang đọc và chia tập dữ liệu UCI Cleveland Heart Disease (70% / 15% / 15%)...")
    X_raw, y_all, data_info = load_heart_csv(DATA_CSV)
    splits = stratified_train_val_test_split(X_raw, y_all, train_ratio=0.70, val_ratio=0.15, seed=42)

    # Tiền xử lý KHÔNG rò rỉ dữ liệu: chỉ fit trên Train!
    prep = TabularPreprocessorNumPy().fit(splits["X_train_raw"])
    X_train = prep.transform(splits["X_train_raw"])
    X_val = prep.transform(splits["X_val_raw"])
    X_test = prep.transform(splits["X_test_raw"])
    y_train, y_val, y_test = splits["y_train"], splits["y_val"], splits["y_test"]
    X_all_filled = prep.impute_only(X_raw)
    X_all_norm = prep.transform(X_raw)

    print(f"   Train: {len(y_train)} mẫu | Val: {len(y_val)} mẫu | Test: {len(y_test)} mẫu")

    # 2. Kiểm tra đạo hàm bằng sai phân hữu hạn trên kiến trúc 13-16-8-1
    print("2. Đang thực hiện Gradient Checking (sai phân hữu hạn eps = 1e-5)...")
    mlp_check = MLPNumPy(layer_sizes=[13, 16, 8, 1], hidden_activation="relu", lr=0.02, l2_lambda=0.002, seed=42)
    grad_check_res = mlp_check.gradient_check(X_train[:8], y_train[:8], eps=1e-5)
    print(f"   Sai số tương đối lớn nhất: {grad_check_res['max_relative_error']:.3e} -> ĐẠT: {grad_check_res['passed']}")

    # 3. Huấn luyện mô hình MLP chính [13 -> 16 -> 8 -> 1] với Early Stopping
    print("3. Đang huấn luyện mạng MLP chính [13 -> 16 -> 8 -> 1] (ReLU + Sigmoid + Early Stopping)...")
    main_mlp = MLPNumPy(layer_sizes=[13, 16, 8, 1], hidden_activation="relu", lr=0.02, l2_lambda=0.008, seed=21)
    main_mlp.fit(X_train, y_train, X_val, y_val, epochs=350, batch_size=24, early_stopping_patience=45)

    # Bản chạy dài không dừng sớm và không L2 để minh họa hiện tượng Overfitting trên biểu đồ
    mlp_overfit_demo = MLPNumPy(layer_sizes=[13, 32, 16, 1], hidden_activation="relu", lr=0.03, l2_lambda=0.0, seed=42)
    mlp_overfit_demo.fit(X_train, y_train, X_val, y_val, epochs=320, batch_size=16, early_stopping_patience=None)

    # 4. Huấn luyện các mô hình Baseline tự code bằng NumPy thuần để đối chiếu
    print("4. Đang huấn luyện các mô hình Baseline bằng NumPy thuần...")
    # Baseline 0: Majority Class (luôn dự đoán 0 - Không bệnh)
    maj_probs_test = np.zeros_like(y_test, dtype=np.float64)
    eval_majority = evaluate_binary_predictions(y_test, maj_probs_test, threshold=0.5)

    # Baseline 1: Perceptron đơn tầng (Pocket PLA)
    pocket_pla = PocketPerceptronNumPy(lr=0.05, max_epochs=250, seed=42).fit(X_train, y_train)
    pla_probs_test = pocket_pla.predict_proba(X_test)
    eval_pla = evaluate_binary_predictions(y_test, pla_probs_test, threshold=0.5)

    # Baseline 2: Nơ-ron đơn Sigmoid + BCE [13 -> 1] (không có lớp ẩn)
    single_sigmoid = MLPNumPy(layer_sizes=[13, 1], hidden_activation="sigmoid", lr=0.02, l2_lambda=0.008, seed=21)
    single_sigmoid.fit(X_train, y_train, X_val, y_val, epochs=350, batch_size=24, early_stopping_patience=45)
    eval_single_sig = evaluate_binary_predictions(y_test, single_sigmoid.predict_proba(X_test), threshold=0.5)

    # Mô hình MLP 1 lớp ẩn [13 -> 8 -> 1]
    mlp_1hidden = MLPNumPy(layer_sizes=[13, 8, 1], hidden_activation="relu", lr=0.02, l2_lambda=0.008, seed=21)
    mlp_1hidden.fit(X_train, y_train, X_val, y_val, epochs=350, batch_size=24, early_stopping_patience=45)
    eval_1hidden = evaluate_binary_predictions(y_test, mlp_1hidden.predict_proba(X_test), threshold=0.5)

    # Đánh giá MLP chính trên Train / Val / Test tại ngưỡng 0.50
    val_probs = main_mlp.predict_proba(X_val)
    test_probs = main_mlp.predict_proba(X_test)
    train_probs = main_mlp.predict_proba(X_train)

    eval_train_05 = evaluate_binary_predictions(y_train, train_probs, threshold=0.5)
    eval_val_05 = evaluate_binary_predictions(y_val, val_probs, threshold=0.5)
    eval_test_05 = evaluate_binary_predictions(y_test, test_probs, threshold=0.5)

    # 5. Tối ưu ngưỡng sàng lọc y tế nhạy cao trên tập Validation (Slide 61-62: ưu tiên giảm FN bỏ sót bệnh)
    val_sweep = sweep_thresholds(y_val, val_probs, thresholds=[0.25, 0.30, 0.35, 0.40, 0.45], cost_fn=10.0, cost_fp=1.0)
    best_val_thr_entry = min(val_sweep, key=lambda d: (d["medical_cost"], -d["recall"], -d["f1"]))
    optimal_medical_threshold = float(best_val_thr_entry["threshold"])

    eval_test_opt = evaluate_binary_predictions(y_test, test_probs, threshold=optimal_medical_threshold, cost_fn=10.0, cost_fp=1.0)
    eval_test_05 = evaluate_binary_predictions(y_test, test_probs, threshold=0.5, cost_fn=10.0, cost_fp=1.0)
    test_sweep = sweep_thresholds(y_test, test_probs, thresholds=[round(t, 2) for t in np.arange(0.20, 0.81, 0.05)], cost_fn=10.0, cost_fp=1.0)

    # 6. Khảo sát đa Seed (5 seed ngẫu nhiên) để chứng minh tính ổn định (Slide 50)
    print("5. Đang chạy kiểm chứng độ ổn định qua 5 seed ngẫu nhiên...")
    seeds = [7, 21, 42, 84, 123]
    multi_seed_results = []
    for s in seeds:
        m_s = MLPNumPy(layer_sizes=[13, 16, 8, 1], hidden_activation="relu", lr=0.02, l2_lambda=0.008, seed=s)
        m_s.fit(X_train, y_train, X_val, y_val, epochs=350, batch_size=24, early_stopping_patience=45)
        ev_s = evaluate_binary_predictions(y_test, m_s.predict_proba(X_test), threshold=0.5)
        multi_seed_results.append({
            "seed": s,
            "best_epoch": m_s.best_epoch,
            "val_loss": float(m_s.best_val_loss),
            "test_accuracy": ev_s["accuracy"],
            "test_recall": ev_s["recall"],
            "test_f1": ev_s["f1"],
            "test_auc": ev_s["roc_auc"],
        })

    # 7. Khảo sát Learning Rate & Activation cho biểu đồ thực nghiệm
    lr_histories = {}
    for lr_val, key in [(0.001, "0.001"), (0.02, "0.02"), (0.60, "0.6")]:
        m_lr = MLPNumPy(layer_sizes=[13, 16, 8, 1], hidden_activation="relu", lr=lr_val, l2_lambda=0.001, seed=42)
        m_lr.fit(X_train, y_train, epochs=120, batch_size=24, early_stopping_patience=None)
        lr_histories[key] = [float(x) for x in m_lr.history["train_loss"]]

    act_histories = {}
    for act_name in ("relu", "tanh", "sigmoid"):
        m_act = MLPNumPy(layer_sizes=[13, 16, 8, 1], hidden_activation=act_name, lr=0.02, l2_lambda=0.002, seed=42)
        m_act.fit(X_train, y_train, X_val, y_val, epochs=150, batch_size=24, early_stopping_patience=None)
        act_histories[act_name] = [float(x) for x in m_act.history["val_loss"]]

    # 8. Phân tích lỗi chi tiết trên tập Test (Error Analysis - Slide 72)
    test_raw_imputed = prep.impute_only(splits["X_test_raw"])
    preds_05 = (test_probs >= 0.50).astype(int)
    preds_opt = (test_probs >= optimal_medical_threshold).astype(int)

    misclassified_cases = []
    for local_i in range(len(y_test)):
        if preds_05[local_i] != y_test[local_i]:
            orig_row_id = int(splits["test_idx"][local_i])
            err_type = "False Negative (Bỏ sót bệnh)" if y_test[local_i] == 1 else "False Positive (Báo nhầm bệnh)"
            feat_dict = {FEATURE_NAMES[j]: float(test_raw_imputed[local_i, j]) for j in range(13)}
            misclassified_cases.append({
                "dataset_row_index": orig_row_id + 1,
                "y_true": int(y_test[local_i]),
                "prob": float(test_probs[local_i]),
                "pred_at_05": int(preds_05[local_i]),
                "pred_at_opt": int(preds_opt[local_i]),
                "rescued_by_opt_threshold": bool(preds_opt[local_i] == y_test[local_i]),
                "error_type": err_type,
                "features": feat_dict,
            })

    # Chọn 4 hồ sơ mẫu tiêu biểu phục vụ nút chọn nhanh trên Web App Demo
    sample_patients = []
    for idx_orig, title in [
        (0, "Ca mẫu 1: Nam 63 tuổi, đau ngực điển hình (Thực tế: Không bệnh)"),
        (1, "Ca mẫu 2: Nam 67 tuổi, hẹp 3 mạch vành, không triệu chứng đau (Thực tế: Có bệnh nặng)"),
        (2, "Ca mẫu 3: Nam 67 tuổi, ST chênh 2.6mm, khiếm khuyết Thal=7 (Thực tế: Có bệnh)"),
        (4, "Ca mẫu 4: Nữ 41 tuổi, chỉ số tim mạch ổn định (Thực tế: Khỏe mạnh)"),
    ]:
        row_imputed = X_all_filled[idx_orig]
        row_norm = X_all_norm[idx_orig]
        prob_val = float(main_mlp.predict_proba(row_norm)[0])
        sample_patients.append({
            "id": idx_orig + 1,
            "title": title,
            "y_true": int(y_all[idx_orig]),
            "prob": prob_val,
            "features": {FEATURE_NAMES[j]: float(row_imputed[j]) for j in range(13)},
        })

    # 9. Vẽ toàn bộ 8 hình ảnh & biểu đồ thực nghiệm
    print("6. Đang xuất 8 sơ đồ & biểu đồ tiếng Việt độ phân giải cao...")
    draw_mlp_architecture_diagram(os.path.join(CHARTS_DIR, "fig1_mlp_architecture.png"))
    draw_data_distribution(X_all_filled, y_all, os.path.join(CHARTS_DIR, "fig2_data_distribution.png"))
    draw_learning_curves(main_mlp, mlp_overfit_demo, os.path.join(CHARTS_DIR, "fig3_learning_curves.png"))
    draw_lr_and_activation_study(lr_histories, act_histories, os.path.join(CHARTS_DIR, "fig4_lr_and_activation.png"))
    draw_confusion_matrices(eval_test_05, eval_test_opt, os.path.join(CHARTS_DIR, "fig5_confusion_matrices.png"))

    roc_compare = [
        ("MLP 2 lớp ẩn [13-16-8-1] (Đề xuất)", compute_roc_curve_and_auc(y_test, test_probs), "#dc2626", "-"),
        ("MLP 1 lớp ẩn [13-8-1]", compute_roc_curve_and_auc(y_test, mlp_1hidden.predict_proba(X_test)), "#2563eb", "--"),
        ("Perceptron đơn tầng (Pocket PLA)", compute_roc_curve_and_auc(y_test, pla_probs_test), "#64748b", "-."),
    ]
    draw_roc_and_threshold_sweep(
        roc_compare, test_sweep, optimal_medical_threshold,
        os.path.join(CHARTS_DIR, "fig6_roc_and_threshold.png")
    )

    comparison_table = [
        {"model_name": "Baseline 0: Dự đoán lớp đa số (Majority)", "short_name": "Majority\nBaseline", **eval_majority},
        {"model_name": "Baseline 1: Perceptron đơn tầng (Pocket PLA)", "short_name": "Pocket PLA\n(1 lớp - Step)", **eval_pla},
        {"model_name": "Baseline 2: Nơ-ron đơn Sigmoid [13→1]", "short_name": "Nơ-ron đơn\nSigmoid [13→1]", **eval_single_sig},
        {"model_name": "MLP 1 lớp ẩn [13→8→1] (ReLU)", "short_name": "MLP 1 lớp ẩn\n[13→8→1]", **eval_1hidden},
        {"model_name": "MLP 2 lớp ẩn [13→16→8→1] (θ = 0.50)", "short_name": "MLP 2 lớp ẩn\n(θ = 0.50)", **eval_test_05},
        {"model_name": f"MLP 2 lớp ẩn [13→16→8→1] (θ = {optimal_medical_threshold:.2f})", "short_name": f"MLP 2 lớp ẩn\n(θ y tế = {optimal_medical_threshold:.2f})", **eval_test_opt},
    ]
    draw_baseline_comparison(comparison_table[1:], os.path.join(CHARTS_DIR, "fig7_baseline_comparison.png"))
    feature_ranking = compute_and_draw_feature_importance(
        main_mlp, X_all_norm, os.path.join(CHARTS_DIR, "fig8_feature_importance.png")
    )

    # 10. Lưu trọng số mô hình & tham số chuẩn hóa để Web App sử dụng tức thì
    np.savez(
        os.path.join(MODELS_DIR, "mlp_heart_model.npz"),
        W1=main_mlp.W[1], b1=main_mlp.b[1],
        W2=main_mlp.W[2], b2=main_mlp.b[2],
        W3=main_mlp.W[3], b3=main_mlp.b[3],
        impute_values=prep.impute_values_,
        scaler_mean=prep.mean_,
        scaler_std=prep.std_,
        X_test=X_test,
        y_test=y_test,
        test_probs=test_probs,
        optimal_threshold=np.array([optimal_medical_threshold]),
    )

    # Ghi nhật ký 1 bước Forward-Backward trên bệnh nhân đầu tiên của tập Test để làm tư liệu báo cáo & demo
    sample_trace = main_mlp.trace_single_sample_step(X_test[0], int(y_test[0]), demo_lr=0.05)

    summary = {
        "dataset": {
            **data_info,
            "train_size": int(len(y_train)),
            "val_size": int(len(y_val)),
            "test_size": int(len(y_test)),
            "train_pos": int(np.sum(y_train == 1)),
            "val_pos": int(np.sum(y_val == 1)),
            "test_pos": int(np.sum(y_test == 1)),
            "impute_values": {FEATURE_NAMES[j]: float(prep.impute_values_[j]) for j in range(13)},
            "scaler_mean": {FEATURE_NAMES[j]: float(prep.mean_[j]) for j in range(13)},
            "scaler_std": {FEATURE_NAMES[j]: float(prep.std_[j]) for j in range(13)},
        },
        "architecture": main_mlp.count_parameters(),
        "hyperparameters": {
            "layer_sizes": main_mlp.layer_sizes,
            "hidden_activation": main_mlp.hidden_activation,
            "output_activation": "sigmoid",
            "loss": "Binary Cross-Entropy + L2 Regularization",
            "learning_rate": main_mlp.lr,
            "l2_lambda": main_mlp.l2_lambda,
            "batch_size": 24,
            "max_epochs": 350,
            "early_stopping_patience": 45,
            "best_epoch": main_mlp.best_epoch,
            "best_val_loss": float(main_mlp.best_val_loss),
            "optimal_medical_threshold": optimal_medical_threshold,
        },
        "gradient_check": grad_check_res,
        "metrics_split": {
            "train_at_05": eval_train_05,
            "val_at_05": eval_val_05,
            "test_at_05": eval_test_05,
            "test_at_optimal_threshold": eval_test_opt,
        },
        "comparison_table": comparison_table,
        "multi_seed": {
            "runs": multi_seed_results,
            "mean_accuracy": float(np.mean([r["test_accuracy"] for r in multi_seed_results])),
            "std_accuracy": float(np.std([r["test_accuracy"] for r in multi_seed_results])),
            "mean_recall": float(np.mean([r["test_recall"] for r in multi_seed_results])),
            "std_recall": float(np.std([r["test_recall"] for r in multi_seed_results])),
            "mean_f1": float(np.mean([r["test_f1"] for r in multi_seed_results])),
            "std_f1": float(np.std([r["test_f1"] for r in multi_seed_results])),
            "mean_auc": float(np.mean([r["test_auc"] for r in multi_seed_results])),
            "std_auc": float(np.std([r["test_auc"] for r in multi_seed_results])),
        },
        "threshold_sweep_test": test_sweep,
        "feature_importance": feature_ranking,
        "error_analysis": misclassified_cases,
        "sample_patients": sample_patients,
        "single_step_backprop_trace": sample_trace,
        "learning_curve": main_mlp.history,
    }

    with open(os.path.join(MODELS_DIR, "experiment_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n================ KẾT QUẢ TỔNG HỢP TRÊN TẬP TEST ================")
    for row in comparison_table:
        print(
            f"- {row['model_name']:<46} | Acc: {row['accuracy']*100:5.1f}% | "
            f"Recall: {row['recall']*100:5.1f}% | F1: {row['f1']*100:5.1f}% | "
            f"FN: {row['FN']:2d} | FP: {row['FP']:2d}"
        )
    print("================================================================")
    print(
        f"Độ ổn định 5 seeds: Acc = {summary['multi_seed']['mean_accuracy']*100:.2f}% ± {summary['multi_seed']['std_accuracy']*100:.2f}%, "
        f"AUC = {summary['multi_seed']['mean_auc']:.3f} ± {summary['multi_seed']['std_auc']:.3f}"
    )
    return summary


if __name__ == "__main__":
    run_all_experiments()
