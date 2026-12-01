const FEATURE_CODES = [
  "age", "sex", "cp", "trestbps", "chol", "fbs",
  "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
];

// Chuyển đổi qua lại giữa 4 Tab
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

function loadPresetPatient(features, yTrue) {
  FEATURE_CODES.forEach((code) => {
    const el = document.getElementById("f_" + code);
    if (el && features[code] !== undefined) {
      el.value = features[code];
    }
  });
  const ySel = document.getElementById("math_y_true");
  if (ySel && yTrue !== undefined) {
    ySel.value = String(yTrue);
  }
  runPrediction();
}

function collectPatientFeatures() {
  const out = {};
  FEATURE_CODES.forEach((code) => {
    const el = document.getElementById("f_" + code);
    out[code] = el ? parseFloat(el.value) : 0;
  });
  return out;
}

async function runPrediction() {
  const features = collectPatientFeatures();
  const threshold = parseFloat(document.getElementById("f_threshold").value || "0.35");
  const assumedLabel = parseInt(document.getElementById("math_y_true").value || "1", 10);
  const demoLr = parseFloat(document.getElementById("math_demo_lr").value || "0.05");

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      features,
      threshold,
      assumed_label: assumedLabel,
      demo_lr: demoLr,
    }),
  });
  const data = await res.json();
  renderPredictionResult(data);
  renderNeuralNetworkSVG(data);
  renderContributions(data.top_contributions || []);
  renderMathBackpropSteps(data);
}

function renderPredictionResult(data) {
  const pct = (data.probability * 100).toFixed(2);
  document.getElementById("res_prob_text").textContent = pct + "%";
  document.getElementById("res_risk_title").textContent = data.risk_level;
  document.getElementById("res_decision_formula").textContent =
    `p = ${data.probability.toFixed(4)} ${data.prediction === 1 ? "≥" : "<"} θ (${data.threshold.toFixed(2)}) ⇒ ŷ = ${data.prediction}`;
  document.getElementById("res_advice").textContent = data.advice;

  const banner = document.getElementById("result_banner");
  banner.className = "result-banner " + data.risk_badge;

  const fill = document.getElementById("res_gauge_fill");
  fill.style.width = Math.min(100, Math.max(2, data.probability * 100)) + "%";
  fill.style.background = data.prediction === 1 ? "#dc2626" : "#059669";

  const badge = document.getElementById("pred_label_badge");
  if (data.prediction === 1) {
    badge.textContent = "KẾT LUẬN: CÓ NGUY CƠ BỆNH TIM (ŷ = 1)";
    badge.style.background = "#fee2e2";
    badge.style.color = "#991b1b";
  } else {
    badge.textContent = "KẾT LUẬN: KHÔNG PHÁT HIỆN NGUY CƠ (ŷ = 0)";
    badge.style.background = "#d1fae5";
    badge.style.color = "#065f46";
  }
}

function renderNeuralNetworkSVG(data) {
  const svg = document.getElementById("nn_svg");
  const W = 760, H = 360;
  let html = "";

  const xCoords = [75, 295, 515, 690];
  const inNodes = data.x_norm_list.map((v, i) => ({ label: FEATURE_CODES[i], val: v }));
  const h1Nodes = data.a1.map((v, i) => ({ label: `h${i + 1}`, val: v, z: data.z1[i] }));
  const h2Nodes = data.a2.map((v, i) => ({ label: `h${i + 1}`, val: v, z: data.z2[i] }));
  const outNodes = [{ label: "ŷ", val: data.probability, z: data.z3 }];

  function calcY(count, top = 26, bottom = 325) {
    if (count === 1) return [(top + bottom) / 2];
    const step = (bottom - top) / (count - 1);
    return Array.from({ length: count }, (_, i) => top + i * step);
  }

  const yIn = calcY(inNodes.length, 22, 328);
  const yH1 = calcY(h1Nodes.length, 18, 332);
  const yH2 = calcY(h2Nodes.length, 48, 302);
  const yOut = calcY(1, 22, 328);

  // Vẽ đường nối mảnh giữa các tầng
  const layersY = [yIn, yH1, yH2, yOut];
  const layersAct = [
    inNodes.map((n) => Math.abs(n.val) > 0.05),
    h1Nodes.map((n) => n.val > 0),
    h2Nodes.map((n) => n.val > 0),
    [true],
  ];

  for (let l = 0; l < 3; l++) {
    const ys1 = layersY[l], ys2 = layersY[l + 1];
    for (let i = 0; i < ys1.length; i++) {
      for (let j = 0; j < ys2.length; j++) {
        const activeEdge = layersAct[l][i] && layersAct[l + 1][j];
        const stroke = activeEdge ? "#60a5fa" : "#e2e8f0";
        const op = activeEdge ? 0.35 : 0.18;
        html += `<line x1="${xCoords[l]}" y1="${ys1[i]}" x2="${xCoords[l + 1]}" y2="${ys2[j]}" stroke="${stroke}" stroke-width="0.9" opacity="${op}" />`;
      }
    }
  }

  // Lớp đầu vào (13 nút)
  inNodes.forEach((n, i) => {
    html += `<circle cx="${xCoords[0]}" cy="${yIn[i]}" r="8.5" fill="#dbeafe" stroke="#1d4ed8" stroke-width="1.3"><title>${n.label}_norm = ${n.val}</title></circle>`;
    html += `<text x="${xCoords[0] - 13}" y="${yIn[i] + 3.5}" text-anchor="end" font-size="10" font-weight="600" fill="#1e293b">${n.label}</text>`;
  });

  // Lớp ẩn 1 (16 nút ReLU)
  const maxA1 = Math.max(0.01, ...h1Nodes.map((n) => n.val));
  h1Nodes.forEach((n, i) => {
    const isOn = n.val > 0;
    const alpha = isOn ? (0.28 + 0.72 * Math.min(1, n.val / maxA1)).toFixed(2) : "1";
    const fill = isOn ? `rgba(16, 185, 129, ${alpha})` : "#e2e8f0";
    const stroke = isOn ? "#047857" : "#94a3b8";
    html += `<circle cx="${xCoords[1]}" cy="${yH1[i]}" r="8" fill="${fill}" stroke="${stroke}" stroke-width="1.3"><title>H1[${i + 1}]: z=${n.z}, a=ReLU(z)=${n.val}</title></circle>`;
    html += `<text x="${xCoords[1] + 12}" y="${yH1[i] + 3}" font-size="9" fill="${isOn ? "#065f46" : "#94a3b8"}">${n.val.toFixed(2)}</text>`;
  });

  // Lớp ẩn 2 (8 nút ReLU)
  const maxA2 = Math.max(0.01, ...h2Nodes.map((n) => n.val));
  h2Nodes.forEach((n, i) => {
    const isOn = n.val > 0;
    const alpha = isOn ? (0.3 + 0.7 * Math.min(1, n.val / maxA2)).toFixed(2) : "1";
    const fill = isOn ? `rgba(245, 158, 11, ${alpha})` : "#e2e8f0";
    const stroke = isOn ? "#b45309" : "#94a3b8";
    html += `<circle cx="${xCoords[2]}" cy="${yH2[i]}" r="10.5" fill="${fill}" stroke="${stroke}" stroke-width="1.5"><title>H2[${i + 1}]: z=${n.z}, a=ReLU(z)=${n.val}</title></circle>`;
    html += `<text x="${xCoords[2] + 15}" y="${yH2[i] + 3.5}" font-size="10" font-weight="600" fill="${isOn ? "#92400e" : "#94a3b8"}">${n.val.toFixed(2)}</text>`;
  });

  // Lớp ra Sigmoid (1 nút)
  const outNode = outNodes[0];
  const outFill = data.prediction === 1 ? "#fee2e2" : "#d1fae5";
  const outStroke = data.prediction === 1 ? "#dc2626" : "#059669";
  html += `<circle cx="${xCoords[3]}" cy="${yOut[0]}" r="22" fill="${outFill}" stroke="${outStroke}" stroke-width="2.2"><title>Output: z3=${outNode.z}, p=sigmoid(z3)=${outNode.val.toFixed(4)}</title></circle>`;
  html += `<text x="${xCoords[3]}" y="${yOut[0] + 4}" text-anchor="middle" font-size="11.5" font-weight="800" fill="#0f172a">${outNode.val.toFixed(3)}</text>`;

  // Nhãn chân tầng
  const footers = [
    [xCoords[0], "Input x_norm (13)"],
    [xCoords[1], `Hidden 1: ReLU (${h1Nodes.filter((n) => n.val > 0).length}/16 bật)`],
    [xCoords[2], `Hidden 2: ReLU (${h2Nodes.filter((n) => n.val > 0).length}/8 bật)`],
    [xCoords[3], "Output: Sigmoid (1)"],
  ];
  footers.forEach(([x, txt]) => {
    html += `<text x="${x}" y="${H - 6}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f2942">${txt}</text>`;
  });

  svg.innerHTML = html;
}

function renderContributions(items) {
  const box = document.getElementById("contrib_container");
  if (!items.length) {
    box.innerHTML = "";
    return;
  }
  const maxAbs = Math.max(0.001, ...items.map((d) => Math.abs(d.effect)));
  box.innerHTML = items
    .map((d) => {
      const w = Math.min(100, (Math.abs(d.effect) / maxAbs) * 100).toFixed(1);
      const isRisk = d.effect >= 0;
      const color = isRisk ? "#dc2626" : "#2563eb";
      const signTxt = (d.effect >= 0 ? "+" : "") + d.effect.toFixed(3);
      return `
      <div class="contrib-row">
        <div style="font-weight:600; color:#1e293b;">${d.code} - ${d.name.split("(")[0]}</div>
        <div class="contrib-bar-bg">
          <div class="contrib-bar-fill" style="width:${w}%; background:${color};"></div>
        </div>
        <div style="text-align:right; font-weight:700; color:${color};">${signTxt}</div>
      </div>`;
    })
    .join("");
}

function renderMathBackpropSteps(data) {
  const bp = data.backprop_trace;
  const l1 = bp.layers[0], l2 = bp.layers[1], l3 = bp.layers[2];
  const container = document.getElementById("math_steps_container");

  container.innerHTML = `
    <div class="step-box">
      <div class="step-header">Bước 1/5 — Chuẩn hóa Z-score đầu vào (Fit trên Train - Chống Data Leakage)</div>
      <span class="formula-pill">x_norm = (x_raw − μ_train) / σ_train</span>
      <div class="mono-box">x_norm (13 chiều) = [${data.x_norm_list.map((v) => v.toFixed(3)).join(", ")}]</div>
    </div>

    <div class="step-box">
      <div class="step-header">Bước 2/5 — Lan truyền thuận (Forward Pass qua 3 lớp có tham số)</div>
      <span class="formula-pill">z⁽¹⁾ = W⁽¹⁾x_norm + b⁽¹⁾ ; a⁽¹⁾ = ReLU(z⁽¹⁾)</span>
      <span class="formula-pill">z⁽²⁾ = W⁽²⁾a⁽¹⁾ + b⁽²⁾ ; a⁽²⁾ = ReLU(z⁽²⁾)</span>
      <span class="formula-pill">z⁽³⁾ = W⁽³⁾a⁽²⁾ + b⁽³⁾ ; ŷ = σ(z⁽³⁾)</span>
      <div class="mono-box">z⁽¹⁾ (6 nút đầu) = [${l1.z.slice(0, 6).map((v) => v.toFixed(4)).join(", ")}, ...]
a⁽¹⁾ (ReLU)      = [${l1.a.slice(0, 6).map((v) => v.toFixed(4)).join(", ")}, ...]
z⁽²⁾ (8 nút)     = [${l2.z.map((v) => v.toFixed(4)).join(", ")}]
a⁽²⁾ (ReLU)      = [${l2.a.map((v) => v.toFixed(4)).join(", ")}]
z⁽³⁾ = ${l3.z[0].toFixed(6)}  ⇒  Xác suất dự đoán ŷ = σ(${l3.z[0].toFixed(6)}) = ${bp.p_before.toFixed(6)}</div>
    </div>

    <div class="step-box">
      <div class="step-header">Bước 3/5 — Tính Hàm mất mát Binary Cross-Entropy (BCE) trước cập nhật</div>
      <span class="formula-pill">L = −[ y·ln(ŷ) + (1 − y)·ln(1 − ŷ) ]   (với nhãn y = ${bp.y_true})</span>
      <div class="mono-box">L_trước = ${bp.loss_before.toFixed(6)}</div>
    </div>

    <div class="step-box">
      <div class="step-header">Bước 4/5 — Lan truyền ngược (Backpropagation theo Quy tắc dây chuyền - Chain Rule)</div>
      <span class="formula-pill">δ⁽³⁾ = ∂L/∂z⁽³⁾ = ŷ − y</span>
      <span class="formula-pill">δ⁽²⁾ = ((W⁽³⁾)ᵀ δ⁽³⁾) ⊙ ReLU'(z⁽²⁾)</span>
      <span class="formula-pill">δ⁽¹⁾ = ((W⁽²⁾)ᵀ δ⁽²⁾) ⊙ ReLU'(z⁽¹⁾)</span>
      <div class="mono-box">δ⁽³⁾ (tín hiệu sai số lớp ra) = ${bp.p_before.toFixed(6)} − ${bp.y_true} = ${bp.output_delta.toFixed(6)}
δ⁽²⁾ (8 nút lớp ẩn 2)         = [${l2.delta.map((v) => v.toFixed(5)).join(", ")}]
δ⁽¹⁾ (6 nút đầu lớp ẩn 1)     = [${l1.delta.slice(0, 6).map((v) => v.toFixed(5)).join(", ")}, ...]
Chuẩn đạo hàm trọng số: ||∇W⁽³⁾|| = ${l3.dW_norm.toFixed(5)} | ||∇W⁽²⁾|| = ${l2.dW_norm.toFixed(5)} | ||∇W⁽¹⁾|| = ${l1.dW_norm.toFixed(5)}</div>
    </div>

    <div class="step-box" style="border-color:#6ee7b7; background:#f0fdf4;">
      <div class="step-header" style="color:#065f46;">Bước 5/5 — Cập nhật đồng thời với η = ${bp.demo_lr} &amp; Kiểm chứng Loss giảm (Slide 87 - 88)</div>
      <span class="formula-pill">W⁽ˡ⁾_mới = W⁽ˡ⁾_cũ − η·∇W⁽ˡ⁾ ; b⁽ˡ⁾_mới = b⁽ˡ⁾_cũ − η·∇b⁽ˡ⁾</span>
      <div class="mono-box">Trước cập nhật : ŷ_cũ  = ${bp.p_before.toFixed(6)}  |  L_trước = ${bp.loss_before.toFixed(6)}
Sau 1 bước học : ŷ_mới = ${bp.p_after.toFixed(6)}  |  L_sau   = ${bp.loss_after.toFixed(6)}
Độ biến thiên  : ΔL = L_sau − L_trước = ${bp.delta_loss.toFixed(6)} ${bp.delta_loss < 0 ? "< 0  (CHÍNH XÁC: Loss đã giảm đúng hướng ngược Gradient!)" : ""}</div>
    </div>
  `;
}

async function updateThresholdLab() {
  const threshold = parseFloat(document.getElementById("lab_thr_slider").value);
  const costFn = parseFloat(document.getElementById("lab_cost_fn").value || "10");
  const costFp = parseFloat(document.getElementById("lab_cost_fp").value || "1");
  document.getElementById("lab_thr_val").textContent = threshold.toFixed(2);

  const res = await fetch("/api/threshold_eval", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ threshold, cost_fn: costFn, cost_fp: costFp }),
  });
  const ev = await res.json();

  document.getElementById("cm_tn").textContent = ev.TN;
  document.getElementById("cm_fp").textContent = ev.FP;
  document.getElementById("cm_fn").textContent = ev.FN;
  document.getElementById("cm_tp").textContent = ev.TP;
  document.getElementById("m_acc").textContent = (ev.accuracy * 100).toFixed(1) + "%";
  document.getElementById("m_rec").textContent = (ev.recall * 100).toFixed(1) + "%";
  document.getElementById("m_prec").textContent = (ev.precision * 100).toFixed(1) + "%";
  document.getElementById("m_f1").textContent = (ev.f1 * 100).toFixed(1) + "%";
  document.getElementById("m_spec").textContent = (ev.specificity * 100).toFixed(1) + "%";
  document.getElementById("m_cost").textContent = ev.medical_cost.toFixed(0);
}

async function runLiveTraining() {
  const btn = document.getElementById("btn_retrain");
  btn.disabled = true;
  btn.textContent = "Đang huấn luyện bằng NumPy...";

  const payload = {
    hidden_layers: document.getElementById("tr_hidden").value,
    activation: document.getElementById("tr_act").value,
    lr: parseFloat(document.getElementById("tr_lr").value || "0.02"),
    epochs: parseInt(document.getElementById("tr_epochs").value || "220", 10),
    seed: parseInt(document.getElementById("tr_seed").value || "21", 10),
    early_stopping: document.getElementById("tr_es").value === "1",
  };

  try {
    const res = await fetch("/api/retrain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const out = await res.json();
    const tm = out.test_metrics;
    document.getElementById("live_train_summary").innerHTML =
      `<strong>Kiến trúc [${out.layer_sizes.join(" → ")}]</strong> (${out.param_info.total_params} tham số) • ` +
      `Best Checkpoint: Epoch <strong>${out.best_epoch}</strong>/${out.epochs_ran} • ` +
      `Test Acc: <strong>${(tm.accuracy * 100).toFixed(1)}%</strong> • ` +
      `Recall: <strong>${(tm.recall * 100).toFixed(1)}%</strong> • ` +
      `F1: <strong>${(tm.f1 * 100).toFixed(1)}%</strong> • ` +
      `GradCheck: <code>${out.grad_check_error.toExponential(2)}</code>`;

    drawLiveLossCanvas(out.train_loss, out.val_loss, out.best_epoch);
  } finally {
    btn.disabled = false;
    btn.textContent = "Huấn luyện Mạng MLP mới bằng NumPy & Vẽ Đường cong Loss";
  }
}

function drawLiveLossCanvas(trainLoss, valLoss, bestEpoch) {
  const canvas = document.getElementById("liveLossCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const padL = 48, padR = 18, padT = 22, padB = 32;
  const allVals = trainLoss.concat(valLoss);
  const minY = Math.max(0, Math.min(...allVals) * 0.9);
  const maxY = Math.min(2.5, Math.max(...allVals) * 1.05);
  const n = trainLoss.length;

  const xOf = (i) => padL + (i / Math.max(1, n - 1)) * (W - padL - padR);
  const yOf = (v) => H - padB - ((Math.min(maxY, v) - minY) / Math.max(1e-6, maxY - minY)) * (H - padT - padB);

  // Lưới ngang
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.font = "11px Segoe UI";
  ctx.fillStyle = "#475569";
  for (let k = 0; k <= 4; k++) {
    const val = minY + (k / 4) * (maxY - minY);
    const y = yOf(val);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(2), 8, y + 4);
  }

  // Vẽ đường Train Loss
  ctx.strokeStyle = "#2563eb";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  trainLoss.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v))));
  ctx.stroke();

  // Vẽ đường Val Loss
  ctx.strokeStyle = "#dc2626";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  valLoss.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v))));
  ctx.stroke();

  // Vạch Best Checkpoint
  if (bestEpoch >= 1 && bestEpoch <= n) {
    const bx = xOf(bestEpoch - 1);
    ctx.strokeStyle = "#16a34a";
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(bx, padT);
    ctx.lineTo(bx, H - padB);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Chú giải
  ctx.fillStyle = "#2563eb";
  ctx.fillText("● Train BCE Loss", padL + 8, 15);
  ctx.fillStyle = "#dc2626";
  ctx.fillText("● Val BCE Loss", padL + 125, 15);
  ctx.fillStyle = "#16a34a";
  ctx.fillText(`| Best Checkpoint (Epoch ${bestEpoch})`, padL + 235, 15);
  ctx.fillStyle = "#334155";
  ctx.fillText(`Epoch 1 → ${n}`, W / 2 - 25, H - 8);
}

window.addEventListener("DOMContentLoaded", () => {
  runPrediction();
  updateThresholdLab();
  runLiveTraining();
});
