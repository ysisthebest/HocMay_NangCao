/* Logic tương tác Web Demo 2 tab tối giản */
const CODES = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"];

let patientsList = window.INITIAL_PATIENTS || [];
let lossData = window.INITIAL_LOSS || { train: [], val: [], bestEpoch: 1 };
let rocData = window.INITIAL_ROC || null;
let edaData = window.EDA_DATA || null;
let lastBatchRows = [];

function switchTab(tabId, btn) {
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
  document.getElementById(tabId).classList.add("active");
  btn.classList.add("active");
  if (tabId === "tab-eval") { drawLossChart(); drawRocChart(); }
  if (tabId === "tab-eda") drawAllEdaCharts();
}

function fillFormFromPatient(p) {
  CODES.forEach((c) => {
    const el = document.getElementById("f_" + c);
    if (el && p.features[c] !== undefined) el.value = p.features[c];
  });
  document.getElementById("current_patient_title").textContent =
    `Hồ sơ ${p.ma_bn} — ${p.ho_ten} (${parseInt(p.features.age, 10)} tuổi)`;
}

function onSelectPatient() {
  const idx = parseInt(document.getElementById("patient_select").value, 10);
  if (patientsList[idx]) {
    fillFormFromPatient(patientsList[idx]);
    predictNow();
  }
}

function onThresholdChange() {
  document.getElementById("lbl_thr").textContent = parseFloat(document.getElementById("f_thr").value).toFixed(2);
  predictNow();
  uploadCsv(true);
}

async function predictNow() {
  const features = {};
  CODES.forEach((c) => { features[c] = parseFloat(document.getElementById("f_" + c).value); });
  const threshold = parseFloat(document.getElementById("f_thr").value);

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features, threshold }),
  });
  const d = await res.json();

  document.getElementById("res_prob").textContent = d.probability_pct + "%";
  document.getElementById("res_conclusion").textContent = d.conclusion;
  document.getElementById("res_formula").textContent =
    `p = ${d.probability} ${d.label === 1 ? "≥" : "<"} θ (${d.threshold.toFixed(2)})`;

  const card = document.getElementById("result_card");
  card.className = "card result-card" + (d.label === 0 ? " safe" : "");
  const fill = document.getElementById("gauge_fill");
  fill.style.width = Math.max(2, d.probability_pct) + "%";
  fill.style.background = d.label === 1 ? "#dc2626" : "#059669";

  document.getElementById("warn_list").innerHTML = (d.warnings || []).map((w) => `<li>${w}</li>`).join("");
  drawXaiChart(d.contributions || []);
  updateMetrics(d.test_metrics);
}

function drawXaiChart(items) {
  const c = document.getElementById("xaiCanvas");
  if (!c || !items.length) return;
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);

  const pL = 152, pR = 54, pT = 10, pB = 10;
  const rowH = (H - pT - pB) / items.length;
  const maxAbs = Math.max(0.25, ...items.map((it) => Math.abs(it.score)));
  const zeroX = pL + (W - pL - pR) * 0.48;
  const halfW = (W - pL - pR) * 0.46;

  ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(zeroX, pT); ctx.lineTo(zeroX, H - pB); ctx.stroke();

  items.forEach((it, idx) => {
    const y = pT + idx * rowH + 3;
    const bh = Math.max(10, rowH - 7);
    const bw = (Math.abs(it.score) / maxAbs) * halfW;
    const x = it.score >= 0 ? zeroX : zeroX - bw;

    ctx.fillStyle = it.score >= 0 ? "#dc2626" : "#059669";
    ctx.fillRect(x, y, bw, bh);

    ctx.fillStyle = "#1e293b"; ctx.font = "11px Segoe UI"; ctx.textAlign = "right";
    ctx.fillText(`${it.label} (${it.raw_val})`, pL - 8, y + bh - 2);

    ctx.fillStyle = it.score >= 0 ? "#b91c1c" : "#047857";
    ctx.font = "bold 10.5px Segoe UI";
    if (it.score >= 0) {
      ctx.textAlign = "left";
      ctx.fillText("+" + it.score.toFixed(2), zeroX + bw + 4, y + bh - 2);
    } else {
      ctx.textAlign = "right";
      ctx.fillText(it.score.toFixed(2), zeroX - bw - 4, y + bh - 2);
    }
  });
  ctx.textAlign = "left";
}

async function uploadCsv(silent = false) {
  const formData = new FormData();
  const fileInput = document.getElementById("csv_file");
  if (fileInput.files.length > 0) formData.append("file", fileInput.files[0]);
  formData.append("threshold", document.getElementById("f_thr").value);

  const res = await fetch("/api/predict_csv", { method: "POST", body: formData });
  const out = await res.json();
  if (!out.ok) {
    if (!silent) alert(out.error);
    return;
  }

  lastBatchRows = out.results;
  document.getElementById("csv_summary").innerHTML =
    `<strong>${out.total} hồ sơ</strong>: <span style="color:#dc2626;">${out.high_risk_count} nguy cơ cao</span> • <span style="color:#059669;">${out.safe_count} an toàn</span>`;

  document.getElementById("csv_tbody").innerHTML = out.results.map((r, i) => `
    <tr onclick="inspectBatchRow(${i})">
      <td><strong>${r.ma_bn}</strong></td>
      <td style="text-align:left;">${r.ho_ten}</td>
      <td>${r.age} • ${r.sex}</td>
      <td><strong>${r.probability_pct}%</strong></td>
      <td>${r.label === 1 ? '<span class="tag-hi">ƯU TIÊN KHÁM</span>' : '<span class="tag-ok">AN TOÀN</span>'}</td>
    </tr>
  `).join("");
}

function inspectBatchRow(i) {
  const r = lastBatchRows[i];
  if (!r) return;
  fillFormFromPatient({ ma_bn: r.ma_bn, ho_ten: r.ho_ten, features: r.features });
  predictNow();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function updateMetrics(m) {
  document.getElementById("cm_tn").textContent = m.TN;
  document.getElementById("cm_fp").textContent = m.FP;
  document.getElementById("cm_fn").textContent = m.FN;
  document.getElementById("cm_tp").textContent = m.TP;
  document.getElementById("k_acc").textContent = m.accuracy + "%";
  document.getElementById("k_prec").textContent = m.precision + "%";
  document.getElementById("k_rec").textContent = m.recall + "%";
  document.getElementById("k_f1").textContent = m.f1 + "%";
}

function drawLossChart() {
  const c = document.getElementById("lossCanvas"), ctx = c.getContext("2d");
  const W = c.width, H = c.height, pL = 42, pR = 14, pT = 24, pB = 26;
  ctx.clearRect(0, 0, W, H);
  const tr = lossData.train, va = lossData.val, n = tr.length;
  if (!n) return;
  const maxY = Math.min(1.5, Math.max(...tr, ...va) * 1.08);
  const xOf = (i) => pL + (i / Math.max(1, n - 1)) * (W - pL - pR);
  const yOf = (v) => H - pB - (Math.min(maxY, v) / Math.max(0.01, maxY)) * (H - pT - pB);

  ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b"; ctx.font = "11px Segoe UI";
  for (let k = 0; k <= 4; k++) {
    const val = (k / 4) * maxY, y = yOf(val);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.fillText(val.toFixed(2), 6, y + 4);
  }
  const line = (arr, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
    arr.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v))));
    ctx.stroke();
  };
  line(tr, "#2563eb"); line(va, "#dc2626");

  // Vạch Best Checkpoint (Early Stopping)
  if (lossData.bestEpoch >= 1 && lossData.bestEpoch <= n) {
    const bx = xOf(lossData.bestEpoch - 1);
    ctx.strokeStyle = "#059669"; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(bx, pT); ctx.lineTo(bx, H - pB); ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.fillStyle = "#2563eb"; ctx.fillText("● Train Loss", pL + 6, 15);
  ctx.fillStyle = "#dc2626"; ctx.fillText("● Val Loss", pL + 95, 15);
  ctx.fillStyle = "#059669"; ctx.fillText(`| Best Epoch ${lossData.bestEpoch}`, pL + 172, 15);
}

function onOptimizerChange() {
  const opt = document.getElementById("rt_opt").value;
  document.getElementById("rt_lr").value = opt === "adam" ? "0.005" : "0.02";
}

function drawRocChart() {
  const c = document.getElementById("rocCanvas");
  if (!c || !rocData) return;
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height, pL = 42, pR = 16, pT = 18, pB = 30;
  ctx.clearRect(0, 0, W, H);
  const xOf = (v) => pL + v * (W - pL - pR);
  const yOf = (v) => H - pB - v * (H - pT - pB);

  // Lưới tọa độ 0..1
  ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b"; ctx.font = "10.5px Segoe UI";
  for (let k = 0; k <= 4; k++) {
    const val = k * 0.25;
    const y = yOf(val), x = xOf(val);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(val.toFixed(2), pL - 5, y + 3);
    ctx.textAlign = "center"; ctx.fillText(val.toFixed(2), x, H - pB + 14);
  }
  // Đường chéo ngẫu nhiên (AUC = 0.50)
  ctx.strokeStyle = "#94a3b8"; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(xOf(0), yOf(0)); ctx.lineTo(xOf(1), yOf(1)); ctx.stroke();
  ctx.setLineDash([]);

  const drawCurve = (curve, color, lw) => {
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.beginPath();
    curve.fpr.forEach((fx, i) => {
      const px = xOf(fx), py = yOf(curve.tpr[i]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  };
  drawCurve(rocData.pla, "#94a3b8", 1.8);
  drawCurve(rocData.mlp1, "#059669", 2.0);
  drawCurve(rocData.mlp2, "#2563eb", 2.6);

  // Chú thích góc dưới phải
  ctx.textAlign = "left"; ctx.font = "bold 11px Segoe UI";
  const lx = W - 205, ly = H - pB - 58;
  ctx.fillStyle = "rgba(255,255,255,0.92)"; ctx.fillRect(lx - 6, ly - 14, 196, 62);
  ctx.strokeStyle = "#e2e8f0"; ctx.strokeRect(lx - 6, ly - 14, 196, 62);
  ctx.fillStyle = "#2563eb"; ctx.fillText(`— MLP 2 ẩn (AUC=${(rocData.mlp2.auc*100).toFixed(1)}%)`, lx, ly);
  ctx.fillStyle = "#059669"; ctx.fillText(`— MLP 1 ẩn (AUC=${(rocData.mlp1.auc*100).toFixed(1)}%)`, lx, ly + 17);
  ctx.fillStyle = "#64748b"; ctx.fillText(`— PLA đơn lớp (AUC=${(rocData.pla.auc*100).toFixed(1)}%)`, lx, ly + 34);
}

async function runKFold() {
  const btn = document.getElementById("btn_kfold");
  const st = document.getElementById("kfold_status");
  btn.disabled = true; btn.textContent = "Đang chạy 5-Fold...";
  st.textContent = "Đang huấn luyện xoay vòng 5 Fold cho cả 4 mô hình (PLA, MLP 1 ẩn, SGD, Adam)...";
  const res = await fetch("/api/kfold", { method: "POST" });
  const out = await res.json();
  document.getElementById("kfold_tbl").style.display = "table";
  document.getElementById("kfold_tbody").innerHTML = out.summary.map((s) => `
    <tr class="${s.highlight ? "row-hi" : ""}">
      <td style="text-align:left;">${s.name}</td>
      <td><strong>${s.acc_mean}%</strong> ± ${s.acc_std}%</td>
      <td>${s.f1_mean}% ± ${s.f1_std}%</td>
      <td><strong>${s.auc_mean}%</strong> ± ${s.auc_std}%</td>
    </tr>
  `).join("");
  st.textContent = "Hoàn tất Stratified 5-Fold Cross-Validation trên toàn bộ 297 hồ sơ (Z-score chỉ fit trong từng Fold Train).";
  btn.disabled = false; btn.textContent = "Chạy lại 5-Fold CV";
}

async function retrainModel() {
  const btn = document.getElementById("btn_retrain");
  btn.disabled = true; btn.textContent = "Đang học...";
  const opt = document.getElementById("rt_opt").value;
  const res = await fetch("/api/retrain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      optimizer: opt,
      lr: parseFloat(document.getElementById("rt_lr").value),
      epochs: parseInt(document.getElementById("rt_ep").value, 10),
      threshold: parseFloat(document.getElementById("f_thr").value),
    }),
  });
  const out = await res.json();
  lossData = { train: out.train_losses, val: out.val_losses, bestEpoch: out.best_epoch };
  rocData = out.roc_curves;
  document.getElementById("lbl_best_ep").textContent = `Epoch ${out.best_epoch} / ${out.epochs_ran}`;
  document.getElementById("lbl_grad").textContent = `${out.grad_check.max_error} (${out.grad_check.passed ? "ĐẠT" : "LỆCH"})`;
  document.getElementById("cmp_tbody").innerHTML = out.comparison.map((r) => `
    <tr class="${r.highlight ? "row-hi" : ""}">
      <td style="text-align:left;">${r.name}</td><td>${r.params}</td>
      <td>${r.accuracy}%</td><td>${r.precision}%</td><td>${r.recall}%</td><td>${r.f1}%</td><td><strong>${r.auc}%</strong></td><td><strong>${r.FN}</strong></td>
    </tr>
  `).join("");
  drawLossChart();
  drawRocChart();
  await predictNow();
  await uploadCsv(true);
  document.getElementById("rt_status").textContent = `Đã huấn luyện xong (${out.optimizer.toUpperCase()}, lr=${out.lr}, Best Epoch ${out.best_epoch}/${out.epochs_ran})!`;
  btn.disabled = false; btn.textContent = "Huấn luyện lại";
}

/* ==================== TAB 3: VẼ BIỂU ĐỒ EDA TRÊN CANVAS ==================== */
function drawAllEdaCharts() {
  if (!edaData) return;
  drawClassChart();
  drawCorrChart();
  drawDistChart();
  drawScatterChart();
}

function drawClassChart() {
  const c = document.getElementById("classCanvas"), ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  const n0 = edaData.n_class_0, n1 = edaData.n_class_1, tot = edaData.n_total;
  const cx = 135, cy = H / 2, rOut = 82, rIn = 46;

  const a0 = (n0 / tot) * Math.PI * 2;
  // Cung Khỏe mạnh (xanh)
  ctx.beginPath(); ctx.moveTo(cx, cy);
  ctx.arc(cx, cy, rOut, -Math.PI / 2, -Math.PI / 2 + a0);
  ctx.closePath(); ctx.fillStyle = "#059669"; ctx.fill();
  // Cung Có bệnh (đỏ)
  ctx.beginPath(); ctx.moveTo(cx, cy);
  ctx.arc(cx, cy, rOut, -Math.PI / 2 + a0, -Math.PI / 2 + Math.PI * 2);
  ctx.closePath(); ctx.fillStyle = "#dc2626"; ctx.fill();
  // Khoét lỗ giữa (Donut)
  ctx.beginPath(); ctx.arc(cx, cy, rIn, 0, Math.PI * 2);
  ctx.fillStyle = "#f8fafc"; ctx.fill();

  ctx.fillStyle = "#0f2942"; ctx.textAlign = "center";
  ctx.font = "bold 20px Segoe UI"; ctx.fillText(String(tot), cx, cy + 2);
  ctx.font = "11px Segoe UI"; ctx.fillStyle = "#64748b"; ctx.fillText("hồ sơ", cx, cy + 18);

  // Chú thích bên phải
  ctx.textAlign = "left";
  const lx = 250;
  ctx.fillStyle = "#059669"; ctx.fillRect(lx, 80, 14, 14);
  ctx.fillStyle = "#1e293b"; ctx.font = "bold 13px Segoe UI";
  ctx.fillText(`Khỏe mạnh (0): ${n0} ca`, lx + 22, 92);
  ctx.fillStyle = "#64748b"; ctx.font = "12px Segoe UI";
  ctx.fillText(`Chiếm ${edaData.pct_class_0}% tập dữ liệu`, lx + 22, 110);

  ctx.fillStyle = "#dc2626"; ctx.fillRect(lx, 138, 14, 14);
  ctx.fillStyle = "#1e293b"; ctx.font = "bold 13px Segoe UI";
  ctx.fillText(`Có bệnh tim (1): ${n1} ca`, lx + 22, 150);
  ctx.fillStyle = "#64748b"; ctx.font = "12px Segoe UI";
  ctx.fillText(`Chiếm ${edaData.pct_class_1}% tập dữ liệu`, lx + 22, 168);
}

function drawCorrChart() {
  const c = document.getElementById("corrCanvas"), ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  const items = edaData.correlations;
  const pL = 68, pR = 44, pT = 12, pB = 14;
  const rowH = (H - pT - pB) / items.length;
  const zeroX = pL + (W - pL - pR) * 0.45;
  const scale = (W - pL - pR) * 0.50 / 0.60;

  ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(zeroX, pT); ctx.lineTo(zeroX, H - pB); ctx.stroke();

  items.forEach((it, idx) => {
    const y = pT + idx * rowH + 2;
    const bh = Math.max(8, rowH - 5);
    const bw = Math.abs(it.corr) * scale;
    const x = it.corr >= 0 ? zeroX : zeroX - bw;

    ctx.fillStyle = it.corr >= 0 ? "#dc2626" : "#2563eb";
    ctx.fillRect(x, y, bw, bh);

    ctx.fillStyle = "#334155"; ctx.font = "11px Segoe UI"; ctx.textAlign = "right";
    ctx.fillText(it.code, pL - 6, y + bh - 1);

    ctx.fillStyle = "#475569"; ctx.font = "10.5px Segoe UI";
    if (it.corr >= 0) {
      ctx.textAlign = "left";
      ctx.fillText("+" + it.corr.toFixed(2), zeroX + bw + 4, y + bh - 1);
    } else {
      ctx.textAlign = "right";
      ctx.fillText(it.corr.toFixed(2), zeroX - bw - 4, y + bh - 1);
    }
  });
  ctx.textAlign = "left";
}

function drawDistChart() {
  const code = document.getElementById("eda_dist_select").value;
  const dist = edaData.distributions[code];
  if (!dist) return;
  const c = document.getElementById("distCanvas"), ctx = c.getContext("2d");
  const W = c.width, H = c.height, pL = 36, pR = 14, pT = 26, pB = 42;
  ctx.clearRect(0, 0, W, H);

  const n = dist.bins.length;
  const maxC = Math.max(1, ...dist.count_0, ...dist.count_1);
  const groupW = (W - pL - pR) / n;
  const barW = Math.min(22, (groupW - 8) / 2);

  // Lưới ngang
  ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b"; ctx.font = "10.5px Segoe UI"; ctx.textAlign = "right";
  for (let k = 0; k <= 4; k++) {
    const val = Math.round((k / 4) * maxC);
    const y = H - pB - (val / maxC) * (H - pT - pB);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.fillText(String(val), pL - 5, y + 3);
  }

  // Vẽ cột đôi Khỏe (xanh) vs Bệnh (đỏ)
  for (let i = 0; i < n; i++) {
    const gx = pL + i * groupW + groupW / 2;
    const h0 = (dist.count_0[i] / maxC) * (H - pT - pB);
    const h1 = (dist.count_1[i] / maxC) * (H - pT - pB);

    ctx.fillStyle = "#059669";
    ctx.fillRect(gx - barW - 1, H - pB - h0, barW, h0);
    ctx.fillStyle = "#dc2626";
    ctx.fillRect(gx + 1, H - pB - h1, barW, h1);

    ctx.fillStyle = "#475569"; ctx.font = "10px Segoe UI"; ctx.textAlign = "center";
    const lbl = dist.bins[i].length > 10 ? dist.bins[i].slice(0, 9) + "…" : dist.bins[i];
    ctx.fillText(lbl, gx, H - pB + 14);
  }

  // Chú thích trên cùng
  ctx.textAlign = "left"; ctx.font = "11px Segoe UI";
  ctx.fillStyle = "#059669"; ctx.fillText("■ Khỏe mạnh (0)", pL + 4, 16);
  ctx.fillStyle = "#dc2626"; ctx.fillText("■ Có bệnh tim (1)", pL + 112, 16);

  const st = dist.stat;
  document.getElementById("eda_dist_note").innerHTML =
    `<strong>${st.label} (${st.code}):</strong> Trung bình nhóm Khỏe = <strong style="color:#047857;">${st.mean_0} ${st.unit}</strong> • Nhóm Bệnh = <strong style="color:#b91c1c;">${st.mean_1} ${st.unit}</strong> • Tương quan Pearson r = <strong>${st.corr > 0 ? "+" : ""}${st.corr}</strong>.`;
}

function drawScatterChart() {
  const xCode = document.getElementById("eda_x_select").value;
  const yCode = document.getElementById("eda_y_select").value;
  const sc = edaData.scatter;
  const xs = sc[xCode], ys = sc[yCode], labs = sc.y;
  if (!xs || !ys) return;

  const c = document.getElementById("scatterCanvas"), ctx = c.getContext("2d");
  const W = c.width, H = c.height, pL = 44, pR = 16, pT = 24, pB = 34;
  ctx.clearRect(0, 0, W, H);

  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const spanX = Math.max(1e-6, maxX - minX), spanY = Math.max(1e-6, maxY - minY);
  const xOf = (v) => pL + ((v - minX) / spanX) * (W - pL - pR);
  const yOf = (v) => H - pB - ((v - minY) / spanY) * (H - pT - pB);

  // Lưới & trục
  ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b"; ctx.font = "10.5px Segoe UI";
  for (let k = 0; k <= 4; k++) {
    const vy = minY + (k / 4) * spanY, y = yOf(vy);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(vy.toFixed(1), pL - 5, y + 3);
    const vx = minX + (k / 4) * spanX, x = xOf(vx);
    ctx.textAlign = "center"; ctx.fillText(vx.toFixed(1), x, H - pB + 14);
  }

  // Vẽ 297 điểm bệnh nhân
  for (let i = 0; i < labs.length; i++) {
    ctx.beginPath();
    ctx.arc(xOf(xs[i]), yOf(ys[i]), 3.5, 0, Math.PI * 2);
    ctx.fillStyle = labs[i] === 1 ? "rgba(220, 38, 38, 0.72)" : "rgba(5, 150, 105, 0.72)";
    ctx.fill();
  }

  ctx.textAlign = "left"; ctx.font = "11px Segoe UI";
  ctx.fillStyle = "#059669"; ctx.fillText("● Khỏe mạnh (0)", pL + 4, 15);
  ctx.fillStyle = "#dc2626"; ctx.fillText("● Có bệnh tim (1)", pL + 114, 15);
  ctx.fillStyle = "#334155"; ctx.textAlign = "right";
  ctx.fillText(`Trục X: ${xCode} | Trục Y: ${yCode}`, W - pR, 15);
  ctx.textAlign = "left";
}

window.addEventListener("DOMContentLoaded", () => {
  onSelectPatient();
  uploadCsv(true);
  const tabParam = new URLSearchParams(window.location.search).get("tab");
  const btns = document.querySelectorAll(".tab-btn");
  if (tabParam === "tab-eval" && btns[1]) switchTab("tab-eval", btns[1]);
  if (tabParam === "tab-eda" && btns[2]) switchTab("tab-eda", btns[2]);
});
