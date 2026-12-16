/* Logic tương tác Web Demo 2 tab — Kiểm định Chất lượng Nước Uống MLP */
const CODES = [
  "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
  "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
];

let samplesList = window.INITIAL_SAMPLES || [];
let lossData = window.INITIAL_LOSS || { train: [], val: [], bestEpoch: 1 };
let lastBatchRows = [];

function switchTab(tabId, btn) {
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
  document.getElementById(tabId).classList.add("active");
  btn.classList.add("active");
  if (tabId === "tab-eval") drawLossChart();
}

function fillFormFromSample(s) {
  CODES.forEach((c) => {
    const el = document.getElementById("f_" + c);
    if (el && s.features[c] !== undefined) el.value = s.features[c];
  });
  document.getElementById("current_sample_title").textContent =
    `Mẫu ${s.ma_mau} — ${s.dia_diem} (pH ${parseFloat(s.features.ph).toFixed(2)})`;
}

function onSelectSample() {
  const idx = parseInt(document.getElementById("sample_select").value, 10);
  if (samplesList[idx]) {
    fillFormFromSample(samplesList[idx]);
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
    `p(an toàn) = ${d.probability} ${d.label === 1 ? "≥" : "<"} θ (${d.threshold.toFixed(2)})`;

  const card = document.getElementById("result_card");
  card.className = "card result-card" + (d.label === 1 ? " safe" : "");
  const fill = document.getElementById("gauge_fill");
  fill.style.width = Math.max(2, d.probability_pct) + "%";
  fill.style.background = d.label === 1 ? "#059669" : "#dc2626";

  document.getElementById("warn_list").innerHTML = (d.warnings || []).map((w) => `<li>${w}</li>`).join("");
  updateMetrics(d.test_metrics);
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
    `<strong>${out.total} mẫu nước</strong>: <span style="color:#dc2626;">${out.unsafe_count} cần xử lý</span> • <span style="color:#059669;">${out.safe_count} đạt chuẩn</span>`;

  document.getElementById("csv_tbody").innerHTML = out.results.map((r, i) => `
    <tr onclick="inspectBatchRow(${i})">
      <td><strong>${r.ma_mau}</strong></td>
      <td style="text-align:left;">${r.dia_diem}</td>
      <td>pH ${r.ph} • ${r.turbidity} NTU</td>
      <td><strong>${r.probability_pct}%</strong></td>
      <td>${r.label === 1 ? '<span class="tag-ok">ĐẠT CHUẨN</span>' : '<span class="tag-hi">CẦN XỬ LÝ</span>'}</td>
    </tr>
  `).join("");
}

function inspectBatchRow(i) {
  const r = lastBatchRows[i];
  if (!r) return;
  fillFormFromSample({ ma_mau: r.ma_mau, dia_diem: r.dia_diem, features: r.features });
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
  line(tr, "#0284c7"); line(va, "#dc2626");

  if (lossData.bestEpoch >= 1 && lossData.bestEpoch <= n) {
    const bx = xOf(lossData.bestEpoch - 1);
    ctx.strokeStyle = "#059669"; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(bx, pT); ctx.lineTo(bx, H - pB); ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.fillStyle = "#0284c7"; ctx.fillText("● Train Loss", pL + 6, 15);
  ctx.fillStyle = "#dc2626"; ctx.fillText("● Val Loss", pL + 95, 15);
  ctx.fillStyle = "#059669"; ctx.fillText(`| Best Epoch ${lossData.bestEpoch}`, pL + 172, 15);
}

async function retrainModel() {
  const btn = document.getElementById("btn_retrain");
  btn.disabled = true; btn.textContent = "Đang học...";
  const res = await fetch("/api/retrain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      lr: parseFloat(document.getElementById("rt_lr").value),
      epochs: parseInt(document.getElementById("rt_ep").value, 10),
      threshold: parseFloat(document.getElementById("f_thr").value),
    }),
  });
  const out = await res.json();
  lossData = { train: out.train_losses, val: out.val_losses, bestEpoch: out.best_epoch };
  document.getElementById("lbl_best_ep").textContent = `Epoch ${out.best_epoch} / ${out.epochs_ran}`;
  document.getElementById("lbl_grad").textContent = `${out.grad_check.max_error} (${out.grad_check.passed ? "ĐẠT" : "LỆCH"})`;
  document.getElementById("cmp_tbody").innerHTML = out.comparison.map((r) => `
    <tr class="${r.highlight ? "row-hi" : ""}">
      <td style="text-align:left;">${r.name}</td><td>${r.params}</td>
      <td>${r.accuracy}%</td><td>${r.precision}%</td><td>${r.recall}%</td><td>${r.f1}%</td><td><strong>${r.FP}</strong></td>
    </tr>
  `).join("");
  drawLossChart();
  await predictNow();
  await uploadCsv(true);
  document.getElementById("rt_status").textContent = `Đã huấn luyện xong (lr=${out.lr}, dừng tại epoch ${out.epochs_ran})!`;
  btn.disabled = false; btn.textContent = "Huấn luyện lại";
}

window.addEventListener("DOMContentLoaded", () => {
  onSelectSample();
  uploadCsv(true);
  const tabParam = new URLSearchParams(window.location.search).get("tab");
  if (tabParam === "eval") {
    const evalBtn = document.querySelectorAll(".tab-btn")[1];
    if (evalBtn) switchTab("tab-eval", evalBtn);
  }
});
