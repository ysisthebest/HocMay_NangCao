/* CardioScreen 70K — Medical Cyan/Teal UI (5 views, 100% offline) */
const CODES = ["age_years","gender","height","weight","ap_hi","ap_lo","cholesterol","gluc","smoke","alco","active"];

let patientsList = window.INITIAL_PATIENTS || [];
let summaryInit = window.INITIAL_SUMMARY || { valBestThreshold: 0.45, metrics: null, trainingHistory: [] };
let lossData = window.INITIAL_LOSS || { train: [], val: [], bestEpoch: 1 };
let rocData = window.INITIAL_ROC || null;
let edaData = window.EDA_DATA || null;
let trainingHistory = summaryInit.trainingHistory || [];

let selectedId = patientsList.length ? patientsList[0].id : null;
let tierFilter = "all";
let valBestThreshold = summaryInit.valBestThreshold || 0.45;
let costBestThreshold = null;
let costCurveData = null;
let currentPred = null;
let whatIfTimer = null;
let toastTimer = null;

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function showToast(msg, isError = false) {
  const el = document.getElementById("toast_banner");
  if (!el) return;
  el.textContent = msg;
  el.className = isError
    ? "fixed bottom-5 right-5 z-[1000] max-w-md px-4 py-3 rounded-xl shadow-lg border text-[13px] font-medium bg-red-50 border-red-200 text-red-700"
    : "fixed bottom-5 right-5 z-[1000] max-w-md px-4 py-3 rounded-xl shadow-lg border text-[13px] font-medium bg-emerald-50 border-emerald-200 text-emerald-700";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 4000);
}

function toggleEmptyDetail(isEmpty) {
  const emptyEl = document.getElementById("empty_detail_state");
  const wrapEl = document.getElementById("detail_cards_wrap");
  if (!emptyEl || !wrapEl) return;
  emptyEl.classList.toggle("hidden", !isEmpty);
  wrapEl.classList.toggle("hidden", isEmpty);
}

function shortTierTag(tier) {
  if (tier === "high") return '<span class="tag-hi">Cao</span>';
  if (tier === "medium") return '<span class="tag-med">Theo dõi</span>';
  return '<span class="tag-ok">Thấp</span>';
}

function statusChipHtml(st) {
  if (st === "Đã khám") return `<span class="st-chip st-done">${esc(st)}</span>`;
  if (st === "Tái khám") return `<span class="st-chip st-re">${esc(st)}</span>`;
  return `<span class="st-chip">${esc(st || "Chờ khám")}</span>`;
}

function getSelectedPatient() {
  return patientsList.find((p) => p.id === selectedId) || null;
}

function switchTab(tabId) {
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach((b) => {
    const isAct = b.getAttribute("data-tab") === tabId;
    b.classList.toggle("active", isAct);
    const badge = b.querySelector("span:first-child");
    if (badge) {
      badge.className = isAct
        ? "w-5 h-5 rounded-md bg-brand-50 text-brand-600 text-[11px] font-bold flex items-center justify-center"
        : "w-5 h-5 rounded-md bg-slate-100 text-slate-600 text-[11px] font-bold flex items-center justify-center";
    }
  });
  const pane = document.getElementById(tabId);
  if (pane) pane.classList.add("active");

  const titles = {
    "tab-screen": "Sàng lọc", "tab-whatif": "Mô phỏng What-if",
    "tab-history": "Khám & Lịch sử", "tab-eval": "Đánh giá mô hình", "tab-eda": "Dữ liệu 70K",
  };
  const h = document.getElementById("page_heading");
  if (h && titles[tabId]) h.textContent = titles[tabId];

  if (tabId === "tab-whatif") updateWhatIfNow();
  if (tabId === "tab-eval") { drawLossChart(); drawRocChart(); if (costCurveData) drawCostChart(costCurveData); }
  if (tabId === "tab-eda") drawAllEdaCharts();
}

function setTierFilter(tier, btn) {
  tierFilter = tier;
  document.querySelectorAll(".filter-bar .pill-btn").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  renderPatientTable();
}

function renderPatientTable() {
  const q = (document.getElementById("search_input").value || "").trim().toLowerCase();
  const stFilter = document.getElementById("status_filter").value;

  const filtered = patientsList.filter((p) => {
    if (tierFilter !== "all" && p.risk_tier !== tierFilter) return false;
    if (stFilter !== "all" && (p.status || "Chờ khám") !== stFilter) return false;
    if (q && !`${p.id} ${p.name}`.toLowerCase().includes(q)) return false;
    return true;
  });

  const nHigh = patientsList.filter((p) => p.risk_tier === "high").length;
  const nMed = patientsList.filter((p) => p.risk_tier === "medium").length;
  const nWait = patientsList.filter((p) => (p.status || "Chờ khám") === "Chờ khám").length;
  const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
  setTxt("kpi_total", patientsList.length);
  setTxt("kpi_high", nHigh);
  setTxt("kpi_med", nMed);
  setTxt("kpi_wait", nWait);

  const tbody = document.getElementById("csv_tbody");
  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="text-slate-400">Không có hồ sơ phù hợp</td></tr>`;
    return;
  }
  tbody.innerHTML = filtered.map((r) => {
    const sexTxt = parseInt(r.features.gender, 10) === 1 ? "Nam" : "Nữ";
    return `
      <tr class="${r.id === selectedId ? "selected" : ""}" onclick="selectPatient('${esc(r.id)}')">
        <td><strong>${esc(r.id)}</strong></td>
        <td style="text-align:left;">${esc(r.name)}</td>
        <td>${Math.round(r.features.age_years)}/${sexTxt}</td>
        <td><strong>${r.prob}%</strong></td>
        <td>${shortTierTag(r.risk_tier)}</td>
        <td>${statusChipHtml(r.status)}</td>
      </tr>
    `;
  }).join("");
}

function fillFormFromPatient(p) {
  if (!p) return;
  CODES.forEach((c) => { const el = document.getElementById("f_" + c); if (el && p.features[c] !== undefined) el.value = p.features[c]; });
  const sexTxt = parseInt(p.features.gender, 10) === 1 ? "Nam" : "Nữ";
  const labelFull = `${p.id} — ${p.name} (${Math.round(p.features.age_years)} tuổi, ${sexTxt})`;
  document.getElementById("current_patient_title").textContent = labelFull;
  const hdrP = document.getElementById("hdr_active_patient");
  if (hdrP) hdrP.textContent = `${p.id} · ${p.name}`;
  const wiP = document.getElementById("wi_patient_name");
  if (wiP) wiP.textContent = labelFull;

  document.getElementById("cl_status").value = p.status || "Chờ khám";
  document.getElementById("cl_action").value = p.action_plan || "";
  document.getElementById("cl_note").value = p.note || "";
  document.getElementById("cl_template").value = "";
  document.getElementById("clinical_save_status").textContent = "";
  document.getElementById("feat_save_status").textContent = "";
  resetWhatIf(true);
}

async function selectPatient(id) {
  selectedId = id;
  renderPatientTable();
  const p = getSelectedPatient();
  if (!p) { toggleEmptyDetail(true); return; }
  toggleEmptyDetail(false);
  fillFormFromPatient(p);
  await predictNow(false);
  await loadPatientHistory(id);
}

async function refreshPatients(keepSelection = true) {
  const thr = parseFloat(document.getElementById("f_thr").value);
  const res = await fetch(`/api/patients?threshold=${thr.toFixed(2)}`);
  const out = await res.json();
  if (!res.ok || !out.ok) return;
  patientsList = out.patients || [];
  if (!keepSelection || !patientsList.some((p) => p.id === selectedId)) selectedId = patientsList.length ? patientsList[0].id : null;
  renderPatientTable();
}

function applyValThreshold() {
  document.getElementById("f_thr").value = valBestThreshold.toFixed(2);
  onThresholdChange();
}

function onThresholdChange() {
  const val = parseFloat(document.getElementById("f_thr").value).toFixed(2);
  document.getElementById("lbl_thr").textContent = val;
  document.getElementById("lbl_thr_eval").textContent = val;
  const ht = document.getElementById("hdr_thr");
  if (ht) ht.textContent = val;
  predictNow(false);
  refreshPatients(true);
  updateWhatIfNow();
}

function collectFormFeatures(prefix = "f_") {
  const features = {};
  for (const c of CODES) {
    const raw = document.getElementById(prefix + c).value;
    if (raw === "") return null;
    features[c] = parseFloat(raw);
  }
  return features;
}

async function predictNow(saveHistory = false) {
  const features = collectFormFeatures("f_");
  if (!features) return;
  const threshold = parseFloat(document.getElementById("f_thr").value);
  try {
    const res = await fetch("/api/predict", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features, threshold, patient_id: selectedId, save_history: saveHistory }),
    });
    const d = await res.json();
    if (!res.ok || d.ok === false) { showToast(d.error || "Chỉ số không hợp lệ.", true); return; }

    currentPred = d;
    document.getElementById("res_prob").textContent = d.prob + "%";
    document.getElementById("res_formula").textContent = `θ = ${d.threshold.toFixed(2)} · Nhãn ${d.label}`;
    if (d.computed) {
      document.getElementById("res_derived").textContent = `BMI: ${d.computed.bmi} · Hiệu áp: ${d.computed.pulse_pressure} mmHg`;
    }
    const badge = document.getElementById("res_badge");
    badge.textContent = d.risk_label;
    badge.className = d.risk_tier === "high" ? "tag-hi" : (d.risk_tier === "medium" ? "tag-med" : "tag-ok");

    document.getElementById("warn_list").innerHTML = (d.recommendations || []).map((r) => `
      <li class="rec-item"><div class="rec-flag">${esc(r.flag)}</div><div class="rec-advice">${esc(r.advice)}</div></li>
    `).join("");

    drawXaiChart(d.contributions || []);
    updateMetrics(d.test_metrics);
    if (d.history) renderHistoryRows(d.history);
  } catch (e) {
    showToast("Không thể kết nối tới máy chủ.", true);
  }
}

/* What-if */
function resetWhatIf(skipFetch = false) {
  const p = getSelectedPatient();
  if (!p) return;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const f = p.features;
  document.getElementById("wi_weight").value = clamp(f.weight, 40, 140);
  document.getElementById("wi_ap_hi").value = clamp(f.ap_hi, 80, 200);
  document.getElementById("wi_ap_lo").value = clamp(f.ap_lo, 50, 130);
  document.getElementById("wi_cholesterol").value = String(Math.round(f.cholesterol));
  document.getElementById("wi_smoke").value = String(Math.round(f.smoke));
  document.getElementById("wi_active").value = String(Math.round(f.active));
  updateWhatIfLabels();

  if (!skipFetch) updateWhatIfNow();
  else {
    document.getElementById("wi_base_prob").textContent = p.prob + "%";
    document.getElementById("wi_sim_prob").textContent = p.prob + "%";
    document.getElementById("wi_sim_bmi").textContent = `${p.bmi} kg/m²`;
    const dEl = document.getElementById("wi_delta");
    dEl.textContent = "0.0%"; dEl.className = "wi-delta-flat text-lg";
    const bEl = document.getElementById("wi_sim_badge");
    bEl.textContent = p.risk_label;
    bEl.className = p.risk_tier === "high" ? "tag-hi" : (p.risk_tier === "medium" ? "tag-med" : "tag-ok");
    drawWhatIfChart(p.prob, p.prob, parseFloat(document.getElementById("f_thr").value) * 100);
  }
}

function updateWhatIfLabels() {
  document.getElementById("wi_lbl_weight").textContent = `${document.getElementById("wi_weight").value} kg`;
  document.getElementById("wi_lbl_ap_hi").textContent = `${document.getElementById("wi_ap_hi").value} mmHg`;
  document.getElementById("wi_lbl_ap_lo").textContent = `${document.getElementById("wi_ap_lo").value} mmHg`;
}

function onWhatIfChange() {
  updateWhatIfLabels();
  clearTimeout(whatIfTimer);
  whatIfTimer = setTimeout(updateWhatIfNow, 80);
}

async function updateWhatIfNow() {
  const p = getSelectedPatient();
  if (!p) return;
  let apHi = parseFloat(document.getElementById("wi_ap_hi").value);
  let apLo = parseFloat(document.getElementById("wi_ap_lo").value);
  if (apHi <= apLo) { apLo = Math.max(50, apHi - 10); document.getElementById("wi_ap_lo").value = apLo; updateWhatIfLabels(); }
  const simFeatures = {
    ...p.features,
    weight: parseFloat(document.getElementById("wi_weight").value),
    ap_hi: apHi, ap_lo: apLo,
    cholesterol: parseFloat(document.getElementById("wi_cholesterol").value),
    smoke: parseFloat(document.getElementById("wi_smoke").value),
    active: parseFloat(document.getElementById("wi_active").value),
  };
  const threshold = parseFloat(document.getElementById("f_thr").value);
  const res = await fetch("/api/predict_whatif", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ base_features: p.features, sim_features: simFeatures, threshold }),
  });
  const d = await res.json();
  if (!res.ok || !d.ok) return;

  document.getElementById("wi_base_prob").textContent = d.base_prob + "%";
  document.getElementById("wi_sim_prob").textContent = d.sim_prob + "%";
  document.getElementById("wi_sim_bmi").textContent = `${d.sim_bmi} kg/m²`;
  const dEl = document.getElementById("wi_delta");
  const sign = d.delta > 0 ? "+" : "";
  dEl.textContent = `${sign}${d.delta.toFixed(1)}%`;
  dEl.className = (d.delta < -0.05 ? "wi-delta-good" : (d.delta > 0.05 ? "wi-delta-bad" : "wi-delta-flat")) + " text-lg";
  const bEl = document.getElementById("wi_sim_badge");
  bEl.textContent = d.sim_tier_label;
  bEl.className = d.sim_tier === "high" ? "tag-hi" : (d.sim_tier === "medium" ? "tag-med" : "tag-ok");
  drawWhatIfChart(d.base_prob, d.sim_prob, threshold * 100);
}

function drawWhatIfChart(baseP, simP, thrP) {
  const c = document.getElementById("whatifCanvas");
  if (!c) return;
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height, pL = 95, pR = 52, pT = 20, pB = 24;
  ctx.clearRect(0, 0, W, H);
  const barW = W - pL - pR;
  const xOf = (v) => pL + (Math.max(0, Math.min(100, v)) / 100) * barW;

  ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b"; ctx.font = "10.5px Segoe UI, Arial";
  [0, 25, 50, 75, 100].forEach((v) => {
    const x = xOf(v);
    ctx.beginPath(); ctx.moveTo(x, pT); ctx.lineTo(x, H - pB); ctx.stroke();
    ctx.textAlign = "center"; ctx.fillText(v + "%", x, H - 6);
  });

  const rows = [
    { label: "Hiện tại", val: baseP, color: "#64748b" },
    { label: "Mô phỏng", val: simP, color: simP < baseP ? "#059669" : "#0891b2" },
  ];
  rows.forEach((r, i) => {
    const y = pT + 14 + i * 52;
    ctx.fillStyle = "#f1f5f9"; ctx.fillRect(pL, y, barW, 28);
    ctx.fillStyle = r.color; ctx.fillRect(pL, y, (r.val / 100) * barW, 28);
    ctx.fillStyle = "#0f172a"; ctx.font = "600 12px Segoe UI, Arial"; ctx.textAlign = "right";
    ctx.fillText(r.label, pL - 10, y + 18);
    ctx.fillStyle = r.color; ctx.textAlign = "left";
    ctx.fillText(r.val.toFixed(1) + "%", xOf(r.val) + 6, y + 18);
  });

  const tx = xOf(thrP);
  ctx.strokeStyle = "#dc2626"; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(tx, pT); ctx.lineTo(tx, H - pB); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#dc2626"; ctx.font = "10.5px Segoe UI, Arial"; ctx.textAlign = "center";
  ctx.fillText(`θ=${(thrP/100).toFixed(2)}`, tx, 13);
  ctx.textAlign = "left";
}

/* Clinical notes & history */
function insertNoteTemplate() {
  const sel = document.getElementById("cl_template");
  if (!sel.value) return;
  const box = document.getElementById("cl_note");
  box.value = box.value.trim() ? `${box.value.trim()}\n${sel.value}` : sel.value;
  sel.value = "";
}

async function saveClinicalInfo() {
  if (!selectedId) return;
  const res = await fetch(`/api/patients/${encodeURIComponent(selectedId)}/clinical`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      status: document.getElementById("cl_status").value,
      action_plan: document.getElementById("cl_action").value,
      note: document.getElementById("cl_note").value,
    }),
  });
  const d = await res.json();
  if (!res.ok || !d.ok) { showToast(d.error || "Lưu thất bại.", true); return; }
  const p = getSelectedPatient();
  if (p) { p.status = d.patient.status; p.action_plan = d.patient.action_plan; p.note = d.patient.note; }
  renderPatientTable();
  document.getElementById("clinical_save_status").textContent = "Đã lưu.";
  showToast("Đã lưu ghi chú.");
}

async function saveCurrentFeatures() {
  const p = getSelectedPatient();
  if (!p) return;
  const features = collectFormFeatures("f_");
  if (!features) { showToast("Vui lòng nhập đầy đủ chỉ số.", true); return; }
  const threshold = parseFloat(document.getElementById("f_thr").value);
  const res = await fetch("/api/patients", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id: p.id, name: p.name, features, threshold }),
  });
  const d = await res.json();
  if (!res.ok || !d.ok) { showToast(d.error || "Lưu thất bại.", true); return; }
  await refreshPatients(true);
  await predictNow(false);
  renderHistoryRows(d.history || []);
  resetWhatIf(true);
  document.getElementById("feat_save_status").textContent = "Đã lưu.";
  showToast("Đã lưu chỉ số và ghi lịch sử.");
}

async function loadPatientHistory(pid) {
  const res = await fetch(`/api/patients/${encodeURIComponent(pid)}/history`);
  const d = await res.json();
  if (res.ok && d.ok) renderHistoryRows(d.history || []);
}

function renderHistoryRows(rows) {
  const tb = document.getElementById("history_tbody");
  if (!rows || !rows.length) { tb.innerHTML = `<tr><td colspan="5" class="text-slate-400">Chưa có lịch sử</td></tr>`; return; }
  tb.innerHTML = rows.map((r) => `
    <tr>
      <td>${esc(r.created_at)}</td><td>${esc(r.model_version)}</td>
      <td><strong>${r.prob}%</strong></td><td>${parseFloat(r.threshold).toFixed(2)}</td>
      <td>${shortTierTag(r.risk_tier)}</td>
    </tr>
  `).join("");
}

/* Modal & CSV & Print */
function openNewPatientModal() {
  document.getElementById("np_error").textContent = "";
  document.getElementById("np_id").value = `BN-${String(patientsList.length + 1).padStart(3, "0")}`;
  document.getElementById("np_name").value = "";
  document.getElementById("new_patient_modal").classList.add("open");
}
function closeNewPatientModal() { document.getElementById("new_patient_modal").classList.remove("open"); }

async function submitNewPatient() {
  const id = document.getElementById("np_id").value.trim();
  const name = document.getElementById("np_name").value.trim();
  const errEl = document.getElementById("np_error");
  if (!id || !name) { errEl.textContent = "Vui lòng nhập mã BN và họ tên."; return; }
  const features = collectFormFeatures("np_");
  if (!features) { errEl.textContent = "Vui lòng nhập đầy đủ chỉ số."; return; }
  const threshold = parseFloat(document.getElementById("f_thr").value);
  const res = await fetch("/api/patients", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id, name, features, threshold }),
  });
  const d = await res.json();
  if (!res.ok || !d.ok) { errEl.textContent = d.error || "Lưu thất bại."; return; }
  closeNewPatientModal();
  await refreshPatients(false);
  await selectPatient(d.patient.id);
  showToast(`Đã thêm ${d.patient.id}.`);
}

async function deleteCurrentPatient() {
  const p = getSelectedPatient();
  if (!p || !confirm(`Xóa hồ sơ ${p.id} — ${p.name}?`)) return;
  const res = await fetch(`/api/patients/${encodeURIComponent(p.id)}`, { method: "DELETE" });
  const d = await res.json();
  if (!res.ok || !d.ok) { showToast(d.error || "Xóa thất bại.", true); return; }
  showToast(`Đã xóa ${p.id}.`);
  await refreshPatients(false);
  if (selectedId) await selectPatient(selectedId);
  else toggleEmptyDetail(true);
}

async function uploadCsv() {
  const formData = new FormData();
  const fileInput = document.getElementById("csv_file");
  if (fileInput.files.length > 0) formData.append("file", fileInput.files[0]);
  formData.append("threshold", document.getElementById("f_thr").value);
  const res = await fetch("/api/predict_csv", { method: "POST", body: formData });
  const out = await res.json();
  if (!res.ok || !out.ok) { showToast(out.error || "File CSV không hợp lệ.", true); return; }
  patientsList = out.results || [];
  if (!patientsList.some((p) => p.id === selectedId)) selectedId = patientsList.length ? patientsList[0].id : null;
  renderPatientTable();
  if (selectedId) await selectPatient(selectedId);
  else toggleEmptyDetail(true);
  showToast(`Đã nạp ${patientsList.length} hồ sơ.`);
}

function exportCsv() {
  const thr = parseFloat(document.getElementById("f_thr").value).toFixed(2);
  window.location.href = `/api/export_csv?threshold=${thr}`;
}

function printScreeningSheet() {
  const p = getSelectedPatient();
  if (!p || !currentPred) return;
  const nowStr = new Date().toLocaleString("vi-VN");
  const f = p.features;
  const sexTxt = parseInt(f.gender, 10) === 1 ? "Nam" : "Nữ";
  const recRows = (currentPred.recommendations || []).map((r) => `<tr><td>${esc(r.flag)}</td><td>${esc(r.advice)}</td></tr>`).join("");
  const factorRows = (currentPred.contributions || []).slice(0, 5).map((it) => `
    <tr><td>${esc(it.label)}</td><td>${esc(it.raw_val)}</td><td>${it.score >= 0 ? "+" : ""}${it.score.toFixed(3)}</td><td>${it.score >= 0 ? "Tăng nguy cơ" : "Giảm nguy cơ"}</td></tr>
  `).join("");

  document.getElementById("print_sheet").innerHTML = `
    <div class="ps-head">
      <div><div class="ps-title">PHIẾU KẾT QUẢ SÀNG LỌC NGUY CƠ TIM MẠCH</div><div>CardioScreen 70K — MLP (${esc(currentPred.model_version || summaryInit.modelVersion)})</div></div>
      <div class="ps-meta"><div>Ngày giờ in: ${esc(nowStr)}</div><div>Mã hồ sơ: <strong>${esc(p.id)}</strong></div></div>
    </div>
    <div class="ps-section">
      <h3>1. Thông tin bệnh nhân</h3>
      <div class="ps-grid">
        <div>Họ tên: <strong>${esc(p.name)}</strong></div>
        <div>Tuổi / Giới: <strong>${Math.round(f.age_years)} / ${sexTxt}</strong></div>
        <div>Cao / Nặng / BMI: <strong>${f.height} cm / ${f.weight} kg / ${currentPred.computed.bmi}</strong></div>
        <div>Huyết áp: <strong>${f.ap_hi}/${f.ap_lo} mmHg</strong></div>
        <div>Trạng thái: <strong>${esc(p.status || "Chờ khám")}</strong></div>
        <div>Hướng xử lý: <strong>${esc(p.action_plan || "Chưa cập nhật")}</strong></div>
      </div>
    </div>
    <div class="ps-section">
      <h3>2. Kết quả sàng lọc</h3>
      <div class="ps-verdict"><span>Xác suất: ${currentPred.prob}% (θ = ${currentPred.threshold.toFixed(2)})</span><span>Mức nguy cơ: ${esc(currentPred.risk_label)}</span></div>
    </div>
    <div class="ps-section"><h3>3. Dấu hiệu &amp; khuyến nghị</h3><table class="ps-table"><thead><tr><th>Dấu hiệu</th><th>Khuyến nghị</th></tr></thead><tbody>${recRows}</tbody></table></div>
    <div class="ps-section"><h3>4. Yếu tố ảnh hưởng (Gradient × Input)</h3><table class="ps-table"><thead><tr><th>Chỉ số</th><th>Giá trị</th><th>Điểm</th><th>Tác động</th></tr></thead><tbody>${factorRows}</tbody></table></div>
    <div class="ps-section"><h3>5. Ghi chú bác sĩ</h3><div style="min-height:48px; border:1px solid #cbd5e1; padding:8px;">${esc(p.note || "Không có ghi chú thêm.")}</div></div>
    <div class="ps-disclaimer">Kết quả tham khảo hỗ trợ sàng lọc ban đầu, không thay thế chẩn đoán lâm sàng của bác sĩ.</div>
    <div class="ps-sign"><div class="ps-sign-box"><div><strong>Bác sĩ / Người sàng lọc</strong></div><div style="font-size:11px;color:#475569;">(Ký và ghi rõ họ tên)</div><div class="ps-sign-space"></div></div></div>
  `;
  window.print();
}

/* Charts (Medical Cyan #0891b2 + Health Green #059669 + Red #dc2626) */
function drawXaiChart(items) {
  const c = document.getElementById("xaiCanvas");
  if (!c || !items.length) return;
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  const top = items.slice(0, 7);
  const pL = 165, pR = 48, pT = 8, pB = 8;
  const rowH = (H - pT - pB) / top.length;
  const maxAbs = Math.max(0.25, ...top.map((it) => Math.abs(it.score)));
  const zeroX = pL + (W - pL - pR) * 0.48;
  const halfW = (W - pL - pR) * 0.46;

  ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(zeroX, pT); ctx.lineTo(zeroX, H - pB); ctx.stroke();

  top.forEach((it, idx) => {
    const y = pT + idx * rowH + 3;
    const bh = Math.max(10, rowH - 6);
    const bw = (Math.abs(it.score) / maxAbs) * halfW;
    const x = it.score >= 0 ? zeroX : zeroX - bw;
    ctx.fillStyle = it.score >= 0 ? "#dc2626" : "#059669";
    ctx.fillRect(x, y, bw, bh);
    ctx.fillStyle = "#0f172a"; ctx.font = "11px Segoe UI, Arial"; ctx.textAlign = "right";
    ctx.fillText(`${it.label} (${it.raw_val})`, pL - 8, y + bh - 2);
    ctx.fillStyle = it.score >= 0 ? "#dc2626" : "#059669"; ctx.font = "bold 10.5px Segoe UI, Arial";
    if (it.score >= 0) { ctx.textAlign = "left"; ctx.fillText("+" + it.score.toFixed(2), zeroX + bw + 4, y + bh - 2); }
    else { ctx.textAlign = "right"; ctx.fillText(it.score.toFixed(2), zeroX - bw - 4, y + bh - 2); }
  });
  ctx.textAlign = "left";
}

function updateMetrics(m) {
  if (!m) return;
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
  const W = c.width, H = c.height, pL = 40, pR = 14, pT = 22, pB = 24;
  ctx.clearRect(0, 0, W, H);
  const tr = lossData.train, va = lossData.val, n = tr.length;
  if (!n) return;
  const maxY = Math.min(1.5, Math.max(...tr, ...va) * 1.08);
  const xOf = (i) => pL + (i / Math.max(1, n - 1)) * (W - pL - pR);
  const yOf = (v) => H - pB - (Math.min(maxY, v) / Math.max(0.01, maxY)) * (H - pT - pB);

  ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b"; ctx.font = "10.5px Segoe UI, Arial";
  for (let k = 0; k <= 4; k++) {
    const val = (k / 4) * maxY, y = yOf(val);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.fillText(val.toFixed(2), 5, y + 3);
  }
  const line = (arr, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    arr.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v))));
    ctx.stroke();
  };
  line(tr, "#0891b2"); line(va, "#dc2626");
  if (lossData.bestEpoch >= 1 && lossData.bestEpoch <= n) {
    const bx = xOf(lossData.bestEpoch - 1);
    ctx.strokeStyle = "#059669"; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(bx, pT); ctx.lineTo(bx, H - pB); ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.fillStyle = "#0891b2"; ctx.fillText("— Train", pL + 4, 14);
  ctx.fillStyle = "#dc2626"; ctx.fillText("— Val", pL + 66, 14);
  ctx.fillStyle = "#059669"; ctx.fillText(`| Best: ${lossData.bestEpoch}`, pL + 118, 14);
}

function onOptimizerChange() {
  document.getElementById("rt_lr").value = document.getElementById("rt_opt").value === "adam" ? "0.005" : "0.02";
}

function drawRocChart() {
  const c = document.getElementById("rocCanvas");
  if (!c || !rocData) return;
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height, pL = 40, pR = 14, pT = 16, pB = 26;
  ctx.clearRect(0, 0, W, H);
  const xOf = (v) => pL + v * (W - pL - pR);
  const yOf = (v) => H - pB - v * (H - pT - pB);

  ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b"; ctx.font = "10.5px Segoe UI, Arial";
  for (let k = 0; k <= 4; k++) {
    const val = k * 0.25, y = yOf(val), x = xOf(val);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(val.toFixed(2), pL - 5, y + 3);
    ctx.textAlign = "center"; ctx.fillText(val.toFixed(2), x, H - pB + 14);
  }
  ctx.strokeStyle = "#94a3b8"; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(xOf(0), yOf(0)); ctx.lineTo(xOf(1), yOf(1)); ctx.stroke();
  ctx.setLineDash([]);

  const drawCurve = (curve, color, lw) => {
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.beginPath();
    curve.fpr.forEach((fx, i) => { const px = xOf(fx), py = yOf(curve.tpr[i]); if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
    ctx.stroke();
  };
  drawCurve(rocData.pla, "#94a3b8", 1.5);
  drawCurve(rocData.mlp1, "#059669", 1.8);
  drawCurve(rocData.mlp2, "#0891b2", 2.3);

  ctx.textAlign = "left"; ctx.font = "11px Segoe UI, Arial";
  const lx = W - 196, ly = H - pB - 52;
  ctx.fillStyle = "rgba(255,255,255,0.95)"; ctx.fillRect(lx - 6, ly - 13, 188, 56);
  ctx.strokeStyle = "#e2e8f0"; ctx.strokeRect(lx - 6, ly - 13, 188, 56);
  ctx.fillStyle = "#0891b2"; ctx.fillText(`MLP 2 lớp: ${(rocData.mlp2.auc*100).toFixed(1)}%`, lx, ly);
  ctx.fillStyle = "#059669"; ctx.fillText(`MLP 1 lớp: ${(rocData.mlp1.auc*100).toFixed(1)}%`, lx, ly + 16);
  ctx.fillStyle = "#64748b"; ctx.fillText(`PLA: ${(rocData.pla.auc*100).toFixed(1)}%`, lx, ly + 32);
}

async function calcCostThreshold() {
  const cost_fn = parseFloat(document.getElementById("cost_fn").value);
  const cost_fp = parseFloat(document.getElementById("cost_fp").value);
  const res = await fetch("/api/cost_threshold", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cost_fn, cost_fp }),
  });
  const d = await res.json();
  if (!res.ok || !d.ok) { showToast(d.error || "Chi phí không hợp lệ.", true); return; }
  costBestThreshold = d.threshold;
  costCurveData = d;
  document.getElementById("btn_apply_cost_thr").disabled = false;
  document.getElementById("cost_summary").innerHTML =
    `Val θ* = <strong>${d.threshold.toFixed(2)}</strong> (Chi phí: ${d.expected_cost}) · Test: FN=${d.test_metrics.FN}, FP=${d.test_metrics.FP}, Recall=${d.test_metrics.recall}%, Acc=${d.test_metrics.accuracy}%`;
  drawCostChart(d);
}

function applyCostThreshold() {
  if (costBestThreshold === null) return;
  document.getElementById("f_thr").value = costBestThreshold.toFixed(2);
  onThresholdChange();
  switchTab("tab-screen");
  showToast(`Đã áp dụng θ = ${costBestThreshold.toFixed(2)}.`);
}

function drawCostChart(d) {
  const c = document.getElementById("costCanvas");
  if (!c || !d || !d.curve) return;
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height, pL = 44, pR = 14, pT = 18, pB = 26;
  ctx.clearRect(0, 0, W, H);
  const pts = d.curve;
  const maxC = Math.max(0.05, ...pts.map((p) => p.cost)) * 1.1;
  const xOf = (th) => pL + ((th - 0.05) / 0.90) * (W - pL - pR);
  const yOf = (val) => H - pB - (val / maxC) * (H - pT - pB);

  ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b"; ctx.font = "10px Segoe UI, Arial";
  for (let k = 0; k <= 4; k++) {
    const val = (k / 4) * maxC, y = yOf(val);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(val.toFixed(2), pL - 5, y + 3);
  }
  [0.05, 0.25, 0.5, 0.75, 0.95].forEach((t) => { ctx.textAlign = "center"; ctx.fillText(t.toFixed(2), xOf(t), H - pB + 14); });

  ctx.strokeStyle = "#0891b2"; ctx.lineWidth = 2.2; ctx.beginPath();
  pts.forEach((pt, i) => { const x = xOf(pt.threshold), y = yOf(pt.cost); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
  ctx.stroke();

  const bx = xOf(d.threshold), by = yOf(d.expected_cost);
  ctx.fillStyle = "#dc2626"; ctx.beginPath(); ctx.arc(bx, by, 4.5, 0, Math.PI * 2); ctx.fill();
  ctx.textAlign = "left"; ctx.fillText(`θ*=${d.threshold.toFixed(2)}`, Math.min(W - 60, bx + 7), Math.max(14, by - 5));
}

function renderTrainingHistory(rows) {
  const tb = document.getElementById("train_hist_tbody");
  if (!tb) return;
  if (!rows || !rows.length) { tb.innerHTML = `<tr><td colspan="8" class="text-slate-400">Chưa có lịch sử</td></tr>`; return; }
  tb.innerHTML = [...rows].reverse().map((r) => `
    <tr>
      <td><strong>${esc(r.version)}</strong></td><td>${esc(String(r.optimizer).toUpperCase())}</td>
      <td>${r.lr}</td><td>${r.best_epoch}/${r.epochs_ran}</td>
      <td><strong class="text-brand-700">${r.auc}%</strong></td><td>${r.f1}%</td>
      <td>${r.brier}</td><td>${parseFloat(r.val_threshold).toFixed(2)}</td>
    </tr>
  `).join("");
}

async function runKFold() {
  const btn = document.getElementById("btn_kfold");
  const st = document.getElementById("kfold_status");
  btn.disabled = true; btn.textContent = "Đang chạy...";
  st.textContent = "Đang chạy 5-Fold CV...";
  const res = await fetch("/api/kfold", { method: "POST" });
  const out = await res.json();
  document.getElementById("kfold_tbody").innerHTML = out.summary.map((s) => `
    <tr class="${s.highlight ? "row-hi" : ""}">
      <td style="text-align:left;">${esc(s.name)}</td>
      <td><strong>${s.acc_mean}%</strong> ± ${s.acc_std}%</td>
      <td>${s.f1_mean}% ± ${s.f1_std}%</td>
      <td><strong class="text-brand-700">${s.auc_mean}%</strong> ± ${s.auc_std}%</td>
    </tr>
  `).join("");
  st.textContent = `Đã cập nhật (n = ${out.n_samples.toLocaleString()}).`;
  btn.disabled = false; btn.textContent = "Chạy lại";
}

async function retrainModel() {
  const btn = document.getElementById("btn_retrain");
  btn.disabled = true; btn.textContent = "Đang chạy...";
  const res = await fetch("/api/retrain", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      optimizer: document.getElementById("rt_opt").value,
      lr: parseFloat(document.getElementById("rt_lr").value),
      epochs: parseInt(document.getElementById("rt_ep").value, 10),
      threshold: parseFloat(document.getElementById("f_thr").value),
    }),
  });
  const out = await res.json();
  btn.disabled = false; btn.textContent = "Chạy lại";
  if (!res.ok || out.ok === false) { showToast(out.error || "Tham số không hợp lệ.", true); return; }

  lossData = { train: out.train_losses, val: out.val_losses, bestEpoch: out.best_epoch };
  rocData = out.roc_curves;
  valBestThreshold = out.val_best_threshold;
  trainingHistory = out.training_history || [];
  ["lbl_model_ver", "sb_model_ver", "hdr_model_ver"].forEach((id) => { const el = document.getElementById(id); if (el) el.textContent = out.model_version; });
  document.getElementById("lbl_best_ep").textContent = `${out.best_epoch}/${out.epochs_ran}`;
  document.getElementById("lbl_grad").textContent = out.grad_check.max_error;
  document.getElementById("lbl_brier").textContent = out.brier_score;
  document.getElementById("lbl_val_thr").textContent = valBestThreshold.toFixed(2);
  document.getElementById("btn_val_thr").textContent = `Val (${valBestThreshold.toFixed(2)})`;

  document.getElementById("cmp_tbody").innerHTML = out.comparison.map((r) => `
    <tr class="${r.highlight ? "row-hi" : ""}">
      <td style="text-align:left;">${esc(r.name)}</td><td>${r.params}</td>
      <td>${r.accuracy}%</td><td>${r.precision}%</td><td>${r.recall}%</td><td>${r.f1}%</td>
      <td><strong class="text-brand-700">${r.auc}%</strong></td><td>${r.FN}</td>
    </tr>
  `).join("");
  renderTrainingHistory(trainingHistory);
  drawLossChart(); drawRocChart();
  if (costCurveData) await calcCostThreshold();
  await refreshPatients(true); await predictNow(false);
  document.getElementById("rt_status").textContent = `Đã lưu ${out.model_version} (${out.optimizer.toUpperCase()}, Best ${out.best_epoch}/${out.epochs_ran}).`;
}

/* EDA Charts */
function drawAllEdaCharts() {
  if (!edaData) return;
  drawClassChart(); drawCorrChart(); drawDistChart(); drawScatterChart();
}

function drawClassChart() {
  const c = document.getElementById("classCanvas"), ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  const n0 = edaData.n_class_0, n1 = edaData.n_class_1, tot = edaData.n_total;
  const cx = 135, cy = H / 2, rOut = 76, rIn = 42, a0 = (n0 / tot) * Math.PI * 2;

  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.arc(cx, cy, rOut, -Math.PI / 2, -Math.PI / 2 + a0); ctx.closePath(); ctx.fillStyle = "#059669"; ctx.fill();
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.arc(cx, cy, rOut, -Math.PI / 2 + a0, -Math.PI / 2 + Math.PI * 2); ctx.closePath(); ctx.fillStyle = "#dc2626"; ctx.fill();
  ctx.beginPath(); ctx.arc(cx, cy, rIn, 0, Math.PI * 2); ctx.fillStyle = "#ffffff"; ctx.fill();

  ctx.fillStyle = "#0f172a"; ctx.textAlign = "center"; ctx.font = "bold 15px Segoe UI, Arial"; ctx.fillText(tot.toLocaleString(), cx, cy + 5);
  ctx.textAlign = "left"; const lx = 240;
  ctx.fillStyle = "#059669"; ctx.fillRect(lx, 78, 12, 12);
  ctx.fillStyle = "#0f172a"; ctx.font = "12.5px Segoe UI, Arial"; ctx.fillText(`Khỏe (0): ${n0.toLocaleString()} (${edaData.pct_class_0}%)`, lx + 20, 89);
  ctx.fillStyle = "#dc2626"; ctx.fillRect(lx, 122, 12, 12);
  ctx.fillStyle = "#0f172a"; ctx.fillText(`Nguy cơ (1): ${n1.toLocaleString()} (${edaData.pct_class_1}%)`, lx + 20, 133);
}

function drawCorrChart() {
  const c = document.getElementById("corrCanvas"), ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  const items = edaData.correlations;
  const pL = 92, pR = 44, pT = 10, pB = 10, rowH = (H - pT - pB) / items.length;
  const maxC = Math.max(0.5, ...items.map((it) => Math.abs(it.corr)));
  const zeroX = pL + (W - pL - pR) * 0.25, scale = (W - pL - pR) * 0.68 / maxC;

  ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(zeroX, pT); ctx.lineTo(zeroX, H - pB); ctx.stroke();

  items.forEach((it, idx) => {
    const y = pT + idx * rowH + 2, bh = Math.max(7, rowH - 5), bw = Math.abs(it.corr) * scale;
    const x = it.corr >= 0 ? zeroX : zeroX - bw;
    ctx.fillStyle = it.corr >= 0 ? "#dc2626" : "#0891b2";
    ctx.fillRect(x, y, bw, bh);
    ctx.fillStyle = "#0f172a"; ctx.font = "10.5px Segoe UI, Arial"; ctx.textAlign = "right";
    ctx.fillText(it.code, pL - 6, y + bh - 1);
    ctx.fillStyle = "#64748b";
    if (it.corr >= 0) { ctx.textAlign = "left"; ctx.fillText("+" + it.corr.toFixed(2), zeroX + bw + 4, y + bh - 1); }
    else { ctx.textAlign = "right"; ctx.fillText(it.corr.toFixed(2), zeroX - bw - 4, y + bh - 1); }
  });
  ctx.textAlign = "left";
}

function drawDistChart() {
  const code = document.getElementById("eda_dist_select").value;
  const dist = edaData.distributions[code];
  if (!dist) return;
  const c = document.getElementById("distCanvas"), ctx = c.getContext("2d");
  const W = c.width, H = c.height, pL = 46, pR = 12, pT = 22, pB = 34;
  ctx.clearRect(0, 0, W, H);
  const n = dist.bins.length, maxC = Math.max(1, ...dist.count_0, ...dist.count_1);
  const groupW = (W - pL - pR) / n, barW = Math.min(20, (groupW - 8) / 2);

  ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b"; ctx.font = "10px Segoe UI, Arial"; ctx.textAlign = "right";
  for (let k = 0; k <= 4; k++) {
    const val = Math.round((k / 4) * maxC), y = H - pB - (val / maxC) * (H - pT - pB);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.fillText(val.toLocaleString(), pL - 4, y + 3);
  }
  for (let i = 0; i < n; i++) {
    const gx = pL + i * groupW + groupW / 2;
    const h0 = (dist.count_0[i] / maxC) * (H - pT - pB), h1 = (dist.count_1[i] / maxC) * (H - pT - pB);
    ctx.fillStyle = "#059669"; ctx.fillRect(gx - barW - 1, H - pB - h0, barW, h0);
    ctx.fillStyle = "#dc2626"; ctx.fillRect(gx + 1, H - pB - h1, barW, h1);
    ctx.fillStyle = "#334155"; ctx.font = "10px Segoe UI, Arial"; ctx.textAlign = "center";
    const lbl = dist.bins[i].length > 10 ? dist.bins[i].slice(0, 9) + "…" : dist.bins[i];
    ctx.fillText(lbl, gx, H - pB + 14);
  }
  ctx.textAlign = "left"; ctx.font = "10.5px Segoe UI, Arial";
  ctx.fillStyle = "#059669"; ctx.fillText("■ Khỏe (0)", pL + 4, 14);
  ctx.fillStyle = "#dc2626"; ctx.fillText("■ Nguy cơ (1)", pL + 84, 14);
}

function drawScatterChart() {
  const xCode = document.getElementById("eda_x_select").value;
  const yCode = document.getElementById("eda_y_select").value;
  const sc = edaData.scatter, xs = sc[xCode], ys = sc[yCode], labs = sc.y;
  if (!xs || !ys) return;
  const c = document.getElementById("scatterCanvas"), ctx = c.getContext("2d");
  const W = c.width, H = c.height, pL = 42, pR = 14, pT = 22, pB = 28;
  ctx.clearRect(0, 0, W, H);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const spanX = Math.max(1e-6, maxX - minX), spanY = Math.max(1e-6, maxY - minY);
  const xOf = (v) => pL + ((v - minX) / spanX) * (W - pL - pR);
  const yOf = (v) => H - pB - ((v - minY) / spanY) * (H - pT - pB);

  ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b"; ctx.font = "10px Segoe UI, Arial";
  for (let k = 0; k <= 4; k++) {
    const vy = minY + (k / 4) * spanY, y = yOf(vy);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(vy.toFixed(0), pL - 4, y + 3);
    const vx = minX + (k / 4) * spanX, x = xOf(vx);
    ctx.textAlign = "center"; ctx.fillText(vx.toFixed(0), x, H - pB + 14);
  }
  for (let i = 0; i < labs.length; i++) {
    ctx.beginPath(); ctx.arc(xOf(xs[i]), yOf(ys[i]), 2.8, 0, Math.PI * 2);
    ctx.fillStyle = labs[i] === 1 ? "rgba(220, 38, 38, 0.65)" : "rgba(5, 150, 105, 0.65)";
    ctx.fill();
  }
  ctx.textAlign = "left"; ctx.font = "10.5px Segoe UI, Arial";
  ctx.fillStyle = "#059669"; ctx.fillText("● Khỏe (0)", pL + 4, 14);
  ctx.fillStyle = "#dc2626"; ctx.fillText("● Nguy cơ (1)", pL + 84, 14);
}

window.addEventListener("DOMContentLoaded", async () => {
  updateMetrics(summaryInit.metrics);
  renderTrainingHistory(trainingHistory);
  renderPatientTable();
  if (selectedId) await selectPatient(selectedId);
  else toggleEmptyDetail(true);
  await calcCostThreshold();

  const tabParam = new URLSearchParams(window.location.search).get("tab");
  if (tabParam && document.getElementById(tabParam)) switchTab(tabParam);
});
