/* Tương tác giao diện phẳng cho hệ thống Sàng lọc nguy cơ tim mạch */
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
let currentVitals = [];
let currentClinicalRecord = null;
let whatIfTimer = null;
let toastTimer = null;

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function fmtDec(v, d = 1) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "--";
  return n.toFixed(d).replace(".", ",");
}

function fmtInt(v) {
  const n = Math.round(Number(v));
  if (!Number.isFinite(n)) return "--";
  return n.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ".");
}

/* Chuẩn hóa Canvas độ phân giải cao (tối thiểu 2x Retina) để mọi biểu đồ siêu nét */
function setupHiDpi(canvas, logicalW, logicalH) {
  const dpr = Math.max(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(logicalW * dpr);
  canvas.height = Math.round(logicalH * dpr);
  canvas.style.width = "100%";
  canvas.style.height = "auto";
  canvas.style.aspectRatio = `${logicalW} / ${logicalH}`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, logicalW, logicalH);
  return { ctx, W: logicalW, H: logicalH };
}

function openParamsModal() {
  const p = getSelectedPatient();
  if (!p || !currentPred) return;
  const f = p.features;
  const sexTxt = parseInt(f.gender, 10) === 1 ? "Nam" : "Nữ";
  const lvlTxt = (v) => ({ 1: "Mức 1 (bình thường)", 2: "Mức 2 (trên bình thường)", 3: "Mức 3 (cao)" }[Math.round(v)] || String(v));
  const ynTxt = (v) => (Math.round(v) === 1 ? "Có" : "Không");
  const actTxt = (v) => (Math.round(v) === 1 ? "Thường xuyên" : "Ít vận động");

  document.getElementById("pm_title").textContent = `Thông số hồ sơ: ${p.name} (${p.id})`;
  document.getElementById("pm_sub").textContent = `Điểm sàng lọc: ${fmtDec(currentPred.prob, 1)}% (${currentPred.risk_label})`;

  const cells = [
    ["Tuổi, giới tính", `${Math.round(f.age_years)} tuổi, ${sexTxt}`],
    ["Chiều cao, cân nặng", `${fmtDec(f.height, 0)} cm, ${fmtDec(f.weight, 1)} kg`],
    ["Chỉ số BMI", `${fmtDec(currentPred.computed.bmi, 1)} kg/m²`],
    ["Huyết áp (thu / trương)", `${Math.round(f.ap_hi)} / ${Math.round(f.ap_lo)} mmHg`],
    ["Hiệu áp", `${fmtDec(currentPred.computed.pulse_pressure, 0)} mmHg`],
    ["Cholesterol (thang 1-3)", lvlTxt(f.cholesterol)],
    ["Đường huyết (thang 1-3)", lvlTxt(f.gluc)],
    ["Hút thuốc lá", ynTxt(f.smoke)],
    ["Uống rượu bia", ynTxt(f.alco)],
    ["Vận động thể chất", actTxt(f.active)],
  ];
  document.getElementById("pm_grid").innerHTML = cells.map(([k, v]) => `
    <div class="param-cell"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>
  `).join("");

  document.getElementById("params_modal").classList.add("open");
  drawXaiChart(currentPred.contributions || []);
}

function closeParamsModal() {
  document.getElementById("params_modal").classList.remove("open");
}

function showToast(msg, isError = false) {
  const el = document.getElementById("toast_banner");
  if (!el) return;
  el.textContent = msg;
  el.className = "toast show " + (isError ? "err" : "ok");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.className = "toast"; }, 4000);
}

function toggleEmptyDetail(isEmpty) {
  const emptyEl = document.getElementById("empty_detail_state");
  const wrapEl = document.getElementById("detail_cards_wrap");
  if (!emptyEl || !wrapEl) return;
  emptyEl.classList.toggle("hidden", !isEmpty);
  wrapEl.classList.toggle("hidden", isEmpty);
}

function tierTag(tier, customLabel) {
  if (tier === "high") return `<span class="tag-hi">${esc(customLabel || "Ưu tiên khám")}</span>`;
  if (tier === "medium") return `<span class="tag-med">${esc(customLabel || "Cần theo dõi")}</span>`;
  return `<span class="tag-ok">${esc(customLabel || "Nguy cơ thấp")}</span>`;
}

function getSelectedPatient() {
  return patientsList.find((p) => p.id === selectedId) || null;
}

function switchTab(tabId) {
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.getAttribute("data-tab") === tabId);
  });
  const pane = document.getElementById(tabId);
  if (pane) pane.classList.add("active");

  const titles = {
    "tab-screen": "Sàng lọc",
    "tab-whatif": "Thử thay đổi chỉ số",
    "tab-history": "Hồ sơ khám",
    "tab-eval": "Đánh giá mô hình",
    "tab-eda": "Dữ liệu huấn luyện",
  };
  const h = document.getElementById("page_heading");
  if (h && titles[tabId]) h.textContent = titles[tabId];

  if (tabId === "tab-whatif") updateWhatIfView();
  if (tabId === "tab-history") drawVitalsTrendChart(currentVitals);
  if (tabId === "tab-eval") {
    drawLossChart();
    drawRocChart();
    if (costCurveData) drawCostChart(costCurveData);
  }
  if (tabId === "tab-eda") drawAllEdaCharts();
}

function switchSubTab(subId, btn) {
  document.querySelectorAll("#tab-history .sub-pane").forEach((p) => p.classList.remove("active"));
  document.querySelectorAll("#tab-history .sub-tab-btn").forEach((b) => b.classList.remove("active"));
  const pane = document.getElementById(subId);
  if (pane) pane.classList.add("active");
  if (btn) btn.classList.add("active");
  if (subId === "sub-vitals") drawVitalsTrendChart(currentVitals);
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
  const nWait = patientsList.filter((p) => (p.status || "Chờ khám") === "Chờ khám").length;
  const sumEl = document.getElementById("summary_line");
  if (sumEl) {
    sumEl.textContent = `${fmtInt(patientsList.length)} hồ sơ, ${fmtInt(nHigh)} cần ưu tiên, ${fmtInt(nWait)} chờ khám`;
  }

  const tbody = document.getElementById("csv_tbody");
  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted">Không có hồ sơ phù hợp</td></tr>`;
    return;
  }
  tbody.innerHTML = filtered.map((r) => {
    const sexTxt = parseInt(r.features.gender, 10) === 1 ? "Nam" : "Nữ";
    return `
      <tr class="${r.id === selectedId ? "selected" : ""}" onclick="selectPatient('${esc(r.id)}')">
        <td><strong>${esc(r.id)}</strong></td>
        <td>${esc(r.name)}</td>
        <td>${Math.round(r.features.age_years)}</td>
        <td>${sexTxt}</td>
        <td><strong>${fmtDec(r.prob, 1)}%</strong></td>
        <td>${tierTag(r.risk_tier, r.risk_label)}</td>
        <td><span class="st-chip">${esc(r.status || "Chờ khám")}</span></td>
      </tr>
    `;
  }).join("");
}

function fillFormFromPatient(p) {
  if (!p) return;
  CODES.forEach((c) => {
    const el = document.getElementById("f_" + c);
    if (el && p.features[c] !== undefined) el.value = p.features[c];
  });
  const sexTxt = parseInt(p.features.gender, 10) === 1 ? "Nam" : "Nữ";
  const heading = `${p.name} (${p.id}), ${Math.round(p.features.age_years)} tuổi, ${sexTxt}`;
  document.getElementById("current_patient_title").textContent = heading;
  const vb = document.getElementById("viewing_patient_banner");
  if (vb) vb.textContent = `Đang xem: ${p.name} (${p.id})`;
  const hb = document.getElementById("hist_patient_banner");
  if (hb) hb.textContent = `Đang xem hồ sơ: ${p.name} (${p.id}), ${Math.round(p.features.age_years)} tuổi, ${sexTxt}`;
  const wiP = document.getElementById("wi_patient_name");
  if (wiP) wiP.textContent = heading;

  // Điền sẵn giá trị nền cho form sinh tồn
  const setVal = (id, v) => { const el = document.getElementById(id); if (el) el.value = v; };
  setVal("vt_ap_hi", Math.round(p.features.ap_hi));
  setVal("vt_ap_lo", Math.round(p.features.ap_lo));
  setVal("vt_weight", p.features.weight);
  setVal("vt_height", Math.round(p.features.height));
  setVal("vt_hr", ""); setVal("vt_temp", ""); setVal("vt_spo2", ""); setVal("vt_resp", ""); setVal("vt_waist", "");
  updateVitalsBmiPreview();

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
  if (!keepSelection || !patientsList.some((p) => p.id === selectedId)) {
    selectedId = patientsList.length ? patientsList[0].id : null;
  }
  renderPatientTable();
}

function applyValThreshold() {
  document.getElementById("f_thr").value = valBestThreshold.toFixed(2);
  onThresholdChange();
}

function onThresholdChange() {
  const val = parseFloat(document.getElementById("f_thr").value);
  document.getElementById("lbl_thr").textContent = fmtDec(val, 2);
  document.getElementById("lbl_thr_eval").textContent = fmtDec(val, 2);
  predictNow(false);
  refreshPatients(true);
  updateWhatIfView();
}

function collectFormFeatures(prefix = "f_") {
  const features = {};
  for (const c of CODES) {
    const el = document.getElementById(prefix + c);
    if (!el || String(el.value).trim() === "") return null;
    features[c] = parseFloat(el.value);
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
    document.getElementById("res_prob").textContent = fmtDec(d.prob, 1) + "%";
    document.getElementById("res_formula").textContent = `Ngưỡng ưu tiên khám đang áp dụng: ${fmtDec(d.threshold, 2)}`;
    if (d.computed) {
      document.getElementById("res_derived").textContent =
        `BMI ${fmtDec(d.computed.bmi, 1)} kg/m², huyết áp ${Math.round(features.ap_hi)}/${Math.round(features.ap_lo)} mmHg, hiệu áp ${fmtDec(d.computed.pulse_pressure, 0)} mmHg`;
    }
    const badge = document.getElementById("res_badge");
    badge.textContent = d.risk_label;
    badge.className = d.risk_tier === "high" ? "tag-hi" : (d.risk_tier === "medium" ? "tag-med" : "tag-ok");

    // Cảnh báo tuổi ngoài khoảng 30-65 (A6)
    const ageBox = document.getElementById("age_warning_box");
    if (d.age_warning) {
      ageBox.textContent = d.age_warning;
      ageBox.classList.remove("hidden");
    } else {
      ageBox.textContent = "";
      ageBox.classList.add("hidden");
    }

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

/* Màn 2: Thử thay đổi chỉ số (đủ rượu bia, đường huyết; báo rõ khi chưa đổi gì) */
function resetWhatIf(skipFetch = false) {
  const p = getSelectedPatient();
  if (!p) return;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const f = p.features;
  document.getElementById("wi_weight").value = clamp(Math.round(f.weight), 40, 140);
  document.getElementById("wi_ap_hi").value = clamp(Math.round(f.ap_hi), 80, 200);
  document.getElementById("wi_ap_lo").value = clamp(Math.round(f.ap_lo), 50, 130);
  document.getElementById("wi_cholesterol").value = String(Math.round(f.cholesterol));
  document.getElementById("wi_gluc").value = String(Math.round(f.gluc));
  document.getElementById("wi_smoke").value = String(Math.round(f.smoke));
  document.getElementById("wi_alco").value = String(Math.round(f.alco));
  document.getElementById("wi_active").value = String(Math.round(f.active));
  updateWhatIfLabels();
  if (!skipFetch) updateWhatIfView();
  else showWhatIfUnchanged(p);
}

function updateWhatIfLabels() {
  document.getElementById("wi_lbl_weight").textContent = `${document.getElementById("wi_weight").value} kg`;
  document.getElementById("wi_lbl_ap_hi").textContent = `${document.getElementById("wi_ap_hi").value} mmHg`;
  document.getElementById("wi_lbl_ap_lo").textContent = `${document.getElementById("wi_ap_lo").value} mmHg`;
}

function showWhatIfUnchanged(p) {
  document.getElementById("wi_unchanged_msg").classList.remove("hidden");
  document.getElementById("wi_compare_area").classList.add("hidden");
  const bEl = document.getElementById("wi_sim_badge");
  bEl.textContent = p ? p.risk_label : "--";
  bEl.className = p && p.risk_tier === "high" ? "tag-hi" : (p && p.risk_tier === "medium" ? "tag-med" : "tag-ok");
}

function getWhatIfFeatures(p) {
  let apHi = parseFloat(document.getElementById("wi_ap_hi").value);
  let apLo = parseFloat(document.getElementById("wi_ap_lo").value);
  if (apHi <= apLo) { apLo = Math.max(50, apHi - 10); document.getElementById("wi_ap_lo").value = apLo; updateWhatIfLabels(); }
  return {
    ...p.features,
    weight: parseFloat(document.getElementById("wi_weight").value),
    ap_hi: apHi,
    ap_lo: apLo,
    cholesterol: parseFloat(document.getElementById("wi_cholesterol").value),
    gluc: parseFloat(document.getElementById("wi_gluc").value),
    smoke: parseFloat(document.getElementById("wi_smoke").value),
    alco: parseFloat(document.getElementById("wi_alco").value),
    active: parseFloat(document.getElementById("wi_active").value),
  };
}

function isWhatIfChanged(base, sim) {
  return ["weight", "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active"].some(
    (k) => Math.abs(Number(base[k]) - Number(sim[k])) > 1e-6
  );
}

function onWhatIfChange() {
  updateWhatIfLabels();
  clearTimeout(whatIfTimer);
  whatIfTimer = setTimeout(updateWhatIfView, 80);
}

async function updateWhatIfView() {
  const p = getSelectedPatient();
  if (!p) return;
  const simFeatures = getWhatIfFeatures(p);
  if (!isWhatIfChanged(p.features, simFeatures)) {
    showWhatIfUnchanged(p);
    return;
  }
  const threshold = parseFloat(document.getElementById("f_thr").value);
  const res = await fetch("/api/predict_whatif", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ base_features: p.features, sim_features: simFeatures, threshold }),
  });
  const d = await res.json();
  if (!res.ok || !d.ok) return;

  document.getElementById("wi_unchanged_msg").classList.add("hidden");
  document.getElementById("wi_compare_area").classList.remove("hidden");
  document.getElementById("wi_base_prob").textContent = fmtDec(d.base_prob, 1) + "%";
  document.getElementById("wi_sim_prob").textContent = fmtDec(d.sim_prob, 1) + "%";
  document.getElementById("wi_sim_bmi").textContent = `${fmtDec(d.sim_bmi, 1)} kg/m²`;

  const dEl = document.getElementById("wi_delta");
  const sign = d.delta > 0 ? "+" : "";
  dEl.textContent = `${sign}${fmtDec(d.delta, 1)} điểm %`;
  dEl.className = d.delta < -0.05 ? "wi-delta-good" : (d.delta > 0.05 ? "wi-delta-bad" : "wi-delta-flat");

  const bEl = document.getElementById("wi_sim_badge");
  bEl.textContent = d.sim_tier_label;
  bEl.className = d.sim_tier === "high" ? "tag-hi" : (d.sim_tier === "medium" ? "tag-med" : "tag-ok");
  drawWhatIfChart(d.base_prob, d.sim_prob, threshold * 100);
}

function drawWhatIfChart(baseP, simP, thrP) {
  const c = document.getElementById("whatifCanvas");
  if (!c) return;
  const { ctx, W, H } = setupHiDpi(c, 520, 175);
  const pL = 122, pR = 62, pT = 24, pB = 26;
  const barW = W - pL - pR;
  const xOf = (v) => pL + (Math.max(0, Math.min(100, v)) / 100) * barW;

  ctx.strokeStyle = "#e5e7eb"; ctx.fillStyle = "#4b5563"; ctx.font = "12px Segoe UI, Arial";
  [0, 25, 50, 75, 100].forEach((v) => {
    const x = xOf(v);
    ctx.beginPath(); ctx.moveTo(x, pT); ctx.lineTo(x, H - pB); ctx.stroke();
    ctx.textAlign = "center"; ctx.fillText(v + "%", x, H - 6);
  });

  const rows = [
    { label: "Hiện tại", val: baseP, color: "#6b7280" },
    { label: "Sau thay đổi", val: simP, color: simP < baseP ? "#166534" : "#1f3a5f" },
  ];
  rows.forEach((r, i) => {
    const y = pT + 14 + i * 54;
    ctx.fillStyle = "#f3f4f6"; ctx.fillRect(pL, y, barW, 28);
    ctx.fillStyle = r.color; ctx.fillRect(pL, y, (r.val / 100) * barW, 28);
    ctx.fillStyle = "#111827"; ctx.font = "600 13px Segoe UI, Arial"; ctx.textAlign = "right";
    ctx.fillText(r.label, pL - 10, y + 19);
    ctx.fillStyle = r.color; ctx.textAlign = "left";
    ctx.fillText(fmtDec(r.val, 1) + "%", xOf(r.val) + 6, y + 19);
  });

  const tx = xOf(thrP);
  ctx.strokeStyle = "#b91c1c"; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(tx, pT); ctx.lineTo(tx, H - pB); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#b91c1c"; ctx.font = "12px Segoe UI, Arial"; ctx.textAlign = "center";
  ctx.fillText(`Ngưỡng ${fmtDec(thrP / 100, 2)}`, tx, 15);
  ctx.textAlign = "left";
  drawAxesWithArrows(ctx, pL, pR, pT, pB, W, H);
}

/* Màn 3: Ghi chú và lịch sử */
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
  if (!res.ok || !d.ok) { showToast(d.error || "Lưu ghi chú thất bại.", true); return; }

  // Đồng bộ luôn lịch hẹn tái khám vào clinical_record
  await saveClinicalRecord(true);

  const p = getSelectedPatient();
  if (p) { p.status = d.patient.status; p.action_plan = d.patient.action_plan; p.note = d.patient.note; }
  renderPatientTable();
  document.getElementById("clinical_save_status").textContent = "Đã lưu ghi chú và lịch hẹn.";
  showToast("Đã lưu ghi chú và lịch hẹn tái khám.");
}

function updateVitalsBmiPreview() {
  const w = parseFloat(document.getElementById("vt_weight")?.value);
  const h = parseFloat(document.getElementById("vt_height")?.value);
  const el = document.getElementById("vt_bmi_preview");
  if (!el) return;
  if (Number.isFinite(w) && Number.isFinite(h) && h > 0) {
    const bmi = w / Math.pow(h / 100, 2);
    el.textContent = `BMI ước tính: ${fmtDec(bmi, 1)} kg/m²`;
  } else {
    el.textContent = "BMI: --";
  }
}

async function saveVitalsRecord() {
  if (!selectedId) return;
  const valOrNull = (id) => {
    const v = document.getElementById(id)?.value;
    return v === undefined || String(v).trim() === "" ? null : parseFloat(v);
  };
  const payload = {
    ap_hi: valOrNull("vt_ap_hi"),
    ap_lo: valOrNull("vt_ap_lo"),
    heart_rate: valOrNull("vt_hr"),
    temp: valOrNull("vt_temp"),
    spo2: valOrNull("vt_spo2"),
    resp_rate: valOrNull("vt_resp"),
    weight: valOrNull("vt_weight"),
    height: valOrNull("vt_height"),
    waist: valOrNull("vt_waist"),
  };
  const res = await fetch(`/api/patients/${encodeURIComponent(selectedId)}/vitals`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const d = await res.json();
  if (!res.ok || !d.ok) { showToast(d.error || "Lưu chỉ số thất bại.", true); return; }
  currentVitals = d.vitals || [];
  renderVitalsSection(currentVitals);
  showToast("Đã lưu chỉ số đo khám.");
}

function renderVitalsSection(rows) {
  const alertBox = document.getElementById("vitals_alerts_box");
  const tbody = document.getElementById("vitals_tbody");
  if (alertBox) {
    const latestAlerts = rows && rows.length ? (rows[0].alerts || []) : [];
    if (latestAlerts.length) {
      alertBox.innerHTML = latestAlerts.map((a) => `<span class="tag-hi">${esc(a)}</span>`).join("");
    } else if (rows && rows.length) {
      alertBox.innerHTML = `<span class="tag-ok">Các chỉ số đo lần gần nhất trong giới hạn ổn định</span>`;
    } else {
      alertBox.innerHTML = `<span class="muted">Chưa có lần đo nào</span>`;
    }
  }
  if (tbody) {
    if (!rows || !rows.length) {
      tbody.innerHTML = `<tr><td colspan="9" class="muted">Chưa có lần đo nào</td></tr>`;
    } else {
      tbody.innerHTML = rows.map((r) => `
        <tr>
          <td>${esc(r.recorded_at)}</td>
          <td><strong>${Math.round(r.ap_hi)}/${Math.round(r.ap_lo)}</strong></td>
          <td>${r.heart_rate != null ? Math.round(r.heart_rate) : "--"}</td>
          <td>${r.temp != null ? fmtDec(r.temp, 1) + "°C" : "--"}</td>
          <td>${r.spo2 != null ? Math.round(r.spo2) + "%" : "--"}</td>
          <td>${r.resp_rate != null ? Math.round(r.resp_rate) : "--"}</td>
          <td>${r.bmi != null ? fmtDec(r.bmi, 1) : "--"}</td>
          <td>${r.waist != null ? fmtDec(r.waist, 1) : "--"}</td>
          <td>${(r.alerts && r.alerts.length) ? `<span class="tag-hi">${esc(r.alerts[0])}</span>` : `<span class="tag-ok">Ổn định</span>`}</td>
        </tr>
      `).join("");
    }
  }
  drawVitalsTrendChart(rows || []);
}

function drawVitalsTrendChart(rows) {
  const c = document.getElementById("vitalsTrendCanvas");
  if (!c) return;
  const { ctx, W, H } = setupHiDpi(c, 560, 245);
  const pL = 58, pR = 18, pT = 28, pB = 42;
  if (!rows || !rows.length) {
    drawAxesWithArrows(ctx, pL, pR, pT, pB, W, H);
    ctx.fillStyle = "#6b7280"; ctx.font = "13px Segoe UI, Arial"; ctx.textAlign = "center";
    ctx.fillText("Chưa có lần đo nào để vẽ xu hướng", pL + (W - pL - pR) / 2, pT + (H - pT - pB) / 2);
    return;
  }
  const ordered = [...rows].reverse();
  const n = ordered.length;
  const allVals = [];
  ordered.forEach((r) => {
    allVals.push(r.ap_hi, r.ap_lo);
    if (r.heart_rate != null) allVals.push(r.heart_rate);
  });
  const minY = Math.max(30, Math.floor((Math.min(...allVals) - 10) / 10) * 10);
  const maxY = Math.ceil((Math.max(...allVals) + 12) / 10) * 10;
  const spanY = Math.max(20, maxY - minY);

  const xOf = (i) => n === 1 ? pL + (W - pL - pR) / 2 : pL + (i / (n - 1)) * (W - pL - pR);
  const yOf = (v) => H - pB - ((v - minY) / spanY) * (H - pT - pB);

  ctx.strokeStyle = "#e5e7eb"; ctx.fillStyle = "#4b5563"; ctx.font = "11px Segoe UI, Arial";
  for (let k = 0; k <= 4; k++) {
    const val = minY + (k / 4) * spanY, y = yOf(val);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(fmtDec(val, 0), pL - 6, y + 4);
  }
  ordered.forEach((r, i) => {
    ctx.textAlign = "center";
    ctx.fillText(`Lần ${i + 1}`, xOf(i), H - pB + 15);
  });

  const plotSeries = (getter, color) => {
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2;
    let started = false;
    ctx.beginPath();
    ordered.forEach((r, i) => {
      const v = getter(r);
      if (v == null) return;
      const x = xOf(i), y = yOf(v);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ordered.forEach((r, i) => {
      const v = getter(r);
      if (v == null) return;
      ctx.beginPath(); ctx.arc(xOf(i), yOf(v), 3.8, 0, Math.PI * 2); ctx.fill();
    });
  };

  plotSeries((r) => r.ap_hi, "#b91c1c");
  plotSeries((r) => r.ap_lo, "#1f3a5f");
  plotSeries((r) => r.heart_rate, "#166534");

  ctx.textAlign = "left"; ctx.font = "11.5px Segoe UI, Arial";
  ctx.fillStyle = "#b91c1c"; ctx.fillText("● HA tâm thu", pL + 4, 15);
  ctx.fillStyle = "#1f3a5f"; ctx.fillText("● HA tâm trương", pL + 98, 15);
  ctx.fillStyle = "#166534"; ctx.fillText("● Nhịp tim", pL + 210, 15);
  drawAxesWithArrows(ctx, pL, pR, pT, pB, W, H);
  drawAxisLabels(ctx, W, H, pL, pR, pT, pB, "Các lần đo theo thời gian", "Giá trị (mmHg / nhịp)");
}

function getCheckedRedFlags() {
  return Array.from(document.querySelectorAll("#redflag_checks input[type='checkbox']:checked")).map((cb) => cb.value);
}

function updateRedFlagBanner() {
  const flags = getCheckedRedFlags();
  const banner = document.getElementById("redflag_alert_banner");
  if (!banner) return;
  if (flags.length) {
    banner.textContent = `CẢNH BÁO KHẨN CẤP (RED FLAGS): ${flags.join(", ")}. Cần xử trí cấp cứu hoặc chuyển chuyên khoa tim mạch ngay.`;
    banner.classList.remove("hidden");
  } else {
    banner.textContent = "";
    banner.classList.add("hidden");
  }
}

function fillClinicalRecordForm(rec) {
  currentClinicalRecord = rec || {};
  const setV = (id, v) => { const el = document.getElementById(id); if (el) el.value = v || ""; };
  setV("cr_chief", rec.chief_complaint);
  setV("cr_hpi", rec.hpi);
  setV("cr_history", rec.medical_history);
  setV("cr_allergies", rec.allergies);
  setV("cr_meds", rec.medications);
  setV("cr_surgeries", rec.surgeries);
  setV("cr_diet", rec.diet_note);
  setV("cr_icd", rec.icd_code);
  setV("cr_diag", rec.prelim_diagnosis);
  setV("cr_esc", rec.esc_risk);
  setV("cr_followup_date", rec.followup_date);
  setV("cr_followup_note", rec.followup_note);

  const rfSet = new Set(rec.red_flags || []);
  document.querySelectorAll("#redflag_checks input[type='checkbox']").forEach((cb) => {
    cb.checked = rfSet.has(cb.value);
  });
  updateRedFlagBanner();

  const fb = document.getElementById("hist_followup_badge");
  if (fb) {
    fb.textContent = rec.followup_date ? `Lịch tái khám: ${rec.followup_date}` : "Chưa có lịch tái khám";
  }
  const st = document.getElementById("record_save_status");
  if (st) st.textContent = "";
}

async function saveClinicalRecord(silent = false) {
  if (!selectedId) return;
  const getV = (id) => (document.getElementById(id)?.value || "").trim();
  const payload = {
    chief_complaint: getV("cr_chief"),
    hpi: getV("cr_hpi"),
    medical_history: getV("cr_history"),
    allergies: getV("cr_allergies"),
    medications: getV("cr_meds"),
    surgeries: getV("cr_surgeries"),
    diet_note: getV("cr_diet"),
    icd_code: getV("cr_icd"),
    prelim_diagnosis: getV("cr_diag"),
    esc_risk: getV("cr_esc"),
    red_flags: getCheckedRedFlags(),
    followup_date: getV("cr_followup_date"),
    followup_note: getV("cr_followup_note"),
  };
  const res = await fetch(`/api/patients/${encodeURIComponent(selectedId)}/record`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const d = await res.json();
  if (!res.ok || !d.ok) {
    if (!silent) showToast(d.error || "Lưu hồ sơ lâm sàng thất bại.", true);
    return;
  }
  fillClinicalRecordForm(d.clinical_record);
  if (!silent) {
    const st = document.getElementById("record_save_status");
    if (st) st.textContent = "Đã lưu hồ sơ lâm sàng.";
    showToast("Đã lưu hồ sơ khám lâm sàng và chẩn đoán.");
  }
}

async function saveCurrentFeatures() {
  const p = getSelectedPatient();
  if (!p) return;
  const features = collectFormFeatures("f_");
  if (!features) { showToast("Vui lòng nhập đầy đủ các chỉ số.", true); return; }
  const threshold = parseFloat(document.getElementById("f_thr").value);
  const res = await fetch("/api/patients", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id: p.id, name: p.name, features, threshold }),
  });
  const d = await res.json();
  if (!res.ok || !d.ok) { showToast(d.error || "Lưu chỉ số thất bại.", true); return; }
  await refreshPatients(true);
  await predictNow(false);
  renderHistoryRows(d.history || []);
  resetWhatIf(true);
  document.getElementById("feat_save_status").textContent = "Đã lưu chỉ số và lịch sử.";
  showToast("Đã lưu chỉ số và ghi lịch sử.");
}

async function loadPatientHistory(pid) {
  const res = await fetch(`/api/patients/${encodeURIComponent(pid)}/history`);
  const d = await res.json();
  if (res.ok && d.ok) {
    renderHistoryRows(d.history || []);
    currentVitals = d.vitals || [];
    renderVitalsSection(currentVitals);
    fillClinicalRecordForm(d.clinical_record || {});
  }
}

function renderHistoryRows(rows) {
  const tb = document.getElementById("history_tbody");
  const cmpBox = document.getElementById("history_compare_box");
  if (cmpBox) {
    if (rows && rows.length >= 2) {
      const diff = Number(rows[0].prob) - Number(rows[1].prob);
      const sign = diff > 0 ? "+" : "";
      const trend = diff < -0.5 ? "giảm" : (diff > 0.5 ? "tăng" : "gần như không đổi");
      cmpBox.innerHTML = `So sánh 2 lần sàng lọc gần nhất: <strong>${fmtDec(rows[1].prob, 1)}%</strong> &rarr; <strong>${fmtDec(rows[0].prob, 1)}%</strong> (${sign}${fmtDec(diff, 1)} điểm %, xu hướng ${trend}).`;
      cmpBox.classList.remove("hidden");
    } else {
      cmpBox.classList.add("hidden");
    }
  }
  if (!rows || !rows.length) { tb.innerHTML = `<tr><td colspan="4" class="muted">Chưa có lịch sử lưu</td></tr>`; return; }
  tb.innerHTML = rows.map((r) => `
    <tr>
      <td>${esc(r.created_at)}</td>
      <td><strong>${fmtDec(r.prob, 1)}%</strong></td>
      <td>${fmtDec(r.threshold, 2)}</td>
      <td>${tierTag(r.risk_tier)}</td>
    </tr>
  `).join("");
}

/* Hộp thêm hồ sơ mới: để trống toàn bộ ô nhập (A7) */
function openNewPatientModal() {
  document.getElementById("np_error").textContent = "";
  document.getElementById("np_id").value = "";
  document.getElementById("np_name").value = "";
  CODES.forEach((c) => {
    const el = document.getElementById("np_" + c);
    if (el) el.value = "";
  });
  document.getElementById("new_patient_modal").classList.add("open");
}

function closeNewPatientModal() {
  document.getElementById("new_patient_modal").classList.remove("open");
}

async function submitNewPatient() {
  const id = document.getElementById("np_id").value.trim();
  const name = document.getElementById("np_name").value.trim();
  const errEl = document.getElementById("np_error");
  if (!id || !name) { errEl.textContent = "Vui lòng nhập mã bệnh nhân và họ tên."; return; }
  const features = collectFormFeatures("np_");
  if (!features) { errEl.textContent = "Vui lòng điền và chọn đầy đủ tất cả các chỉ số bắt buộc."; return; }
  const threshold = parseFloat(document.getElementById("f_thr").value);

  const res = await fetch("/api/patients", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id, name, features, threshold }),
  });
  const d = await res.json();
  if (!res.ok || !d.ok) { errEl.textContent = d.error || "Không thể lưu hồ sơ."; return; }
  closeNewPatientModal();
  await refreshPatients(false);
  await selectPatient(d.patient.id);
  showToast(`Đã thêm hồ sơ ${d.patient.id}.`);
}

async function deleteCurrentPatient() {
  const p = getSelectedPatient();
  if (!p || !confirm(`Xóa hồ sơ ${p.name} (${p.id})?`)) return;
  const res = await fetch(`/api/patients/${encodeURIComponent(p.id)}`, { method: "DELETE" });
  const d = await res.json();
  if (!res.ok || !d.ok) { showToast(d.error || "Xóa hồ sơ thất bại.", true); return; }
  showToast(`Đã xóa hồ sơ ${p.id}.`);
  await refreshPatients(false);
  if (selectedId) {
    await selectPatient(selectedId);
    switchTab("tab-screen");
  } else {
    toggleEmptyDetail(true);
    switchTab("tab-screen");
  }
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
  showToast(`Đã nạp ${fmtInt(patientsList.length)} hồ sơ.`);
}

function exportCsv() {
  const thr = parseFloat(document.getElementById("f_thr").value).toFixed(2);
  window.location.href = `/api/export_csv?threshold=${thr}`;
}

/* Phiếu in A4: bỏ Gradient x Input, bỏ θ/tên model, in đủ khuyến nghị & bảng chỉ số đầu vào (D1-D4) */
function printScreeningSheet() {
  const p = getSelectedPatient();
  if (!p || !currentPred) return;
  const nowStr = new Date().toLocaleString("vi-VN");
  const f = p.features;
  const sexTxt = parseInt(f.gender, 10) === 1 ? "Nam" : "Nữ";
  const lvlTxt = (v) => ({ 1: "Mức 1 (bình thường)", 2: "Mức 2 (trên bình thường)", 3: "Mức 3 (cao)" }[Math.round(v)] || String(v));
  const ynTxt = (v) => (Math.round(v) === 1 ? "Có" : "Không");
  const actTxt = (v) => (Math.round(v) === 1 ? "Thường xuyên" : "Ít vận động");

  const recRows = (currentPred.recommendations || []).map((r) => `
    <tr><td>${esc(r.flag)}</td><td>${esc(r.advice)}</td></tr>
  `).join("");

  const ageWarnHtml = currentPred.age_warning
    ? `<div style="margin-top:8px; padding:6px 8px; border:1px solid #92400e; font-size:11.5px;">${esc(currentPred.age_warning)}</div>`
    : "";

  document.getElementById("print_sheet").innerHTML = `
    <div class="ps-head">
      <div>
        <div class="ps-title">PHIẾU KẾT QUẢ SÀNG LỌC NGUY CƠ TIM MẠCH</div>
        <div>Hỗ trợ đánh giá ban đầu trước khi bác sĩ thăm khám</div>
      </div>
      <div class="ps-meta">
        <div>Ngày giờ in: ${esc(nowStr)}</div>
        <div>Mã hồ sơ: <strong>${esc(p.id)}</strong></div>
      </div>
    </div>

    <div class="ps-section">
      <h3>1. Thông tin bệnh nhân và chỉ số đầu vào</h3>
      <table class="ps-table">
        <tbody>
          <tr>
            <th>Họ và tên</th><td><strong>${esc(p.name)}</strong></td>
            <th>Tuổi, giới tính</th><td>${Math.round(f.age_years)} tuổi, ${sexTxt}</td>
          </tr>
          <tr>
            <th>Chiều cao, cân nặng</th><td>${fmtDec(f.height, 0)} cm, ${fmtDec(f.weight, 1)} kg</td>
            <th>Chỉ số BMI</th><td>${fmtDec(currentPred.computed.bmi, 1)} kg/m²</td>
          </tr>
          <tr>
            <th>Huyết áp (thu / trương)</th><td>${Math.round(f.ap_hi)} / ${Math.round(f.ap_lo)} mmHg</td>
            <th>Hiệu áp</th><td>${fmtDec(currentPred.computed.pulse_pressure, 0)} mmHg</td>
          </tr>
          <tr>
            <th>Cholesterol (thang 1 đến 3)</th><td>${lvlTxt(f.cholesterol)}</td>
            <th>Đường huyết (thang 1 đến 3)</th><td>${lvlTxt(f.gluc)}</td>
          </tr>
          <tr>
            <th>Hút thuốc lá</th><td>${ynTxt(f.smoke)}</td>
            <th>Uống rượu bia</th><td>${ynTxt(f.alco)}</td>
          </tr>
          <tr>
            <th>Vận động thể chất</th><td>${actTxt(f.active)}</td>
            <th>Trạng thái, hướng xử lý</th><td>${esc(p.status || "Chờ khám")}${p.action_plan ? ", " + esc(p.action_plan) : ""}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="ps-section">
      <h3>2. Kết quả sàng lọc</h3>
      <div class="ps-verdict">
        <span>Điểm sàng lọc: ${fmtDec(currentPred.prob, 1)}%</span>
        <span>Mức ưu tiên: ${esc(currentPred.risk_label)}</span>
      </div>
      ${ageWarnHtml}
    </div>

    <div class="ps-section">
      <h3>3. Các dấu hiệu cần lưu ý và khuyến nghị</h3>
      <table class="ps-table">
        <thead><tr><th>Dấu hiệu</th><th>Khuyến nghị</th></tr></thead>
        <tbody>${recRows}</tbody>
      </table>
    </div>

    <div class="ps-section">
      <h3>4. Ghi chú của bác sĩ</h3>
      <div style="min-height:48px; border:1px solid #9ca3af; padding:8px;">${esc(p.note || "Không có ghi chú thêm.")}</div>
    </div>

    <div class="ps-disclaimer">
      Lưu ý: Kết quả trên chỉ dùng hỗ trợ sàng lọc ban đầu, không thay thế chẩn đoán lâm sàng cuối cùng của bác sĩ chuyên khoa.
    </div>

    <div class="ps-sign">
      <div class="ps-sign-box">
        <div><strong>Bác sĩ / Người thực hiện</strong></div>
        <div style="font-size:11px;color:#4b5563;">(Ký và ghi rõ họ tên)</div>
        <div class="ps-sign-space"></div>
      </div>
    </div>
  `;
  window.print();
}

/* Biểu đồ yếu tố ảnh hưởng: rộng toàn khung, chữ >= 13px (C1) */
function drawXaiChart(items) {
  const c = document.getElementById("xaiCanvas");
  if (!c || !items.length) return;
  const { ctx, W, H } = setupHiDpi(c, 720, 290);

  const top = items.slice(0, 7);
  const pL = 255, pR = 68, pT = 16, pB = 22;
  const rowH = (H - pT - pB) / top.length;
  const maxAbs = Math.max(0.25, ...top.map((it) => Math.abs(it.score)));
  const zeroX = pL + (W - pL - pR) * 0.44;
  const halfW = (W - pL - pR) * 0.46;

  top.forEach((it, idx) => {
    const y = pT + idx * rowH + 6;
    const bh = Math.max(16, rowH - 12);
    const bw = (Math.abs(it.score) / maxAbs) * halfW;
    const x = it.score >= 0 ? zeroX : zeroX - bw;

    ctx.fillStyle = it.score >= 0 ? "#b91c1c" : "#166534";
    ctx.fillRect(x, y, bw, bh);

    ctx.fillStyle = "#111827"; ctx.font = "13.5px Segoe UI, Arial"; ctx.textAlign = "right";
    const valStr = Number.isInteger(it.raw_val) ? String(it.raw_val) : fmtDec(it.raw_val, 1);
    ctx.fillText(`${it.label} (${valStr})`, pL - 12, y + bh - 4);

    ctx.fillStyle = it.score >= 0 ? "#b91c1c" : "#166534";
    ctx.font = "bold 13px Segoe UI, Arial";
    const scoreStr = (it.score >= 0 ? "+" : "") + fmtDec(it.score, 2);
    if (it.score >= 0) { ctx.textAlign = "left"; ctx.fillText(scoreStr, zeroX + bw + 6, y + bh - 4); }
    else { ctx.textAlign = "right"; ctx.fillText(scoreStr, zeroX - bw - 6, y + bh - 4); }
  });
  ctx.textAlign = "left";
  drawAxesWithArrows(ctx, pL, pR, pT, pB, W, H, { yAxisX: zeroX });
}

function updateMetrics(m) {
  if (!m) return;
  document.getElementById("cm_tn").textContent = fmtInt(m.TN);
  document.getElementById("cm_fp").textContent = fmtInt(m.FP);
  document.getElementById("cm_fn").textContent = fmtInt(m.FN);
  document.getElementById("cm_tp").textContent = fmtInt(m.TP);
  document.getElementById("k_acc").textContent = fmtDec(m.accuracy, 1) + "%";
  document.getElementById("k_prec").textContent = fmtDec(m.precision, 1) + "%";
  document.getElementById("k_rec").textContent = fmtDec(m.recall, 1) + "%";
  document.getElementById("k_f1").textContent = fmtDec(m.f1, 1) + "%";
}

/* Vẽ hệ trục tọa độ Oxy có mũi tên rõ nét cho mọi biểu đồ */
function drawAxesWithArrows(ctx, pL, pR, pT, pB, W, H, opts = {}) {
  const yAxisX = opts.yAxisX !== undefined ? opts.yAxisX : pL;
  const xEnd = W - pR + 7;
  const yTop = Math.max(6, pT - 7);
  const yBot = H - pB;

  ctx.save();
  ctx.strokeStyle = "#334155";
  ctx.fillStyle = "#334155";
  ctx.lineWidth = 1.4;

  // Trục ngang (Ox) + mũi tên sang phải
  ctx.beginPath();
  ctx.moveTo(pL, yBot);
  ctx.lineTo(xEnd, yBot);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(xEnd, yBot);
  ctx.lineTo(xEnd - 7, yBot - 3.5);
  ctx.lineTo(xEnd - 7, yBot + 3.5);
  ctx.closePath();
  ctx.fill();

  // Trục dọc (Oy) + mũi tên hướng lên trên
  ctx.beginPath();
  ctx.moveTo(yAxisX, yBot);
  ctx.lineTo(yAxisX, yTop);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(yAxisX, yTop);
  ctx.lineTo(yAxisX - 3.5, yTop + 7);
  ctx.lineTo(yAxisX + 3.5, yTop + 7);
  ctx.closePath();
  ctx.fill();

  ctx.restore();
}

function drawAxisLabels(ctx, W, H, pL, pR, pT, pB, xLabel, yLabel) {
  ctx.save();
  ctx.fillStyle = "#374151";
  ctx.font = "600 11.5px Segoe UI, Arial";
  ctx.textAlign = "center";
  if (xLabel) ctx.fillText(xLabel, pL + (W - pL - pR) / 2, H - 5);
  if (yLabel) {
    ctx.translate(14, pT + (H - pT - pB) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
  }
  ctx.restore();
}

/* Đồ thị Loss: thu hẹp trục Y theo vùng dữ liệu + ghi rõ tên 2 trục */
function drawLossChart() {
  const c = document.getElementById("lossCanvas");
  if (!c) return;
  const { ctx, W, H } = setupHiDpi(c, 520, 245);
  const pL = 68, pR = 16, pT = 26, pB = 42;
  const tr = lossData.train, va = lossData.val, n = tr.length;
  if (!n) return;

  const allV = [...tr, ...va];
  const minRaw = Math.min(...allV), maxRaw = Math.max(...allV);
  const pad = Math.max(0.015, (maxRaw - minRaw) * 0.12);
  const minY = Math.max(0, minRaw - pad);
  const maxY = maxRaw + pad;
  const spanY = Math.max(0.01, maxY - minY);

  const xOf = (i) => pL + (i / Math.max(1, n - 1)) * (W - pL - pR);
  const yOf = (v) => H - pB - ((v - minY) / spanY) * (H - pT - pB);

  ctx.strokeStyle = "#e5e7eb"; ctx.fillStyle = "#4b5563"; ctx.font = "11px Segoe UI, Arial";
  for (let k = 0; k <= 4; k++) {
    const val = minY + (k / 4) * spanY, y = yOf(val);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(fmtDec(val, 3), pL - 6, y + 4);
  }
  ctx.textAlign = "center";
  [1, Math.round(n / 2), n].forEach((ep) => {
    ctx.fillText(String(ep), xOf(ep - 1), H - pB + 15);
  });

  const line = (arr, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    arr.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v))));
    ctx.stroke();
  };
  line(tr, "#1f3a5f"); line(va, "#b91c1c");
  if (lossData.bestEpoch >= 1 && lossData.bestEpoch <= n) {
    const bx = xOf(lossData.bestEpoch - 1);
    ctx.strokeStyle = "#166534"; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(bx, pT); ctx.lineTo(bx, H - pB); ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.textAlign = "left"; ctx.font = "11.5px Segoe UI, Arial";
  ctx.fillStyle = "#1f3a5f"; ctx.fillText("— Train", pL + 4, 15);
  ctx.fillStyle = "#b91c1c"; ctx.fillText("— Validation", pL + 68, 15);
  ctx.fillStyle = "#166534"; ctx.fillText(`Epoch tốt nhất: ${lossData.bestEpoch}`, pL + 158, 15);
  drawAxesWithArrows(ctx, pL, pR, pT, pB, W, H);
  drawAxisLabels(ctx, W, H, pL, pR, pT, pB, "Vòng huấn luyện (Epoch)", "Hàm mất mát (BCE Loss)");
}

function onOptimizerChange() {
  document.getElementById("rt_lr").value = document.getElementById("rt_opt").value === "adam" ? "0.005" : "0.02";
}

function drawRocChart() {
  const c = document.getElementById("rocCanvas");
  if (!c || !rocData) return;
  const { ctx, W, H } = setupHiDpi(c, 520, 270);
  const pL = 62, pR = 16, pT = 16, pB = 42;
  const xOf = (v) => pL + v * (W - pL - pR);
  const yOf = (v) => H - pB - v * (H - pT - pB);

  ctx.strokeStyle = "#e5e7eb"; ctx.fillStyle = "#4b5563"; ctx.font = "11px Segoe UI, Arial";
  for (let k = 0; k <= 4; k++) {
    const val = k * 0.25, y = yOf(val), x = xOf(val);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(fmtDec(val, 2), pL - 6, y + 4);
    ctx.textAlign = "center"; ctx.fillText(fmtDec(val, 2), x, H - pB + 15);
  }
  ctx.strokeStyle = "#9ca3af"; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(xOf(0), yOf(0)); ctx.lineTo(xOf(1), yOf(1)); ctx.stroke();
  ctx.setLineDash([]);

  const drawCurve = (curve, color, lw) => {
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.beginPath();
    curve.fpr.forEach((fx, i) => { const px = xOf(fx), py = yOf(curve.tpr[i]); if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
    ctx.stroke();
  };
  drawCurve(rocData.pla, "#9ca3af", 1.5);
  drawCurve(rocData.mlp1, "#166534", 1.8);
  drawCurve(rocData.mlp2, "#1f3a5f", 2.3);

  ctx.textAlign = "left"; ctx.font = "11.5px Segoe UI, Arial";
  const lx = W - 205, ly = H - pB - 54;
  ctx.fillStyle = "rgba(255,255,255,0.96)"; ctx.fillRect(lx - 8, ly - 15, 195, 58);
  ctx.strokeStyle = "#d1d5db"; ctx.strokeRect(lx - 8, ly - 15, 195, 58);
  ctx.fillStyle = "#1f3a5f"; ctx.fillText(`MLP 2 lớp: ${fmtDec(rocData.mlp2.auc * 100, 1)}%`, lx, ly);
  ctx.fillStyle = "#166534"; ctx.fillText(`MLP 1 lớp: ${fmtDec(rocData.mlp1.auc * 100, 1)}%`, lx, ly + 17);
  ctx.fillStyle = "#6b7280"; ctx.fillText(`PLA: ${fmtDec(rocData.pla.auc * 100, 1)}%`, lx, ly + 34);
  drawAxesWithArrows(ctx, pL, pR, pT, pB, W, H);
  drawAxisLabels(ctx, W, H, pL, pR, pT, pB, "Tỷ lệ báo nhầm (FPR)", "Tỷ lệ phát hiện đúng (TPR)");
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
    `Ngưỡng tối ưu trên Validation: <strong>${fmtDec(d.threshold, 2)}</strong> (chi phí trung bình ${fmtDec(d.expected_cost, 4)}). ` +
    `Khi áp lên tập Test: FN = ${fmtInt(d.test_metrics.FN)}, FP = ${fmtInt(d.test_metrics.FP)}, Recall = ${fmtDec(d.test_metrics.recall, 1)}%, Accuracy = ${fmtDec(d.test_metrics.accuracy, 1)}%.`;
  drawCostChart(d);
}

function applyCostThreshold() {
  if (costBestThreshold === null) return;
  document.getElementById("f_thr").value = costBestThreshold.toFixed(2);
  onThresholdChange();
  switchTab("tab-screen");
  showToast(`Đã áp dụng ngưỡng ưu tiên khám ${fmtDec(costBestThreshold, 2)}.`);
}

function drawCostChart(d) {
  const c = document.getElementById("costCanvas");
  if (!c || !d || !d.curve) return;
  const { ctx, W, H } = setupHiDpi(c, 520, 230);
  const pL = 62, pR = 16, pT = 20, pB = 42;
  const pts = d.curve;
  const maxC = Math.max(0.05, ...pts.map((p) => p.cost)) * 1.1;
  const xOf = (th) => pL + ((th - 0.05) / 0.90) * (W - pL - pR);
  const yOf = (val) => H - pB - (val / maxC) * (H - pT - pB);

  ctx.strokeStyle = "#e5e7eb"; ctx.fillStyle = "#4b5563"; ctx.font = "11px Segoe UI, Arial";
  for (let k = 0; k <= 4; k++) {
    const val = (k / 4) * maxC, y = yOf(val);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(fmtDec(val, 2), pL - 6, y + 4);
  }
  [0.05, 0.25, 0.5, 0.75, 0.95].forEach((t) => { ctx.textAlign = "center"; ctx.fillText(fmtDec(t, 2), xOf(t), H - pB + 15); });

  ctx.strokeStyle = "#1f3a5f"; ctx.lineWidth = 2.2; ctx.beginPath();
  pts.forEach((pt, i) => { const x = xOf(pt.threshold), y = yOf(pt.cost); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
  ctx.stroke();

  const bx = xOf(d.threshold), by = yOf(d.expected_cost);
  ctx.fillStyle = "#b91c1c"; ctx.beginPath(); ctx.arc(bx, by, 4.5, 0, Math.PI * 2); ctx.fill();
  ctx.textAlign = "left"; ctx.font = "11.5px Segoe UI, Arial";
  ctx.fillText(`Tối ưu: ${fmtDec(d.threshold, 2)}`, Math.min(W - 95, bx + 8), Math.max(15, by - 6));
  drawAxesWithArrows(ctx, pL, pR, pT, pB, W, H);
  drawAxisLabels(ctx, W, H, pL, pR, pT, pB, "Ngưỡng ưu tiên khám (θ)", "Chi phí trung bình / ca");
}

function renderTrainingHistory(rows) {
  const tb = document.getElementById("train_hist_tbody");
  if (!tb) return;
  if (!rows || !rows.length) { tb.innerHTML = `<tr><td colspan="8" class="muted">Chưa có lịch sử</td></tr>`; return; }
  tb.innerHTML = [...rows].reverse().map((r) => `
    <tr>
      <td><strong>${esc(r.version)}</strong></td><td>${esc(String(r.optimizer).toUpperCase())}</td>
      <td>${fmtDec(r.lr, 3)}</td><td>${r.best_epoch}/${r.epochs_ran}</td>
      <td><strong>${fmtDec(r.auc, 1)}%</strong></td><td>${fmtDec(r.f1, 1)}%</td>
      <td>${fmtDec(r.brier, 4)}</td><td>${fmtDec(r.val_threshold, 2)}</td>
    </tr>
  `).join("");
}

async function runKFold() {
  const btn = document.getElementById("btn_kfold");
  const st = document.getElementById("kfold_status");
  btn.disabled = true; btn.textContent = "Đang chạy...";
  st.textContent = "Đang chạy kiểm định chéo 5-Fold...";
  const res = await fetch("/api/kfold", { method: "POST" });
  const out = await res.json();
  document.getElementById("kfold_tbody").innerHTML = out.summary.map((s) => `
    <tr class="${s.highlight ? "row-hi" : ""}">
      <td style="text-align:left;">${esc(s.name)}</td>
      <td><strong>${fmtDec(s.acc_mean, 1)}%</strong> ± ${fmtDec(s.acc_std, 1)}%</td>
      <td>${fmtDec(s.f1_mean, 1)}% ± ${fmtDec(s.f1_std, 1)}%</td>
      <td><strong>${fmtDec(s.auc_mean, 1)}%</strong> ± ${fmtDec(s.auc_std, 1)}%</td>
    </tr>
  `).join("");
  st.textContent = `Đã cập nhật trên ${fmtInt(out.n_samples)} mẫu.`;
  btn.disabled = false; btn.textContent = "Chạy lại";
}

async function retrainModel() {
  const btn = document.getElementById("btn_retrain");
  btn.disabled = true; btn.textContent = "Đang huấn luyện...";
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
  btn.disabled = false; btn.textContent = "Huấn luyện lại";
  if (!res.ok || out.ok === false) { showToast(out.error || "Tham số không hợp lệ.", true); return; }

  lossData = { train: out.train_losses, val: out.val_losses, bestEpoch: out.best_epoch };
  rocData = out.roc_curves;
  valBestThreshold = out.val_best_threshold;
  document.getElementById("lbl_best_ep").textContent = `${out.best_epoch}/${out.epochs_ran}`;
  document.getElementById("lbl_grad").textContent = out.grad_check.max_error;
  document.getElementById("lbl_brier").textContent = fmtDec(out.brier_score, 4);
  document.getElementById("lbl_val_thr").textContent = fmtDec(valBestThreshold, 2);
  document.getElementById("btn_val_thr").textContent = `Dùng ngưỡng đề xuất (${fmtDec(valBestThreshold, 2)})`;

  document.getElementById("cmp_tbody").innerHTML = out.comparison.map((r) => `
    <tr class="${r.highlight ? "row-hi" : ""}">
      <td style="text-align:left;">${esc(r.name)}</td><td>${r.params}</td>
      <td>${fmtDec(r.accuracy, 1)}%</td><td>${fmtDec(r.precision, 1)}%</td><td>${fmtDec(r.recall, 1)}%</td><td>${fmtDec(r.f1, 1)}%</td>
      <td><strong>${fmtDec(r.auc, 1)}%</strong></td><td>${r.FN}</td>
    </tr>
  `).join("");
  drawLossChart(); drawRocChart();
  if (costCurveData) await calcCostThreshold();
  await refreshPatients(true); await predictNow(false);
  document.getElementById("rt_status").textContent = `Đã huấn luyện lại (${out.optimizer.toUpperCase()}, dừng ở epoch ${out.best_epoch}/${out.epochs_ran}).`;
}

/* Màn 5: EDA (có tên thuộc tính tiếng Việt + tên trục đầy đủ + biểu đồ theo nhóm tuổi) */
function drawAllEdaCharts() {
  if (!edaData) return;
  drawCorrChart(); drawAgeRateChart(); drawDistChart(); drawScatterChart();
}

function drawCorrChart() {
  const c = document.getElementById("corrCanvas");
  if (!c) return;
  const { ctx, W, H } = setupHiDpi(c, 560, 310);
  const items = edaData.correlations;
  const pL = 225, pR = 54, pT = 12, pB = 34, rowH = (H - pT - pB) / items.length;
  const maxC = Math.max(0.5, ...items.map((it) => Math.abs(it.corr)));
  const zeroX = pL + (W - pL - pR) * 0.22, scale = (W - pL - pR) * 0.72 / maxC;

  ctx.strokeStyle = "#9ca3af"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(zeroX, pT); ctx.lineTo(zeroX, H - pB); ctx.stroke();

  items.forEach((it, idx) => {
    const y = pT + idx * rowH + 3, bh = Math.max(10, rowH - 6), bw = Math.abs(it.corr) * scale;
    const x = it.corr >= 0 ? zeroX : zeroX - bw;
    ctx.fillStyle = it.corr >= 0 ? "#b91c1c" : "#1f3a5f";
    ctx.fillRect(x, y, bw, bh);
    ctx.fillStyle = "#111827"; ctx.font = "11.5px Segoe UI, Arial"; ctx.textAlign = "right";
    ctx.fillText(`${it.label} (${it.code})`, pL - 8, y + bh - 2);
    ctx.fillStyle = "#374151"; ctx.font = "600 11px Segoe UI, Arial";
    const s = (it.corr >= 0 ? "+" : "") + fmtDec(it.corr, 2);
    if (it.corr >= 0) { ctx.textAlign = "left"; ctx.fillText(s, zeroX + bw + 5, y + bh - 2); }
    else { ctx.textAlign = "right"; ctx.fillText(s, zeroX - bw - 5, y + bh - 2); }
  });
  drawAxisLabels(ctx, W, H, pL, pR, pT, pB, "Hệ số tương quan Pearson (r)", "");
}

function drawAgeRateChart() {
  const c = document.getElementById("ageRateCanvas");
  if (!c || !edaData.age_group_rates) return;
  const { ctx, W, H } = setupHiDpi(c, 560, 310);
  const items = edaData.age_group_rates;
  const pL = 62, pR = 16, pT = 22, pB = 46;
  const slotW = (W - pL - pR) / items.length;
  const barW = Math.min(54, slotW * 0.56);

  ctx.strokeStyle = "#e5e7eb"; ctx.fillStyle = "#4b5563"; ctx.font = "11px Segoe UI, Arial";
  for (let k = 0; k <= 4; k++) {
    const val = k * 25, y = H - pB - (val / 100) * (H - pT - pB);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(val + "%", pL - 6, y + 4);
  }

  items.forEach((it, i) => {
    const cx = pL + i * slotW + slotW / 2;
    const bh = (it.rate / 100) * (H - pT - pB);
    const y = H - pB - bh;
    ctx.fillStyle = it.rate >= 50 ? "#b91c1c" : "#1f3a5f";
    ctx.fillRect(cx - barW / 2, y, barW, bh);

    ctx.fillStyle = "#111827"; ctx.font = "600 11.5px Segoe UI, Arial"; ctx.textAlign = "center";
    ctx.fillText(fmtDec(it.rate, 1) + "%", cx, y - 5);
    ctx.fillStyle = "#374151"; ctx.font = "11.5px Segoe UI, Arial";
    ctx.fillText(it.group, cx, H - pB + 16);
  });
  drawAxesWithArrows(ctx, pL, pR, pT, pB, W, H);
  drawAxisLabels(ctx, W, H, pL, pR, pT, pB, "Nhóm tuổi (năm)", "Tỷ lệ có bệnh tim (%)");
}

function drawDistChart() {
  const code = document.getElementById("eda_dist_select").value;
  const dist = edaData.distributions[code];
  const meta = (edaData.feature_stats || []).find((s) => s.code === code);
  if (!dist) return;
  const c = document.getElementById("distCanvas");
  if (!c) return;
  const { ctx, W, H } = setupHiDpi(c, 560, 285);
  const pL = 68, pR = 14, pT = 24, pB = 48;
  const n = dist.bins.length, maxC = Math.max(1, ...dist.count_0, ...dist.count_1);
  const groupW = (W - pL - pR) / n, barW = Math.min(22, (groupW - 8) / 2);

  ctx.strokeStyle = "#e5e7eb"; ctx.fillStyle = "#4b5563"; ctx.font = "11px Segoe UI, Arial"; ctx.textAlign = "right";
  for (let k = 0; k <= 4; k++) {
    const val = Math.round((k / 4) * maxC), y = H - pB - (val / maxC) * (H - pT - pB);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.fillText(fmtInt(val), pL - 5, y + 4);
  }
  for (let i = 0; i < n; i++) {
    const gx = pL + i * groupW + groupW / 2;
    const h0 = (dist.count_0[i] / maxC) * (H - pT - pB), h1 = (dist.count_1[i] / maxC) * (H - pT - pB);
    ctx.fillStyle = "#166534"; ctx.fillRect(gx - barW - 1, H - pB - h0, barW, h0);
    ctx.fillStyle = "#b91c1c"; ctx.fillRect(gx + 1, H - pB - h1, barW, h1);
    ctx.fillStyle = "#374151"; ctx.font = "10.5px Segoe UI, Arial"; ctx.textAlign = "center";
    const lbl = dist.bins[i].length > 11 ? dist.bins[i].slice(0, 10) + "…" : dist.bins[i];
    ctx.fillText(lbl, gx, H - pB + 15);
  }
  ctx.textAlign = "left"; ctx.font = "11.5px Segoe UI, Arial";
  ctx.fillStyle = "#166534"; ctx.fillText("■ Không bệnh (0)", pL + 4, 15);
  ctx.fillStyle = "#b91c1c"; ctx.fillText("■ Có bệnh (1)", pL + 118, 15);
  const xTitle = meta ? `${meta.label} (${meta.unit})` : code;
  drawAxesWithArrows(ctx, pL, pR, pT, pB, W, H);
  drawAxisLabels(ctx, W, H, pL, pR, pT, pB, xTitle, "Số hồ sơ");
}

function drawScatterChart() {
  const xCode = document.getElementById("eda_x_select").value;
  const yCode = document.getElementById("eda_y_select").value;
  const metaX = (edaData.feature_stats || []).find((s) => s.code === xCode);
  const metaY = (edaData.feature_stats || []).find((s) => s.code === yCode);
  const sc = edaData.scatter, xs = sc[xCode], ys = sc[yCode], labs = sc.y;
  if (!xs || !ys) return;
  const c = document.getElementById("scatterCanvas");
  if (!c) return;
  const { ctx, W, H } = setupHiDpi(c, 560, 285);
  const pL = 62, pR = 16, pT = 24, pB = 44;
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const spanX = Math.max(1e-6, maxX - minX), spanY = Math.max(1e-6, maxY - minY);
  const xOf = (v) => pL + ((v - minX) / spanX) * (W - pL - pR);
  const yOf = (v) => H - pB - ((v - minY) / spanY) * (H - pT - pB);

  ctx.strokeStyle = "#e5e7eb"; ctx.fillStyle = "#4b5563"; ctx.font = "11px Segoe UI, Arial";
  for (let k = 0; k <= 4; k++) {
    const vy = minY + (k / 4) * spanY, y = yOf(vy);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(fmtDec(vy, 0), pL - 5, y + 4);
    const vx = minX + (k / 4) * spanX, x = xOf(vx);
    ctx.textAlign = "center"; ctx.fillText(fmtDec(vx, 0), x, H - pB + 15);
  }
  for (let i = 0; i < labs.length; i++) {
    ctx.beginPath(); ctx.arc(xOf(xs[i]), yOf(ys[i]), 3.0, 0, Math.PI * 2);
    ctx.fillStyle = labs[i] === 1 ? "rgba(185, 28, 28, 0.62)" : "rgba(22, 101, 52, 0.62)";
    ctx.fill();
  }
  ctx.textAlign = "left"; ctx.font = "11.5px Segoe UI, Arial";
  ctx.fillStyle = "#166534"; ctx.fillText("● Không bệnh (0)", pL + 4, 15);
  ctx.fillStyle = "#b91c1c"; ctx.fillText("● Có bệnh (1)", pL + 122, 15);
  drawAxesWithArrows(ctx, pL, pR, pT, pB, W, H);
  drawAxisLabels(
    ctx, W, H, pL, pR, pT, pB,
    metaX ? `${metaX.label} (${metaX.unit})` : xCode,
    metaY ? `${metaY.label} (${metaY.unit})` : yCode
  );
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
