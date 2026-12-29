"""Lưu trữ hồ sơ bệnh nhân, ghi chú lâm sàng và lịch sử sàng lọc bằng SQLite nhẹ."""

import json
import os
import sqlite3
from datetime import datetime

from core.mlp_model import BASE_DIR, RAW_INPUT_NAMES, doc_danh_sach_benh_an, tinh_dac_trung_day_du

DB_PATH = os.path.join(BASE_DIR, "data", "lich_su_kham.db")
VALID_STATUSES = ("Chờ khám", "Đã khám", "Tái khám")

NOTE_TEMPLATES = [
    "Theo dõi huyết áp tại nhà sáng và tối trong 2 tuần.",
    "Tư vấn điều chỉnh chế độ ăn giảm muối, kiểm soát cân nặng.",
    "Khuyến khích vận động thể chất tối thiểu 30 phút/ngày.",
    "Tư vấn cai thuốc lá và hạn chế rượu bia.",
    "Đề xuất xét nghiệm mỡ máu (Lipid) và đường huyết đói.",
    "Ưu tiên chuyển khám chuyên khoa tim mạch.",
    "Các chỉ số ổn định, hẹn tái khám sau 3 tháng.",
]


def _connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def _now_iso():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def init_db(seed_if_empty=True):
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS patients (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                features_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Chờ khám',
                action_plan TEXT NOT NULL DEFAULT '',
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS screening_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id TEXT NOT NULL,
                prob REAL NOT NULL,
                label INTEGER NOT NULL,
                risk_tier TEXT NOT NULL,
                threshold REAL NOT NULL,
                model_version TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_history_patient ON screening_history(patient_id, id DESC)")
        conn.commit()

        if seed_if_empty:
            count = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
            if count == 0:
                samples = doc_danh_sach_benh_an()
                now = _now_iso()
                for p in samples:
                    feats = {k: float(p["features"][k]) for k in RAW_INPUT_NAMES}
                    conn.execute(
                        "INSERT INTO patients (id, name, features_json, status, action_plan, note, created_at, updated_at) VALUES (?, ?, ?, 'Chờ khám', '', '', ?, ?)",
                        (str(p["ma_bn"]).strip(), str(p["ho_ten"]).strip(), json.dumps(feats), now, now),
                    )
                conn.commit()


def _row_to_patient(row):
    feats = json.loads(row["features_json"])
    full = tinh_dac_trung_day_du(feats)
    return {
        "id": row["id"], "name": row["name"], "features": feats,
        "bmi": full["bmi"], "pulse_pressure": full["pulse_pressure"],
        "status": row["status"], "action_plan": row["action_plan"], "note": row["note"],
        "created_at": row["created_at"], "updated_at": row["updated_at"],
    }


def list_patients():
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM patients ORDER BY id ASC").fetchall()
    return [_row_to_patient(r) for r in rows]


def get_patient(patient_id):
    with _connect() as conn:
        row = conn.execute("SELECT * FROM patients WHERE id = ?", (str(patient_id).strip(),)).fetchone()
    return _row_to_patient(row) if row else None


def upsert_patient(patient_id, name, features, status=None, action_plan=None, note=None):
    pid = str(patient_id).strip()
    pname = str(name).strip()
    if not pid or not pname:
        raise ValueError("Mã bệnh nhân và họ tên không được để trống.")
    if len(pid) > 32 or len(pname) > 100:
        raise ValueError("Mã bệnh nhân hoặc họ tên quá dài.")

    clean_feats = {k: float(features[k]) for k in RAW_INPUT_NAMES}
    now = _now_iso()

    with _connect() as conn:
        existing = conn.execute("SELECT * FROM patients WHERE id = ?", (pid,)).fetchone()
        if existing:
            new_status = status if status in VALID_STATUSES else existing["status"]
            new_action = existing["action_plan"] if action_plan is None else str(action_plan).strip()
            new_note = existing["note"] if note is None else str(note).strip()
            conn.execute(
                "UPDATE patients SET name = ?, features_json = ?, status = ?, action_plan = ?, note = ?, updated_at = ? WHERE id = ?",
                (pname, json.dumps(clean_feats), new_status, new_action, new_note, now, pid),
            )
        else:
            new_status = status if status in VALID_STATUSES else "Chờ khám"
            new_action = "" if action_plan is None else str(action_plan).strip()
            new_note = "" if note is None else str(note).strip()
            conn.execute(
                "INSERT INTO patients (id, name, features_json, status, action_plan, note, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (pid, pname, json.dumps(clean_feats), new_status, new_action, new_note, now, now),
            )
        conn.commit()
    return get_patient(pid)


def update_patient_clinical(patient_id, status, action_plan, note):
    pid = str(patient_id).strip()
    if status not in VALID_STATUSES:
        raise ValueError(f"Trạng thái không hợp lệ. Chỉ nhận: {', '.join(VALID_STATUSES)}.")
    now = _now_iso()
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE patients SET status = ?, action_plan = ?, note = ?, updated_at = ? WHERE id = ?",
            (status, str(action_plan or "").strip()[:200], str(note or "").strip()[:1000], now, pid),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise KeyError(f"Không tìm thấy hồ sơ '{pid}'.")
    return get_patient(pid)


def delete_patient(patient_id):
    pid = str(patient_id).strip()
    with _connect() as conn:
        conn.execute("DELETE FROM screening_history WHERE patient_id = ?", (pid,))
        cur = conn.execute("DELETE FROM patients WHERE id = ?", (pid,))
        conn.commit()
    return cur.rowcount > 0


def bulk_import_patients(patients):
    for p in patients:
        upsert_patient(p.get("ma_bn", p.get("id", "")), p.get("ho_ten", p.get("name", "")), p["features"])
    return len(patients)


def add_screening_record(patient_id, prob, label, risk_tier, threshold, model_version):
    with _connect() as conn:
        conn.execute(
            "INSERT INTO screening_history (patient_id, prob, label, risk_tier, threshold, model_version, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (str(patient_id).strip(), float(prob), int(label), str(risk_tier), float(threshold), str(model_version), _now_iso()),
        )
        conn.commit()


def get_patient_history(patient_id, limit=12):
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, patient_id, prob, label, risk_tier, threshold, model_version, created_at FROM screening_history WHERE patient_id = ? ORDER BY id DESC LIMIT ?",
            (str(patient_id).strip(), int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def phan_tang_nguy_co(prob_pct, threshold):
    th_pct = float(threshold) * 100.0
    watch_pct = max(5.0, th_pct - 15.0)
    if prob_pct >= th_pct:
        return "high", "Ưu tiên khám"
    if prob_pct >= watch_pct:
        return "medium", "Cần theo dõi"
    return "low", "Nguy cơ thấp"


def kiem_tra_canh_bao_tuoi(age_years):
    age = float(age_years)
    if age < 30.0 or age > 65.0:
        return (
            f"Tuổi ({int(round(age))}) nằm ngoài khoảng dữ liệu huấn luyện chủ yếu (30 đến 65 tuổi). "
            "Kết quả sàng lọc chỉ mang tính tham khảo hạn chế."
        )
    return ""


def phan_tich_khuyen_nghi(raw_features):
    f = tinh_dac_trung_day_du(raw_features)
    items = []
    if f["ap_hi"] >= 140 or f["ap_lo"] >= 90:
        items.append((f"Tăng huyết áp ({int(f['ap_hi'])}/{int(f['ap_lo'])} mmHg)", "Theo dõi huyết áp sáng và tối, giảm muối trong bữa ăn."))
    elif f["ap_hi"] >= 130 or f["ap_lo"] >= 85:
        items.append((f"Tiền tăng huyết áp ({int(f['ap_hi'])}/{int(f['ap_lo'])} mmHg)", "Kiểm tra huyết áp định kỳ."))
    if f["bmi"] >= 25.0:
        level = "Béo phì" if f["bmi"] >= 30.0 else "Thừa cân"
        bmi_vn = f"{f['bmi']:.1f}".replace(".", ",")
        items.append((f"{level} (BMI {bmi_vn})", "Kiểm soát cân nặng và chế độ ăn."))
    if f["cholesterol"] >= 2:
        items.append((f"Cholesterol mức {f['cholesterol']} (theo thang 1 đến 3 của bộ dữ liệu)", "Cân nhắc xét nghiệm mỡ máu."))
    if f["gluc"] >= 2:
        items.append((f"Đường huyết mức {f['gluc']} (theo thang 1 đến 3 của bộ dữ liệu)", "Kiểm tra đường huyết đói hoặc HbA1c."))
    if f["smoke"] == 1:
        items.append(("Có hút thuốc lá", "Tư vấn ngưng thuốc lá."))
    if f["alco"] == 1:
        items.append(("Có uống rượu bia", "Hạn chế rượu bia."))
    if f["active"] == 0:
        items.append(("Ít vận động thể chất", "Duy trì vận động tối thiểu 30 phút mỗi ngày."))
    if not items:
        items.append(("Các chỉ số trong ngưỡng tham chiếu", "Tiếp tục duy trì lối sống lành mạnh."))
    return [{"flag": fl, "advice": adv} for fl, adv in items]
