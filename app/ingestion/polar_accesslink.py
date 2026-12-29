from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import text
from app.database.sqlite import SessionLocal

API_BASE = "ht" + "tps://www.polaraccesslink.com/v3"


def ensure_polar_tables() -> None:
    with SessionLocal() as db:
        db.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS polar_telemetry_raw (
                    id SERIAL PRIMARY KEY,
                    stream_type VARCHAR(48) NOT NULL,
                    record_key VARCHAR(120) NOT NULL,
                    observed_utc TIMESTAMP NOT NULL,
                    payload_json TEXT NOT NULL,
                    ingested_utc TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (stream_type, record_key)
                );
                CREATE TABLE IF NOT EXISTS polar_sync_audit_log (
                    id SERIAL PRIMARY KEY,
                    started_utc TIMESTAMP NOT NULL,
                    finished_utc TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    trigger_source VARCHAR(32) NOT NULL DEFAULT 'AUTO',
                    status VARCHAR(24) NOT NULL,
                    window_from VARCHAR(16) NULL,
                    window_to VARCHAR(16) NULL,
                    upserted_rows INTEGER NOT NULL DEFAULT 0,
                    total_vault_rows INTEGER NOT NULL DEFAULT 0,
                    streams_json TEXT NOT NULL,
                    error_detail TEXT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_polar_raw_stream_obs
                    ON polar_telemetry_raw (stream_type, record_key);
                CREATE TABLE IF NOT EXISTS polar_node_snapshots (
                    node_id VARCHAR(16) PRIMARY KEY,
                    node_name VARCHAR(80) NOT NULL,
                    primary_value DOUBLE PRECISION NULL,
                    unit VARCHAR(32) NOT NULL,
                    secondary_json TEXT NOT NULL,
                    vasodilation_factor DOUBLE PRECISION NOT NULL DEFAULT 1.0,
                    insulin_sensitivity_mod DOUBLE PRECISION NOT NULL DEFAULT 1.0,
                    updated_utc TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
        )
        db.commit()


def _polar_get(path: str, token: str) -> Optional[Any]:
    url = f"{API_BASE}{path}"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status == 204:
                return None
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else None
    except urllib.error.HTTPError as he:
        if he.code in (204, 404):
            return None
        return {"_http_error": he.code, "_path": path}
    except Exception as exc:
        return {"_error": str(exc), "_path": path}


def _to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_int(val: Any) -> Optional[int]:
    f = _to_float(val)
    return int(round(f)) if f is not None else None


def _pick_float(d: Dict[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        if k in d:
            fv = _to_float(d[k])
            if fv is not None:
                return fv
    return None


def _pick_first(d: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _unwrap_records(stype: str, data: Any) -> List[Dict[str, Any]]:
    """Normalizes Polar AccessLink v3 wrapper dicts into flat lists of actual daily/event records."""
    if not data or (isinstance(data, dict) and ("_http_error" in data or "_error" in data)):
        return []
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        if stype == "CONTINUOUS_HR":
            if isinstance(data.get("heart_rates"), list):
                return [r for r in data["heart_rates"] if isinstance(r, dict)]
            hrs = data.get("heart_rate_samples")
            if isinstance(hrs, list) and hrs:
                if isinstance(hrs[0], dict) and ("heart_rate" in hrs[0] or "sample_time" in hrs[0]):
                    return [data]
                return [r for r in hrs if isinstance(r, dict)]
            return []
        for list_key in (
            "nights",
            "recharges",
            "exercises",
            "activities",
            "activity_log",
            "cardio_load",
            "samples",
            "data",
            "sleep_temperature",
            "body_temperature",
        ):
            if list_key in data and isinstance(data[list_key], list):
                return [r for r in data[list_key] if isinstance(r, dict)]
        if any(k in data for k in ("date", "id", "start_time", "created", "active_calories", "steps", "active-calories")):
            return [data]
    return []


def sync_polar_vantage_m3(days_back: int = 27, trigger_source: str = 'AUTO') -> Dict[str, Any]:
    """Pulls Polar Vantage M3 AccessLink v3 streams into PostgreSQL 16 & updates NODE-12..NODE-15."""
    ensure_polar_tables()
    token = (os.getenv("POLAR_ACCESS_TOKEN") or "").strip()
    if not token:
        return {"status": "unconfigured", "message": "POLAR_ACCESS_TOKEN missing in environment."}

    # Pad to Brisbane AEST date (+10h) without stepping into tomorrow (Polar rejects future `to=` dates with HTTP 400!)
    today_aest = (datetime.now(timezone.utc) + timedelta(hours=10)).date()
    today_utc = datetime.now(timezone.utc).date()
    # Query up to today_aest, falling back to today_utc if Polar server enforces UTC ceiling
    d_from = (today_utc - timedelta(days=min(27, max(1, days_back)))).isoformat()
    d_to = today_aest.isoformat()

    endpoints = {
        "CONTINUOUS_HR": f"/users/continuous-heart-rate?from={d_from}&to={d_to}",
        "SLEEP": "/users/sleep",
        "NIGHTLY_RECHARGE": "/users/nightly-recharge",
        "CARDIO_LOAD": "/users/cardio-load",
        "ACTIVITIES": f"/users/activities?from={d_from}&to={d_to}",
        "EXERCISES": "/exercises?samples=true&zones=true",
        "SLEEPWISE_ALERTNESS": "/users/sleepwise/alertness",
        "SLEEPWISE_BEDTIME": "/users/sleepwise/circadian-bedtime",
        "BODY_TEMP": f"/users/biosensing/bodytemperature?from={d_from}&to={d_to}",
        "SLEEP_SKIN_TEMP": f"/users/biosensing/sleeptemperature?from={d_from}&to={d_to}",
        "SPO2": f"/users/biosensing/spo2?from={d_from}&to={d_to}",
        "ECG": f"/users/biosensing/ecg?from={d_from}&to={d_to}",
    }

    unwrapped_map: Dict[str, List[Dict[str, Any]]] = {}
    raw_debug: Dict[str, Any] = {}
    saved_counts: Dict[str, int] = {}
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    with SessionLocal() as db:
        for stype, ep in endpoints.items():
            data = _polar_get(ep, token)
            # If Polar's UTC server rejects an AEST date after 10 AM AEST (when AEST is ahead of UTC), retry with today_utc
            if isinstance(data, dict) and data.get("_http_error") == 400 and f"to={d_to}" in ep and d_to != today_utc.isoformat():
                ep_utc = ep.replace(f"to={d_to}", f"to={today_utc.isoformat()}")
                data = _polar_get(ep_utc, token)
            raw_debug[stype] = (
                f"list[{len(data)}]" if isinstance(data, list)
                else (list(data.keys()) if isinstance(data, dict) else str(type(data).__name__))
            )
            records = _unwrap_records(stype, data)
            unwrapped_map[stype] = records
            cnt = 0
            for idx, rec in enumerate(records):
                if stype in ("BODY_TEMP", "SLEEP_SKIN_TEMP", "ACTIVITIES") and rec.get("start_time") and rec.get("end_time"):
                    m_tag = rec.get("measurement_type") or ""
                    rkey = f"{rec['start_time']}__{rec['end_time']}" + (f"__{m_tag}" if m_tag else "")
                    rkey = rkey[:118]
                else:
                    rkey = str(
                        _pick_first(rec, "id", "date", "start_time", "startTime", "test_time", "created") or f"{d_to}_{idx}"
                    )[:118]
                db.execute(
                    text(
                        """
                        INSERT INTO polar_telemetry_raw (stream_type, record_key, observed_utc, payload_json, ingested_utc)
                        VALUES (:st, :rk, :obs, :pj, CURRENT_TIMESTAMP)
                        ON CONFLICT (stream_type, record_key) DO UPDATE SET
                            payload_json = EXCLUDED.payload_json,
                            ingested_utc = CURRENT_TIMESTAMP
                        """
                    ),
                    {"st": stype, "rk": rkey, "obs": now_utc, "pj": json.dumps(rec)},
                )
                cnt += 1
            saved_counts[stype] = cnt
        db.commit()

    nodes = _derive_causal_nodes_from_records(unwrapped_map)
    with SessionLocal() as db:
        for nid, nd in nodes.items():
            db.execute(
                text(
                    """
                    INSERT INTO polar_node_snapshots
                        (node_id, node_name, primary_value, unit, secondary_json, vasodilation_factor, insulin_sensitivity_mod, updated_utc)
                    VALUES (:nid, :nm, :pv, :u, :sj, :vf, :ism, CURRENT_TIMESTAMP)
                    ON CONFLICT (node_id) DO UPDATE SET
                        node_name = EXCLUDED.node_name,
                        primary_value = EXCLUDED.primary_value,
                        unit = EXCLUDED.unit,
                        secondary_json = EXCLUDED.secondary_json,
                        vasodilation_factor = EXCLUDED.vasodilation_factor,
                        insulin_sensitivity_mod = EXCLUDED.insulin_sensitivity_mod,
                        updated_utc = CURRENT_TIMESTAMP
                    """
                ),
                {
                    "nid": nid,
                    "nm": nd["name"],
                    "pv": nd["value"],
                    "u": nd["unit"],
                    "sj": json.dumps(nd["meta"]),
                    "vf": nd.get("vasodilation_factor", 1.0),
                    "ism": nd.get("insulin_sensitivity_mod", 1.0),
                },
            )
        db.commit()

    upserted_total = sum(int(v) for v in saved_counts.values())
    http_errs = {k: v for k, v in raw_debug.items() if isinstance(v, list) and "_http_error" in v}
    total_vault_rows = 0
    with SessionLocal() as db:
        total_vault_rows = int(db.execute(text("SELECT COUNT(*) FROM polar_telemetry_raw")).scalar() or 0)
        db.execute(
            text(
                """
                INSERT INTO polar_sync_audit_log
                    (started_utc, finished_utc, trigger_source, status, window_from, window_to,
                     upserted_rows, total_vault_rows, streams_json, error_detail)
                VALUES
                    (:st, CURRENT_TIMESTAMP, :trig, :stat, :wf, :wt, :up, :tot, :sj, :err)
                """
            ),
            {
                "st": now_utc,
                "trig": str(trigger_source)[:30],
                "stat": "ok" if not http_errs else "partial_warning",
                "wf": d_from,
                "wt": d_to,
                "up": upserted_total,
                "tot": total_vault_rows,
                "sj": json.dumps(saved_counts),
                "err": json.dumps(http_errs) if http_errs else None,
            },
        )
        db.commit()

    return {
        "status": "ok",
        "window": f"{d_from}..{d_to}",
        "upserted_rows": upserted_total,
        "total_vault_rows": total_vault_rows,
        "raw_shapes": raw_debug,
        "saved_counts": saved_counts,
        "nodes": nodes,
    }


def _derive_causal_nodes_from_records(rec_map: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    latest_hr: Optional[float] = None
    latest_hr_time: Optional[str] = None
    hr_min_day: Optional[float] = None
    hr_max_day: Optional[float] = None

    for day_rec in reversed(rec_map.get("CONTINUOUS_HR", [])):
        samples = day_rec.get("heart_rate_samples") or day_rec.get("samples") or []
        if isinstance(samples, list) and samples:
            vals = [_to_float(s.get("heart_rate")) for s in samples if isinstance(s, dict)]
            clean_vals = [v for v in vals if v is not None]
            if clean_vals:
                latest_hr = clean_vals[-1]
                hr_min_day = min(clean_vals)
                hr_max_day = max(clean_vals)
                s_last = samples[-1]
                latest_hr_time = f"{day_rec.get('date', '')} {s_last.get('sample_time', '')}".strip()
                break

    # Fallback HR from ECG or latest Exercise if Continuous HR 5-min cloud batch hasn't flushed yet
    if latest_hr is None and rec_map.get("ECG"):
        ecg_last = rec_map["ECG"][-1]
        latest_hr = _pick_float(ecg_last, "average_heart_rate_bpm", "average_heart_rate", "heart_rate_bpm", "heart_rate")
        if latest_hr is not None:
            latest_hr_time = str(_pick_first(ecg_last, "test_time", "start_time", "created", "date") or "ECG test")

    if latest_hr is None and rec_map.get("EXERCISES"):
        ex_last = rec_map["EXERCISES"][-1]
        hr_obj = ex_last.get("heart_rate") or ex_last.get("heart-rate") or {}
        if isinstance(hr_obj, dict):
            latest_hr = _pick_float(hr_obj, "average", "maximum")

    steps_today: Optional[int] = None
    active_kcal: Optional[float] = None
    if rec_map.get("ACTIVITIES"):
        for act in reversed(rec_map["ACTIVITIES"]):
            st_v = _pick_float(act, "active_steps", "steps", "active-steps")
            cal_v = _pick_float(act, "active_calories", "calories", "active-calories")
            if st_v is not None or cal_v is not None:
                steps_today = int(round(st_v)) if st_v is not None else None
                active_kcal = cal_v
                break

    cl_ratio = None
    cl_strain = None
    if rec_map.get("CARDIO_LOAD"):
        for cl in reversed(rec_map["CARDIO_LOAD"]):
            st_val = _pick_float(cl, "cardio_load", "strain")
            if st_val is not None and st_val >= 0 and cl_strain is None:
                cl_strain = round(st_val, 2)
            val = _pick_float(cl, "cardio_load_ratio", "cardio-load-ratio")
            if val is not None and val > 0:
                cl_ratio = round(val, 2)
                break

    hrv_rmssd: Optional[float] = None
    ans_charge: Optional[float] = None
    breath_rate: Optional[float] = None
    ecg_hrv_status: Optional[str] = None
    ptt_sys_ms: Optional[float] = None

    if rec_map.get("NIGHTLY_RECHARGE"):
        nr_last = rec_map["NIGHTLY_RECHARGE"][-1]
        hrv_rmssd = _pick_float(nr_last, "heart_rate_variability_avg", "heart-rate-variability-avg")
        ans_charge = _pick_float(nr_last, "ans_charge", "ans-charge")
        breath_rate = _pick_float(nr_last, "breathing_rate_avg", "breathing-rate-avg")

    if rec_map.get("ECG"):
        ecg_last = rec_map["ECG"][-1]
        ptt_sys_ms = _pick_float(ecg_last, "pulse_transit_time_systolic_ms")
        lvl = _pick_first(ecg_last, "heart_rate_variability_level", "hrv_level")
        if isinstance(lvl, str):
            ecg_hrv_status = lvl
        if hrv_rmssd is None:
            hrv_rmssd = _pick_float(
                ecg_last,
                "heart_rate_variability",
                "heart_rate_variability_ms",
                "rmssd_ms",
                "rmssd",
                "hrv",
            )

    sleep_score: Optional[float] = None
    deep_min: Optional[float] = None
    rem_min: Optional[float] = None
    if rec_map.get("SLEEP"):
        sl_last = rec_map["SLEEP"][-1]
        sleep_score = _pick_float(sl_last, "sleep_score", "sleep-score")
        v_dp = _pick_float(sl_last, "deep_sleep", "deep-sleep")
        v_rm = _pick_float(sl_last, "rem_sleep", "rem-sleep")
        deep_min = round(v_dp / 60.0, 1) if v_dp is not None else None
        rem_min = round(v_rm / 60.0, 1) if v_rm is not None else None

    skin_delta_c: Optional[float] = None
    skin_abs_c: Optional[float] = None
    spo2_pct: Optional[float] = None

    if rec_map.get("SLEEP_SKIN_TEMP"):
        last_st = rec_map["SLEEP_SKIN_TEMP"][-1]
        v_dev = _pick_float(last_st, "deviation_from_baseline", "temperature_deviation", "delta_c")
        if v_dev is not None:
            skin_delta_c = round(v_dev, 2)

    if rec_map.get("BODY_TEMP"):
        for bt_rec in reversed(rec_map["BODY_TEMP"]):
            bt_samples = bt_rec.get("samples") or []
            if isinstance(bt_samples, list) and bt_samples:
                t_vals = [_to_float(s.get("temperature_celsius")) for s in bt_samples if isinstance(s, dict)]
                clean_t = [v for v in t_vals if v is not None]
                if clean_t:
                    skin_abs_c = round(clean_t[-1], 2)
                    break
            v_top = _pick_float(bt_rec, "average_temperature", "temperature_celsius")
            if v_top is not None:
                skin_abs_c = round(v_top, 2)
                break

    if rec_map.get("SPO2"):
        sp_last = rec_map["SPO2"][-1]
        spo2_pct = _pick_float(sp_last, "blood_oxygen_percent", "spo2", "oxygen_saturation")

    vaso_factor = 1.0
    # Distal wrist skin temp physiological neutral point is ~32.8°C; prefer Polar's calibrated sleep Δ°C once 3-night baseline forms, else estimate from live distal skin °C
    effective_delta_c = skin_delta_c if (skin_delta_c is not None and -5.0 <= skin_delta_c <= 5.0) else (
        round(skin_abs_c - 32.8, 2) if (skin_abs_c is not None and 25.0 <= skin_abs_c <= 40.0) else None
    )
    if effective_delta_c is not None:
        vaso_factor = round(max(0.88, min(1.18, 1.0 + 0.05 * effective_delta_c)), 3)

    is_mod = 1.0
    if ans_charge is not None:
        is_mod = round(max(0.85, min(1.12, 1.0 + 0.01 * ans_charge)), 3)
    elif steps_today is not None and steps_today >= 6000:
        is_mod = round(min(1.10, 1.0 + (steps_today - 5000) / 100000.0), 3)

    n12_val = latest_hr if latest_hr is not None else (float(steps_today) if steps_today is not None else None)
    n12_unit = "bpm" if latest_hr is not None else ("steps" if steps_today is not None else "bpm")
    if skin_delta_c is not None:
        n15_val, n15_unit = skin_delta_c, "Δ°C"
    elif skin_abs_c is not None:
        n15_val, n15_unit = skin_abs_c, "°C skin"
    else:
        n15_val, n15_unit = spo2_pct, "% SpO2"

    return {
        "NODE-07": {
            "name": "Polar Cardio & Muscular Demand",
            "value": n12_val,
            "unit": n12_unit,
            "meta": {
                "latest_hr_bpm": latest_hr,
                "latest_hr_time": latest_hr_time,
                "hr_range_today": [hr_min_day, hr_max_day] if hr_min_day is not None else None,
                "steps_today": steps_today,
                "active_kcal": active_kcal,
                "cardio_load_ratio": cl_ratio, "cardio_strain_trimp": cl_strain,
                "source": "Polar Vantage M3",
            },
            "vasodilation_factor": 1.0,
            "insulin_sensitivity_mod": is_mod,
        },
        "NODE-13": {
            "name": "Autonomic & Stress Tone (HRV)",
            "value": hrv_rmssd,
            "unit": "ms RMSSD",
            "meta": {
                "ans_charge": ans_charge,
                "breathing_rate_rpm": breath_rate,
                "ecg_hrv_status": ecg_hrv_status, "pulse_transit_time_sys_ms": ptt_sys_ms,
                "source": "Polar Elixir / Nightly Recharge",
            },
            "vasodilation_factor": 1.0,
            "insulin_sensitivity_mod": is_mod,
        },
        "NODE-14": {
            "name": "Sleep & Circadian Recovery",
            "value": sleep_score,
            "unit": "/100",
            "meta": {"deep_sleep_min": deep_min, "rem_sleep_min": rem_min, "source": "Polar Sleep Plus Stages"},
            "vasodilation_factor": 1.0,
            "insulin_sensitivity_mod": is_mod,
        },
        "NODE-15": {
            "name": "Elixir Thermal & Vascular State",
            "value": n15_val,
            "unit": n15_unit,
            "meta": {
                "skin_temp_celsius": skin_abs_c, "sleep_temp_delta_c": skin_delta_c, "effective_delta_c": effective_delta_c,
                "spo2_pct": spo2_pct,
                "vasodilation_factor": vaso_factor,
                "source": "Polar Elixir Biosensing",
            },
            "vasodilation_factor": vaso_factor,
            "insulin_sensitivity_mod": 1.0,
        },
    }

def load_polar_nodes_snapshot() -> List[Dict[str, Any]]:
    ensure_polar_tables()
    with SessionLocal() as db:
        rows = db.execute(
            text(
                """
                SELECT node_id, node_name, primary_value, unit, secondary_json,
                       vasodilation_factor, insulin_sensitivity_mod, updated_utc
                FROM polar_node_snapshots
                ORDER BY node_id ASC
                """
            )
        ).mappings().all()
    return [dict(r) for r in rows]

_ARCHIVER_LOCK = threading.Lock()
_ARCHIVER_STARTED = False


def get_polar_vault_health() -> Dict[str, Any]:
    """Queries PostgreSQL 16 directly to prove permanent Polar archival counts, date spans, storage bytes & staleness."""
    ensure_polar_tables()
    with SessionLocal() as db:
        db_engine_ver = str(db.execute(text("SELECT version()")).scalar() or "PostgreSQL")
        total_rows = int(db.execute(text("SELECT COUNT(*) FROM polar_telemetry_raw")).scalar() or 0)
        vault_bytes = int(
            db.execute(text("SELECT COALESCE(SUM(OCTET_LENGTH(payload_json)), 0) FROM polar_telemetry_raw")).scalar() or 0
        )
        by_stream = db.execute(
            text(
                """
                SELECT stream_type,
                       COUNT(*) AS records,
                       MIN(record_key) AS earliest_key,
                       MAX(record_key) AS latest_key,
                       MAX(ingested_utc) AS last_upserted_utc
                FROM polar_telemetry_raw
                GROUP BY stream_type
                ORDER BY stream_type ASC
                """
            )
        ).mappings().all()
        last_audit = db.execute(
            text(
                """
                SELECT id, finished_utc, trigger_source, status, window_from, window_to,
                       upserted_rows, total_vault_rows, streams_json, error_detail
                FROM polar_sync_audit_log
                ORDER BY id DESC
                LIMIT 1
                """
            )
        ).mappings().first()
        audit_count_24h = int(
            db.execute(
                text(
                    "SELECT COUNT(*) FROM polar_sync_audit_log "
                    "WHERE finished_utc >= (CURRENT_TIMESTAMP - INTERVAL '24 hours') AND status IN ('ok', 'partial_warning')"
                )
            ).scalar() or 0
        )

    age_min: Optional[float] = None
    if last_audit and last_audit["finished_utc"] is not None:
        fin = last_audit["finished_utc"]
        fin_utc = fin.replace(tzinfo=timezone.utc) if fin.tzinfo is None else fin.astimezone(timezone.utc)
        age_min = round((datetime.now(timezone.utc) - fin_utc).total_seconds() / 60.0, 1)

    return {
        "postgres_version": db_engine_ver.split(",")[0],
        "total_vault_rows": total_rows,
        "vault_payload_kb": round(vault_bytes / 1024.0, 1),
        "streams": [dict(r) for r in by_stream],
        "last_audit": dict(last_audit) if last_audit else None,
        "minutes_since_last_sync": age_min,
        "successful_syncs_24h": audit_count_24h,
        "is_healthy": (age_min is not None and age_min <= 360.0 and total_rows > 0),
    }


def start_background_polar_archiver(interval_seconds: int = 1800) -> bool:
    """Starts an idempotent in-container daemon thread that sweeps Polar's 27-day buffer into PostgreSQL 16 every 30 min."""
    global _ARCHIVER_STARTED
    with _ARCHIVER_LOCK:
        if _ARCHIVER_STARTED:
            return False
        _ARCHIVER_STARTED = True

    def _worker() -> None:
        # Initial check 15s after container boot if last sync > 25m old
        time.sleep(15)
        while True:
            try:
                hlth = get_polar_vault_health()
                age = hlth.get("minutes_since_last_sync")
                if age is None or age >= 25.0:
                    sync_polar_vantage_m3(days_back=27, trigger_source="DOCKER_DAEMON_30M")
            except Exception:
                pass
            time.sleep(max(300, int(interval_seconds)))

    t = threading.Thread(target=_worker, name="polar_pg16_archiver", daemon=True)
    t.start()
    return True
