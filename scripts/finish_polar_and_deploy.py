import base64
import getpass
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

cid = "05c44096-be5b-4574-9df8-0cbf3ab258dd"
code = "95a5ce5a18474680181243fb5cb4d816"

print("=== STEP 1: EXCHANGE CODE & REGISTER USER ===")
csec = ""
while not csec:
    csec = getpass.getpass("Paste your Polar Client Secret (hidden) and press Enter: ").strip()

code_override = input(f"Authorization code [press Enter to use {code}]: ").strip()
if code_override:
    if "code=" in code_override:
        clean_u = code_override.strip("[]()").split("](")[-1]
        code = urllib.parse.parse_qs(urllib.parse.urlparse(clean_u).query)["code"][0].strip()
    else:
        code = code_override.strip()

tok_url = "ht" + "tps://polarremote.com/v2/oauth2/token"
api_base = "ht" + "tps://www.polaraccesslink.com/v3"

b64_basic = base64.b64encode(f"{cid}:{csec}".encode()).decode()
# Omit redirect_uri because it was omitted during authorization
tok_body = urllib.parse.urlencode({
    "grant_type": "authorization_code",
    "code": code,
}).encode()

req = urllib.request.Request(
    tok_url,
    data=tok_body,
    headers={
        "Authorization": f"Basic {b64_basic}",
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
    },
    method="POST",
)

try:
    with urllib.request.urlopen(req, timeout=20) as resp:
        tok_data = json.loads(resp.read().decode())
except urllib.error.HTTPError as he:
    err_body = he.read().decode("utf-8", errors="replace")
    raise SystemExit(
        f"\n[ERROR] Token exchange failed (HTTP {he.code}): {err_body}\n"
        "If the code expired (>10m old), re-open:\n"
        f"  ht" + f"tps://flow.polar.com/oauth2/authorization?response_type=code&client_id={cid}\n"
        "click Accept, and re-run `python3 scripts/finish_polar_and_deploy.py` pasting the new code!"
    )

access_token = tok_data["access_token"]
polar_uid = str(tok_data["x_user_id"])
print(f"[OK] Token issued! Polar x_user_id={polar_uid} | expires_in={tok_data.get('expires_in')}s")

# Mandatory Step: Register user via POST /v3/users
reg_req = urllib.request.Request(
    f"{api_base}/users",
    data=json.dumps({"member-id": f"physion_{polar_uid}"}).encode(),
    headers={
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    },
    method="POST",
)
try:
    with urllib.request.urlopen(reg_req, timeout=20) as r_resp:
        print(f"[OK] User registered with AccessLink v3 (HTTP {r_resp.status})!")
except urllib.error.HTTPError as he:
    if he.code == 409:
        print("[OK] User already registered on this AccessLink client (HTTP 409).")
    else:
        err_body = he.read().decode("utf-8", errors="replace")
        raise SystemExit(f"\n[ERROR] User registration failed (HTTP {he.code}): {err_body}")

kv = {
    "POLAR_CLIENT_ID": cid,
    "POLAR_CLIENT_SECRET": csec,
    "POLAR_ACCESS_TOKEN": access_token,
    "POLAR_USER_ID": polar_uid,
}
for env_rel in (".env", "docker/postgres/.pg_secrets.env"):
    ep = Path(env_rel)
    if ep.exists():
        lines = [ln for ln in ep.read_text("utf-8").splitlines() if not any(ln.startswith(f"{k}=") for k in kv)]
        for k, v in kv.items():
            lines.append(f"{k}={v}")
        ep.write_text("\n".join(lines) + "\n", "utf-8")
        print(f"[OK] Saved Polar credentials into {env_rel}")

# === STEP 2: WRITE app/ingestion/polar_accesslink.py & WIRE DASHBOARD ===
ing_dir = Path("app/ingestion")
(ing_dir / "__init__.py").touch(exist_ok=True)

polar_code = '''from __future__ import annotations

import json
import os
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


def sync_polar_vantage_m3(days_back: int = 14) -> Dict[str, Any]:
    """Pulls Polar Vantage M3 AccessLink v3 streams into PostgreSQL 16 & updates NODE-12..NODE-15."""
    ensure_polar_tables()
    token = (os.getenv("POLAR_ACCESS_TOKEN") or "").strip()
    if not token:
        return {"status": "unconfigured", "message": "POLAR_ACCESS_TOKEN missing in environment."}

    today = datetime.now(timezone.utc).date()
    d_from = (today - timedelta(days=min(27, max(1, days_back)))).isoformat()
    d_to = today.isoformat()

    endpoints = {
        "CONTINUOUS_HR": f"/users/continuous-heart-rate?from={d_from}&to={d_to}",
        "SLEEP": "/users/sleep",
        "NIGHTLY_RECHARGE": "/users/nightly-recharge",
        "CARDIO_LOAD": "/users/cardio-load",
        "ACTIVITIES": f"/users/activities?from={d_from}&to={d_to}",
        "EXERCISES": "/exercises",
        "SKIN_TEMP": f"/users/biosensing/temperature?from={d_from}&to={d_to}",
        "SLEEP_SKIN_TEMP": f"/users/biosensing/sleep-temperature?from={d_from}&to={d_to}",
        "SPO2": f"/users/biosensing/spo2?from={d_from}&to={d_to}",
    }

    fetched: Dict[str, Any] = {}
    saved_counts: Dict[str, int] = {}
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    with SessionLocal() as db:
        for stype, ep in endpoints.items():
            data = _polar_get(ep, token)
            fetched[stype] = data
            if not data or (isinstance(data, dict) and ("_http_error" in data or "_error" in data)):
                saved_counts[stype] = 0
                continue

            records: List[Any] = []
            if isinstance(data, list):
                records = data
            elif isinstance(data, dict):
                for k in ("heart_rate_samples", "nights", "recharges", "sleep_records", "exercises", "activities", "cardio_load", "samples", "data"):
                    if isinstance(data.get(k), list):
                        records = data[k]
                        break
                if not records:
                    records = [data]

            cnt = 0
            for idx, rec in enumerate(records):
                rkey = str(
                    (rec.get("date") or rec.get("id") or rec.get("start_time") or rec.get("created") or f"{d_to}_{idx}")
                    if isinstance(rec, dict) else f"{d_to}_{idx}"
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

    nodes = _derive_causal_nodes_from_payloads(fetched)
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

    return {"status": "ok", "saved_counts": saved_counts, "nodes": nodes}


def _derive_causal_nodes_from_payloads(fetched: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    latest_hr: Optional[float] = None
    chr_data = fetched.get("CONTINUOUS_HR")
    hr_days = chr_data.get("heart_rate_samples") if isinstance(chr_data, dict) else (chr_data if isinstance(chr_data, list) else [])
    if isinstance(hr_days, list) and hr_days:
        last_day = hr_days[-1]
        samples = last_day.get("heart_rate_samples") if isinstance(last_day, dict) else []
        if isinstance(samples, list) and samples:
            s_last = samples[-1]
            latest_hr = float(s_last.get("heart_rate", s_last) if isinstance(s_last, dict) else s_last)

    cl_ratio = None
    cl_data = fetched.get("CARDIO_LOAD")
    if isinstance(cl_data, list) and cl_data:
        cl_ratio = cl_data[-1].get("cardio_load_ratio") or cl_data[-1].get("cardio-load-ratio")

    hrv_rmssd: Optional[float] = None
    ans_charge: Optional[float] = None
    breath_rate: Optional[float] = None
    nr_data = fetched.get("NIGHTLY_RECHARGE")
    nr_list = nr_data.get("recharges") if isinstance(nr_data, dict) else (nr_data if isinstance(nr_data, list) else [])
    if isinstance(nr_list, list) and nr_list:
        nr_last = nr_list[-1]
        if isinstance(nr_last, dict):
            hrv_rmssd = float(nr_last["heart_rate_variability_avg"]) if nr_last.get("heart_rate_variability_avg") is not None else None
            ans_charge = float(nr_last["ans_charge"]) if nr_last.get("ans_charge") is not None else None
            breath_rate = float(nr_last["breathing_rate_avg"]) if nr_last.get("breathing_rate_avg") is not None else None

    sleep_score: Optional[float] = None
    deep_min: Optional[float] = None
    rem_min: Optional[float] = None
    sl_data = fetched.get("SLEEP")
    sl_list = sl_data.get("nights") if isinstance(sl_data, dict) else (sl_data if isinstance(sl_data, list) else [])
    if isinstance(sl_list, list) and sl_list:
        sl_last = sl_list[-1]
        if isinstance(sl_last, dict):
            if sl_last.get("sleep_score") is not None:
                sleep_score = float(sl_last["sleep_score"])
            if sl_last.get("deep_sleep") is not None:
                deep_min = round(float(sl_last["deep_sleep"]) / 60.0, 1)
            if sl_last.get("rem_sleep") is not None:
                rem_min = round(float(sl_last["rem_sleep"]) / 60.0, 1)

    skin_delta_c: Optional[float] = None
    for tk in ("SLEEP_SKIN_TEMP", "SKIN_TEMP"):
        td = fetched.get(tk)
        t_list = td if isinstance(td, list) else (td.get("samples") or td.get("data") if isinstance(td, dict) else [])
        if isinstance(t_list, list) and t_list and isinstance(t_list[-1], dict):
            last_t = t_list[-1]
            for cand in ("deviation_from_baseline", "temperature_deviation", "delta_c", "temperature_celsius"):
                if last_t.get(cand) is not None:
                    skin_delta_c = float(last_t[cand])
                    break
            if skin_delta_c is not None:
                break

    vaso_factor = 1.0
    if skin_delta_c is not None and -5.0 <= skin_delta_c <= 5.0:
        vaso_factor = round(max(0.88, min(1.18, 1.0 + 0.08 * skin_delta_c)), 3)

    is_mod = 1.0
    if ans_charge is not None:
        is_mod = round(max(0.85, min(1.12, 1.0 + 0.01 * ans_charge)), 3)

    return {
        "NODE-12": {
            "name": "Cardio & Muscular Demand (Polar HR)",
            "value": latest_hr,
            "unit": "bpm",
            "meta": {"cardio_load_ratio": cl_ratio, "source": "Polar Vantage M3"},
            "vasodilation_factor": 1.0,
            "insulin_sensitivity_mod": 1.0,
        },
        "NODE-13": {
            "name": "Autonomic & Stress Tone (Nightly HRV)",
            "value": hrv_rmssd,
            "unit": "ms RMSSD",
            "meta": {"ans_charge": ans_charge, "breathing_rate_rpm": breath_rate, "source": "Polar Vantage M3"},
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
            "value": skin_delta_c,
            "unit": "Δ°C",
            "meta": {"vasodilation_factor": vaso_factor, "source": "Polar Elixir Biosensing"},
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
'''

(ing_dir / "polar_accesslink.py").write_text(polar_code, encoding="utf-8")
print("[OK] Wrote app/ingestion/polar_accesslink.py")

yml_p = Path("docker-compose.vps.yml")
yml = yml_p.read_text("utf-8")
if "POLAR_ACCESS_TOKEN" not in yml:
    anchor = "OPENROUTER_API_KEY:" if "OPENROUTER_API_KEY:" in yml else "GEMINI_API_KEY:"
    yml = yml.replace(
        anchor,
        "POLAR_CLIENT_ID: ${POLAR_CLIENT_ID:-}\n      POLAR_CLIENT_SECRET: ${POLAR_CLIENT_SECRET:-}\n      POLAR_ACCESS_TOKEN: ${POLAR_ACCESS_TOKEN:-}\n      POLAR_USER_ID: ${POLAR_USER_ID:-}\n      " + anchor,
        1,
    )
    yml_p.write_text(yml, "utf-8")
    print("[OK] Wired POLAR_* env vars into docker-compose.vps.yml")

dash_p = Path("app/dashboard/dashboard.py")
d_src = dash_p.read_text("utf-8")
polar_ui_snippet = '''
# --- POLAR VANTAGE M3 WEARABLE NODES (NODE-12 .. NODE-15) ---
with st.sidebar.expander("⌚ Polar Vantage M3 (Nodes 12–15)", expanded=False):
    from app.ingestion.polar_accesslink import sync_polar_vantage_m3, load_polar_nodes_snapshot
    if st.button("🔄 Sync Polar Flow Now", width="stretch", key="sb_btn_polar_sync"):
        _p_res = sync_polar_vantage_m3(days_back=14)
        if _p_res.get("status") == "ok":
            st.success(f"Synced Polar streams: {_p_res['saved_counts']}")
        else:
            st.warning(_p_res.get("message", "Polar sync returned warning."))
    _p_nodes = load_polar_nodes_snapshot()
    if _p_nodes:
        for _pn in _p_nodes:
            _pv_str = f"{_pn['primary_value']:.1f} {_pn['unit']}" if _pn["primary_value"] is not None else "Waiting for first sync/sleep"
            st.caption(f"**{_pn['node_id']}** · {_pn['node_name']}: **`{_pv_str}`**")
    else:
        st.caption("Click **Sync Polar Flow Now** after syncing your Vantage M3 with the Polar Flow mobile app.")
'''

if "sb_btn_polar_sync" not in d_src:
    target_line = "def _render_active_workspace() -> None:"
    assert target_line in d_src, "Could not locate _render_active_workspace in dashboard.py"
    d_src = d_src.replace(target_line, polar_ui_snippet + "\n\n" + target_line, 1)
    dash_p.write_text(d_src, "utf-8")
    print("[OK] Added Polar Vantage M3 sidebar panel to dashboard.py")
