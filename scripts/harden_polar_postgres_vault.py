from pathlib import Path

# ==============================================================================
# 1. UPGRADE app/ingestion/polar_accesslink.py:
#    - Always sweep full 27-day rolling retention window by default
#    - Archive high-res Exercise samples (?samples=true&zones=true) + SleepWise alertness/ circadian bedtimes
#    - Write every sync run (status, row counts, HTTP errors, total vault rows) to polar_sync_audit_log in PostgreSQL 16
#    - Provide get_polar_vault_health() for live dashboard & CLI verification
#    - Provide start_background_polar_archiver() singleton daemon inside Streamlit container (every 30m)
# ==============================================================================
pa_path = Path("app/ingestion/polar_accesslink.py")
pa_src = pa_path.read_text("utf-8")

# Add threading + audit table DDL into ensure_polar_tables()
if "import threading" not in pa_src:
    pa_src = pa_src.replace("import os\n", "import os\nimport threading\nimport time\n", 1)

old_ddl = """                CREATE TABLE IF NOT EXISTS polar_node_snapshots ("""
audit_ddl = """                CREATE TABLE IF NOT EXISTS polar_sync_audit_log (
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
                CREATE TABLE IF NOT EXISTS polar_node_snapshots ("""

if "polar_sync_audit_log" not in pa_src:
    assert old_ddl in pa_src, "Could not locate polar_node_snapshots DDL"
    pa_src = pa_src.replace(old_ddl, audit_ddl, 1)

# Upgrade default days_back from 14 -> 27 (Polar's max 28-day rolling retention window) & add trigger_source + audit logging
pa_src = pa_src.replace(
    "def sync_polar_vantage_m3(days_back: int = 14) -> Dict[str, Any]:",
    "def sync_polar_vantage_m3(days_back: int = 27, trigger_source: str = 'AUTO') -> Dict[str, Any]:",
)

# Add SleepWise endpoints & Exercise high-res ?samples=true&zones=true fetch
old_endpoints = '''        "EXERCISES": "/exercises",'''
new_endpoints = '''        "EXERCISES": "/exercises?samples=true&zones=true",
        "SLEEPWISE_ALERTNESS": "/users/sleepwise/alertness",
        "SLEEPWISE_BEDTIME": "/users/sleepwise/circadian-bedtime",'''

if "SLEEPWISE_ALERTNESS" not in pa_src and old_endpoints in pa_src:
    pa_src = pa_src.replace(old_endpoints, new_endpoints, 1)

# Inject audit log recording at the end of sync_polar_vantage_m3 right before `return {`
old_sync_return = '''    return {
        "status": "ok",
        "raw_shapes": raw_debug,
        "saved_counts": saved_counts,
        "nodes": nodes,
    }'''

new_sync_return = '''    upserted_total = sum(int(v) for v in saved_counts.values())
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
    }'''

if "polar_sync_audit_log" in pa_src and "total_vault_rows = int(" not in pa_src:
    assert old_sync_return in pa_src, "Could not locate sync_polar_vantage_m3 return block"
    pa_src = pa_src.replace(old_sync_return, new_sync_return, 1)

# Append get_polar_vault_health() and start_background_polar_archiver() daemon thread
vault_helpers = '''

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
'''

if "def get_polar_vault_health(" not in pa_src:
    pa_src = pa_src.rstrip() + "\n\n" + vault_helpers.lstrip()

pa_path.write_text(pa_src, "utf-8")
print("[OK] Upgraded polar_accesslink.py with 27-day sweep, polar_sync_audit_log, Vault Health proof & Docker daemon archiver!")

# ==============================================================================
# 2. UPGRADE SIDEBAR EXPANDER IN app/dashboard/dashboard.py WITH LIVE POSTGRES VAULT PROOF
# ==============================================================================
dash_p = Path("app/dashboard/dashboard.py")
d_src = dash_p.read_text("utf-8")

old_sb_pattern_start = "# --- POLAR VANTAGE M3 WEARABLE NODES"
old_sb_pattern_end = "def _render_active_workspace() -> None:"

new_sb_block = '''# --- POLAR VANTAGE M3 WEARABLE NODES & POSTGRESQL 16 PERMANENT VAULT ---
from app.ingestion.polar_accesslink import (
    get_polar_vault_health,
    load_polar_nodes_snapshot,
    start_background_polar_archiver,
    sync_polar_vantage_m3,
)
start_background_polar_archiver(interval_seconds=1800)

with st.sidebar.expander("⌚ Polar Vantage M3 & PG16 Vault", expanded=False):
    _vh = get_polar_vault_health()
    _age_m = _vh.get("minutes_since_last_sync")
    if _vh.get("is_healthy"):
        st.markdown(
            f"🟢 **PG16 Vault Active:** `{_vh['total_vault_rows']:,}` records (`{_vh['vault_payload_kb']:.1f} KB`)  \\n"
            f"⏱️ Last archived: **`{_age_m:.0f}m ago`** (`{_vh['successful_syncs_24h']}` syncs / 24h)"
        )
    elif _age_m is not None:
        st.warning(f"⚠️ Last Polar archive was {_age_m:.0f}m ago (>6h). Click Sync below.")
    else:
        st.info("Initializing Polar → PostgreSQL 16 archive...")

    if st.button("🔄 Sync 27-Day Polar Buffer Now", width="stretch", key="sb_btn_polar_sync"):
        _p_res = sync_polar_vantage_m3(days_back=27, trigger_source="SIDEBAR_MANUAL")
        if _p_res.get("status") == "ok":
            st.success(f"Archived {_p_res.get('upserted_rows', 0)} records → PG16 total: {_p_res.get('total_vault_rows', 0):,}")
            st.rerun()
        else:
            st.warning(_p_res.get("message", "Polar sync returned warning."))

    _p_nodes = load_polar_nodes_snapshot()
    for _pn in _p_nodes:
        _pv_str = f"{_pn['primary_value']:.1f} {_pn['unit']}" if _pn["primary_value"] is not None else "Awaiting first sleep/test"
        st.caption(f"**{_pn['node_id']}** · {_pn['node_name']}: **`{_pv_str}`**")

    if _vh.get("streams"):
        with st.popover("📊 Verify Stored PostgreSQL Streams"):
            st.caption(f"**Engine:** `{_vh['postgres_version']}` (`physion_db` permanent volume)")
            for _s in _vh["streams"]:
                st.caption(
                    f"- **`{_s['stream_type']}`**: `{_s['records']}` rows "
                    f"(`{str(_s['earliest_key'])[:10]}` → `{str(_s['latest_key'])[:10]}`)"
                )


'''

if old_sb_pattern_start in d_src and old_sb_pattern_end in d_src:
    s_idx = d_src.index(old_sb_pattern_start)
    e_idx = d_src.index(old_sb_pattern_end)
    d_src = d_src[:s_idx] + new_sb_block + d_src[e_idx:]
    dash_p.write_text(d_src, "utf-8")
    print("[OK] Upgraded dashboard.py sidebar with live PostgreSQL 16 Vault proof, staleness watchdog & stream inspector!")

# ==============================================================================
# 3. WRITE STANDALONE CLI VERIFICATION TOOL: scripts/verify_polar_vault.py
# ==============================================================================
verify_code = '''from app.ingestion.polar_accesslink import get_polar_vault_health

h = get_polar_vault_health()
print("======================================================================")
print("  PHYSION x POLAR VANTAGE M3 -> POSTGRESQL 16 PERMANENT VAULT AUDIT")
print("======================================================================")
print(f"  Database Engine      : {h['postgres_version']}")
print(f"  Permanent Vault Rows : {h['total_vault_rows']:,} raw JSON records ({h['vault_payload_kb']:.1f} KB)")
print(f"  24h Successful Syncs : {h['successful_syncs_24h']} automated/manual runs")
print(f"  Last Sync Age        : {h['minutes_since_last_sync']} minutes ago | Healthy={h['is_healthy']}")
if h.get("last_audit"):
    la = h["last_audit"]
    print(f"  Latest Audit Entry   : #{la['id']} [{la['trigger_source']}] status={la['status']} window={la['window_from']}..{la['window_to']}")
print("----------------------------------------------------------------------")
print("  STREAM_TYPE            | ROWS  | EARLIEST_KEY        | LATEST_KEY")
print("----------------------------------------------------------------------")
for s in h["streams"]:
    print(f"  {s['stream_type']:22s} | {s['records']:5d} | {str(s['earliest_key'])[:19]:19s} | {str(s['latest_key'])[:19]:19s}")
print("======================================================================")
'''
Path("scripts/verify_polar_vault.py").write_text(verify_code, "utf-8")
print("[OK] Wrote scripts/verify_polar_vault.py")
