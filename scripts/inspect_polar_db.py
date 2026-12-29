import pprint
from sqlalchemy import text
from app.database.sqlite import SessionLocal
from app.ingestion.polar_accesslink import sync_polar_vantage_m3

print("=== 1. RUNNING UPDATED POLAR VANTAGE M3 SYNC ===")
pprint.pprint(sync_polar_vantage_m3(days_back=14))

print("\n=== 2. SAMPLE PAYLOADS IN POSTGRESQL polar_telemetry_raw ===")
with SessionLocal() as db:
    rows = db.execute(
        text("SELECT stream_type, record_key, LEFT(payload_json, 350) AS sample FROM polar_telemetry_raw ORDER BY id DESC LIMIT 12")
    ).mappings().all()
for r in rows:
    print(f"[{r['stream_type']}] key={r['record_key']} -> {r['sample']}")
