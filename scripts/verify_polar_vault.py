from app.ingestion.polar_accesslink import get_polar_vault_health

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
