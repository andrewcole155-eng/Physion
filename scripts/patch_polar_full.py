from pathlib import Path
import re

p = Path("app/ingestion/polar_accesslink.py")
src = p.read_text("utf-8")

# 1. Fix CONTINUOUS_HR top-level key: Polar v3 uses "heart_rates" -> [{"date": ..., "heart_rate_samples": [...]}]
old_chr = '''        if stype == "CONTINUOUS_HR":
            hrs = data.get("heart_rate_samples")
            if isinstance(hrs, list) and hrs:
                if isinstance(hrs[0], dict) and ("heart_rate" in hrs[0] or "sample_time" in hrs[0]):
                    return [data]
                return [r for r in hrs if isinstance(r, dict)]
            return []'''

new_chr = '''        if stype == "CONTINUOUS_HR":
            if isinstance(data.get("heart_rates"), list):
                return [r for r in data["heart_rates"] if isinstance(r, dict)]
            hrs = data.get("heart_rate_samples")
            if isinstance(hrs, list) and hrs:
                if isinstance(hrs[0], dict) and ("heart_rate" in hrs[0] or "sample_time" in hrs[0]):
                    return [data]
                return [r for r in hrs if isinstance(r, dict)]
            return []'''

assert old_chr in src, "CONTINUOUS_HR block not found"
src = src.replace(old_chr, new_chr, 1)

# 2. Extract nested samples[-1]["temperature_celsius"] from BODY_TEMP, PTT from ECG, and raw cardio_load/strain
old_temp = '''    skin_delta_c: Optional[float] = None
    spo2_pct: Optional[float] = None
    for tk in ("SLEEP_SKIN_TEMP", "BODY_TEMP"):
        if rec_map.get(tk):
            last_t = rec_map[tk][-1]
            v_td = _pick_float(
                last_t,
                "deviation_from_baseline",
                "temperature_deviation",
                "delta_c",
                "average_temperature",
                "temperature_celsius",
            )
            if v_td is not None:
                skin_delta_c = round(v_td, 2)
                break'''

new_temp = '''    skin_delta_c: Optional[float] = None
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
                break'''

assert old_temp in src, "Temperature block not found"
src = src.replace(old_temp, new_temp, 1)

# Update vasodilation & NODE-15 assembly so live distal wrist skin temp (~32.5°C neutral baseline) drives subtle real-time vasodilation even on Day 1
old_vaso = '''    vaso_factor = 1.0
    # Only treat skin_delta_c as a deviation from baseline when within [-5, +5] Δ°C (absolute ~33°C skin temp stays neutral 1.0 until baseline forms)
    if skin_delta_c is not None and -5.0 <= skin_delta_c <= 5.0:
        vaso_factor = round(max(0.88, min(1.18, 1.0 + 0.08 * skin_delta_c)), 3)'''

new_vaso = '''    vaso_factor = 1.0
    # Distal wrist skin temp physiological neutral point is ~32.8°C; prefer Polar's calibrated sleep Δ°C once 3-night baseline forms, else estimate from live distal skin °C
    effective_delta_c = skin_delta_c if (skin_delta_c is not None and -5.0 <= skin_delta_c <= 5.0) else (
        round(skin_abs_c - 32.8, 2) if (skin_abs_c is not None and 25.0 <= skin_abs_c <= 40.0) else None
    )
    if effective_delta_c is not None:
        vaso_factor = round(max(0.88, min(1.18, 1.0 + 0.05 * effective_delta_c)), 3)'''

assert old_vaso in src, "Vasodilation block not found"
src = src.replace(old_vaso, new_vaso, 1)

old_n15 = '''    n15_val = skin_delta_c if skin_delta_c is not None else spo2_pct
    n15_unit = ("Δ°C" if (skin_delta_c is not None and -5.0 <= skin_delta_c <= 5.0) else ("°C" if skin_delta_c is not None else ("% SpO2" if spo2_pct is not None else "Δ°C")))'''

new_n15 = '''    if skin_delta_c is not None:
        n15_val, n15_unit = skin_delta_c, "Δ°C"
    elif skin_abs_c is not None:
        n15_val, n15_unit = skin_abs_c, "°C skin"
    else:
        n15_val, n15_unit = spo2_pct, "% SpO2"'''

assert old_n15 in src, "n15_val block not found"
src = src.replace(old_n15, new_n15, 1)

src = src.replace(
    '"skin_temp_c_or_delta": skin_delta_c,',
    '"skin_temp_celsius": skin_abs_c, "sleep_temp_delta_c": skin_delta_c, "effective_delta_c": effective_delta_c,',
)

# Also capture cardio_load strain & ECG Pulse Transit Time (PTT) in meta
src = src.replace(
    '''    cl_ratio = None
    if rec_map.get("CARDIO_LOAD"):
        for cl in reversed(rec_map["CARDIO_LOAD"]):
            val = _pick_float(cl, "cardio_load_ratio", "cardio-load-ratio")
            if val is not None and val > 0:
                cl_ratio = round(val, 2)
                break''',
    '''    cl_ratio = None
    cl_strain = None
    if rec_map.get("CARDIO_LOAD"):
        for cl in reversed(rec_map["CARDIO_LOAD"]):
            st_val = _pick_float(cl, "cardio_load", "strain")
            if st_val is not None and st_val >= 0 and cl_strain is None:
                cl_strain = round(st_val, 2)
            val = _pick_float(cl, "cardio_load_ratio", "cardio-load-ratio")
            if val is not None and val > 0:
                cl_ratio = round(val, 2)
                break''',
)
src = src.replace('"cardio_load_ratio": cl_ratio,', '"cardio_load_ratio": cl_ratio, "cardio_strain_trimp": cl_strain,')

src = src.replace(
    '    ecg_hrv_status: Optional[str] = None',
    '    ecg_hrv_status: Optional[str] = None\n    ptt_sys_ms: Optional[float] = None',
)
src = src.replace(
    '        lvl = _pick_first(ecg_last, "heart_rate_variability_level", "hrv_level")',
    '        ptt_sys_ms = _pick_float(ecg_last, "pulse_transit_time_systolic_ms")\n        lvl = _pick_first(ecg_last, "heart_rate_variability_level", "hrv_level")',
)
src = src.replace(
    '"ecg_hrv_status": ecg_hrv_status,',
    '"ecg_hrv_status": ecg_hrv_status, "pulse_transit_time_sys_ms": ptt_sys_ms,',
)

p.write_text(src, "utf-8")
print("[OK] Upgraded polar_accesslink.py -> CONTINUOUS_HR ('heart_rates'), nested BODY_TEMP samples, Cardio Strain & ECG PTT!")

# Print _safe_fetch_thermal_context and Console 3 extended node hooks so we can wire NODE-12..15 into PK + 3D Graph next
for rel_p, pattern in [
    ("app/ml/physion_inference.py", r"def _safe_fetch_thermal_context"),
    ("app/dashboard/human_graph.py", r"def _compute_grounded_extended_physics_nodes"),
]:
    fp = Path(rel_p)
    if fp.exists():
        lines = fp.read_text("utf-8").splitlines()
        for i, ln in enumerate(lines, 1):
            if re.search(pattern, ln):
                print(f"\n=== {rel_p} (lines {i}..{min(len(lines), i+55)}) ===")
                for j in range(i - 1, min(len(lines), i + 55)):
                    print(f"{j+1:4d}: {lines[j]}")
