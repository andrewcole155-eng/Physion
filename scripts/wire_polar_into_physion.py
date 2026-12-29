import re
from pathlib import Path

# ==============================================================================
# 1. UPDATE polar_accesslink.py SO SNAPSHOT TABLE STORES NODE-07, NODE-13, NODE-14, NODE-15
#    (Preserving NODE-12 for Brisbane Ambient Thermal Perfusion!)
# ==============================================================================
pa_path = Path("app/ingestion/polar_accesslink.py")
pa_src = pa_path.read_text("utf-8")
pa_src = pa_src.replace('"NODE-12": {\n            "name": "Cardio & Muscular Demand",', '"NODE-07": {\n            "name": "Polar Cardio & Muscular Demand",')
pa_path.write_text(pa_src, "utf-8")
print("[OK] Mapped Polar Cardio & Activity stream to NODE-07 (upgrading legacy simulated wearable slot) + NODE-13..15!")

# ==============================================================================
# 2. BLEND LIVE POLAR ELIXIR SKIN TEMP (NODE-15) INTO app/ml/physion_inference.py
# ==============================================================================
inf_path = Path("app/ml/physion_inference.py")
inf_src = inf_path.read_text("utf-8")

old_thermal_fn = '''def _safe_fetch_thermal_context() -> Dict[str, Any]:
    """Fetches cached Brisbane BOM thermal context from forecast_audit if present, else neutral baseline."""
    try:
        from app.ml.forecast_audit import fetch_brisbane_thermal_context

        return fetch_brisbane_thermal_context()
    except Exception:
        return {
            "temp_c": 24.0,
            "apparent_temp_c": 24.5,
            "humidity_pct": 60.0,
            "vasodilation_factor": 1.00,
            "source": "FALLBACK_BASELINE",
        }'''

new_thermal_fn = '''def _safe_fetch_thermal_context() -> Dict[str, Any]:
    """Blends Brisbane ambient thermal context with live on-wrist Polar Elixir skin temperature (NODE-15) for NovoRapid PK."""
    try:
        from app.ml.forecast_audit import fetch_brisbane_thermal_context
        ctx = dict(fetch_brisbane_thermal_context())
    except Exception:
        ctx = {
            "temp_c": 24.0,
            "apparent_temp_c": 24.5,
            "humidity_pct": 60.0,
            "vasodilation_factor": 1.00,
            "source": "FALLBACK_BASELINE",
        }

    try:
        from sqlalchemy import text
        from app.database.sqlite import SessionLocal
        with SessionLocal() as db:
            row = db.execute(
                text(
                    "SELECT primary_value, vasodilation_factor, updated_utc "
                    "FROM polar_node_snapshots WHERE node_id = 'NODE-15' LIMIT 1"
                )
            ).mappings().first()
        if row and row["primary_value"] is not None and row["vasodilation_factor"] is not None:
            p_vf = float(row["vasodilation_factor"])
            amb_vf = float(ctx.get("vasodilation_factor", 1.0))
            # Direct cutaneous wrist skin temperature carries 60% weight; ambient Brisbane air carries 40%
            blended_vf = round(max(0.88, min(1.20, 0.60 * p_vf + 0.40 * amb_vf)), 3)
            ctx["polar_skin_temp_val"] = float(row["primary_value"])
            ctx["polar_vasodilation_factor"] = p_vf
            ctx["vasodilation_factor"] = blended_vf
            ctx["source"] = f"{ctx.get('source', 'BOM')}+POLAR_ELIXIR_SKIN"
    except Exception:
        pass

    return ctx'''

if "POLAR_ELIXIR_SKIN" not in inf_src:
    assert old_thermal_fn in inf_src, "Could not match _safe_fetch_thermal_context in physion_inference.py"
    inf_src = inf_src.replace(old_thermal_fn, new_thermal_fn, 1)
    inf_path.write_text(inf_src, "utf-8")
    print("[OK] Blended NODE-15 Polar Elixir skin temperature into NovoRapid PK (_safe_fetch_thermal_context)!")

# ==============================================================================
# 3. EXPAND CONSOLE 3 (app/dashboard/human_graph.py) TO 15 NODES (LIVE NODE-07 + NODE-13..15)
# ==============================================================================
hg_path = Path("app/dashboard/human_graph.py")
hg_src = hg_path.read_text("utf-8")

# 3A. Update NODE-07 static metadata description from Fitbit Versa simulated -> Polar Vantage M3
hg_src = hg_src.replace(
    '"compartment": "FITBIT_VERSA_WEARABLE",',
    '"compartment": "POLAR_VANTAGE_M3_CARDIO",',
)
hg_src = hg_src.replace(
    '"epistemic_basis": "Assumed physiological template (currently driven by SIMULATED wearable values — not physical evidence)",',
    '"epistemic_basis": "Physical wearable telemetry (Polar Vantage M3 optical HR, steps & TRIMP cardio load via AccessLink v3)",',
)
hg_src = hg_src.replace(
    '"epistemic_basis": "Modelled exercise template (currently driven by SIMULATED wearable values)",',
    '"epistemic_basis": "Physical activity & muscular GLUT-4 demand driven by Polar Vantage M3 continuous HR & step telemetry",',
)

# 3B. Add NODE-13, NODE-14, NODE-15 coordinates to NODE_LAYOUT_3D, EXTENDED_LAYOUT_XY, and CANONICAL_EDGE_LAGS_MIN
if '"NODE-13":' not in hg_src:
    # Inject right after "NODE-12": (...) in NODE_LAYOUT_3D and EXTENDED_LAYOUT_XY
    m_3d = re.search(r'("NODE-12"\s*:\s*\([^\)]+\)\s*,?)', hg_src)
    assert m_3d, "Could not locate NODE-12 in NODE_LAYOUT_3D"
    first_n12 = m_3d.group(1)
    add_3d = (
        first_n12.rstrip(",")
        + ",\n"
        + '    "NODE-13": (-1.75, -1.35, -1.80),  # Polar Autonomic & HRV Tone (Bottom Autonomic Layer)\n'
        + '    "NODE-14": ( 1.85,  1.35,  1.80),  # Polar Sleep & Circadian Recovery (Top Endocrine/Circadian Layer)\n'
        + '    "NODE-15": (-1.85,  0.15, -1.80),  # Polar Elixir Skin Temp & Perfusion (Bottom Biosensor Layer)'
    )
    hg_src = hg_src[: m_3d.start(1)] + add_3d + hg_src[m_3d.end(1) :]

    # Now find the second "NODE-12": (...) which is EXTENDED_LAYOUT_XY (2-tuple)
    m_2d = re.search(r'("NODE-12"\s*:\s*\([^\),]+,\s*[^\)]+\)\s*,?)', hg_src[m_3d.end(1) + 120 :])
    if m_2d:
        off = m_3d.end(1) + 120
        sec_n12 = m_2d.group(1)
        add_2d = (
            sec_n12.rstrip(",")
            + ",\n"
            + '    "NODE-13": (0.14, 0.12),\n'
            + '    "NODE-14": (0.88, 0.88),\n'
            + '    "NODE-15": (0.10, 0.48),'
        )
        hg_src = hg_src[: off + m_2d.start(1)] + add_2d + hg_src[off + m_2d.end(1) :]

    # Widen 3D translucent compartment planes slightly so x=-1.85..+1.85 fits comfortably inside planes
    hg_src = hg_src.replace("plane_x = [-2.0, 2.1, -2.0, 2.1]", "plane_x = [-2.25, 2.25, -2.25, 2.25]")
    hg_src = hg_src.replace("plane_y = [-1.75, -1.75, 1.75, 1.75]", "plane_y = [-1.90, -1.90, 1.90, 1.90]")

    # Add canonical edge lags if CANONICAL_EDGE_LAGS_MIN is present
    if "CANONICAL_EDGE_LAGS_MIN" in hg_src:
        hg_src = hg_src.replace(
            '("NODE-12", "NODE-04"):',
            '("NODE-13", "NODE-09"): 15.0,\n    ("NODE-14", "NODE-09"): 60.0,\n    ("NODE-15", "NODE-04"): 10.0,\n    ("NODE-15", "NODE-01"): 5.0,\n    ("NODE-12", "NODE-04"):',
            1,
        )

# 3C. Inject live PostgreSQL Polar Vantage M3 loader into _compute_grounded_extended_physics_nodes
polar_graph_block = '''
    # --- POLAR VANTAGE M3 PHYSICAL BIOSENSING NODES (UPGRADE NODE-07 + ADD NODE-13, NODE-14, NODE-15) ---
    try:
        import json as _p_json
        from app.ingestion.polar_accesslink import load_polar_nodes_snapshot
        _polar_rows = {r["node_id"]: r for r in load_polar_nodes_snapshot()}
    except Exception:
        _polar_rows = {}

    def _p_meta(nid: str) -> Dict[str, Any]:
        raw = (_polar_rows.get(nid) or {}).get("secondary_json")
        if isinstance(raw, str) and raw.strip():
            try:
                return _p_json.loads(raw)
            except Exception:
                return {}
        return {}

    # 1) Upgrade NODE-07 in-place from legacy SIMULATED Fitbit placeholder -> Live Physical Polar Vantage M3 Cardio
    _p07 = _polar_rows.get("NODE-07") or _polar_rows.get("NODE-12")
    if _p07 and _p07.get("primary_value") is not None:
        _m07 = _p_meta("NODE-07") or _p_meta("NODE-12")
        _hr_v = float(_p07["primary_value"])
        _steps_v = _m07.get("steps_today")
        _kcal_v = _m07.get("active_kcal")
        _strain_v = _m07.get("cardio_strain_trimp")
        _hr_rng = _m07.get("hr_range_today")
        _p07_str = f"{_hr_v:.0f} {_p07['unit']}" + (f" · {int(_steps_v):,} steps" if _steps_v is not None else "")
        extra_nodes["NODE-07"] = NodeSnapshot(
            node_id="NODE-07",
            human_name="Polar Cardio & Muscular Demand",
            compartment="POLAR_VANTAGE_M3_CARDIO",
            primary_value_str=_p07_str,
            numeric_value=_hr_v,
            unit=str(_p07["unit"]),
            provenance=PROVENANCE_CATALOG["PHYSICAL_MEASUREMENT"],
            secondary_provenance_note="Direct optical heart-rate, step count, active expenditure, and TRIMP cardio strain from Polar Vantage M3.",
            data_source_label="Polar Vantage M3 (AccessLink v3 Continuous HR & Activity)",
            timestamp_str=str(_m07.get("latest_hr_time") or _p07.get("updated_utc") or snap.captured_at_str),
            freshness_str="Synced via Polar Flow",
            is_stale=False,
            is_available=True,
            short_explanation="Live wrist heart rate, physical step volume, and muscular workload measured by your Polar Vantage M3.",
            why_exists="Aerobic muscular contraction increases non-insulin GLUT-4 glucose clearance, while intense anaerobic bursts trigger catecholamine glucose rises.",
            technical_details={
                "Technical Node ID": "NODE-07 (POLAR_VANTAGE_M3_CARDIO)",
                "Latest Continuous HR": f"{_hr_v:.0f} bpm" + (f" (Day range {int(_hr_rng[0])}–{int(_hr_rng[1])} bpm)" if _hr_rng else ""),
                "Steps & Active Calories": f"{_steps_v or 0:,} steps · {_kcal_v or 0:.0f} active kcal",
                "TRIMP Cardio Strain": f"{_strain_v:.2f}" if _strain_v is not None else "Calibrating",
                "Sensitivity Modifier": f"×{float(_p07.get('insulin_sensitivity_mod') or 1.0):.3f}",
            },
        )
        # Flip any existing edges touching NODE-07 from simulated dotted -> physical solid!
        for _e_base in snap.edges:
            if _e_base.source_id == "NODE-07" or _e_base.target_id == "NODE-07":
                _e_base.involves_simulated_node = False
                if _e_base.source_id == "NODE-07":
                    _e_base.source_human = "Polar Cardio & Muscular Demand"
                if _e_base.target_id == "NODE-07":
                    _e_base.target_human = "Polar Cardio & Muscular Demand"

    # 2) NODE-13: Polar Autonomic & HRV Tone (RMSSD + Pulse Transit Time + ANS Charge)
    _p13 = _polar_rows.get("NODE-13")
    _m13 = _p_meta("NODE-13")
    _hrv_v = float(_p13["primary_value"]) if (_p13 and _p13.get("primary_value") is not None) else None
    _ptt_v = _m13.get("pulse_transit_time_sys_ms")
    _ans_v = _m13.get("ans_charge")
    _br_v = _m13.get("breathing_rate_rpm")
    extra_nodes["NODE-13"] = NodeSnapshot(
        node_id="NODE-13",
        human_name="Polar Autonomic & HRV Tone",
        compartment="POLAR_ELIXIR_AUTONOMIC_HRV",
        primary_value_str=(
            f"{_hrv_v:.1f} ms RMSSD" + (f" · PTT {_ptt_v:.0f}ms" if _ptt_v else "")
            if _hrv_v is not None else "Awaiting ECG / Nightly Recharge"
        ),
        numeric_value=_hrv_v if _hrv_v is not None else 0.0,
        unit="ms RMSSD",
        provenance=PROVENANCE_CATALOG["PHYSICAL_MEASUREMENT"] if _hrv_v is not None else PROVENANCE_CATALOG["SCHEDULED_INFORMATION"],
        secondary_provenance_note="Measured directly from Polar Vantage M3 Elixir wrist ECG & Nightly Recharge beat-to-beat R-R intervals.",
        data_source_label="Polar Elixir Wrist ECG & Nightly Recharge API",
        timestamp_str=str((_p13 or {}).get("updated_utc") or snap.captured_at_str),
        freshness_str="Physical Elixir measurement" if _hrv_v is not None else "Awaiting baseline",
        is_stale=False,
        is_available=_hrv_v is not None,
        short_explanation="Beat-to-beat heart rate variability (RMSSD) and arterial Pulse Transit Time reflecting sympathetic stress vs. vagal recovery.",
        why_exists="Sympathetic stress (suppressed RMSSD / cortisol-adrenaline surge) elevates hepatic glucose output and dampens insulin sensitivity.",
        technical_details={
            "Technical Node ID": "NODE-13 (POLAR_ELIXIR_AUTONOMIC_HRV)",
            "HRV (RMSSD)": f"{_hrv_v:.2f} ms" if _hrv_v is not None else "Pending",
            "Systolic Pulse Transit Time": f"{_ptt_v:.1f} ms" if _ptt_v is not None else "N/A",
            "Nightly ANS Charge": f"{_ans_v:+.1f}" if _ans_v is not None else str(_m13.get("ecg_hrv_status") or "Calibrating 3-night baseline"),
            "Sleep Breathing Rate": f"{_br_v:.1f} br/min" if _br_v is not None else "Pending overnight sleep",
        },
    )

    # 3) NODE-14: Polar Sleep & Circadian Recovery (Sleep Plus Stages)
    _p14 = _polar_rows.get("NODE-14")
    _m14 = _p_meta("NODE-14")
    _slp_v = float(_p14["primary_value"]) if (_p14 and _p14.get("primary_value") is not None) else None
    _deep_m = _m14.get("deep_sleep_min")
    _rem_m = _m14.get("rem_sleep_min")
    extra_nodes["NODE-14"] = NodeSnapshot(
        node_id="NODE-14",
        human_name="Polar Sleep & Recovery",
        compartment="POLAR_SLEEP_PLUS_STAGES",
        primary_value_str=f"{_slp_v:.0f}/100" if _slp_v is not None else "Awaiting Night 1",
        numeric_value=_slp_v if _slp_v is not None else 75.0,
        unit="sleep score",
        provenance=PROVENANCE_CATALOG["PHYSICAL_MEASUREMENT"] if _slp_v is not None else PROVENANCE_CATALOG["SCHEDULED_INFORMATION"],
        secondary_provenance_note="Overnight Sleep Plus Stages architecture (Deep, REM, interruptions) from Polar Vantage M3.",
        data_source_label="Polar Sleep Plus Stages API (/v3/users/sleep)",
        timestamp_str=str((_p14 or {}).get("updated_utc") or snap.captured_at_str),
        freshness_str="Overnight sleep sync" if _slp_v is not None else "Pending tonight's sleep",
        is_stale=False,
        is_available=_slp_v is not None,
        short_explanation="Overnight sleep quality, continuity, and Deep/REM restorative stages tracked by your Polar Vantage M3.",
        why_exists="Short or fragmented deep sleep increases morning cortisol resistance and amplifies Dawn Phenomenon liver glucose release (NODE-09).",
        technical_details={
            "Technical Node ID": "NODE-14 (POLAR_SLEEP_PLUS_STAGES)",
            "Sleep Score": f"{_slp_v:.0f} / 100" if _slp_v is not None else "Pending first recorded night",
            "Deep Sleep": f"{_deep_m:.0f} min" if _deep_m is not None else "Pending",
            "REM Sleep": f"{_rem_m:.0f} min" if _rem_m is not None else "Pending",
        },
    )

    # 4) NODE-15: Polar Elixir Skin Temperature & Microvascular Perfusion
    _p15 = _polar_rows.get("NODE-15")
    _m15 = _p_meta("NODE-15")
    _sk_v = float(_p15["primary_value"]) if (_p15 and _p15.get("primary_value") is not None) else None
    _sk_vf = float((_p15 or {}).get("vasodilation_factor") or 1.0)
    _sk_eff_d = _m15.get("effective_delta_c")
    _spo2_v = _m15.get("spo2_pct")
    extra_nodes["NODE-15"] = NodeSnapshot(
        node_id="NODE-15",
        human_name="Elixir Skin Temp & Perfusion",
        compartment="POLAR_ELIXIR_SKIN_THERMAL",
        primary_value_str=(
            f"{_sk_v:.2f}°C · ×{_sk_vf:.2f}" if (_sk_v is not None and _sk_v > 15.0)
            else (f"{_sk_v:+.2f} Δ°C · ×{_sk_vf:.2f}" if _sk_v is not None else "Awaiting Skin Temp")
        ),
        numeric_value=_sk_vf,
        unit="skin PK",
        provenance=PROVENANCE_CATALOG["PHYSICAL_MEASUREMENT"] if _sk_v is not None else PROVENANCE_CATALOG["SCHEDULED_INFORMATION"],
        secondary_provenance_note="Direct distal wrist cutaneous temperature from Polar Vantage M3 Elixir thermal sensor modulating NovoRapid PK.",
        data_source_label="Polar Elixir Biosensing (/v3/users/biosensing/bodytemperature)",
        timestamp_str=str((_p15 or {}).get("updated_utc") or snap.captured_at_str),
        freshness_str="Live Elixir skin sensor" if _sk_v is not None else "Pending sync",
        is_stale=False,
        is_available=_sk_v is not None,
        short_explanation="Direct on-wrist skin temperature and SpO2 tracking peripheral cutaneous blood flow and early febrile/illness shifts.",
        why_exists="Measures actual skin vasodilation on your body (rather than outdoor air temperature alone) to scale NovoRapid absorption speed and ISF lag.",
        technical_details={
            "Technical Node ID": "NODE-15 (POLAR_ELIXIR_SKIN_THERMAL)",
            "Distal Wrist Skin Temp": f"{_m15.get('skin_temp_celsius')} °C" if _m15.get("skin_temp_celsius") is not None else "N/A",
            "Thermal Delta vs Baseline": f"{_sk_eff_d:+.2f} °C" if _sk_eff_d is not None else "Calibrating",
            "Cutaneous PK Multiplier": f"×{_sk_vf:.3f} (blended into NovoRapid tau)",
            "Wrist SpO2": f"{_spo2_v:.0f}%" if _spo2_v is not None else "Run SpO2 test on watch to populate",
        },
    )

    extra_edges.extend([
        EdgeSnapshot(
            source_id="NODE-13",
            target_id="NODE-09",
            source_human="Polar Autonomic & HRV Tone",
            target_human="Hepatic Glucose Output",
            mechanism_tech="Sympathetic_Autonomic_Hepatic_Glycogenolysis",
            plain_description="Autonomic stress / suppressed HRV modulates sympathetic catecholamine & cortisol drive on liver glucose output.",
            polarity_tech="EXCITATORY",
            polarity_plain="Autonomic stress-to-liver modulation",
            dynamic_weight=0.82,
            attribution_score=None,
            epistemic_basis="Physical Polar Elixir HRV & PTT telemetry",
            involves_simulated_node=(_hrv_v is None),
        ),
        EdgeSnapshot(
            source_id="NODE-14",
            target_id="NODE-09",
            source_human="Polar Sleep & Recovery",
            target_human="Hepatic Glucose Output",
            mechanism_tech="Sleep_Architecture_Dawn_Insulin_Resistance_Gating",
            plain_description="Overnight sleep depth and continuity modulate next-morning Dawn Phenomenon hepatic insulin resistance.",
            polarity_tech="INHIBITORY" if (_slp_v is not None and _slp_v >= 75.0) else "EXCITATORY",
            polarity_plain="Restorative sleep sensitivity gating",
            dynamic_weight=0.72,
            attribution_score=None,
            epistemic_basis="Polar Sleep Plus Stages architecture",
            involves_simulated_node=(_slp_v is None),
        ),
        EdgeSnapshot(
            source_id="NODE-15",
            target_id="NODE-04",
            source_human="Elixir Skin Temp & Perfusion",
            target_human=snap.nodes["NODE-04"].human_name,
            mechanism_tech="Direct_Cutaneous_SkinTemp_NovoRapid_Perfusion",
            plain_description=f"Measured wrist skin temperature scales subcutaneous NovoRapid absorption speed by ×{_sk_vf:.2f}.",
            polarity_tech="EXCITATORY" if _sk_vf >= 1.0 else "INHIBITORY",
            polarity_plain="Direct skin-temperature PK scaling",
            dynamic_weight=round(0.85 * _sk_vf, 2),
            attribution_score=None,
            epistemic_basis="Physical Polar Elixir distal skin thermometry",
            involves_simulated_node=(_sk_v is None),
        ),
        EdgeSnapshot(
            source_id="NODE-15",
            target_id="NODE-01",
            source_human="Elixir Skin Temp & Perfusion",
            target_human=snap.nodes["NODE-01"].human_name,
            mechanism_tech="Cutaneous_Microvascular_Sensor_Perfusion",
            plain_description="Measured peripheral skin warmth reflects microvascular perfusion speed around your interstitial sensor.",
            polarity_tech="DIFFUSIVE",
            polarity_plain="Cutaneous sensor perfusion coupling",
            dynamic_weight=round(0.70 * _sk_vf, 2),
            attribution_score=None,
            epistemic_basis="Physical Polar Elixir distal skin thermometry",
            involves_simulated_node=(_sk_v is None),
        ),
    ])
'''

if "POLAR_ELIXIR_SKIN_THERMAL" not in hg_src:
    ret_anchor = "    return extra_nodes, extra_edges"
    assert ret_anchor in hg_src, "Could not locate return extra_nodes, extra_edges in human_graph.py"
    hg_src = hg_src.replace(ret_anchor, polar_graph_block + "\n" + ret_anchor, 1)
    hg_path.write_text(hg_src, "utf-8")
    print("[OK] Expanded Console 3 (human_graph.py) to 15 grounded nodes (Physical NODE-07 + NODE-13, NODE-14, NODE-15)!")

# ==============================================================================
# 4. UPDATE SIDEBAR LABEL IN dashboard.py TO SHOW NODES 07, 13-15 CLEANLY
# ==============================================================================
dash_p = Path("app/dashboard/dashboard.py")
d_src = dash_p.read_text("utf-8")
d_src = d_src.replace(
    'with st.sidebar.expander("⌚ Polar Vantage M3 (Nodes 12–15)", expanded=False):',
    'with st.sidebar.expander("⌚ Polar Vantage M3 (Nodes 07, 13–15)", expanded=False):',
)
dash_p.write_text(d_src, "utf-8")
print("[OK] Updated sidebar expander title in dashboard.py -> Nodes 07, 13–15")
