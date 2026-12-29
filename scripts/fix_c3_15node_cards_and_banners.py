import re
from pathlib import Path

p = Path("app/dashboard/human_graph.py")
src = p.read_text("utf-8")

# 1. Fix duplicate unit on NODE-07 ("66 bpm · 3,911 steps bpm" -> value="66", unit="bpm · 3,911 steps")
src = src.replace(
    '_p07_str = f"{_hr_v:.0f} {_p07[\'unit\']}" + (f" · {int(_steps_v):,} steps" if _steps_v is not None else "")',
    '_p07_str = f"{_hr_v:.0f}"\n        _p07_unit = f"{_p07[\'unit\']}" + (f" · {int(_steps_v):,} steps" if _steps_v is not None else "")',
)
src = src.replace(
    '            primary_value_str=_p07_str,\n            numeric_value=_hr_v,\n            unit=str(_p07["unit"]),',
    '            primary_value_str=_p07_str,\n            numeric_value=_hr_v,\n            unit=_p07_unit,',
)

# 2. Expand ANY hardcoded node-ID display list in Section 5 (and anywhere else in human_graph.py) that lists NODE-09..NODE-12 without NODE-13..15
def expand_node_tuple(match: re.Match) -> str:
    block = match.group(0)
    if '"NODE-13"' in block:
        return block
    return block.replace(
        '"NODE-12"',
        '"NODE-12", "NODE-13", "NODE-14", "NODE-15"',
    )

# Match any list/tuple containing NODE-10, NODE-11, NODE-12
src_new = re.sub(r'[\[\(][^\]\)]*"NODE-10"[^\]\)]*"NODE-12"[^\]\)]*[\]\)]', expand_node_tuple, src)
if src_new != src:
    print("[OK] Expanded hardcoded Section 5 node rendering list to include NODE-13, NODE-14, NODE-15!")
    src = src_new
else:
    print("[INFO] Checking alternative node card loop patterns...")
    for i, ln in enumerate(src.splitlines(), 1):
        if "NODE-12" in ln or "NODE-09" in ln:
            print(f"  line {i}: {ln}")

# 3. Also ensure node_order / Inspector / 3D / 2D graphs include NODE-13..15 whenever extended physics is enabled
# Upgrade snap banners & Section 2/4 text right after _compute_grounded_extended_physics_nodes merges into snap!
banner_upgrade_hook = '''    _ext_nodes, _ext_edges = _compute_grounded_extended_physics_nodes(snap, cgm_df=cgm_df, wear_h=wear_h, local_scope=local_scope)'''
banner_upgrade_replacement = '''    _ext_nodes, _ext_edges = _compute_grounded_extended_physics_nodes(snap, cgm_df=cgm_df, wear_h=wear_h, local_scope=local_scope)
    # If Polar Vantage M3 upgraded NODE-07 to PHYSICAL_MEASUREMENT, immediately propagate into snap & strip legacy "Wearable Simulated" banners!
    if "NODE-07" in _ext_nodes and _ext_nodes["NODE-07"].provenance.code == "PHYSICAL_MEASUREMENT":
        snap.nodes["NODE-07"] = _ext_nodes["NODE-07"]
        if hasattr(snap, "sync_badge_label") and isinstance(snap.sync_badge_label, str):
            snap.sync_badge_label = snap.sync_badge_label.replace("(Wearable Simulated)", "(Polar Vantage M3 Live)")
        if hasattr(snap, "at_a_glance_summary") and isinstance(snap.at_a_glance_summary, str):
            snap.at_a_glance_summary = snap.at_a_glance_summary.replace(
                "Wearable heart-rate/activity inputs are currently simulated placeholders and are not treated as real physical signals.",
                f"Polar Vantage M3 wearable telemetry is live ({_ext_nodes['NODE-07'].primary_value_str} {_ext_nodes['NODE-07'].unit}; skin thermal PK active).",
            )
        if hasattr(snap, "certainty_note") and isinstance(snap.certainty_note, str):
            snap.certainty_note = snap.certainty_note.replace(
                "Wearable node (NODE-07) is simulated and excluded from real-world causal claims.",
                "Polar Vantage M3 physical biosensing nodes (NODE-07, NODE-13..15) are active.",
            )
        if hasattr(snap, "supporting_cards") and isinstance(snap.supporting_cards, list):
            for _sc in snap.supporting_cards:
                if isinstance(_sc, dict) and "simulator" in str(_sc.get("limitation", "")):
                    _sc["limitation"] = "Optical wrist HR, step volume, and Elixir skin thermometry sync periodically via Polar Flow (AccessLink v3) and cannot standalone diagnose hypoglycaemia."
                elif hasattr(_sc, "limitation") and "simulator" in str(getattr(_sc, "limitation", "")):
                    _sc.limitation = "Optical wrist HR, step volume, and Elixir skin thermometry sync periodically via Polar Flow (AccessLink v3) and cannot standalone diagnose hypoglycaemia."'''

if banner_upgrade_hook in src and "(Polar Vantage M3 Live)" not in src:
    src = src.replace(banner_upgrade_hook, banner_upgrade_replacement, 1)
    print("[OK] Wired Polar live status propagation into At-a-Glance banner, Certainty Note & Section 4 Supporting Cards!")
else:
    # Print where _compute_grounded_extended_physics_nodes is called if variable names differed
    for i, ln in enumerate(src.splitlines(), 1):
        if "_compute_grounded_extended_physics_nodes(" in ln or "Wearable Simulated" in ln or "digital-twin simulator" in ln:
            print(f"  hook check line {i}: {ln[:120]}")

# 4. Make sure "Hide Wearable Cardio Node (NODE-07)" defaults to False (shown!) when Polar physical data is active
src = src.replace(
    'key="c3_hide_sim_wearable",\n            value=True,',
    'key="c3_hide_sim_wearable",\n            value=(snap.nodes["NODE-07"].provenance.code == "SIMULATED_INFORMATION"),',
)
src = src.replace(
    'value=True,\n            key="c3_hide_sim_wearable",',
    'value=(snap.nodes["NODE-07"].provenance.code == "SIMULATED_INFORMATION"),\n            key="c3_hide_sim_wearable",',
)

# 5. Add human-friendly titles to NODE_META / static lookup if Section 3 relationship cards look up human names from a dict
if '"NODE-12":' in src and '"human_name"' in src:
    # Check if NODE-09..12 are missing from the top metadata dict (notice "NODE-10 -> Glucose Sensor" printed raw ID "NODE-10" in relationship #2!)
    top_meta_anchor = '    "NODE-08": {'
    if top_meta_anchor in src and '"NODE-13": {\n        "human_name":' not in src:
        extra_meta_entries = '''    "NODE-09": {
        "human_name": "Hepatic Glucose Output",
        "compartment": "HEPATIC_GLUCONEOGENESIS",
        "short_explain": "Estimated background liver glucose release modulated by dawn circadian rhythm and basal insulin.",
        "why_exists": "Decouples endogenous liver glucose flux from circadian clock and sensor wear.",
    },
    "NODE-10": {
        "human_name": "Sensor Filament & Jerk QA",
        "compartment": "BIOSENSOR_FILAMENT_QA",
        "short_explain": "Physical Libre 2 Plus filament wear day and 3rd-derivative Jerk compression artifact screen.",
        "why_exists": "Screens mechanical compression drops and filament aging.",
    },
    "NODE-11": {
        "human_name": "Kinematic Force & Braking",
        "compartment": "GLYCEMIC_KINEMATICS_FORCE",
        "short_explain": "Instantaneous glucose velocity (dG/dt) and acceleration/braking force (d²G/dt²).",
        "why_exists": "Detects post-meal cresting and insulin braking inflection points early.",
    },
    "NODE-12": {
        "human_name": "Brisbane Thermal Perfusion",
        "compartment": "AMBIENT_THERMAL_LOAD",
        "short_explain": "Ambient Mango Hill / Brisbane apparent temperature modulating cutaneous perfusion.",
        "why_exists": "Captures ambient Queensland heat effects on subcutaneous insulin absorption.",
    },
    "NODE-13": {
        "human_name": "Polar Autonomic & HRV Tone",
        "compartment": "POLAR_ELIXIR_AUTONOMIC_HRV",
        "short_explain": "Physical beat-to-beat HRV (RMSSD) and systolic Pulse Transit Time from Polar Vantage M3.",
        "why_exists": "Quantifies sympathetic stress vs. vagal recovery driving cortisol/hepatic insulin resistance.",
    },
    "NODE-14": {
        "human_name": "Polar Sleep & Recovery",
        "compartment": "POLAR_SLEEP_PLUS_STAGES",
        "short_explain": "Overnight Sleep Plus Stages score and Deep/REM restorative sleep architecture.",
        "why_exists": "Modulates next-morning Dawn Phenomenon hepatic sensitivity.",
    },
    "NODE-15": {
        "human_name": "Elixir Skin Temp & Perfusion",
        "compartment": "POLAR_ELIXIR_SKIN_THERMAL",
        "short_explain": "Direct distal wrist skin temperature and SpO2 from Polar Vantage M3 Elixir biosensing.",
        "why_exists": "Scales NovoRapid subcutaneous absorption and sensor microvascular perfusion from measured body skin warmth.",
    },
'''
        src = src.replace(top_meta_anchor, extra_meta_entries + top_meta_anchor, 1)
        print("[OK] Added NODE-09..NODE-15 human names to top metadata catalog (fixes raw 'NODE-10'/'NODE-11' labels in Key Relationships)!")

p.write_text(src, "utf-8")
