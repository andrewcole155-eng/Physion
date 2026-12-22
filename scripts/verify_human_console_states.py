"""Stage 4 Automated Verification of all 10 Human-Centred Console Display States & Safety Rules."""
from datetime import datetime, timedelta, timezone
from app.dashboard.human_console import evaluate_human_glucose_status

NOW = datetime(2026, 12, 22, 6, 0, 0, tzinfo=timezone.utc)  # 4:00 PM AEST
FRESH = NOW - timedelta(minutes=1)
STALE_45M = NOW - timedelta(minutes=45)

FORBIDDEN_DOSING_TERMS = [
    "inject ",
    "take insulin",
    "bolus now",
    "correction dose",
    "administer ",
    "increase basal",
    "decrease basal",
    "suspend insulin",
    "eat 15g",
    "consume carbs",
]

scenarios = [
    (
        "1. Stable glucose & No action currently indicated",
        dict(
            latest_glucose_mmol=6.8,
            latest_timestamp=FRESH,
            roc_mmol_min=0.004,
            data_origin="PHYSICAL",
            gnn_pred={"forecasts": {"30m": {"p10": 6.3, "p50": 6.9, "p90": 7.4}}},
            recent_points_30m=25,
            now_utc=NOW,
        ),
        "NO_ACTION",
        "Stable",
    ),
    (
        "2. Gradually rising glucose",
        dict(
            latest_glucose_mmol=8.1,
            latest_timestamp=FRESH,
            roc_mmol_min=0.035,
            data_origin="PHYSICAL",
            gnn_pred={"forecasts": {"30m": {"p10": 8.4, "p50": 9.1, "p90": 9.8}}},
            recent_points_30m=25,
            now_utc=NOW,
        ),
        "KEEP_AN_EYE",
        "Rising slowly",
    ),
    (
        "3. Gradually falling glucose",
        dict(
            latest_glucose_mmol=6.4,
            latest_timestamp=FRESH,
            roc_mmol_min=-0.035,
            data_origin="PHYSICAL",
            gnn_pred={"forecasts": {"30m": {"p10": 5.1, "p50": 5.6, "p90": 6.1}}},
            recent_points_30m=25,
            now_utc=NOW,
        ),
        "KEEP_AN_EYE",
        "Falling slowly",
    ),
    (
        "4. Rapid glucose movement (falling quickly inside range)",
        dict(
            latest_glucose_mmol=6.2,
            latest_timestamp=FRESH,
            roc_mmol_min=-0.125,
            data_origin="PHYSICAL",
            gnn_pred={"forecasts": {"30m": {"p10": 3.4, "p50": 4.0, "p90": 4.7}}},
            recent_points_30m=25,
            now_utc=NOW,
        ),
        "KEEP_AN_EYE",
        "Falling quickly",
    ),
    (
        "5A. Glucose outside target range (Below < 3.9 mmol/L)",
        dict(
            latest_glucose_mmol=3.5,
            latest_timestamp=FRESH,
            roc_mmol_min=-0.03,
            data_origin="PHYSICAL",
            recent_points_30m=25,
            now_utc=NOW,
        ),
        "ATTENTION_REQUIRED",
        "Falling slowly",
    ),
    (
        "5B. Glucose outside target range (Markedly high > 13.9 mmol/L)",
        dict(
            latest_glucose_mmol=14.6,
            latest_timestamp=FRESH,
            roc_mmol_min=0.07,
            data_origin="PHYSICAL",
            recent_points_30m=25,
            now_utc=NOW,
        ),
        "ATTENTION_REQUIRED",
        "Rising",
    ),
    (
        "6. Missing CGM readings",
        dict(
            latest_glucose_mmol=None,
            latest_timestamp=None,
            roc_mmol_min=None,
            data_origin="PHYSICAL",
            recent_points_30m=0,
            now_utc=NOW,
        ),
        "DATA_UNAVAILABLE",
        "No current reading",
    ),
    (
        "7. Stale sensor data (45 minutes old)",
        dict(
            latest_glucose_mmol=7.4,
            latest_timestamp=STALE_45M,
            roc_mmol_min=0.0,
            data_origin="PHYSICAL",
            recent_points_30m=0,
            now_utc=NOW,
        ),
        "DATA_UNAVAILABLE",
        "Stable",
    ),
    (
        "8. Simulated data mode",
        dict(
            latest_glucose_mmol=5.9,
            latest_timestamp=FRESH,
            roc_mmol_min=0.002,
            data_origin="SIMULATED",
            recent_points_30m=25,
            now_utc=NOW,
        ),
        "DATA_UNAVAILABLE",
        "Stable",
    ),
    (
        "9. Uncertain predictions / sparse recent readings",
        dict(
            latest_glucose_mmol=7.2,
            latest_timestamp=FRESH,
            roc_mmol_min=0.003,
            data_origin="PHYSICAL",
            gnn_pred={"forecasts": {"30m": {"p10": 4.1, "p50": 7.3, "p90": 11.8}}},
            recent_points_30m=1,
            now_utc=NOW,
        ),
        "KEEP_AN_EYE",
        "Stable",
    ),
]

for label, kwargs, expected_action, expected_dir in scenarios:
    res = evaluate_human_glucose_status(**kwargs)
    assert res.action_state_code == expected_action, f"{label}: got {res.action_state_code}, expected {expected_action}"
    assert res.direction_label == expected_dir, f"{label}: got {res.direction_label}, expected {expected_dir}"
    combined_txt = " ".join([
        res.what_this_means_title,
        res.what_this_means_body,
        res.action_explanation,
        res.next_check_guidance,
    ]).lower()
    for term in FORBIDDEN_DOSING_TERMS:
        assert term not in combined_txt, f"Safety violation ('{term}') in {label}"
    print(f"[PASS] {label} -> {res.action_state_heading} | {res.direction_arrow} {res.direction_label} | Badge={res.data_source_badge}")

print("\nAll 10 Stage-4 display & safety verification checks PASSED!")
