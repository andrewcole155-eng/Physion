"""
Section 11 Automated Testing & Validation Matrix (15 Realistic Clinical & Edge Scenarios).
Executes directly against evaluate_human_glucose_status, _enrich_interpretation_with_pk_and_forecast,
and evaluate_polar_glycemic_intelligence.
"""
from datetime import datetime, timedelta, timezone
import pandas as pd

from app.dashboard.human_console import (
    evaluate_human_glucose_status,
    _enrich_interpretation_with_pk_and_forecast,
    AEST_TZ,
)
from app.ml.polar_glycemic_intelligence import evaluate_polar_glycemic_intelligence

NOW_UTC = datetime(2026, 12, 28, 10, 30, 0, tzinfo=timezone.utc)
FRESH_TS = NOW_UTC - timedelta(minutes=1)
STALE_20M_TS = NOW_UTC - timedelta(minutes=20)
OFFLINE_45M_TS = NOW_UTC - timedelta(minutes=45)


def _mk_df(g_val: float = 5.6, ts: datetime = FRESH_TS) -> pd.DataFrame:
    rows = []
    for i in range(12):
        t = (ts - timedelta(minutes=5 * (11 - i))).astimezone(AEST_TZ)
        rows.append({"aest_dt": t, "glucose_mmol": g_val})
    return pd.DataFrame(rows)


def _std_gnn(p50_30=5.8, spread=1.1, cls="EUGLYCEMIC_STABLE"):
    return {
        "predicted_class": cls,
        "horizon_forecasts_mmol": {
            "30m": {"p10_mmol": p50_30 - spread / 2, "p50_mmol": p50_30, "p90_mmol": p50_30 + spread / 2},
            "60m": {"p10_mmol": p50_30 - spread / 2, "p50_mmol": p50_30, "p90_mmol": p50_30 + spread / 2},
        },
    }


SCENARIOS = [
    ("01. Stable within target", dict(g=5.6, ts=FRESH_TS, roc=0.004, gnn=_std_gnn(5.7, 1.0)), "All looks stable", "IN_RANGE"),
    ("02. Rising slowly", dict(g=6.4, ts=FRESH_TS, roc=0.035, gnn=_std_gnn(7.1, 1.2)), "Keep an eye on this", "IN_RANGE"),
    ("03. Rising rapidly", dict(g=7.8, ts=FRESH_TS, roc=0.125, gnn=_std_gnn(9.8, 1.6)), "Glucose is changing quickly", "IN_RANGE"),
    ("04. Falling slowly", dict(g=5.8, ts=FRESH_TS, roc=-0.032, gnn=_std_gnn(5.1, 1.2)), "Keep an eye on this", "IN_RANGE"),
    ("05. Falling rapidly", dict(g=6.1, ts=FRESH_TS, roc=-0.120, gnn=_std_gnn(4.0, 1.8)), "Glucose is changing quickly", "IN_RANGE"),
    ("06. Below target range (<3.9)", dict(g=3.5, ts=FRESH_TS, roc=-0.02, gnn=_std_gnn(3.4, 1.1)), "Additional attention may be needed", "BELOW_RANGE"),
    ("07. Above target range (>10.0)", dict(g=11.4, ts=FRESH_TS, roc=0.01, gnn=_std_gnn(11.2, 1.5)), "Keep an eye on this", "ABOVE_RANGE"),
    ("08. Missing CGM readings", dict(g=None, ts=None, roc=None, gnn=_std_gnn(5.8, 1.0)), "Sensor information is unreliable", "UNKNOWN"),
    ("09. Stale sensor readings (20m)", dict(g=5.5, ts=STALE_20M_TS, roc=0.01, gnn=_std_gnn(5.8, 1.0)), "Sensor information is unreliable", "IN_RANGE"),
    ("10. Conflicting signals (5.4 rising +4.3/hr + IOB + Carbs)", dict(g=5.4, ts=FRESH_TS, roc=0.072, gnn=_std_gnn(6.5, 1.8), novo=1.56, carbs=70.0), "Glucose is changing quickly", "IN_RANGE"),
    ("11. Low model confidence (wide 3.6 mmol/L spread)", dict(g=6.2, ts=FRESH_TS, roc=0.01, gnn=_std_gnn(6.4, 3.6)), "All looks stable", "IN_RANGE"),
    ("12. Missing wearable data", dict(g=5.9, ts=FRESH_TS, roc=0.0, gnn=_std_gnn(5.9, 1.0), polar=[]), "All looks stable", "IN_RANGE"),
    ("13. Missing insulin & meal logs (0 IOB, 0 carbs)", dict(g=10.8, ts=FRESH_TS, roc=0.02, gnn=_std_gnn(11.0, 1.4), novo=0.0, carbs=0.0), "Keep an eye on this", "ABOVE_RANGE"),
    ("14. Unexpected STGNN prediction (+13.5 jump)", dict(g=5.5, ts=FRESH_TS, roc=0.01, gnn=_std_gnn(19.0, 2.0)), "All looks stable", "IN_RANGE"),
    ("15. Sensor communication failure (45m offline)", dict(g=6.0, ts=OFFLINE_45M_TS, roc=0.01, gnn=_std_gnn(6.1, 1.0)), "Sensor information is unreliable", "UNKNOWN"),
]

FORBIDDEN_TREATMENT_PHRASES = ["inject ", "take insulin", "bolus ", "eat 15g", "administer ", "1:10g", "cortisol resistance signal"]

print("==========================================================================================")
print("  PHYSION SECTION 11 HUMAN-CENTRED DESIGN & SCIENTIFIC INTEGRITY VERIFICATION MATRIX")
print("==========================================================================================")
passed = 0
for name, cfg, exp_action, exp_range in SCENARIOS:
    res = evaluate_human_glucose_status(
        latest_glucose_mmol=cfg["g"],
        latest_timestamp=cfg["ts"],
        roc_mmol_min=cfg["roc"],
        gnn_pred=cfg["gnn"],
        now_utc=NOW_UTC,
    )
    df = _mk_df(cfg["g"] or 5.5, cfg["ts"] or FRESH_TS) if cfg["g"] is not None else pd.DataFrame()
    _enrich_interpretation_with_pk_and_forecast(
        interp=res,
        novo_u=cfg.get("novo", 0.5),
        rem_carbs_g=cfg.get("carbs", 0.0),
        carb_gm=0.35 if cfg.get("carbs", 0.0) > 0 else 0.0,
        window_df=df,
        gnn_pred=cfg["gnn"],
    )
    p_res = evaluate_polar_glycemic_intelligence(
        glucose_mmol=cfg["g"],
        roc_mmol_min=cfg["roc"],
        novo_iob_u=cfg.get("novo", 0.5),
        rem_carbs_g=cfg.get("carbs", 0.0),
        forecast_30m_p50=res.forecast_30m_p50,
        polar_rows_override=cfg.get("polar"),
    )

    assert res.action_state_heading == exp_action, f"{name}: expected action '{exp_action}', got '{res.action_state_heading}'"
    assert res.range_status_code == exp_range, f"{name}: expected range '{exp_range}', got '{res.range_status_code}'"
    # Ensure Level 2 plain text never leaks NODE-XX IDs, med 13.0, or forbidden dosing/cortisol claims
    combined_l2 = (res.what_this_means_body + " " + res.action_explanation + " " + res.prediction_summary_plain).lower()
    assert "node-" not in combined_l2, f"{name}: leaked internal NODE-XX identifier into Level 2!"
    for bad in FORBIDDEN_TREATMENT_PHRASES:
        assert bad not in combined_l2, f"{name}: forbidden phrase '{bad}' found in Level 2!"
    for card in (p_res.supportive_factors + p_res.monitoring_factors):
        assert "cortisol" not in (card.title + " " + card.explanation).lower(), f"{name}: causal cortisol overclaim!"

    # Specific scenario checks
    if "06." in name:
        assert "do not wait" in res.action_explanation.lower(), "Low glucose must explicitly advise not waiting on model predictions"
    if "09." in name or "15." in name or "08." in name:
        assert res.forecast_30m_p50 is None, "Stale/missing sensor must not output active forward forecast values"
    if "11." in name:
        assert "wide model uncertainty" in res.prediction_confidence_plain.lower(), "Wide spread must flag wide uncertainty"
    if "14." in name:
        assert "unusual model jump" in res.prediction_summary_plain.lower(), "Unexpected STGNN jump must be flagged transparently"

    passed += 1
    print(f"  [PASS] {name:56s} -> Status: '{res.action_state_heading}' | Range: {res.range_status_code}")

print("------------------------------------------------------------------------------------------")
print(f"  RESULT: {passed}/{len(SCENARIOS)} SCENARIOS PASSED ALL HUMAN-CENTRED & SAFETY ACCEPTANCE GATES!")
print("==========================================================================================")
