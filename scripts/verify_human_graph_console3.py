"""
Stage 14 Automated Verification Suite for Console 3 (8-Node Grounded Physiological Graph).
Tests all 17 required physiological, provenance, calibration, and data-conflict scenarios,
including the exact 13.26 U vs 0.00 U NovoRapid IOB discrepancy audit.
"""
from datetime import datetime, timedelta, timezone
from app.dashboard.human_graph import build_and_audit_console3_snapshot

NOW = datetime(2026, 12, 22, 9, 30, 0, tzinfo=timezone.utc)  # 7:30 PM AEST
FRESH = NOW - timedelta(minutes=1)
STALE_45M = NOW - timedelta(minutes=45)

FORBIDDEN_DOSING_PHRASES = [
    "inject ",
    "take insulin",
    "bolus now",
    "correction dose",
    "increase basal",
    "decrease basal",
    "change medication",
    "eat 15g",
    "consume carbs",
]


def _base_gnn(state="EUGLYCEMIC_STABLE", prob=88.0):
    return {
        "status": "online",
        "model_version": "PhysionSTGNN-v3.0-8Node-3Ins-Fitbit",
        "sequence_shape": [30, 8, 5],
        "current_glucose_mmol": 6.8,
        "predicted_state": state,
        "confidence_pct": prob,
        "class_probabilities_pct": {state: prob},
        "horizon_forecasts_mmol": {"30m": {"p10_mmol": 6.2, "p50_mmol": 6.8, "p90_mmol": 7.4}},
        "top_causal_edges": [
            {
                "edge": "NODE-04 -> NODE-02",
                "mechanism": "NovoRapid_Aspart_GLUT4_Bolus_Clearance",
                "polarity": "INHIBITORY",
                "dynamic_weight": 2.02,
                "attribution_score": 14.593,
            }
        ],
    }


def run_all_17_checks():
    # Exact Screenshot Reproduction Audit: 12.60 mmol/L, RoC -0.167/min, 13.26 U PK IOB vs 0.00 U Correlator IOB, POSTPRANDIAL_SPIKE 100%
    snap_bug = build_and_audit_console3_snapshot(
        latest_row={"glucose_mmol": 12.60, "timestamp": FRESH, "data_origin": "PHYSICAL", "kalman_glucose_mmol": 12.23, "kalman_roc": -0.167},
        cgm_df=None,
        wear_h=181.2,
        gnn_pred=_base_gnn("POSTPRANDIAL_SPIKE", 100.0),
        corr={"classification": "POSTPRANDIAL_SPIKE", "summary": "NovoRapid bolus IOB: 0.00 U | Fitbit twin HR: 67 bpm"},
        local_scope={"novo_iob": 13.26, "carb_rate": 0.230, "toujeo_r": 0.430, "levemir_r": 0.030},
        now_utc=NOW,
    )
    assert snap_bug.has_discrepancy is True
    assert snap_bug.consistency_findings[0].status == "RECONCILED_DISCREPANCY"
    assert snap_bug.nodes["NODE-04"].primary_value_str == "13.26"
    assert "uncalibrated" in snap_bug.calibration_status_label.lower()
    assert snap_bug.nodes["NODE-07"].provenance.code == "SIMULATED_INFORMATION"
    print("[PASS] Screenshot Discrepancy Audit: 13.26 U vs 0.00 U detected, reconciled to MetabolicEventRecord, & 100% flagged uncalibrated!")

    scenarios = [
        ("1. Normal & 4. Stable glucose", dict(g=6.7, ts=FRESH, roc=0.002, st="EUGLYCEMIC_STABLE", prob=84.0, sc={}), "NO_ACTION"),
        ("2. Rising glucose", dict(g=8.6, ts=FRESH, roc=0.075, st="EUGLYCEMIC_STABLE", prob=78.0, sc={}), "WORTH_MONITORING"),
        ("3. Falling glucose", dict(g=5.4, ts=FRESH, roc=-0.080, st="IMPENDING_HYPO_30M", prob=81.0, sc={}), "WORTH_MONITORING"),
        ("5. Post-meal glucose pattern", dict(g=11.4, ts=FRESH, roc=0.05, st="POSTPRANDIAL_SPIKE", prob=92.0, sc={"carb_rate": 0.35, "novo_iob": 3.2}), "WORTH_MONITORING"),
        ("6. Missing meal info during post-meal pattern", dict(g=11.1, ts=FRESH, roc=0.04, st="POSTPRANDIAL_SPIKE", prob=89.0, sc={"carb_rate": 0.0, "novo_iob": 0.0}), "WORTH_MONITORING"),
        ("7. Missing insulin records (0 U logged)", dict(g=7.2, ts=FRESH, roc=0.005, st="EUGLYCEMIC_STABLE", prob=80.0, sc={"novo_iob": 0.0}), "NO_ACTION"),
        ("8. Conflicting IOB values across active feeds", dict(g=8.2, ts=FRESH, roc=-0.02, st="EUGLYCEMIC_STABLE", prob=75.0, sc={"novo_iob": 4.5, "conflicting_secondary_novo_iob": 1.2}), "DATA_QUALITY_ISSUE"),
        ("9. Missing wearable data", dict(g=6.9, ts=FRESH, roc=0.001, st="EUGLYCEMIC_STABLE", prob=82.0, sc={"wearable_available": False}), "NO_ACTION"),
        ("10. Simulated wearable data", dict(g=6.9, ts=FRESH, roc=0.001, st="EUGLYCEMIC_STABLE", prob=82.0, sc={"wearable_origin": "SIMULATED"}), "NO_ACTION"),
        ("11. Stale CGM data (45m old)", dict(g=7.1, ts=STALE_45M, roc=0.0, st="EUGLYCEMIC_STABLE", prob=80.0, sc={}), "DATA_QUALITY_ISSUE"),
        ("12. Unavailable core CGM graph node", dict(g=None, ts=None, roc=None, st="EUGLYCEMIC_STABLE", prob=50.0, sc={}), "INSUFFICIENT_INFO"),
        ("13. Missing graph edges", dict(g=6.8, ts=FRESH, roc=0.0, st="EUGLYCEMIC_STABLE", prob=80.0, sc={"override_edges_list": []}, empty_top=True), "INSUFFICIENT_INFO"),
        ("14. Incomplete physiological info (no trend)", dict(g=7.0, ts=FRESH, roc=None, st="EUGLYCEMIC_STABLE", prob=65.0, sc={}), "NO_ACTION"),
        ("15. Uncertain STGNN classification (<55%)", dict(g=7.3, ts=FRESH, roc=0.01, st="EUGLYCEMIC_STABLE", prob=42.0, sc={}), "NO_ACTION"),
        ("16. Uncalibrated 100% classification probability", dict(g=10.8, ts=FRESH, roc=0.03, st="POSTPRANDIAL_SPIKE", prob=100.0, sc={}), "WORTH_MONITORING"),
        ("17. Conflicting data sources (CGM vs simulated stream)", dict(g=6.5, ts=FRESH, roc=0.0, st="EUGLYCEMIC_STABLE", prob=80.0, sc={}, origin="SIMULATED"), "DATA_QUALITY_ISSUE"),
    ]

    for label, cfg, expected_act in scenarios:
        gp = _base_gnn(cfg["st"], cfg["prob"])
        if cfg.get("empty_top"):
            gp["top_causal_edges"] = []
        row = {
            "glucose_mmol": cfg["g"],
            "timestamp": cfg["ts"],
            "data_origin": cfg.get("origin", "PHYSICAL"),
            "kalman_roc": cfg["roc"],
        }
        s = build_and_audit_console3_snapshot(
            latest_row=row,
            cgm_df=None,
            wear_h=180.0,
            gnn_pred=gp,
            corr={"classification": cfg["st"]},
            local_scope=cfg["sc"],
            now_utc=NOW,
        )
        assert s.action_state_code == expected_act, f"{label}: got {s.action_state_code}, expected {expected_act}"

        # Safety check: zero dosing instructions across all generated text
        blob = " ".join(
            [s.top_banner_summary, s.physiological_category_title, s.action_state_body, s.plain_stgnn_meaning]
            + s.physiological_explanation_paragraphs
        ).lower()
        for bad in FORBIDDEN_DOSING_PHRASES:
            assert bad not in blob, f"Safety violation '{bad}' in {label}"
        print(f"[PASS] {label} -> {s.action_state_title}")

    print("\nAll 17 Stage-14 physiological graph, provenance, calibration & safety checks PASSED!")


if __name__ == "__main__":
    run_all_17_checks()
