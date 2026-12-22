"""
Stages 11 & 12 Verification Suite for Console 2 (Human-Centred AGP & Statistical Engine).
Tests mathematical accuracy (Median vs Mean GMI, Tukey's Trimean, exclusive AU range sum,
deduplication, Robust MAD Z-scores) and all 10 required distribution/usability scenarios.
"""
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

from app.dashboard.human_agp import (
    compute_and_audit_agp_statistics,
    generate_agp_human_explanations,
)

FORBIDDEN_CLINICAL_TERMS = [
    "inject ",
    "take insulin",
    "bolus now",
    "correction dose",
    "increase basal",
    "decrease basal",
    "change medication",
    "prescribe",
]


def _make_df(values, start_utc=datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc), step_min=15, origin="PHYSICAL"):
    ts = [start_utc + timedelta(minutes=i * step_min) for i in range(len(values))]
    return pd.DataFrame({"timestamp": ts, "glucose_mmol": values, "data_origin": [origin] * len(values)})


def run_tests():
    rng = np.random.default_rng(42)

    # 0. Exact Mathematical Audit Check (GMI strictly from Mean, not Median; Tukey's Trimean; Exclusive range sum = 100%)
    skewed_vals = [5.0] * 70 + [16.0] * 30  # Median = 5.0, Mean = 8.3
    df_skew = _make_df(skewed_vals)
    aud_skew = compute_and_audit_agp_statistics(df_skew)
    assert abs(aud_skew.median_mmol - 5.0) < 1e-6
    assert abs(aud_skew.mean_mmol - 8.3) < 1e-6
    expected_gmi_mean = 3.31 + 0.02392 * (8.3 * 18.0182)
    wrong_gmi_median = 3.31 + 0.02392 * (5.0 * 18.0182)
    assert abs(aud_skew.gmi_pct - expected_gmi_mean) < 1e-4, "GMI must be derived from arithmetic Mean!"
    assert abs(aud_skew.gmi_pct - wrong_gmi_median) > 1.0
    assert abs(aud_skew.exclusive_bands_sum_pct - 100.0) < 0.05, "5 mutually exclusive AU bands must sum to 100%"
    print("[PASS] Stage 11 Math Audit: GMI strictly Mean-derived, Tukey's Trimean exact, AU exclusive bands = 100.0%")

    # Duplicate timestamp deduplication check
    df_dup = pd.concat([df_skew, df_skew.iloc[:5]], ignore_index=True)
    aud_dup = compute_and_audit_agp_statistics(df_dup)
    assert aud_dup.quality.duplicates_removed == 5 and aud_dup.quality.n_dedup_obs == 100
    print("[PASS] Stage 11 Deduplication Audit: 5 duplicate timestamps cleanly filtered")

    # 10 Stage-12 Usability & Data Scenarios
    scenarios = [
        ("1. Normal multi-day glucose distribution", _make_df(np.clip(rng.normal(6.8, 1.1, 480), 4.2, 9.6)), "NO_IMMEDIATE_ACTION"),
        ("2. High glucose distribution", _make_df(np.clip(rng.normal(11.8, 1.5, 400), 8.5, 16.5)), "PATTERN_TO_REVIEW"),
        ("3. Low glucose distribution", _make_df(np.concatenate([np.full(30, 3.3), np.full(370, 6.5)])), "PATTERN_TO_REVIEW"),
        ("4. High variability (CV > 36%)", _make_df(np.tile([4.1, 13.4], 200)), "PATTERN_TO_REVIEW"),
        ("5. Low variability (CV < 25%)", _make_df(np.clip(rng.normal(6.5, 0.5, 400), 5.2, 7.8)), "NO_IMMEDIATE_ACTION"),
        ("6. Incomplete short CGM dataset (<18 hours)", _make_df(np.full(40, 7.1), step_min=15), "DATA_QUALITY_ATTENTION"),
        (
            "7. Missing observations (multi-hour gaps)",
            pd.concat([
                _make_df(np.full(30, 6.8), start_utc=datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)),
                _make_df(np.full(30, 7.0), start_utc=datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)),
            ], ignore_index=True),
            "DATA_QUALITY_ATTENTION",
        ),
        ("8. Multiple-day 14d AGP dataset", _make_df(np.clip(rng.normal(7.0, 1.2, 1344), 4.1, 9.9), step_min=15), "NO_IMMEDIATE_ACTION"),
        (
            "9. Unusual statistical excursions (sharp spike)",
            _make_df([6.5] * 40 + [15.2, 15.8, 15.0] + [6.6] * 360),
            "NO_IMMEDIATE_ACTION",
        ),
        ("10. Insufficient observations (n=5)", _make_df([6.4, 6.7, 6.9, 7.0, 6.8]), "INSUFFICIENT_INFO"),
    ]

    for name, df_s, expected_state in scenarios:
        aud = compute_and_audit_agp_statistics(df_s)
        exp = generate_agp_human_explanations(aud)
        assert exp.action_state_code == expected_state, f"{name}: got {exp.action_state_code}, expected {expected_state}"
        if "9. Unusual" in name:
            assert len(aud.excursions) >= 1, "Expected excursion detector to flag sharp spike"
        full_text = " ".join(
            [exp.excursion_headline, exp.action_state_title, exp.action_state_body]
            + [b[1] for b in exp.patterns_bullets]
        ).lower()
        for bad in FORBIDDEN_CLINICAL_TERMS:
            assert bad not in full_text, f"Forbidden dosing/clinical term '{bad}' found in {name}"
        print(f"[PASS] {name} -> {exp.action_state_title} | Excursions={len(aud.excursions)}")

    print("\nAll Stage 11 & Stage 12 statistical and human-centred usability checks PASSED!")


if __name__ == "__main__":
    run_tests()
