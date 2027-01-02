"""
Chronological Walk-Forward & Paired-Bootstrap Validation Suite for Physion ISEE (Deliverable G).
Evaluates Gates G1-G7 against actual PostgreSQL telemetry_records and forecast_audit_ledger.
"""
from __future__ import annotations

from datetime import timedelta, timezone
import numpy as np
import pandas as pd
from sqlalchemy import text

from app.database.sqlite import SessionLocal, engine
from app.ml.insulin_sensitivity import (
    ISEE_MODEL_VERSION,
    InsulinSensitivityEngine,
    _iob_fraction,
    ensure_insulin_sensitivity_tables,
)
from app.ingestion.polar_accesslink import load_polar_nodes_snapshot
from app.models.orm import MetabolicEventRecord, TelemetryRecord


def paired_bootstrap_ci(err_new: np.ndarray, err_base: np.ndarray, n_draws: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    diff = err_new - err_base
    n = len(diff)
    if n < 8:
        return float(np.mean(diff)), float("nan"), float("nan")
    draws = np.empty(n_draws, dtype=float)
    for i in range(n_draws):
        idx = rng.integers(0, n, size=n)
        draws[i] = float(np.mean(diff[idx]))
    return float(np.mean(diff)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def run_validation(tenant_id: str = "org-demo-001", model_filter: str = "PhysionSTGNN-v4.3.1") -> int:
    ensure_insulin_sensitivity_tables(engine)
    isee = InsulinSensitivityEngine()

    with SessionLocal() as db:
        t_row = db.execute(
            text(
                "SELECT tenant_id, COUNT(*) AS c FROM telemetry_records "
                "WHERE glucose_mmol IS NOT NULL AND COALESCE(is_simulated, FALSE) = FALSE "
                "GROUP BY tenant_id ORDER BY c DESC LIMIT 1"
            )
        ).fetchone()
        if t_row:
            tenant_id = str(t_row[0])

        print(f"=== PHYSION ISEE VALIDATION SUITE ({ISEE_MODEL_VERSION}) | Tenant: {tenant_id} ===")
        cgm_rows = (
            db.query(
                TelemetryRecord.timestamp,
                TelemetryRecord.glucose_mmol,
                TelemetryRecord.kalman_glucose_mmol,
                TelemetryRecord.heart_rate_bpm,
                TelemetryRecord.hrv_rmssd_ms,
                TelemetryRecord.activity_mets,
                TelemetryRecord.elapsed_wear_hours,
                TelemetryRecord.sensor_drift_score,
                TelemetryRecord.compression_pressure_index,
                TelemetryRecord.is_simulated,
                TelemetryRecord.data_origin,
            )
            .filter(
                TelemetryRecord.tenant_id == tenant_id,
                TelemetryRecord.glucose_mmol.isnot(None),
            )
            .order_by(TelemetryRecord.timestamp.asc())
            .all()
        )
        cgm_df = pd.DataFrame([r._asdict() for r in cgm_rows])
        events = (
            db.query(MetabolicEventRecord)
            .filter(MetabolicEventRecord.tenant_id == tenant_id)
            .order_by(MetabolicEventRecord.timestamp.asc())
            .all()
        )
        if cgm_df.empty:
            print("FAIL: No non-simulated CGM rows found.")
            return 1

        ts_utc = pd.to_datetime(cgm_df["timestamp"], utc=True)
        t_min, t_max = ts_utc.min().to_pydatetime(), ts_utc.max().to_pydatetime()
        grid = isee.build_causal_5min_deconvolution_grid(cgm_df, events, t_min, t_max)
        print(f"1. Causal 5-min Grid Built: {len(grid):,} intervals ({t_min.date()} -> {t_max.date()})")

        eval_start = max(t_min + timedelta(hours=24), t_max - timedelta(days=14))
        hourly_points = pd.date_range(eval_start, t_max, freq="1h", tz=timezone.utc)
        polar_once = load_polar_nodes_snapshot() or []
        states = []
        total_pts = len(hourly_points)
        for idx_h, h_ts in enumerate(hourly_points, 1):
            if idx_h == 1 or idx_h % 50 == 0 or idx_h == total_pts:
                print(f"   ... walk-forward hour {idx_h}/{total_pts} ({h_ts.strftime('%Y-%m-%d %H:%M UTC')})", flush=True)
            res = isee.evaluate(
                db,
                tenant_id,
                now_utc=h_ts.to_pydatetime(),
                persist_snapshot=False,
                precomputed_grid=grid[grid.index <= h_ts],
                preloaded_events=events,
                polar_nodes_override=polar_once,
            )
            states.append(res)

        avail_states = [s for s in states if s.available and s.model_estimated_isf_mmol_per_u is not None]
        print(f"2. Hourly Walk-Forward Evaluations: {len(states)} total | {len(avail_states)} available ({len(avail_states)/max(1,len(states))*100:.1f}%)")

        # Gate G5: False-shift flip rate (HIGHER <-> LOWER within 6h)
        codes = [s.status_code for s in states]
        opposite_flips = 0
        valid_6h_windows = 0
        for i in range(6, len(codes)):
            win = codes[i - 6 : i + 1]
            if "INSUFFICIENT_DATA" in win:
                continue
            valid_6h_windows += 1
            if "HIGHER_SENSITIVITY" in win and "LOWER_SENSITIVITY" in win:
                opposite_flips += 1
        flip_rate = (opposite_flips / max(1, valid_6h_windows)) * 100.0
        isf_series = pd.Series([s.model_estimated_isf_mmol_per_u for s in avail_states], dtype=float)
        med_step_delta = float(isf_series.diff().abs().median()) if len(isf_series) > 2 else 0.0
        print(f"3. Stability (Gate G5): 6h Opposite-Flip Rate = {flip_rate:.2f}% (target <5%) | Median 1h |ΔISF| = {med_step_delta:.3f} mmol/L/U")

        # Gate G4: Clinical ISF & Clean Correction Episode Alignment
        ep_isfs = isee.extract_clean_correction_episodes(grid, events, t_max - timedelta(days=28))
        if avail_states:
            med_model_isf = float(isf_series.median())
            print(
                f"4. Physiological Alignment (Gate G4): Median Model ISF = {med_model_isf:.2f} mmol/L/U | "
                f"Clean Correction Episodes (28d, n={len(ep_isfs)}): "
                f"{f'{np.median(ep_isfs):.2f} mmol/L/U' if ep_isfs else 'insufficient isolated episodes'}"
            )

        # Gates G1-G3 & G6: Reconciled Forecast Audit Ledger Shadow Test
        ledger_rows = db.execute(
            text(
                """
                SELECT issued_at_utc, horizon_min, anchor_glucose_mmol, p50_mmol,
                       actual_glucose_mmol, abs_error_mmol, predicted_state, model_version
                FROM forecast_audit_ledger
                WHERE tenant_id = :tid
                  AND actual_glucose_mmol IS NOT NULL
                  AND model_version LIKE :mfilt
                ORDER BY issued_at_utc ASC
                """
            ),
            {"tid": tenant_id, "mfilt": f"{model_filter}%"},
        ).mappings().all()

        print(f"\n=== SHADOW FORECAST COUPLED EVALUATION vs {model_filter} (Rows: {len(ledger_rows)}) ===")
        state_by_hour = {pd.Timestamp(s.evaluated_at_utc).floor("1h"): s for s in avail_states}
        all_gates_pass = True

        for hor, kappa in ((15, 0.45), (30, 0.65), (60, 0.80)):
            h_rows = [r for r in ledger_rows if int(r["horizon_min"]) == hor]
            err_base_l, err_isee_l, hypo_base_l, hypo_isee_l = [], [], [], []
            for r in h_rows:
                iss = pd.to_datetime(r["issued_at_utc"], utc=True)
                st_match = state_by_hour.get(iss.floor("1h"))
                p50 = float(r["p50_mmol"])
                act = float(r["actual_glucose_mmol"])
                if st_match and st_match.available:
                    adj = float(st_match.shadow_forecast_deltas_mmol.get(f"{hor}m", 0.0))
                    # Enforce live-timestamp hypo guard at exact forecast issuance
                    anc_g = float(r["anchor_glucose_mmol"] or p50)
                    if (anc_g < 6.5 or str(r["predicted_state"] or "") == "IMPENDING_HYPO_30M") and adj > 0.0:
                        adj = 0.0
                    p50_isee = p50 + adj
                else:
                    p50_isee = p50

                eb = abs(p50 - act)
                ei = abs(p50_isee - act)
                err_base_l.append(eb)
                err_isee_l.append(ei)
                if str(r["predicted_state"] or "") == "IMPENDING_HYPO_30M" or act < 4.4:
                    hypo_base_l.append(eb)
                    hypo_isee_l.append(ei)

            n_h = len(err_base_l)
            if n_h == 0:
                all_gates_pass = False
                continue
            eb_arr, ei_arr = np.array(err_base_l), np.array(err_isee_l)
            d_mean, ci_lo, ci_hi = paired_bootstrap_ci(ei_arr, eb_arr)
            hypo_ok = (np.mean(hypo_isee_l) <= np.mean(hypo_base_l) + 1e-4) if hypo_base_l else True
            print(
                f"  {hor:2d}m (N={n_h:3d}) | STGNN MAE: {eb_arr.mean():.3f} | STGNN+ISEE MAE: {ei_arr.mean():.3f} | "
                f"ΔMAE: {d_mean:+.4f} [{ci_lo:+.4f}, {ci_hi:+.4f}] | Hypo Safety OK: {hypo_ok}"
            )
            if n_h < 150 or (hor == 60 and ci_hi >= 0.0) or not hypo_ok:
                all_gates_pass = False

        # Gate G7: 30% Missing-Bolus Robustness Replay on latest timestamp
        rng = np.random.default_rng(7)
        masked_events = [
            e for e in events
            if not (float(getattr(e, "insulin_units", 0.0) or 0.0) > 0 and rng.random() < 0.30)
        ]
        g_masked = isee.build_causal_5min_deconvolution_grid(cgm_df, masked_events, t_max - timedelta(days=3), t_max)
        robust_ok = True
        if not g_masked.empty:
            y_m = g_masked.tail(96)["y_resp_5m"].dropna()
            b_m = g_masked.tail(96)["B_ins_5m"].reindex(y_m.index)
            ratio_est = float(np.clip(y_m.sum() / max(0.1, b_m.sum()), 0.35, 2.20))
            robust_ok = ratio_est <= 2.0
        print(f"\n5. Missing-Bolus Robustness (Gate G7): {'PASS' if robust_ok else 'FAIL'}")

        verdict = (
            "APPROVED FOR FORECAST COUPLING"
            if (all_gates_pass and flip_rate < 5.0 and robust_ok)
            else "HOLD IN OBSERVATIONAL SHADOW MODE (Keep isee_enable_forecast_adjustment=False)"
        )
        print(f"\n=== FINAL GATE VERDICT: {verdict} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_validation())
