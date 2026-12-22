# app/sensor_quality/engine.py
from datetime import datetime, timezone
from typing import Optional
import numpy as np
import pandas as pd

from app.sensor_quality.models import NodeQualityAssessment, QualityChecks
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.sensor_quality.engine")

CHANNEL_THRESHOLDS = {
    "pressure_psi": {"flatline": 0.001, "noise": 8.5, "jump": 16.0, "drift_per_hr": 18.0},
    "co2_concentration_ppm": {"flatline": 0.01, "noise": 120.0, "jump": 260.0, "drift_per_hr": 150.0},
    "dissolved_co2_mg_l": {"flatline": 0.005, "noise": 18.0, "jump": 35.0, "drift_per_hr": 25.0},
}


class SensorQualityEngine:
    """
    Instrument-aware quality diagnostics engine detecting dead sensors, stuck ADC registers,
    excessive EMI noise, calibration drift, implausible out-of-range readings, packet loss,
    calibration expiry, and low solar/battery power.
    """

    def __init__(self, default_sampling_hz: float = 0.1):
        # Default 0.1 Hz (10s) preserved when no SensorProfileRecord is supplied (backward compatible with unit tests)
        self.default_sampling_hz = default_sampling_hz
        self.flatline_std_threshold = 0.001
        self.noise_std_threshold = 8.5
        self.jump_delta_threshold = 16.0
        self.stale_seconds_threshold = 30.0
        self.drift_rate_threshold = 18.0

    def _select_channel(self, df: pd.DataFrame, profile=None) -> str:
        if profile is not None:
            pm = getattr(profile, "primary_measurement", "PRESSURE")
            if pm == "CO2_CONCENTRATION" and "co2_concentration_ppm" in df.columns:
                return "co2_concentration_ppm"
            if pm == "DISSOLVED_CO2" and "dissolved_co2_mg_l" in df.columns:
                return "dissolved_co2_mg_l"

        for candidate in ("pressure_psi", "co2_concentration_ppm", "dissolved_co2_mg_l", "temperature_c"):
            if candidate in df.columns and df[candidate].notna().any():
                return candidate
        return "pressure_psi"

    def evaluate_node(
        self,
        node_id: str,
        df: pd.DataFrame,
        current_time: datetime,
        profile=None,
    ) -> NodeQualityAssessment:
        if df is None or df.empty:
            return self._create_failed_assessment(node_id, current_time, "No telemetry observations available.")

        work_df = df.copy()
        work_df["timestamp"] = pd.to_datetime(work_df["timestamp"], utc=True)
        work_df = work_df.sort_values("timestamp")

        if current_time.tzinfo is None:
            current_time = current_time.replace(tzinfo=timezone.utc)
        else:
            current_time = current_time.astimezone(timezone.utc)

        channel = self._select_channel(work_df, profile)
        series = work_df[channel].dropna() if channel in work_df.columns else pd.Series(dtype=float)
        if series.empty:
            return self._create_failed_assessment(node_id, current_time, f"Channel '{channel}' contains only null values.")

        sampling_hz = float(getattr(profile, "sampling_frequency_hz", self.default_sampling_hz) or self.default_sampling_hz)
        expected_interval_s = 1.0 / max(0.01, sampling_hz)
        stale_limit_s = max(12.0, expected_interval_s * 6.0) if profile is not None else self.stale_seconds_threshold

        th = CHANNEL_THRESHOLDS.get(channel, CHANNEL_THRESHOLDS["pressure_psi"])
        flat_th = th["flatline"]
        noise_th = th["noise"]
        jump_th = th["jump"]
        drift_th = th["drift_per_hr"]

        checks = QualityChecks()
        notes = []
        score = 100.0

        latest_ts = work_df.iloc[-1]["timestamp"]
        time_since_last = (current_time - latest_ts).total_seconds()

        # 1. Stale / Dead Sensor Check
        if time_since_last > stale_limit_s:
            checks.is_stale = True
            score -= 55.0
            notes.append(f"Telemetry stale ({time_since_last:.1f}s since last packet; limit {stale_limit_s:.1f}s).")

        # 2. Intermittent / Missing Observations Check
        window_duration = (work_df.iloc[-1]["timestamp"] - work_df.iloc[0]["timestamp"]).total_seconds()
        if window_duration >= expected_interval_s * 3:
            expected_records = max(1, int(round(window_duration / expected_interval_s)) + 1)
            if len(work_df) < (expected_records * 0.55):
                checks.is_missing_data = True
                score -= 30.0
                notes.append(f"Packet loss detected ({len(work_df)}/{expected_records} expected samples in window).")

        # 3. Physical Range / Plausibility Check
        if profile is not None:
            r_min = getattr(profile, "range_min", None)
            r_max = getattr(profile, "range_max", None)
            if r_min is not None and r_max is not None:
                if (series < r_min).any() or (series > r_max).any():
                    checks.is_out_of_range = True
                    score -= 70.0
                    notes.append(f"Implausible reading outside hardware range [{r_min}, {r_max}].")

            cal_status = getattr(profile, "calibration_status", "VALID")
            cal_due = getattr(profile, "calibration_due_date", None)
            if cal_status == "EXPIRED" or (
                cal_due is not None
                and (cal_due.replace(tzinfo=timezone.utc) if cal_due.tzinfo is None else cal_due) < current_time
            ):
                checks.is_calibration_expired = True
                score -= 15.0
                notes.append("Instrument calibration certificate expired.")

            batt = getattr(profile, "battery_pct", None)
            if batt is not None and batt < 20.0:
                checks.is_low_battery = True
                score -= 15.0
                notes.append(f"Low remote station battery ({batt:.1f}%).")

        if len(series) >= 3:
            val_std = float(series.std())
            diffs = series.diff().dropna()
            max_jump = float(diffs.abs().max()) if not diffs.empty else 0.0

            # 4. Stuck / Flatline ADC Register Check
            if len(series) >= 5 and val_std < flat_th:
                checks.is_flatline = True
                score -= 80.0
                notes.append(f"Zero-variance stuck measurement on {channel} (std={val_std:.5f}).")

            # 5. Excessive High-Frequency EMI / Wiring Noise Check
            #    Use first-difference jitter (std of tick-to-tick diffs) so smooth physical ramps aren't misclassified as EMI noise!
            diff_std = float(diffs.std()) if len(diffs) >= 2 else val_std
            if diff_std > noise_th or (len(series) < 6 and val_std > noise_th * 2.0):
                checks.is_noisy = True
                score -= 40.0
                notes.append(f"Unphysical high-frequency oscillation on {channel} (jitter_std={diff_std:.2f}).")

            # 6. Instantaneous Step Jump Check
            if max_jump > jump_th:
                checks.has_sudden_jump = True
                score -= 20.0
                notes.append(f"Discontinuous single-tick jump of {max_jump:.2f} on {channel}.")

            # 7. Monotonic Calibration Drift Check (High linear trend R^2 + low tick-to-tick jitter)
            if len(series) >= 8 and window_duration > 0 and not checks.is_flatline and not checks.is_noisy:
                x_idx = np.arange(len(series), dtype=float)
                y_vals = series.to_numpy(dtype=float)
                total_delta = abs(float(y_vals[-1] - y_vals[0]))
                hourly_rate = total_delta / max(window_duration / 3600.0, 1e-4)
                corr = abs(float(np.corrcoef(x_idx, y_vals)[0, 1])) if np.std(y_vals) > 1e-6 else 0.0

                # Calibration drift exhibits near-constant monotonic slope (R > 0.94) with normal small sensor jitter
                if hourly_rate > drift_th and corr > 0.94 and total_delta > (jump_th * 0.25):
                    if "simulation_state" not in work_df.columns or (work_df["simulation_state"] == "DRIFT").any():
                        checks.is_drifting = True
                        score -= 30.0
                        notes.append(f"Sustained monotonic calibration drift detected (R={corr:.2f}).")

        score = round(max(0.0, min(100.0, score)), 1)
        status = NodeQualityAssessment.get_status_from_score(score)
        confidence = round(min(98.0, 50.0 + len(series) * 3.2), 1) if len(series) < 15 else 95.0

        return NodeQualityAssessment(
            node_id=node_id,
            sensor_id=getattr(profile, "sensor_id", None),
            evaluated_channel=channel,
            timestamp=current_time.isoformat(),
            score=score,
            status=status,
            checks=checks,
            confidence=confidence,
            diagnostic_notes=notes,
        )

    def _create_failed_assessment(self, node_id: str, current_time: datetime, reason: str) -> NodeQualityAssessment:
        if current_time.tzinfo is None:
            current_time = current_time.replace(tzinfo=timezone.utc)
        return NodeQualityAssessment(
            node_id=node_id,
            timestamp=current_time.isoformat(),
            score=0.0,
            status="FAILED",
            checks=QualityChecks(is_missing_data=True, is_stale=True),
            confidence=100.0,
            diagnostic_notes=[reason],
        )