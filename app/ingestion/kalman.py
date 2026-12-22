# app/ingestion/kalman.py
"""
Causal 2-State Constant-Velocity Kalman Filter for 1-Minute CGM Streams.
Suppresses integer mg/dL quantization chatter on FreeStyle Libre 2 Plus ticks
to produce smooth interstitial glucose estimates and reliable mmol/L/min RoC.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

from app.models.telemetry import GlucoseTrendArrow


@dataclass
class KalmanCGMState:
    glucose_mmol: float
    roc_mmol_min: float
    p00: float = 0.04      # Glucose variance (mmol/L)^2
    p01: float = 0.0
    p10: float = 0.0
    p11: float = 0.0025    # Velocity variance (mmol/L/min)^2
    last_ts: Optional[datetime] = None


class CausalGlucoseKalmanFilter:
    """
    2-state linear Kalman tracker:
        state x_k = [G_k (mmol/L), v_k (mmol/L/min)]^T
        transition F(dt) = [[1, dt], [0, 1]]
    Tuned so +/- 1-2 mg/dL (~0.06-0.11 mmol/L) 1-minute quantization jitter does not
    cause spurious fast-arrow spikes, while tracking real physiological excursions
    (postprandial rises, exercise drops, and abrupt compression artifacts).
    """

    def __init__(
        self,
        measurement_noise_r: float = 0.0225,   # ~0.15 mmol/L (~2.7 mg/dL) sensor + quantization sigma
        process_accel_q: float = 0.00035,      # Physiological glycemic acceleration variance
        reset_gap_minutes: float = 30.0,       # Re-initialize filter state after >30 min BLE outage
    ):
        self.r = float(measurement_noise_r)
        self.q_accel = float(process_accel_q)
        self.reset_gap_minutes = float(reset_gap_minutes)
        self._states: Dict[str, KalmanCGMState] = {}

    def reset(self, stream_key: Optional[str] = None) -> None:
        if stream_key is None:
            self._states.clear()
        else:
            self._states.pop(stream_key, None)

    def update(
        self,
        stream_key: str,
        timestamp_iso: str,
        measured_glucose_mmol: Optional[float],
    ) -> Tuple[Optional[float], Optional[float], GlucoseTrendArrow]:
        """
        Advances the causal filter for `stream_key` (e.g. sensor_serial or node_id).
        Returns (kalman_glucose_mmol, roc_mmol_min, derived_trend_arrow).
        """
        if measured_glucose_mmol is None:
            return None, None, GlucoseTrendArrow.NOT_COMPUTABLE

        ts = datetime.fromisoformat(timestamp_iso.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        else:
            ts = ts.astimezone(timezone.utc)

        z = float(measured_glucose_mmol)
        st = self._states.get(stream_key)

        if st is None or st.last_ts is None:
            self._states[stream_key] = KalmanCGMState(
                glucose_mmol=z,
                roc_mmol_min=0.0,
                last_ts=ts,
            )
            return round(z, 3), 0.0, GlucoseTrendArrow.STABLE

        dt_min = (ts - st.last_ts).total_seconds() / 60.0

        # Out-of-order backfill packet: return measurement without corrupting causal forward state
        if dt_min <= 0.0:
            return round(z, 3), round(st.roc_mmol_min, 4), GlucoseTrendArrow.from_roc_mmol_min(st.roc_mmol_min)

        # Long BLE disconnect gap: re-anchor filter state cleanly
        if dt_min > self.reset_gap_minutes:
            self._states[stream_key] = KalmanCGMState(
                glucose_mmol=z,
                roc_mmol_min=0.0,
                last_ts=ts,
            )
            return round(z, 3), 0.0, GlucoseTrendArrow.STABLE

        # 1. Predict step: x_pred = F * x
        g_pred = st.glucose_mmol + st.roc_mmol_min * dt_min
        v_pred = st.roc_mmol_min

        # Continuous white-noise acceleration process covariance Q(dt)
        dt2 = dt_min * dt_min
        dt3 = dt2 * dt_min
        dt4 = dt2 * dt2
        q00 = 0.25 * dt4 * self.q_accel
        q01 = 0.50 * dt3 * self.q_accel
        q11 = dt2 * self.q_accel

        p00_pred = st.p00 + dt_min * (st.p10 + st.p01) + dt2 * st.p11 + q00
        p01_pred = st.p01 + dt_min * st.p11 + q01
        p10_pred = st.p10 + dt_min * st.p11 + q01
        p11_pred = st.p11 + q11

        # 2. Update step with scalar observation H = [1, 0]
        innovation = z - g_pred
        s_cov = p00_pred + self.r
        k0 = p00_pred / s_cov
        k1 = p10_pred / s_cov

        st.glucose_mmol = g_pred + k0 * innovation
        st.roc_mmol_min = v_pred + k1 * innovation

        st.p00 = (1.0 - k0) * p00_pred
        st.p01 = (1.0 - k0) * p01_pred
        st.p10 = p10_pred - k1 * p00_pred
        st.p11 = p11_pred - k1 * p01_pred
        st.last_ts = ts

        g_out = round(st.glucose_mmol, 3)
        roc_out = round(st.roc_mmol_min, 4)
        return g_out, roc_out, GlucoseTrendArrow.from_roc_mmol_min(roc_out)


# Shared singleton filter for live ingestion pipeline
shared_glucose_kalman = CausalGlucoseKalmanFilter()