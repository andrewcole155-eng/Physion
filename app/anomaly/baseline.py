# app/anomaly/baseline.py
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models.orm import TelemetryRecord
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.anomaly.baseline")

# Process-wide TTL cache for commissioned baselines: (tenant_id, node_id) -> (cached_at_monotonic, baseline_dict)
_BASELINE_CACHE: Dict[Tuple[str, str], Tuple[float, dict]] = {}
_CACHE_TTL_SECONDS = 20.0


def invalidate_baseline_cache():
    _BASELINE_CACHE.clear()


def _median_and_mad(values: List[float], min_std: float) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    med = float(np.median(arr))
    mad = 1.4826 * float(np.median(np.abs(arr - med)))
    return round(med, 3), round(max(mad, min_std), 3)


class DynamicBaselineEngine:
    """
    Tenant-isolated, commissioned Median/MAD statistical baseline engine covering
    reservoir, caprock, groundwater geochemistry, and surface NDIR CO2 sensors.
    """

    def __init__(self, db: Session, tenant_id: str = "DEMO-ORG"):
        self.db = db
        self.tenant_id = tenant_id
        self.rolling_window_size = 300

    def get_node_baseline(self, node_id: str) -> Optional[dict]:
        cache_key = (self.tenant_id, node_id)
        now_mono = time.monotonic()
        cached = _BASELINE_CACHE.get(cache_key)
        if cached and (now_mono - cached[0]) < _CACHE_TTL_SECONDS and cached[1].get("window_size", 0) >= 50:
            return cached[1]

        # Prefer healthy NORMAL commissioning ticks; fall back to earliest ticks if needed
        records = (
            self.db.query(TelemetryRecord)
            .filter(
                TelemetryRecord.tenant_id == self.tenant_id,
                TelemetryRecord.node_id == node_id,
                TelemetryRecord.simulation_state == "NORMAL",
            )
            .order_by(TelemetryRecord.timestamp.asc())
            .limit(self.rolling_window_size)
            .all()
        )
        if len(records) < 8:
            records = (
                self.db.query(TelemetryRecord)
                .filter(
                    TelemetryRecord.tenant_id == self.tenant_id,
                    TelemetryRecord.node_id == node_id,
                )
                .order_by(TelemetryRecord.timestamp.asc())
                .limit(self.rolling_window_size)
                .all()
            )

        if len(records) < 8:
            return None

        baseline: dict = {
            "zone": records[0].zone or "RESERVOIR",
            "depth_m": records[0].depth_m or 0.0,
            "window_size": len(records),
        }

        channel_specs = [
            ("pressure_psi", "pressure", 0.45),
            ("temperature_c", "temperature", 0.08),
            ("seismic_noise_db", "seismic", 0.55),
            ("co2_concentration_ppm", "co2_ppm", 8.0),
            ("co2_flux_umol_m2_s", "co2_flux", 0.25),
            ("dissolved_co2_mg_l", "dissolved_co2", 1.2),
            ("aquifer_ph", "ph", 0.04),
            ("conductivity_us_cm", "conductivity", 4.0),
        ]

        for attr, prefix, min_std in channel_specs:
            vals = [getattr(r, attr) for r in records if getattr(r, attr) is not None]
            if len(vals) >= 6:
                med, mad = _median_and_mad(vals, min_std)
                baseline[f"expected_{prefix}"] = med
                baseline[f"{prefix}_std"] = mad

        # Backward-compatible keys expected by legacy callers
        if "expected_pressure" in baseline:
            baseline["expected_pressure_psi"] = baseline["expected_pressure"]
        if "expected_seismic" in baseline:
            baseline["expected_seismic_db"] = baseline["expected_seismic"]

        _BASELINE_CACHE[cache_key] = (now_mono, baseline)
        return baseline


class AnomalyDetector:
    """Multi-zone deterministic Z-score and physical-threshold anomaly detector."""

    def __init__(self, db: Session, tenant_id: str = "DEMO-ORG"):
        self.db = db
        self.tenant_id = tenant_id
        self.baseline_engine = DynamicBaselineEngine(db, tenant_id=tenant_id)

        self.pressure_z_threshold = 3.5
        self.seismic_z_threshold = 4.0
        self.co2_z_threshold = 3.8
        self.geochem_z_threshold = 3.8

        self.pressure_drop_min_abs = 2.0
        self.seismic_spike_min_abs = 3.0

    def detect_anomalies(self) -> List[dict]:
        anomalies = []

        latest_subq = (
            self.db.query(
                TelemetryRecord.node_id,
                func.max(TelemetryRecord.timestamp).label("max_ts"),
            )
            .filter(TelemetryRecord.tenant_id == self.tenant_id)
            .group_by(TelemetryRecord.node_id)
            .subquery()
        )

        latest_rows = (
            self.db.query(TelemetryRecord)
            .filter(TelemetryRecord.tenant_id == self.tenant_id)
            .join(
                latest_subq,
                (TelemetryRecord.node_id == latest_subq.c.node_id)
                & (TelemetryRecord.timestamp == latest_subq.c.max_ts),
            )
            .all()
        )

        for current in latest_rows:
            if current.node_id == "INJ-01-RES-NODE":
                continue

            baseline = self.baseline_engine.get_node_baseline(current.node_id)
            if not baseline:
                continue

            zone = current.zone or baseline.get("zone", "RESERVOIR")
            signals = []

            # 1. Reservoir & Caprock Pressure Dynamics
            if current.pressure_psi is not None and "expected_pressure" in baseline:
                p_exp = baseline["expected_pressure"]
                p_std = baseline["pressure_std"]
                p_diff = current.pressure_psi - p_exp

                if zone == "RESERVOIR" and (-p_diff) > self.pressure_drop_min_abs:
                    z = (-p_diff) / p_std
                    if z > self.pressure_z_threshold:
                        signals.append(self._sig("PRESSURE_DROP", current.pressure_psi, p_exp, p_diff, z, "psi"))
                elif zone == "CAPROCK" and p_diff > 2.5:
                    z = p_diff / p_std
                    if z > self.pressure_z_threshold:
                        signals.append(self._sig("CAPROCK_OVERPRESSURE", current.pressure_psi, p_exp, p_diff, z, "psi"))

            # 2. Acoustic / Microseismic Background Emission
            if current.seismic_noise_db is not None and "expected_seismic" in baseline:
                s_exp = baseline["expected_seismic"]
                s_std = baseline["seismic_std"]
                s_spike = current.seismic_noise_db - s_exp
                if s_spike > self.seismic_spike_min_abs:
                    z = s_spike / s_std
                    if z > self.seismic_z_threshold:
                        signals.append(self._sig("SEISMIC_SPIKE", current.seismic_noise_db, s_exp, s_spike, z, "dB"))

            # 3. Thermal Anomalies (Joule-Thomson Reservoir Cooling vs Warm Caprock Fluid Advection)
            if current.temperature_c is not None and "expected_temperature" in baseline:
                t_exp = baseline["expected_temperature"]
                t_std = baseline["temperature_std"]
                t_diff = current.temperature_c - t_exp
                if zone == "CAPROCK" and t_diff > 0.35 and (t_diff / t_std) > 3.8:
                    signals.append(self._sig("CAPROCK_THERMAL_INTRUSION", current.temperature_c, t_exp, t_diff, t_diff / t_std, "C"))
                elif zone == "RESERVOIR" and (-t_diff) > 0.35 and ((-t_diff) / t_std) > 3.8:
                    signals.append(self._sig("JOULE_THOMSON_COOLING", current.temperature_c, t_exp, t_diff, (-t_diff) / t_std, "C"))

            # 4. Shallow Groundwater Aquifer Geochemistry (450m)
            if zone == "AQUIFER":
                if current.dissolved_co2_mg_l is not None and "expected_dissolved_co2" in baseline:
                    d_exp = baseline["expected_dissolved_co2"]
                    d_diff = current.dissolved_co2_mg_l - d_exp
                    z = d_diff / baseline["dissolved_co2_std"]
                    if d_diff > 6.0 and z > self.geochem_z_threshold:
                        signals.append(self._sig("DISSOLVED_CO2_ELEVATION", current.dissolved_co2_mg_l, d_exp, d_diff, z, "mg/L"))

                if current.aquifer_ph is not None and "expected_ph" in baseline:
                    ph_exp = baseline["expected_ph"]
                    ph_drop = ph_exp - current.aquifer_ph
                    z = ph_drop / baseline["ph_std"]
                    if ph_drop > 0.15 and z > self.geochem_z_threshold:
                        signals.append(self._sig("AQUIFER_PH_DROP", current.aquifer_ph, ph_exp, -ph_drop, z, "pH"))

                if current.conductivity_us_cm is not None and "expected_conductivity" in baseline:
                    c_exp = baseline["expected_conductivity"]
                    c_diff = current.conductivity_us_cm - c_exp
                    z = c_diff / baseline["conductivity_std"]
                    if c_diff > 20.0 and z > self.geochem_z_threshold:
                        signals.append(self._sig("CONDUCTIVITY_SPIKE", current.conductivity_us_cm, c_exp, c_diff, z, "uS/cm"))

            # 5. Surface Atmospheric / Vadose NDIR CO2 & Soil Flux (0m)
            if zone == "SURFACE":
                if current.co2_concentration_ppm is not None and "expected_co2_ppm" in baseline:
                    co2_exp = baseline["expected_co2_ppm"]
                    co2_diff = current.co2_concentration_ppm - co2_exp
                    z = co2_diff / baseline["co2_ppm_std"]
                    if co2_diff > 55.0 and z > self.co2_z_threshold:
                        signals.append(self._sig("SURFACE_CO2_EXCURSION", current.co2_concentration_ppm, co2_exp, co2_diff, z, "ppm"))

                if current.co2_flux_umol_m2_s is not None and "expected_co2_flux" in baseline:
                    f_exp = baseline["expected_co2_flux"]
                    f_diff = current.co2_flux_umol_m2_s - f_exp
                    z = f_diff / baseline["co2_flux_std"]
                    if f_diff > 1.2 and z > self.co2_z_threshold:
                        signals.append(self._sig("SOIL_CO2_FLUX_SPIKE", current.co2_flux_umol_m2_s, f_exp, f_diff, z, "umol/m2/s"))

            if signals:
                anomalies.append(
                    {
                        "node_id": current.node_id,
                        "well_id": current.well_id,
                        "zone": zone,
                        "timestamp": current.timestamp.isoformat(),
                        "depth_m": current.depth_m,
                        "data_origin": current.data_origin or "SIMULATED",
                        "quality_flag": current.quality_flag or "VALID",
                        "severity": len(signals),
                        "signals": signals,
                    }
                )

        return anomalies

    @staticmethod
    def _sig(sig_type: str, obs: float, exp: float, dev: float, z: float, unit: str) -> dict:
        return {
            "type": sig_type,
            "observed": round(float(obs), 3),
            "expected": round(float(exp), 3),
            "deviation": round(float(dev), 3),
            "z_score": round(float(z), 2),
            "unit": unit,
        }