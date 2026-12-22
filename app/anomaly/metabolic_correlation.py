# app/anomaly/metabolic_correlation.py
"""
8-Node Multi-Compartment Physiological, 3-Insulin & Fitbit Versa Correlator.
"""
from datetime import timezone
from typing import Dict, Optional

from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.graph.physiology_topology import PHYSION_NODE_ORDER
from app.models.orm import TelemetryRecord
from app.simulator.metabolic_simulator import compute_scheduled_basal_rates_u_hr


class MetabolicCorrelationEngine:
    def __init__(self, db: Session, tenant_id: str = "DEMO-ORG"):
        self.db = db
        self.tenant_id = tenant_id

    def _latest_snapshot(self) -> Dict[str, TelemetryRecord]:
        snap: Dict[str, TelemetryRecord] = {}
        for nid in PHYSION_NODE_ORDER:
            rec = (
                self.db.query(TelemetryRecord)
                .filter(TelemetryRecord.tenant_id == self.tenant_id, TelemetryRecord.node_id == nid)
                .order_by(desc(TelemetryRecord.timestamp), desc(TelemetryRecord.id))
                .first()
            )
            if rec is not None:
                snap[nid] = rec
        return snap

    def evaluate_current_state(self) -> dict:
        snap = self._latest_snapshot()
        n1: Optional[TelemetryRecord] = snap.get("NODE-01")
        if n1 is None:
            return {
                "classification": "NO_DATA",
                "is_artifact": False,
                "severity": "NONE",
                "summary": "No CGM telemetry available.",
                "causal_evidence": [],
            }

        if n1.quality_flag == "WARMUP" or n1.glucose_mmol is None:
            return {
                "classification": "SENSOR_WARMUP_OR_OOR",
                "is_artifact": True,
                "severity": "INFO",
                "summary": f"Libre 2 Plus non-numeric state ({n1.quality_flag}).",
                "causal_evidence": [f"NODE-01 quality_flag={n1.quality_flag}"],
            }

        ts_utc = n1.timestamp.replace(tzinfo=timezone.utc) if n1.timestamp.tzinfo is None else n1.timestamp
        sched_toujeo, sched_levemir = compute_scheduled_basal_rates_u_hr(
            ts_utc,
            toujeo_daily_u=settings.TOUJEO_DAILY_UNITS,
            levemir_daily_u=settings.LEVEMIR_DAILY_UNITS,
        )

        g_mmol = float(n1.glucose_mmol)
        roc = float(n1.rate_of_change_mmol_min or 0.0)
        carbs = float(snap["NODE-03"].carb_absorption_g_min or 0.0) if "NODE-03" in snap else 0.0
        novo = float(snap["NODE-04"].novorapid_iob_u or 0.0) if "NODE-04" in snap else 0.0
        toujeo = float(snap["NODE-05"].toujeo_basal_u_hr or sched_toujeo) if "NODE-05" in snap else sched_toujeo
        levemir = float(snap["NODE-06"].levemir_basal_u_hr or sched_levemir) if "NODE-06" in snap else sched_levemir

        n7 = snap.get("NODE-07")
        hr = float(n7.heart_rate_bpm or 62.0) if n7 else 62.0
        hrv = float(n7.hrv_rmssd_ms or 52.0) if n7 else 52.0
        mets = float(n7.activity_mets or 1.0) if n7 else 1.0
        skin_dt = float(n7.skin_temp_delta_c or 0.0) if n7 else 0.0

        n8 = snap.get("NODE-08")
        comp = float(n8.compression_pressure_index or 0.0) if n8 else 0.0
        cort = float(n8.cortisol_stress_index or 0.2) if n8 else 0.2

        if g_mmol < 4.0:
            is_calm_sleeping = (hr < 66.0 and hrv >= 48.0 and mets < 1.4)
            if comp >= 0.45 or (is_calm_sleeping and skin_dt >= 0.35 and novo < 0.8):
                return {
                    "classification": "SENSOR_COMPRESSION_ARTIFACT",
                    "is_artifact": True,
                    "severity": "GUARDED",
                    "summary": (
                        "Suspected mechanical compression low (sleeping posture on Libre 2 Plus arm). "
                        "Fitbit autonomic profile shows calm sleeping HR/HRV without NovoRapid bolus excess."
                    ),
                    "causal_evidence": [
                        f"NODE-01 ISF dip ({g_mmol:.2f} mmol/L) without autonomic tachycardia",
                        f"NODE-08 compression index={comp:.2f} | NODE-07 skin temp delta={skin_dt:+.2f} °C",
                        f"NODE-07 Fitbit HR={hr:.1f} bpm, HRV={hrv:.1f} ms | NODE-04 NovoRapid IOB={novo:.2f} U",
                    ],
                }

            return {
                "classification": "IMPENDING_HYPO_30M",
                "is_artifact": False,
                "severity": "URGENT_LOW" if g_mmol < 3.0 else "LOW",
                "summary": "Low interstitial glucose corroborated by active insulin / metabolic uptake.",
                "causal_evidence": [
                    f"NODE-01 glucose={g_mmol:.2f} mmol/L (RoC {roc:+.3f} mmol/L/min)",
                    f"NODE-04 NovoRapid IOB={novo:.2f} U | Toujeo={toujeo:.2f} U/hr | Levemir={levemir:.2f} U/hr",
                    f"NODE-07 Fitbit HR={hr:.1f} bpm, HRV={hrv:.1f} ms, METs={mets:.1f}",
                ],
            }

        if g_mmol < 4.65 and roc <= -0.045:
            return {
                "classification": "IMPENDING_HYPO_30M",
                "is_artifact": False,
                "severity": "WARNING",
                "summary": f"Downward velocity ({roc:+.3f} mmol/L/min at {g_mmol:.2f} mmol/L) approaches <3.9 mmol/L within 30m.",
                "causal_evidence": [
                    f"Kalman RoC={roc:+.3f} mmol/L/min | NovoRapid IOB={novo:.2f} U | Levemir={levemir:.2f} U/hr",
                ],
            }

        if g_mmol > 8.5:
            if carbs > 0.10 or novo > 0.5:
                return {
                    "classification": "POSTPRANDIAL_SPIKE",
                    "is_artifact": False,
                    "severity": "ELEVATED" if g_mmol <= 10.0 else "HIGH",
                    "summary": f"Postprandial excursion ({g_mmol:.2f} mmol/L; gut carbs {carbs:.2f} g/min, NovoRapid IOB {novo:.2f} U).",
                    "causal_evidence": [
                        f"NODE-03 carb appearance={carbs:.2f} g/min | NODE-04 NovoRapid IOB={novo:.2f} U",
                    ],
                }
            if cort >= 0.48:
                return {
                    "classification": "DAWN_PHENOMENON",
                    "is_artifact": False,
                    "severity": "ELEVATED",
                    "summary": f"Morning circadian hepatic rise ({g_mmol:.2f} mmol/L) as evening Levemir tapers ({levemir:.2f} U/hr).",
                    "causal_evidence": [
                        f"NODE-08 dawn drive={cort:.2f} | NODE-06 Levemir tapered to {levemir:.2f} U/hr | Toujeo {toujeo:.2f} U/hr",
                    ],
                }

        return {
            "classification": "EUGLYCEMIC_STABLE",
            "is_artifact": False,
            "severity": "NOMINAL",
            "summary": (
                f"Euglycemic in AU target range ({g_mmol:.2f} mmol/L, RoC {roc:+.3f}/min | "
                f"NovoRapid {novo:.1f}U, Toujeo {toujeo:.2f}U/h, Levemir {levemir:.2f}U/h)."
            ),
            "causal_evidence": [
                f"Basal tone active: Toujeo {toujeo:.2f} U/hr + Levemir {levemir:.2f} U/hr (20:15 AEST schedule)",
                f"NovoRapid bolus IOB: {novo:.2f} U | Fitbit twin HR: {hr:.0f} bpm ({mets:.1f} MET)",
            ],
        }