# app/ml/physion_inference.py
"""
Real-Time CPU Inference, 1-Minute Resampler, Physics Enricher, Thermal Perfusion Modulator
& Calibrated Forecast Audit Predictor for 11-Node PhysionSTGNN v4.0 / v4.1.
"""
from __future__ import annotations

import math
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import torch
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.graph.physiology_topology import (
    CANONICAL_CAUSAL_EDGES,
    PHYSION_NODE_ORDER,
    build_static_pyg_topology,
    compute_dynamic_edge_overrides,
)
from app.ml.physion_gnn import (
    FORECAST_HORIZONS_MIN,
    PHYSION_STATE_CLASSES,
    SEQ_LEN_MINUTES,
    PhysionSTGNN,
    build_spatiotemporal_sequence_tensor,
    enrich_frames_with_grounded_physics_nodes,
)
from app.models.orm import MetabolicEventRecord, TelemetryRecord
from app.simulator.metabolic_simulator import compute_scheduled_basal_rates_u_hr
from app.utils.logging import setup_logger

logger = setup_logger("physion.ml.inference")
AEST_TZ = ZoneInfo("Australia/Brisbane")

NUMERIC_NODE_FIELDS: List[str] = [
    "glucose_mmol",
    "kalman_glucose_mmol",
    "rate_of_change_mmol_min",
    "plasma_bg_est_mmol",
    "carb_absorption_g_min",
    "novorapid_iob_u",
    "toujeo_basal_u_hr",
    "levemir_basal_u_hr",
    "active_insulin_u",
    "heart_rate_bpm",
    "hrv_rmssd_ms",
    "activity_mets",
    "steps_per_min",
    "active_zone_min",
    "spo2_pct",
    "breathing_rate_brpm",
    "skin_temp_delta_c",
    "sleep_stage_code",
    "circadian_sin",
    "circadian_cos",
    "cortisol_stress_index",
    "sensor_drift_score",
    "compression_pressure_index",
    "elapsed_wear_hours",
]


def _safe_fetch_thermal_context() -> Dict[str, Any]:
    """Blends Brisbane ambient thermal context with live on-wrist Polar Elixir skin temperature (NODE-15) for NovoRapid PK."""
    try:
        from app.ml.forecast_audit import fetch_brisbane_thermal_context
        ctx = dict(fetch_brisbane_thermal_context())
    except Exception:
        ctx = {
            "temp_c": 24.0,
            "apparent_temp_c": 24.5,
            "humidity_pct": 60.0,
            "vasodilation_factor": 1.00,
            "source": "FALLBACK_BASELINE",
        }

    try:
        from sqlalchemy import text
        from app.database.sqlite import SessionLocal
        with SessionLocal() as db:
            row = db.execute(
                text(
                    "SELECT primary_value, vasodilation_factor, updated_utc "
                    "FROM polar_node_snapshots WHERE node_id = 'NODE-15' LIMIT 1"
                )
            ).mappings().first()
        if row and row["primary_value"] is not None and row["vasodilation_factor"] is not None:
            p_vf = float(row["vasodilation_factor"])
            amb_vf = float(ctx.get("vasodilation_factor", 1.0))
            # Direct cutaneous wrist skin temperature carries 60% weight; ambient Brisbane air carries 40%
            blended_vf = round(max(0.88, min(1.20, 0.60 * p_vf + 0.40 * amb_vf)), 3)
            ctx["polar_skin_temp_val"] = float(row["primary_value"])
            ctx["polar_vasodilation_factor"] = p_vf
            ctx["vasodilation_factor"] = blended_vf
            ctx["source"] = f"{ctx.get('source', 'BOM')}+POLAR_ELIXIR_SKIN"
    except Exception:
        pass

    return ctx


def _compute_logged_novorapid_and_carbs_at(
    ts_utc: datetime,
    events: List[MetabolicEventRecord],
    vasodilation_factor: float = 1.0,
) -> Tuple[float, float]:
    """
    Reconstructs NovoRapid IOB (U) and Hovorka carb appearance (g/min) from logged events.
    - Supports Dual-Wave ("Pizza Effect" / High-Fat-Protein) meals tagged via `[DUAL_WAVE]` in notes
      or `EXTENDED_DUAL` GI class (60% fast gastric wave + 40% delayed 135-min secondary wave).
    - Modulates subcutaneous NovoRapid time-constant (tau_novo = 55m / vasodilation_factor) under ambient heat.
    """
    novo_iob = 0.0
    carb_g_min = 0.0
    tau_novo = max(38.0, min(68.0, 55.0 / max(0.85, float(vasodilation_factor))))

    ts_ref = (
        ts_utc.replace(tzinfo=timezone.utc)
        if ts_utc.tzinfo is None
        else ts_utc.astimezone(timezone.utc)
    )

    for ev in events:
        if ev.timestamp is None:
            continue
        ev_ts = (
            ev.timestamp.replace(tzinfo=timezone.utc)
            if ev.timestamp.tzinfo is None
            else ev.timestamp.astimezone(timezone.utc)
        )
        dt_min = (ts_ref - ev_ts).total_seconds() / 60.0
        if dt_min < 0 or dt_min > 420:
            continue

        if ev.carbs_g and float(ev.carbs_g) > 0:
            gi_cls = str(ev.glycemic_index_class or "").upper()
            notes_u = str(getattr(ev, "notes", "") or "").upper()
            is_dual = (
                ("DUAL_WAVE" in notes_u)
                or ("HIGH_FAT" in notes_u)
                or (gi_cls == "EXTENDED_DUAL")
            )

            if is_dual:
                # 60% primary gastric wave (tau=45m) + 40% delayed lipid/protein gluconeogenic tail (tau=135m, 35m lag)
                c_tot = float(ev.carbs_g)
                w1 = 0.60 * c_tot * (dt_min / (45.0 * 45.0)) * math.exp(-dt_min / 45.0)
                dt_tail = max(0.0, dt_min - 35.0)
                w2 = (
                    0.40 * c_tot * (dt_tail / (135.0 * 135.0)) * math.exp(-dt_tail / 135.0)
                    if dt_tail > 0
                    else 0.0
                )
                carb_g_min += w1 + w2
            else:
                tau_c = (
                    26.0
                    if gi_cls == "HIGH_GI"
                    else (65.0 if gi_cls == "LOW_GI" else 42.0)
                )
                if dt_min <= 360:
                    carb_g_min += (
                        float(ev.carbs_g)
                        * (dt_min / (tau_c * tau_c))
                        * math.exp(-dt_min / tau_c)
                    )

        if ev.insulin_units and float(ev.insulin_units) > 0 and dt_min <= 360:
            brand = (ev.insulin_brand or "").upper()
            kind = (ev.insulin_kind or "").upper()
            if brand == "NOVORAPID" or (not brand and kind == "RAPID"):
                novo_iob += (
                    float(ev.insulin_units)
                    * (1.0 + dt_min / tau_novo)
                    * math.exp(-dt_min / tau_novo)
                )

    return round(novo_iob, 3), round(carb_g_min, 4)


class PhysionGNNInferenceEngine:
    def __init__(self, model_path: str = "data/exports/physion_gnn_baseline.pth"):
        self.model_path = model_path
        self.model = PhysionSTGNN()
        self._loaded_mtime: Optional[float] = None
        self._is_calibrated: bool = False
        self._brier_score: Optional[float] = None
        self._personal_tau_novo: Optional[float] = None
        self._conformal_offsets: List[float] = [0.0, 0.0, 0.0]
        self._kinematic_alphas: List[float] = [0.345, 0.285, 0.165]
        self._kinematic_blend_w: float = 0.0
        self._model_version: str = "PhysionSTGNN-v4.0-11Node-Physics"
        self._reload_if_needed()
        self._model_version = 'PhysionSTGNN-v4.3.1-ACI-RegimeCalibrated'

    def _reload_if_needed(self) -> None:
        if os.path.exists(self.model_path):
            mtime = os.path.getmtime(self.model_path)
            if mtime != self._loaded_mtime:
                try:
                    ckpt = torch.load(
                        self.model_path, map_location="cpu", weights_only=True
                    )
                    state_dict = (
                        ckpt["model_state_dict"]
                        if isinstance(ckpt, dict) and "model_state_dict" in ckpt
                        else ckpt
                    )
                    self.model.load_state_dict(state_dict, strict=False)
                    if isinstance(ckpt, dict):
                        c_off = ckpt.get("conformal_q80_offsets_mmol")
                        if isinstance(c_off, (list, tuple)) and len(c_off) == 3:
                            self._conformal_offsets = [float(x) for x in c_off]
                        k_alp = ckpt.get("kinematic_alphas")
                        if isinstance(k_alp, (list, tuple)) and len(k_alp) == 3:
                            self._kinematic_alphas = [float(x) for x in k_alp]
                        if "kinematic_blend_weight" in ckpt:
                            self._kinematic_blend_w = float(ckpt["kinematic_blend_weight"])
                    self.model.eval()
                    self._loaded_mtime = mtime
                    if isinstance(ckpt, dict):
                        self._is_calibrated = bool(ckpt.get("is_calibrated", False))
                        self._brier_score = ckpt.get("val_brier_score")
                        self._personal_tau_novo = ckpt.get(
                            "estimated_personal_tau_novo_min"
                        )
                        self._model_version = str(
                            ckpt.get("model_version") or self._model_version
                        )
                    logger.info(
                        f"Loaded {self._model_version} from {self.model_path} "
                        f"(T={float(self.model.temperature.item()):.3f}, calibrated={self._is_calibrated})"
                    )
                except RuntimeError as exc:
                    logger.warning(
                        f"Checkpoint mismatch on {self.model_path} ({exc}); run `python scripts/train_gnn.py`."
                    )

    @staticmethod
    def _resample_nodes_to_1min_grid(
        db: Session,
        tenant_id: str = "DEMO-ORG",
        seq_len_minutes: int = SEQ_LEN_MINUTES,
        prefer_real_cgm: bool = True,
        vasodilation_factor: float = 1.0,
    ) -> List[Dict[str, dict]]:
        base_q = db.query(TelemetryRecord).filter(
            TelemetryRecord.tenant_id == tenant_id,
            TelemetryRecord.node_id == "NODE-01",
        )
        anchor_rec = None
        if prefer_real_cgm:
            anchor_rec = (
                base_q.filter(
                    TelemetryRecord.data_origin.in_(["PHYSICAL", "HISTORICAL_IMPORT"])
                )
                .order_by(desc(TelemetryRecord.timestamp), desc(TelemetryRecord.id))
                .first()
            )
        cgm_only_real = anchor_rec is not None
        if anchor_rec is None:
            anchor_rec = base_q.order_by(
                desc(TelemetryRecord.timestamp), desc(TelemetryRecord.id)
            ).first()
        if anchor_rec is None:
            return []

        t_end = anchor_rec.timestamp
        t_end = (
            t_end.replace(tzinfo=timezone.utc)
            if t_end.tzinfo is None
            else t_end.astimezone(timezone.utc)
        )
        t_end_floor = t_end.replace(second=0, microsecond=0)
        t_query_start = t_end_floor - timedelta(minutes=max(90, seq_len_minutes * 3))
        grid_index = pd.date_range(
            end=t_end_floor, periods=seq_len_minutes, freq="1min", tz="UTC"
        )

        # Query 48h of events using naive UTC bound so both tz-naive & tz-aware DB columns match cleanly
        cutoff_events_naive = (t_end_floor - timedelta(hours=48)).replace(tzinfo=None)
        recent_events = (
            db.query(MetabolicEventRecord)
            .filter(
                MetabolicEventRecord.tenant_id == tenant_id,
                MetabolicEventRecord.timestamp >= cutoff_events_naive,
            )
            .all()
        )
        manual_basals = [
            (
                ev.timestamp.replace(tzinfo=timezone.utc)
                if ev.timestamp.tzinfo is None
                else ev.timestamp.astimezone(timezone.utc),
                (ev.insulin_brand or "").upper(),
                float(ev.insulin_units),
            )
            for ev in recent_events
            if (ev.insulin_brand or "").upper() in ("TOUJEO", "LEVEMIR")
            and ev.insulin_units
        ]

        per_node_dfs: Dict[str, pd.DataFrame] = {}
        t_query_start_naive = t_query_start.replace(tzinfo=None)
        for nid in [f"NODE-{i:02d}" for i in range(1, 9)]:
            nq = db.query(TelemetryRecord).filter(
                TelemetryRecord.tenant_id == tenant_id,
                TelemetryRecord.node_id == nid,
                TelemetryRecord.timestamp >= t_query_start_naive,
            )
            if nid == "NODE-01" and cgm_only_real:
                nq = nq.filter(
                    TelemetryRecord.data_origin.in_(["PHYSICAL", "HISTORICAL_IMPORT"])
                )

            rows = nq.order_by(
                TelemetryRecord.timestamp.asc(), TelemetryRecord.id.asc()
            ).all()
            if not rows:
                continue

            records = []
            for r in rows:
                ts = r.timestamp
                ts = (
                    ts.replace(tzinfo=timezone.utc)
                    if ts.tzinfo is None
                    else ts.astimezone(timezone.utc)
                )
                rec_dict = {"ts": ts.replace(second=0, microsecond=0)}
                for f_name in NUMERIC_NODE_FIELDS:
                    rec_dict[f_name] = getattr(r, f_name, None)
                records.append(rec_dict)

            ndf = pd.DataFrame(records).groupby("ts", as_index=True).last()
            combined_idx = ndf.index.union(grid_index).sort_values()
            ndf = ndf.reindex(combined_idx).apply(pd.to_numeric, errors="coerce")
            # Strictly causal forward-fill (max 6 min for CGM, 30 min for slower nodes; zero future interpolation/bfill)
            ff_lim = 6 if nid == "NODE-01" else 30
            ndf = ndf.ffill(limit=ff_lim)
            ndf = ndf.reindex(grid_index)

            if nid == "NODE-01" and ndf["glucose_mmol"].notna().any():
                derived_roc = (
                    ndf["glucose_mmol"]
                    .diff()
                    .rolling(3, min_periods=1)
                    .mean()
                    .fillna(0.0)
                )
                ndf["rate_of_change_mmol_min"] = ndf[
                    "rate_of_change_mmol_min"
                ].fillna(derived_roc)
                zero_mask = ndf["rate_of_change_mmol_min"].abs() < 1e-6
                ndf.loc[zero_mask, "rate_of_change_mmol_min"] = derived_roc[zero_mask]

            per_node_dfs[nid] = ndf

        frames: List[Dict[str, dict]] = []
        for ts_step in grid_index:
            py_dt = ts_step.to_pydatetime()
            aest_dt = py_dt.astimezone(AEST_TZ)
            hr_dec = aest_dt.hour + aest_dt.minute / 60.0
            rad = (2.0 * math.pi * hr_dec) / 24.0
            c_sin, c_cos = math.sin(rad), math.cos(rad)
            dawn_prior = 0.15 + 0.85 * math.exp(-((hr_dec - 6.0) ** 2) / 6.5)

            toujeo_r, levemir_r = compute_scheduled_basal_rates_u_hr(
                py_dt,
                toujeo_daily_u=settings.TOUJEO_DAILY_UNITS,
                levemir_daily_u=settings.LEVEMIR_DAILY_UNITS,
                schedule_hour_aest=settings.BASAL_SCHEDULE_HOUR_AEST,
                schedule_min_aest=settings.BASAL_SCHEDULE_MINUTE_AEST,
                extra_doses=manual_basals,
            )
            ev_novo, ev_carb = _compute_logged_novorapid_and_carbs_at(
                py_dt,
                recent_events,
                vasodilation_factor=vasodilation_factor,
            )

            frame: Dict[str, dict] = {"_meta": {"ts_utc": py_dt}}
            for nid in [f"NODE-{i:02d}" for i in range(1, 9)]:
                if nid in per_node_dfs:
                    row_s = per_node_dfs[nid].loc[ts_step]
                    nd_dict = {
                        col: (None if pd.isna(row_s[col]) else float(row_s[col]))
                        for col in NUMERIC_NODE_FIELDS
                    }
                else:
                    nd_dict = {col: None for col in NUMERIC_NODE_FIELDS}

                if (
                    nid == "NODE-03"
                    and (not nd_dict.get("carb_absorption_g_min"))
                    and ev_carb > 0
                ):
                    nd_dict["carb_absorption_g_min"] = ev_carb
                elif (
                    nid == "NODE-04"
                    and (not nd_dict.get("novorapid_iob_u"))
                    and ev_novo > 0
                ):
                    nd_dict["novorapid_iob_u"] = ev_novo
                elif nid == "NODE-05" and nd_dict.get("toujeo_basal_u_hr") is None:
                    nd_dict["toujeo_basal_u_hr"] = toujeo_r
                elif nid == "NODE-06" and nd_dict.get("levemir_basal_u_hr") is None:
                    nd_dict["levemir_basal_u_hr"] = levemir_r
                elif nid == "NODE-08":
                    if nd_dict.get("circadian_sin") is None:
                        nd_dict["circadian_sin"] = c_sin
                    if nd_dict.get("circadian_cos") is None:
                        nd_dict["circadian_cos"] = c_cos
                    if nd_dict.get("cortisol_stress_index") is None:
                        nd_dict["cortisol_stress_index"] = dawn_prior

                frame[nid] = nd_dict
            frames.append(frame)

        # Keep compatibility alias for any legacy caller invoking _resample_8_nodes_to_1min_grid
        return enrich_frames_with_grounded_physics_nodes(frames)

    # Backwards-compatible alias
    _resample_8_nodes_to_1min_grid = _resample_nodes_to_1min_grid

    def _get_aci_band_multipliers(self, db: Session, tenant_id: str) -> Dict[int, float]:
        """
        Causal Adaptive Conformal Inference (ACI) multiplier per horizon.
        Inspects the last 60 reconciled forecasts per horizon (cached 5 min) and nudges
        p10-p90 half-widths toward empirical 80.0% coverage (bounded [0.85, 1.45]).
        """
        import time as _time
        from sqlalchemy import text as _sa_text

        now_mono = _time.monotonic()
        cache = getattr(self, "_aci_mult_cache", None)
        if cache and (now_mono - cache[0]) < 300.0:
            return cache[1]

        mults = {15: 1.12, 30: 1.12, 60: 1.12}  # gentle v4.2 audit prior (~70% -> 80%)
        try:
            for h in (15, 30, 60):
                rows = db.execute(
                    _sa_text(
                        """
                        SELECT inside_80_band
                        FROM forecast_audit_ledger
                        WHERE horizon_min = :h
                          AND actual_glucose_mmol IS NOT NULL
                          AND inside_80_band IS NOT NULL
                          AND (tenant_id = :tid OR tenant_id IS NULL)
                        ORDER BY issued_at_utc DESC
                        LIMIT 60
                        """
                    ),
                    {"h": h, "tid": tenant_id},
                ).fetchall()
                if len(rows) >= 20:
                    emp_cov = sum(1 for r in rows if bool(r[0])) / float(len(rows))
                    # Proportional ACI scale: +1.5% width per 1% coverage shortfall
                    adj = 1.0 + 1.5 * (0.80 - emp_cov)
                    mults[h] = round(max(0.85, min(1.45, adj)), 3)
        except Exception:
            pass

        self._aci_mult_cache = (now_mono, mults)
        return mults

    def predict(
        self,
        db: Session,
        tenant_id: str = "DEMO-ORG",
        prefer_real_cgm: bool = True,
        skip_audit_write: bool = False,
    ) -> dict:
        self._reload_if_needed()

        # 1. Fetch cached Brisbane BOM thermal perfusion context (NODE-12 modulation)
        thermal_ctx = _safe_fetch_thermal_context()
        vaso_f = float(thermal_ctx.get("vasodilation_factor", 1.0))

        # 2. Resample & enrich 11-node physiological + kinematic sequence on 1-min causal grid
        frames = self._resample_nodes_to_1min_grid(
            db,
            tenant_id=tenant_id,
            seq_len_minutes=SEQ_LEN_MINUTES,
            prefer_real_cgm=prefer_real_cgm,
            vasodilation_factor=vaso_f,
        )
        if not frames:
            return {
                "status": "no_telemetry",
                "reason": "No physiological frames in database.",
            }

        latest = frames[-1]
        anchor_ts_utc = (latest.get("_meta") or {}).get("ts_utc") or datetime.now(
            timezone.utc
        )
        curr_g = float(
            (latest.get("NODE-01") or {}).get("kalman_glucose_mmol")
            or (latest.get("NODE-01") or {}).get("glucose_mmol")
            or 5.5
        )
        x_seq = build_spatiotemporal_sequence_tensor(frames, seq_len=SEQ_LEN_MINUTES)

        # 3. Use stable canonical static graph for GNN message passing (ablation-verified) while retaining dynamic weights for UI attribution
        overrides = compute_dynamic_edge_overrides(latest)
        base_novo_w = overrides.get(("NODE-04", "NODE-02"), 0.92)
        overrides[("NODE-04", "NODE-02")] = round(
            min(2.5, max(0.05, base_novo_w * vaso_f)), 3
        )
        base_fick_w = overrides.get(("NODE-02", "NODE-01"), 0.96)
        overrides[("NODE-02", "NODE-01")] = round(
            min(2.5, max(0.05, base_fick_w * (1.0 + 0.35 * (vaso_f - 1.0)))), 3
        )
        _, static_ei, static_ew = build_static_pyg_topology(None)
        _, _, edge_weight = build_static_pyg_topology(overrides)

        # 4. Calibrated STGNN forward pass + Damped Kinematic Anchor Blend + Split Conformal 80% Intervals
        self.model.eval()
        with torch.no_grad():
            logits, q_mmol = self.model(
                x_seq, static_ei, static_ew, current_glucose_mmol=curr_g
            )
            temp = max(1.0, float(self.model.temperature.item()))

        # Compute causal 10-minute glucose velocity (mmol/L/min) for kinematic anchor & physiological state rules
        g_hist = [
            float((fr.get("NODE-01") or {}).get("kalman_glucose_mmol") or (fr.get("NODE-01") or {}).get("glucose_mmol") or curr_g)
            for fr in frames
        ]
        roc_10 = (g_hist[-1] - g_hist[-11]) / 10.0 if len(g_hist) >= 11 else 0.0

        # Extract live metabolic context for v4.3 regime-gated calibration
        qa_score = float((latest.get("NODE-10") or {}).get("filament_qa_score") or 0.95)
        aest_hr = anchor_ts_utc.astimezone(AEST_TZ).hour + anchor_ts_utc.astimezone(AEST_TZ).minute / 60.0
        carb_rate = float((latest.get("NODE-03") or {}).get("carb_absorption_g_min") or 0.0)
        node04 = latest.get("NODE-04") or {}
        rapid_iob = float(
            node04.get("novorapid_iob_u")
            or node04.get("active_insulin_u")
            or node04.get("iob_units")
            or node04.get("active_insulin_units")
            or 0.0
        )
        is_basal_cruising = (carb_rate < 0.01) and (rapid_iob < 0.15) and (abs(roc_10) < 0.025)
        is_falling_toward_hypo = (curr_g < 5.2) and (roc_10 < -0.025) and (carb_rate < 0.02)
        aci_mults = self._get_aci_band_multipliers(db, tenant_id)

        forecasts: Dict[str, Dict[str, float]] = {}
        bw_base = max(0.0, min(0.5, self._kinematic_blend_w))
        cruise_bw_by_idx = (0.55, 0.35, 0.15)
        hypo_bw_by_idx = (0.65, 0.50, 0.35)
        for h_idx, horizon_min in enumerate(FORECAST_HORIZONS_MIN):
            raw_p10 = float(q_mmol[0, h_idx, 0].item())
            raw_p50 = float(q_mmol[0, h_idx, 1].item())
            raw_p90 = float(q_mmol[0, h_idx, 2].item())
            kin_p50 = max(1.8, min(28.0, curr_g + self._kinematic_alphas[h_idx] * roc_10 * float(horizon_min)))

            # v4.3.1 Horizon-Tapered Regime-Gated Kinematic Shrinkage:
            # - Strong short-horizon kinematic anchor (15m), tapering at 30m/60m so STGNN captures delayed tails
            if is_falling_toward_hypo:
                bw_eff = max(bw_base, hypo_bw_by_idx[h_idx])
            elif is_basal_cruising:
                bw_eff = max(bw_base, cruise_bw_by_idx[h_idx])
            else:
                bw_eff = bw_base

            p50_cal = (1.0 - bw_eff) * raw_p50 + bw_eff * kin_p50
            if is_falling_toward_hypo and p50_cal > curr_g:
                # Never project upward rebound while actively falling below 5.2 mmol/L
                p50_cal = min(p50_cal, kin_p50)

            aci_m = float(aci_mults.get(horizon_min, 1.12))
            half_lo = max(0.15, ((raw_p50 - raw_p10) + self._conformal_offsets[h_idx]) * aci_m)
            half_hi = max(0.15, ((raw_p90 - raw_p50) + self._conformal_offsets[h_idx]) * aci_m)
            if is_falling_toward_hypo:
                half_lo *= 1.25  # Asymmetric downside safety buffer in hypo approach

            forecasts[f"{horizon_min}m"] = {
                "p10_mmol": round(max(1.8, min(28.0, p50_cal - half_lo)), 2),
                "p50_mmol": round(max(1.8, min(28.0, p50_cal)), 2),
                "p90_mmol": round(max(1.8, min(28.0, p50_cal + half_hi)), 2),
                "kinematic_p50_mmol": round(kin_p50, 2),
            }

        # Calibrated physiological state probabilities derived from conformal 30m distribution & kinematics
        f30 = forecasts["30m"]
        sigma_30 = max(0.25, (f30["p90_mmol"] - f30["p10_mmol"]) / 2.563)
        z_hypo = (3.9 - f30["p50_mmol"]) / sigma_30
        p_hypo = 0.5 * (1.0 + math.erf(z_hypo / math.sqrt(2.0)))
        z_hyper = (f30["p50_mmol"] - 10.0) / sigma_30
        p_hyper = 0.5 * (1.0 + math.erf(z_hyper / math.sqrt(2.0)))

        raw_scores = {cls_name: 0.02 for cls_name in PHYSION_STATE_CLASSES}
        if "IMPENDING_HYPO_30M" in raw_scores:
            raw_scores["IMPENDING_HYPO_30M"] = max(0.01, p_hypo * (1.35 if roc_10 < -0.04 else 1.0))
        if "SENSOR_COMPRESSION_ARTIFACT" in raw_scores:
            # v4.3.1 Nocturnal + physiological glucose ceiling: compression lows are false low plunges (<6.5 mmol/L)
            is_overnight = (aest_hr >= 22.0) or (aest_hr <= 7.0)
            day_attenuation = 1.0 if (is_overnight or (qa_score < 0.45 and curr_g < 5.8)) else 0.25
            glucose_ceiling = 1.0 if curr_g <= 5.8 else (0.35 if curr_g <= 6.8 else 0.03)
            drop_gate = 1.5 if roc_10 < -0.08 else (0.6 if roc_10 < -0.015 else 0.15)
            raw_scores["SENSOR_COMPRESSION_ARTIFACT"] = max(
                0.01, (1.0 - qa_score) * drop_gate * day_attenuation * glucose_ceiling
            )
        if "DAWN_PHENOMENON" in raw_scores:
            in_dawn = 1.0 if (4.0 <= aest_hr <= 8.5 and carb_rate < 0.05 and roc_10 > -0.01) else 0.04
            raw_scores["DAWN_PHENOMENON"] = max(0.01, in_dawn * (0.35 + 0.55 * max(0.0, roc_10 * 10.0) + 0.25 * p_hyper))
        if "POSTPRANDIAL_SPIKE" in raw_scores:
            post_drive = 1.0 if (carb_rate >= 0.05 or roc_10 >= 0.055 or curr_g > 10.5) else 0.15
            raw_scores["POSTPRANDIAL_SPIKE"] = max(0.01, post_drive * (0.55 * p_hyper + 0.45 * min(1.0, max(0.0, roc_10 / 0.12))))
        if "EUGLYCEMIC_STABLE" in raw_scores:
            in_tir_prob = max(0.02, 1.0 - p_hypo - p_hyper)
            stability = math.exp(-abs(roc_10) / 0.06)
            raw_scores["EUGLYCEMIC_STABLE"] = max(0.02, in_tir_prob * (0.45 + 0.55 * stability))

        tot_s = sum(raw_scores.values())
        class_probs = {k: round((v / tot_s) * 100.0, 2) for k, v in raw_scores.items()}
        pred_class = max(class_probs, key=class_probs.get)

        # 5. Compute live temporal energy attributions across all 17 directed causal edges
        node_idx_map = {nid: i for i, nid in enumerate(PHYSION_NODE_ORDER)}
        recent_tail = x_seq[-15:]
        attributions = []
        for edge, w_val in zip(CANONICAL_CAUSAL_EDGES, edge_weight.tolist()):
            if edge.source not in node_idx_map:
                continue
            s_idx = node_idx_map[edge.source]
            temporal_energy = float(
                (
                    recent_tail[:, s_idx, 0].abs().mean()
                    + 0.5 * recent_tail[:, s_idx, 1].abs().mean()
                ).item()
            )
            attributions.append(
                {
                    "edge": f"{edge.source} -> {edge.target}",
                    "mechanism": edge.mechanism,
                    "polarity": edge.polarity,
                    "dynamic_weight": round(w_val, 3),
                    "attribution_score": round(temporal_energy * w_val, 3),
                }
            )
        attributions.sort(key=lambda item: item["attribution_score"], reverse=True)

        # 6. Persist & reconcile out-of-sample forecast ledger against physical NODE-01 CGM readings
        # Only log audit rows when anchored near live physical time (within last 20 minutes)
        age_sec = abs((datetime.now(timezone.utc) - anchor_ts_utc).total_seconds())
        if (not skip_audit_write) and prefer_real_cgm and age_sec <= 1200.0:
            try:
                from app.ml.forecast_audit import record_and_reconcile_stgnn_forecasts

                record_and_reconcile_stgnn_forecasts(
                    db=db,
                    tenant_id=tenant_id,
                    issued_at_utc=anchor_ts_utc,
                    curr_g=curr_g,
                    forecasts=forecasts,
                    pred_state=pred_class,
                    conf_pct=class_probs[pred_class],
                    model_version=self._model_version,
                    ambient_temp_c=thermal_ctx.get("apparent_temp_c"),
                )
            except Exception as audit_exc:
                logger.debug(f"Forecast audit hook skipped: {audit_exc}")

        return {
            "status": "online" if self._loaded_mtime is not None else "untrained_weights",
            "model_version": self._model_version,
            "is_calibrated": self._is_calibrated,
            "temperature_T": round(temp, 3),
            "val_brier_score": self._brier_score,
            "personal_tau_novo_min": self._personal_tau_novo,
            "ambient_thermal": thermal_ctx,
            "sequence_shape": list(x_seq.shape),
            "current_glucose_mmol": round(curr_g, 2),
            "predicted_state": pred_class,
            "confidence_pct": class_probs[pred_class],
            "class_probabilities_pct": class_probs,
            "horizon_forecasts_mmol": forecasts,
            "forecasts": forecasts,
            "top_causal_edges": attributions,
        }