# app/ml/physion_inference.py
"""
Real-Time CPU Inference, 1-Minute Resampler & Live Insulin-PK Reconstructor for 8-Node PhysionSTGNN v3.0.
"""
import math
import os
from datetime import timedelta, timezone
from typing import Dict, List, Optional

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
)
from app.models.orm import MetabolicEventRecord, TelemetryRecord
from app.simulator.metabolic_simulator import compute_scheduled_basal_rates_u_hr
from app.utils.logging import setup_logger

logger = setup_logger("physion.ml.inference")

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


def _compute_logged_novorapid_and_carbs_at(
    ts_utc, events: List[MetabolicEventRecord]
) -> tuple[float, float]:
    """Reconstructs real NovoRapid IOB (U) and Hovorka carb appearance (g/min) from logged events."""
    novo_iob = 0.0
    carb_g_min = 0.0
    tau_novo = 55.0

    for ev in events:
        ev_ts = ev.timestamp.replace(tzinfo=timezone.utc) if ev.timestamp.tzinfo is None else ev.timestamp.astimezone(timezone.utc)
        dt_min = (ts_utc - ev_ts).total_seconds() / 60.0
        if dt_min < 0 or dt_min > 360:
            continue

        # Meal carbs appearance: two-compartment impulse response (t / tau^2) * exp(-t / tau)
        if ev.carbs_g and ev.carbs_g > 0:
            tau_c = 26.0 if ev.glycemic_index_class == "HIGH_GI" else (65.0 if ev.glycemic_index_class == "LOW_GI" else 42.0)
            carb_g_min += float(ev.carbs_g) * (dt_min / (tau_c * tau_c)) * math.exp(-dt_min / tau_c)

        # NovoRapid IOB remaining in 2-compartment chain: Dose * (1 + t/tau) * exp(-t/tau)
        if ev.insulin_units and ev.insulin_units > 0:
            brand = (ev.insulin_brand or "").upper()
            kind = (ev.insulin_kind or "").upper()
            if brand == "NOVORAPID" or (not brand and kind == "RAPID"):
                novo_iob += float(ev.insulin_units) * (1.0 + dt_min / tau_novo) * math.exp(-dt_min / tau_novo)

    return round(novo_iob, 3), round(carb_g_min, 4)


class PhysionGNNInferenceEngine:
    def __init__(self, model_path: str = "data/exports/physion_gnn_baseline.pth"):
        self.model_path = model_path
        self.model = PhysionSTGNN()
        self._loaded_mtime: Optional[float] = None
        self._reload_if_needed()

    def _reload_if_needed(self) -> None:
        if os.path.exists(self.model_path):
            mtime = os.path.getmtime(self.model_path)
            if mtime != self._loaded_mtime:
                try:
                    ckpt = torch.load(self.model_path, map_location="cpu", weights_only=True)
                    state_dict = (
                        ckpt["model_state_dict"]
                        if isinstance(ckpt, dict) and "model_state_dict" in ckpt
                        else ckpt
                    )
                    self.model.load_state_dict(state_dict)
                    self.model.eval()
                    self._loaded_mtime = mtime
                    logger.info(f"Loaded 8-Node PhysionSTGNN v3.0 weights from {self.model_path}")
                except RuntimeError as exc:
                    logger.warning(
                        f"Checkpoint mismatch on {self.model_path} ({exc}); run `python scripts/train_gnn.py`."
                    )

    @staticmethod
    def _resample_8_nodes_to_1min_grid(
        db: Session,
        tenant_id: str = "DEMO-ORG",
        seq_len_minutes: int = SEQ_LEN_MINUTES,
        prefer_real_cgm: bool = True,
    ) -> List[Dict[str, dict]]:
        base_q = db.query(TelemetryRecord).filter(
            TelemetryRecord.tenant_id == tenant_id,
            TelemetryRecord.node_id == "NODE-01",
        )
        anchor_rec = None
        if prefer_real_cgm:
            anchor_rec = (
                base_q.filter(TelemetryRecord.data_origin.in_(["PHYSICAL", "HISTORICAL_IMPORT"]))
                .order_by(desc(TelemetryRecord.timestamp), desc(TelemetryRecord.id))
                .first()
            )
        cgm_only_real = anchor_rec is not None
        if anchor_rec is None:
            anchor_rec = base_q.order_by(desc(TelemetryRecord.timestamp), desc(TelemetryRecord.id)).first()
        if anchor_rec is None:
            return []

        t_end = anchor_rec.timestamp
        t_end = t_end.replace(tzinfo=timezone.utc) if t_end.tzinfo is None else t_end.astimezone(timezone.utc)
        t_end_floor = t_end.replace(second=0, microsecond=0)
        t_query_start = t_end_floor - timedelta(minutes=max(90, seq_len_minutes * 3))
        grid_index = pd.date_range(end=t_end_floor, periods=seq_len_minutes, freq="1min", tz="UTC")

        # Load recent logged meals & insulin doses from metabolic_events (last 48h)
        recent_events = (
            db.query(MetabolicEventRecord)
            .filter(
                MetabolicEventRecord.tenant_id == tenant_id,
                MetabolicEventRecord.timestamp >= (t_end_floor - timedelta(hours=48)),
            )
            .all()
        )
        manual_basals = [
            (
                ev.timestamp.replace(tzinfo=timezone.utc) if ev.timestamp.tzinfo is None else ev.timestamp.astimezone(timezone.utc),
                (ev.insulin_brand or "").upper(),
                float(ev.insulin_units),
            )
            for ev in recent_events
            if ev.insulin_brand in ("TOUJEO", "LEVEMIR") and ev.insulin_units
        ]

        per_node_dfs: Dict[str, pd.DataFrame] = {}
        for nid in PHYSION_NODE_ORDER:
            nq = db.query(TelemetryRecord).filter(
                TelemetryRecord.tenant_id == tenant_id,
                TelemetryRecord.node_id == nid,
                TelemetryRecord.timestamp >= t_query_start,
            )
            if nid == "NODE-01" and cgm_only_real:
                nq = nq.filter(TelemetryRecord.data_origin.in_(["PHYSICAL", "HISTORICAL_IMPORT"]))

            rows = nq.order_by(TelemetryRecord.timestamp.asc(), TelemetryRecord.id.asc()).all()
            if not rows:
                continue

            records = []
            for r in rows:
                ts = r.timestamp
                ts = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
                rec_dict = {"ts": ts.replace(second=0, microsecond=0)}
                for f_name in NUMERIC_NODE_FIELDS:
                    rec_dict[f_name] = getattr(r, f_name)
                records.append(rec_dict)

            ndf = pd.DataFrame(records).groupby("ts", as_index=True).last()
            combined_idx = ndf.index.union(grid_index).sort_values()
            ndf = ndf.reindex(combined_idx).apply(pd.to_numeric, errors="coerce")
            ndf = ndf.interpolate(method="time", limit=30).ffill().bfill()
            ndf = ndf.reindex(grid_index)

            if nid == "NODE-01" and ndf["glucose_mmol"].notna().any():
                derived_roc = ndf["glucose_mmol"].diff().rolling(3, min_periods=1).mean().fillna(0.0)
                ndf["rate_of_change_mmol_min"] = ndf["rate_of_change_mmol_min"].fillna(derived_roc)
                zero_mask = ndf["rate_of_change_mmol_min"].abs() < 1e-6
                ndf.loc[zero_mask, "rate_of_change_mmol_min"] = derived_roc[zero_mask]

            per_node_dfs[nid] = ndf

        frames: List[Dict[str, dict]] = []
        for ts_step in grid_index:
            py_dt = ts_step.to_pydatetime()
            toujeo_r, levemir_r = compute_scheduled_basal_rates_u_hr(
                py_dt,
                toujeo_daily_u=settings.TOUJEO_DAILY_UNITS,
                levemir_daily_u=settings.LEVEMIR_DAILY_UNITS,
                schedule_hour_aest=settings.BASAL_SCHEDULE_HOUR_AEST,
                schedule_min_aest=settings.BASAL_SCHEDULE_MINUTE_AEST,
                extra_doses=manual_basals,
            )
            ev_novo, ev_carb = _compute_logged_novorapid_and_carbs_at(py_dt, recent_events)

            frame: Dict[str, dict] = {}
            for nid in PHYSION_NODE_ORDER:
                if nid in per_node_dfs:
                    row_s = per_node_dfs[nid].loc[ts_step]
                    nd_dict = {
                        col: (None if pd.isna(row_s[col]) else float(row_s[col]))
                        for col in NUMERIC_NODE_FIELDS
                    }
                else:
                    nd_dict = {col: None for col in NUMERIC_NODE_FIELDS}

                # Overlay deterministic PK & logged events whenever DB columns are empty/zero
                if nid == "NODE-03" and (not nd_dict.get("carb_absorption_g_min")) and ev_carb > 0:
                    nd_dict["carb_absorption_g_min"] = ev_carb
                elif nid == "NODE-04" and (not nd_dict.get("novorapid_iob_u")) and ev_novo > 0:
                    nd_dict["novorapid_iob_u"] = ev_novo
                elif nid == "NODE-05" and nd_dict.get("toujeo_basal_u_hr") is None:
                    nd_dict["toujeo_basal_u_hr"] = toujeo_r
                elif nid == "NODE-06" and nd_dict.get("levemir_basal_u_hr") is None:
                    nd_dict["levemir_basal_u_hr"] = levemir_r
                frame[nid] = nd_dict
            frames.append(frame)
        return frames

    def predict(
        self,
        db: Session,
        tenant_id: str = "DEMO-ORG",
        prefer_real_cgm: bool = True,
    ) -> dict:
        self._reload_if_needed()
        frames = self._resample_8_nodes_to_1min_grid(
            db, tenant_id=tenant_id, seq_len_minutes=SEQ_LEN_MINUTES, prefer_real_cgm=prefer_real_cgm
        )
        if not frames:
            return {"status": "no_telemetry", "reason": "No physiological frames in database."}

        latest = frames[-1]
        curr_g = float(
            (latest.get("NODE-01") or {}).get("kalman_glucose_mmol")
            or (latest.get("NODE-01") or {}).get("glucose_mmol")
            or 5.5
        )
        x_seq = build_spatiotemporal_sequence_tensor(frames, seq_len=SEQ_LEN_MINUTES)
        overrides = compute_dynamic_edge_overrides(latest)
        _, edge_index, edge_weight = build_static_pyg_topology(overrides)

        self.model.eval()
        with torch.no_grad():
            logits, q_mmol = self.model(x_seq, edge_index, edge_weight, current_glucose_mmol=curr_g)
            probs = torch.softmax(logits[0], dim=-1)

        pred_idx = int(probs.argmax().item())
        pred_class = PHYSION_STATE_CLASSES[pred_idx]
        class_probs = {
            cls_name: round(float(probs[i].item()) * 100.0, 2)
            for i, cls_name in enumerate(PHYSION_STATE_CLASSES)
        }

        forecasts = {}
        for h_idx, horizon_min in enumerate(FORECAST_HORIZONS_MIN):
            forecasts[f"{horizon_min}m"] = {
                "p10_mmol": round(float(q_mmol[0, h_idx, 0].item()), 2),
                "p50_mmol": round(float(q_mmol[0, h_idx, 1].item()), 2),
                "p90_mmol": round(float(q_mmol[0, h_idx, 2].item()), 2),
            }

        node_idx_map = {nid: i for i, nid in enumerate(PHYSION_NODE_ORDER)}
        recent_tail = x_seq[-15:]
        attributions = []
        for edge, w_val in zip(CANONICAL_CAUSAL_EDGES, edge_weight.tolist()):
            s_idx = node_idx_map[edge.source]
            temporal_energy = float(
                (recent_tail[:, s_idx, 0].abs().mean() + 0.5 * recent_tail[:, s_idx, 1].abs().mean()).item()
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

        return {
            "status": "online" if self._loaded_mtime is not None else "untrained_weights",
            "model_version": "PhysionSTGNN-v3.0-8Node-3Ins-Fitbit",
            "sequence_shape": list(x_seq.shape),
            "current_glucose_mmol": round(curr_g, 2),
            "predicted_state": pred_class,
            "confidence_pct": class_probs[pred_class],
            "class_probabilities_pct": class_probs,
            "horizon_forecasts_mmol": forecasts,
            "top_causal_edges": attributions[:4],
        }