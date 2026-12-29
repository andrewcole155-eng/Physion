# app/ml/forecast_audit.py
"""
Out-of-Sample STGNN Forecast Audit Ledger, Keyless Brisbane BOM Thermal Perfusion Cache (NODE-12),
PostgreSQL Composite Indexing & Zstd Apache Parquet Cold-Tier Archiver.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.utils.logging import setup_logger

logger = setup_logger("physion.ml.forecast_audit")

# Mango Hill / North Brisbane coordinates for keyless Open-Meteo BOM ACCESS-G model
BRISBANE_LAT = -27.2408
BRISBANE_LON = 153.0281
_THERMAL_MEM_CACHE: Dict[str, Any] = {"fetched_epoch": 0.0, "data": None}


def ensure_audit_schema_and_pg_indexes(db: Session) -> None:
    """Creates the lightweight forecast_audit_ledger table and composite telemetry index idempotently."""
    ddl_statements = [
        """
        CREATE TABLE IF NOT EXISTS forecast_audit_ledger (
            id SERIAL PRIMARY KEY,
            tenant_id VARCHAR(64) NOT NULL,
            issued_at_utc TIMESTAMP WITH TIME ZONE NOT NULL,
            horizon_min INTEGER NOT NULL,
            target_at_utc TIMESTAMP WITH TIME ZONE NOT NULL,
            anchor_glucose_mmol DOUBLE PRECISION NOT NULL,
            p10_mmol DOUBLE PRECISION NOT NULL,
            p50_mmol DOUBLE PRECISION NOT NULL,
            p90_mmol DOUBLE PRECISION NOT NULL,
            predicted_state VARCHAR(64),
            confidence_pct DOUBLE PRECISION,
            model_version VARCHAR(96),
            ambient_temp_c DOUBLE PRECISION,
            actual_glucose_mmol DOUBLE PRECISION,
            abs_error_mmol DOUBLE PRECISION,
            inside_80_band BOOLEAN,
            reconciled_at_utc TIMESTAMP WITH TIME ZONE
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS ix_forecast_audit_lookup
        ON forecast_audit_ledger (tenant_id, horizon_min, target_at_utc DESC);
        """,
        """
        CREATE INDEX IF NOT EXISTS ix_telemetry_tenant_node_ts_desc
        ON telemetry_records (tenant_id, node_id, timestamp DESC);
        """,
        "ALTER TABLE forecast_audit_ledger ADD COLUMN IF NOT EXISTS kinematic_p50_mmol DOUBLE PRECISION;",
        "ALTER TABLE forecast_audit_ledger ADD COLUMN IF NOT EXISTS persist_abs_error_mmol DOUBLE PRECISION;",
        "ALTER TABLE forecast_audit_ledger ADD COLUMN IF NOT EXISTS kinematic_abs_error_mmol DOUBLE PRECISION;",
        """
        UPDATE forecast_audit_ledger
        SET persist_abs_error_mmol = ROUND(CAST(ABS(actual_glucose_mmol - anchor_glucose_mmol) AS NUMERIC), 3)
        WHERE actual_glucose_mmol IS NOT NULL AND persist_abs_error_mmol IS NULL;
        """,
    ]
    for stmt in ddl_statements:
        try:
            db.execute(text(stmt))
            db.commit()
        except Exception:
            db.rollback()


def fetch_brisbane_thermal_context(ttl_seconds: int = 1800) -> Dict[str, Any]:
    """
    Polls keyless Open-Meteo BOM ACCESS-G weather for Brisbane / Mango Hill once every 30 minutes.
    Computes a bounded cutaneous vasodilation factor [0.85 .. 1.28] modulating subcutaneous NovoRapid kinetics.
    """
    now_ep = time.time()
    if _THERMAL_MEM_CACHE["data"] is not None and (now_ep - _THERMAL_MEM_CACHE["fetched_epoch"]) < ttl_seconds:
        return dict(_THERMAL_MEM_CACHE["data"])

    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={BRISBANE_LAT}&longitude={BRISBANE_LON}"
        "&current=temperature_2m,apparent_temperature,relative_humidity_2m"
        "&timezone=Australia%2FBrisbane"
    )
    payload = {
        "temp_c": 24.0,
        "apparent_temp_c": 24.5,
        "humidity_pct": 60.0,
        "vasodilation_factor": 1.00,
        "source": "FALLBACK_BASELINE",
    }
    try:
        with urlopen(url, timeout=2.5) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        curr = raw.get("current") or {}
        t_c = float(curr.get("temperature_2m", 24.0))
        app_c = float(curr.get("apparent_temperature", t_c))
        rh = float(curr.get("relative_humidity_2m", 60.0))
        # Above 25C apparent temp, cutaneous perfusion accelerates subcut insulin absorption gently
        vaso = float(np.clip(1.0 + (app_c - 24.0) * 0.018, 0.88, 1.28))
        payload = {
            "temp_c": round(t_c, 1),
            "apparent_temp_c": round(app_c, 1),
            "humidity_pct": round(rh, 0),
            "vasodilation_factor": round(vaso, 3),
            "source": "OPEN_METEO_BOM_ACCESS_G",
        }
    except Exception:
        pass

    _THERMAL_MEM_CACHE["fetched_epoch"] = now_ep
    _THERMAL_MEM_CACHE["data"] = payload
    return dict(payload)


def record_and_reconcile_stgnn_forecasts(
    db: Session,
    tenant_id: str,
    issued_at_utc: datetime,
    curr_g: float,
    forecasts: Dict[str, Dict[str, float]],
    pred_state: str,
    conf_pct: float,
    model_version: str,
    ambient_temp_c: Optional[float] = None,
) -> None:
    """
    1. Logs new +15m/+30m/+60m predictions (throttled to at most once every 4 minutes per horizon).
    2. Reconciles matured historical predictions against physical NODE-01 CGM readings (+/- 4 min tolerance).
    """
    ensure_audit_schema_and_pg_indexes(db)
    issued_utc = issued_at_utc.astimezone(timezone.utc) if issued_at_utc.tzinfo else issued_at_utc.replace(tzinfo=timezone.utc)

    try:
        # Step 1: Throttle duplicate logging inside 4-minute windows
        recent_cnt = db.execute(
            text(
                """
                SELECT COUNT(*) FROM forecast_audit_ledger
                WHERE tenant_id = :tid AND issued_at_utc >= :cutoff
                """
            ),
            {"tid": tenant_id, "cutoff": issued_utc - timedelta(minutes=4)},
        ).scalar()

        if not recent_cnt:
            for h_min in (15, 30, 60):
                f_h = forecasts.get(f"{h_min}m")
                if not isinstance(f_h, dict):
                    continue
                p10 = float(f_h.get("p10_mmol", curr_g))
                p50 = float(f_h.get("p50_mmol", curr_g))
                p90 = float(f_h.get("p90_mmol", curr_g))
                kin_p50 = float(f_h["kinematic_p50_mmol"]) if f_h.get("kinematic_p50_mmol") is not None else None
                db.execute(
                    text(
                        """
                        INSERT INTO forecast_audit_ledger (
                            tenant_id, issued_at_utc, horizon_min, target_at_utc,
                            anchor_glucose_mmol, p10_mmol, p50_mmol, p90_mmol, kinematic_p50_mmol,
                            predicted_state, confidence_pct, model_version, ambient_temp_c
                        ) VALUES (
                            :tid, :issued, :h, :target,
                            :cg, :p10, :p50, :p90, :kp50,
                            :st, :conf, :mv, :amb
                        )
                        """
                    ),
                    {
                        "tid": tenant_id,
                        "issued": issued_utc,
                        "h": h_min,
                        "target": issued_utc + timedelta(minutes=h_min),
                        "cg": curr_g,
                        "p10": p10,
                        "p50": p50,
                        "p90": p90,
                        "kp50": kin_p50,
                        "st": pred_state,
                        "conf": conf_pct,
                        "mv": model_version,
                        "amb": ambient_temp_c,
                    },
                )
            db.commit()

        # Step 2: Reconcile matured rows whose target_at_utc has passed
        pending = db.execute(
            text(
                """
                SELECT id, target_at_utc, p10_mmol, p50_mmol, p90_mmol, anchor_glucose_mmol, kinematic_p50_mmol
                FROM forecast_audit_ledger
                WHERE tenant_id = :tid
                  AND actual_glucose_mmol IS NULL
                  AND target_at_utc <= :now_u
                ORDER BY target_at_utc DESC
                LIMIT 60
                """
            ),
            {"tid": tenant_id, "now_u": datetime.now(timezone.utc)},
        ).fetchall()

        for row in pending:
            t_target = row[1]
            if t_target.tzinfo is None:
                t_target = t_target.replace(tzinfo=timezone.utc)
            match = db.execute(
                text(
                    """
                    SELECT glucose_mmol FROM telemetry_records
                    WHERE tenant_id = :tid
                      AND node_id = 'NODE-01'
                      AND data_origin IN ('PHYSICAL', 'HISTORICAL_IMPORT')
                      AND glucose_mmol IS NOT NULL
                      AND (timestamp AT TIME ZONE 'UTC') BETWEEN (:t_lo AT TIME ZONE 'UTC') AND (:t_hi AT TIME ZONE 'UTC')
                    ORDER BY ABS(EXTRACT(EPOCH FROM ((timestamp AT TIME ZONE 'UTC') - (:t_mid AT TIME ZONE 'UTC')))) ASC
                    LIMIT 1
                    """
                ),
                {
                    "tid": tenant_id,
                    "t_lo": (t_target - timedelta(minutes=4)).replace(tzinfo=None),
                    "t_hi": (t_target + timedelta(minutes=4)).replace(tzinfo=None),
                    "t_mid": t_target.replace(tzinfo=None),
                },
            ).fetchone()
            if match and match[0] is not None:
                act_g = float(match[0])
                err = abs(act_g - float(row[3]))
                p_err = abs(act_g - float(row[5])) if row[5] is not None else None
                k_err = abs(act_g - float(row[6])) if row[6] is not None else None
                in_band = bool(float(row[2]) <= act_g <= float(row[4]))
                db.execute(
                    text(
                        """
                        UPDATE forecast_audit_ledger
                        SET actual_glucose_mmol = :act,
                            abs_error_mmol = :err,
                            persist_abs_error_mmol = :perr,
                            kinematic_abs_error_mmol = :kerr,
                            inside_80_band = :ib,
                            reconciled_at_utc = :now_u
                        WHERE id = :rid
                        """
                    ),
                    {
                        "act": act_g,
                        "err": round(err, 3),
                        "perr": round(p_err, 3) if p_err is not None else None,
                        "kerr": round(k_err, 3) if k_err is not None else None,
                        "ib": in_band,
                        "now_u": datetime.now(timezone.utc),
                        "rid": row[0],
                    },
                )
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.debug(f"Forecast ledger update skipped: {exc}")


def get_forecast_audit_summary(
    db: Session,
    tenant_id: str = "DEMO-ORG",
    days: int = 14,
    model_version: Optional[str] = None,
) -> Dict[int, Dict[str, Any]]:
    """Returns empirical out-of-sample MAE, baseline skill scores, and p10-p90 coverage across +15m, +30m, +60m."""
    ensure_audit_schema_and_pg_indexes(db)
    out: Dict[int, Dict[str, Any]] = {}
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    mv_clause = "AND model_version = :mv" if model_version else ""
    params: Dict[str, Any] = {"tid": tenant_id, "cutoff": cutoff}
    if model_version:
        params["mv"] = model_version
    try:
        rows = db.execute(
            text(
                f"""
                SELECT horizon_min,
                       COUNT(*) AS n_eval,
                       AVG(abs_error_mmol) AS mae,
                       AVG(CASE WHEN inside_80_band THEN 1.0 ELSE 0.0 END) * 100.0 AS cov_pct,
                       AVG(persist_abs_error_mmol) AS persist_mae,
                       AVG(kinematic_abs_error_mmol) AS kinematic_mae,
                       AVG(p50_mmol - actual_glucose_mmol) AS bias_mmol
                FROM forecast_audit_ledger
                WHERE tenant_id = :tid
                  AND actual_glucose_mmol IS NOT NULL
                  AND target_at_utc >= :cutoff
                  {mv_clause}
                GROUP BY horizon_min
                """
            ),
            params,
        ).fetchall()
        for r in rows:
            mae_v = float(r[2] or 0.0)
            per_v = float(r[4]) if r[4] is not None else None
            kin_v = float(r[5]) if r[5] is not None else None
            bias_v = float(r[6] or 0.0)
            skill_per = round((1.0 - mae_v / per_v) * 100.0, 1) if (per_v and per_v > 1e-6) else None
            skill_kin = round((1.0 - mae_v / kin_v) * 100.0, 1) if (kin_v and kin_v > 1e-6) else None
            out[int(r[0])] = {
                "n": int(r[1] or 0),
                "mae_mmol": round(mae_v, 3),
                "cov80_pct": round(float(r[3] or 0.0), 1),
                "bias_mmol": round(bias_v, 3),
                "persist_mae_mmol": round(per_v, 3) if per_v is not None else None,
                "kinematic_mae_mmol": round(kin_v, 3) if kin_v is not None else None,
                "skill_vs_persist_pct": skill_per,
                "skill_vs_kinematic_pct": skill_kin,
            }
    except Exception:
        db.rollback()
    return out


def export_zstd_parquet_cold_archive(
    cgm_df: pd.DataFrame,
    tenant_id: str = "DEMO-ORG",
    archive_dir: str = "data/archives/parquet",
) -> Optional[str]:
    """Exports real CGM telemetry to Zstd-compressed Apache Parquet partitioned by year-month."""
    if cgm_df is None or cgm_df.empty:
        return None
    out_dir = Path(archive_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y_%m")
    out_file = out_dir / f"physion_cgm_{tenant_id.lower()}_{stamp}.parquet"
    cgm_df.to_parquet(out_file, engine="pyarrow", compression="zstd", index=False)
    return str(out_file)