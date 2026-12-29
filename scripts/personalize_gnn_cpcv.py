# scripts/personalize_gnn_cpcv.py
"""
Fast Pre-Encoded & Mini-Batched Combinatorial Purged Cross-Validation (CPCV) Personalizer
for PhysionSTGNN v4.1 (90-Minute Embargo Buffer + Canary Gate).
Pre-computes frozen TCN+GCN spatial representations once under torch.no_grad() and fine-tunes
the Node-GRU + Quantile Forecast Head in vectorized mini-batches (B=64) in ~5-12 seconds on CPU.
"""
from __future__ import annotations

import math
import os
import shutil
import sys
import time

# Must be set BEFORE importing numpy/torch so container OMP=1 doesn't throttle multi-core BLAS
CPU_THREADS = str(max(2, min(8, (os.cpu_count() or 4))))
os.environ["OMP_NUM_THREADS"] = CPU_THREADS
os.environ["MKL_NUM_THREADS"] = CPU_THREADS
os.environ["OPENBLAS_NUM_THREADS"] = CPU_THREADS

from datetime import timedelta, timezone
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

torch.set_num_threads(int(CPU_THREADS))

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config.settings import settings
from app.database.sqlite import SessionLocal
from app.graph.physiology_topology import build_static_pyg_topology, compute_dynamic_edge_overrides
from app.ml.physion_gnn import (
    FORECAST_HORIZONS_MIN,
    QUANTILES,
    SEQ_LEN_MINUTES,
    PhysionSTGNN,
    build_spatiotemporal_sequence_tensor,
    enrich_frames_with_grounded_physics_nodes,
    pinball_quantile_loss,
)
from app.ml.physion_inference import _compute_logged_novorapid_and_carbs_at
from app.models.orm import MetabolicEventRecord, TelemetryRecord
from app.simulator.metabolic_simulator import compute_scheduled_basal_rates_u_hr
from app.utils.logging import setup_logger

logger = setup_logger("physion.ml.cpcv_personalize")

EMBARGO_MINUTES = 90
MIN_REAL_WINDOWS_REQUIRED = 80


def estimate_personal_novorapid_tau(cgm_1m: pd.Series, events: List[MetabolicEventRecord]) -> float:
    """
    Estimates personal subcutaneous NovoRapid peak-action time-constant tau_novo in [40 .. 76 min].
    Prefers standalone/low-carb boluses ( minimal meal confounding ) when >=3 exist, else uses all boluses >=1.5U.
    """
    boluses = [
        ev for ev in events
        if (ev.insulin_units and float(ev.insulin_units) >= 1.5)
        and str(ev.insulin_brand or ev.insulin_kind or "").upper() in ("NOVORAPID", "RAPID")
    ]
    if len(boluses) < 3:
        return 55.0

    # Prefer boluses without large concurrent carbs within +/- 20 min so meal climbs don't delay apparent peak drop
    meal_times = [
        (ev.timestamp.replace(tzinfo=timezone.utc) if ev.timestamp.tzinfo is None else ev.timestamp.astimezone(timezone.utc))
        for ev in events
        if ev.carbs_g and float(ev.carbs_g) >= 20.0 and ev.timestamp is not None
    ]
    clean_boluses = []
    for b in boluses:
        bt = b.timestamp.replace(tzinfo=timezone.utc) if b.timestamp.tzinfo is None else b.timestamp.astimezone(timezone.utc)
        if not any(abs((bt - mt).total_seconds()) <= 1200.0 for mt in meal_times):
            clean_boluses.append(b)

    eval_set = clean_boluses if len(clean_boluses) >= 3 else boluses

    peak_drop_mins = []
    for ev in eval_set:
        t0 = ev.timestamp.replace(tzinfo=timezone.utc) if ev.timestamp.tzinfo is None else ev.timestamp.astimezone(timezone.utc)
        t_slice = cgm_1m.loc[t0 + timedelta(minutes=20) : t0 + timedelta(minutes=115)].dropna()
        if len(t_slice) < 35:
            continue
        roc = t_slice.diff().rolling(7, min_periods=3).mean().dropna()
        if roc.empty or float(roc.min()) >= -0.01:
            continue
        peak_drop_mins.append((roc.idxmin() - t0).total_seconds() / 60.0)

    if len(peak_drop_mins) < 3:
        return 55.0
    return float(np.clip(round(float(np.median(peak_drop_mins)), 1), 40.0, 76.0))


def build_real_physical_windows(tenant_id: str = "DEMO-ORG", stride_min: int = 15) -> Tuple[List[dict], float]:
    """Extracts contiguous 90-minute physical CGM + PK windows ([t-29m..t] input -> [t+15, t+30, t+60] targets)."""
    with SessionLocal() as db:
        rows = (
            db.query(TelemetryRecord)
            .filter(
                TelemetryRecord.tenant_id == tenant_id,
                TelemetryRecord.node_id == "NODE-01",
                TelemetryRecord.data_origin.in_(["PHYSICAL", "HISTORICAL_IMPORT"]),
                TelemetryRecord.glucose_mmol.isnot(None),
            )
            .order_by(TelemetryRecord.timestamp.asc())
            .all()
        )
        events = db.query(MetabolicEventRecord).filter(MetabolicEventRecord.tenant_id == tenant_id).all()

    if len(rows) < 300:
        return [], 55.0

    recs = [
        {
            "ts": (
                r.timestamp.replace(tzinfo=timezone.utc)
                if r.timestamp.tzinfo is None
                else r.timestamp.astimezone(timezone.utc)
            ).replace(second=0, microsecond=0),
            "g": float(r.glucose_mmol),
            "wear_h": float(r.elapsed_wear_hours or 72.0),
        }
        for r in rows
    ]
    df = pd.DataFrame(recs).groupby("ts", as_index=True).last().sort_index()
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="1min", tz="UTC")
    # Strictly causal forward-fill up to 5 minutes (zero bidirectional interpolation across future targets)
    s_g = df["g"].reindex(full_idx).ffill(limit=5)
    s_w = df["wear_h"].reindex(full_idx).ffill(limit=60).fillna(72.0)

    tau_hat = estimate_personal_novorapid_tau(s_g, events)
    roc_s = s_g.diff().rolling(3, min_periods=1).mean().fillna(0.0)
    aest_tz = timezone(timedelta(hours=10))
    _, static_ei, static_ew = build_static_pyg_topology(None)

    windows: List[dict] = []
    timestamps = full_idx.to_list()
    g_np = s_g.to_numpy(dtype=float)
    roc_np = roc_s.to_numpy(dtype=float)
    w_np = s_w.to_numpy(dtype=float)

    for idx in range(SEQ_LEN_MINUTES, len(timestamps) - 61, stride_min):
        in_g = g_np[idx - (SEQ_LEN_MINUTES - 1) : idx + 1]
        t_targets = [g_np[idx + 15], g_np[idx + 30], g_np[idx + 60]]
        if np.isnan(in_g).any() or any(np.isnan(v) for v in t_targets):
            continue

        raw_frames: List[Dict[str, dict]] = []
        for t_i in range(idx - (SEQ_LEN_MINUTES - 1), idx + 1):
            ts_u = timestamps[t_i].to_pydatetime()
            aest_dt = ts_u.astimezone(aest_tz)
            hr_dec = aest_dt.hour + aest_dt.minute / 60.0
            rad = (2.0 * math.pi * hr_dec) / 24.0
            c_sin, c_cos = math.sin(rad), math.cos(rad)
            dawn_prior = 0.15 + 0.85 * math.exp(-((hr_dec - 6.0) ** 2) / 6.5)

            nv, cv = _compute_logged_novorapid_and_carbs_at(ts_u, events)
            tr, lr = compute_scheduled_basal_rates_u_hr(
                ts_u,
                toujeo_daily_u=settings.TOUJEO_DAILY_UNITS,
                levemir_daily_u=settings.LEVEMIR_DAILY_UNITS,
            )
            raw_frames.append(
                {
                    "NODE-01": {
                        "glucose_mmol": float(g_np[t_i]),
                        "rate_of_change_mmol_min": float(roc_np[t_i]),
                        "elapsed_wear_hours": float(w_np[t_i]),
                    },
                    "NODE-03": {"carb_absorption_g_min": cv},
                    "NODE-04": {"novorapid_iob_u": nv},
                    "NODE-05": {"toujeo_basal_u_hr": tr},
                    "NODE-06": {"levemir_basal_u_hr": lr},
                    "NODE-07": {},
                    "NODE-08": {
                        "circadian_sin": c_sin,
                        "circadian_cos": c_cos,
                        "cortisol_stress_index": dawn_prior,
                    },
                }
            )

        frames = enrich_frames_with_grounded_physics_nodes(raw_frames)
        x_seq = build_spatiotemporal_sequence_tensor(frames, seq_len=SEQ_LEN_MINUTES)
        curr_g = float(g_np[idx])
        roc_10 = float((g_np[idx] - g_np[idx - 10]) / 10.0)
        y_hor = torch.tensor([float(t_targets[0]), float(t_targets[1]), float(t_targets[2])], dtype=torch.float)

        windows.append(
            {
                "anchor_utc": timestamps[idx],
                "x_seq": x_seq,
                "ei": static_ei,
                "ew": static_ew,
                "curr_g": curr_g,
                "roc_10": roc_10,
                "y_hor": y_hor,
            }
        )
    return windows, tau_hat


@torch.no_grad()
def _precompute_frozen_spatial_sequences(
    base_model: PhysionSTGNN,
    windows: List[dict],
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Runs frozen TCN1 -> GCN1 -> SpatialNorm1 -> TCN2 -> GCN2 -> SpatialNorm2 ONCE in vectorized chunks
    for all windows, returning `h_spatial_all` of shape [W, N=11, T=30, H=32], `curr_g_all` [W], `y_hor_all` [W, 3].
    """
    base_model.eval()
    h_dim = base_model.hidden_dim
    h_chunks = []

    for start in range(0, len(windows), chunk_size):
        batch = windows[start : start + chunk_size]
        bsz = len(batch)
        t_steps, n_nodes, n_feat = batch[0]["x_seq"].shape

        x_stack = torch.stack([w["x_seq"] for w in batch], dim=0)  # [B, T, N, F]
        x_bntf = x_stack.permute(0, 2, 1, 3).reshape(bsz * n_nodes, t_steps, n_feat)

        ei_blocks, ew_blocks = [], []
        for b_i, w in enumerate(batch):
            ei_b, ew_b = base_model._tile_graph_across_time(w["ei"], w["ew"], t_steps, n_nodes)
            ei_blocks.append(ei_b + b_i * (t_steps * n_nodes))
            ew_blocks.append(ew_b)
        big_ei = torch.cat(ei_blocks, dim=1)
        big_ew = torch.cat(ew_blocks, dim=0)

        h_ntc = base_model.tcn1(x_bntf)
        h_btnh = h_ntc.view(bsz, n_nodes, t_steps, h_dim).permute(0, 2, 1, 3).reshape(bsz * t_steps * n_nodes, h_dim)
        g1 = F.gelu(base_model.gcn1(h_btnh, big_ei, edge_weight=big_ew))
        h_ntc = (
            base_model.spatial_norm1(h_btnh + g1)
            .view(bsz, t_steps, n_nodes, h_dim)
            .permute(0, 2, 1, 3)
            .reshape(bsz * n_nodes, t_steps, h_dim)
        )

        h_ntc = base_model.tcn2(h_ntc)
        h_btnh2 = h_ntc.view(bsz, n_nodes, t_steps, h_dim).permute(0, 2, 1, 3).reshape(bsz * t_steps * n_nodes, h_dim)
        g2 = F.gelu(base_model.gcn2(h_btnh2, big_ei, edge_weight=big_ew))
        h_ntc = (
            base_model.spatial_norm2(h_btnh2 + g2)
            .view(bsz, t_steps, n_nodes, h_dim)
            .permute(0, 2, 1, 3)
        )  # [B, N, T, H]
        h_chunks.append(h_ntc)

    h_all = torch.cat(h_chunks, dim=0)
    curr_g_all = torch.tensor([w["curr_g"] for w in windows], dtype=torch.float)
    y_hor_all = torch.stack([w["y_hor"] for w in windows], dim=0)
    return h_all, curr_g_all, y_hor_all


def _gru_forecast_from_precomputed(
    model: PhysionSTGNN,
    h_bnth: torch.Tensor,
    curr_g_b: torch.Tensor,
) -> torch.Tensor:
    """Fast batched pass through trainable Node-GRU + Readout + Quantile Forecast Head -> [B, 3, 3]."""
    bsz, n_nodes, t_steps, h_dim = h_bnth.shape
    _, h_last = model.node_gru(h_bnth.reshape(bsz * n_nodes, t_steps, h_dim))
    h_nodes = h_last.squeeze(0).view(bsz, n_nodes, h_dim)

    readout = torch.cat(
        [
            h_nodes[:, 0],
            h_nodes[:, 1],
            h_nodes[:, 3],
            h_nodes[:, 8],
            h_nodes[:, 9],
            h_nodes[:, 10],
            h_nodes.mean(dim=1),
        ],
        dim=-1,
    )
    raw_deltas = model.forecast_head(readout).view(bsz, len(FORECAST_HORIZONS_MIN), len(QUANTILES))
    p50 = curr_g_b.view(bsz, 1) + raw_deltas[:, :, 1]
    lower_spread = F.softplus(raw_deltas[:, :, 0]) + 0.15
    upper_spread = F.softplus(raw_deltas[:, :, 2]) + 0.15

    p10 = (p50 - lower_spread).clamp(min=1.8, max=28.0)
    p50_c = p50.clamp(min=1.8, max=28.0)
    p90 = (p50 + upper_spread).clamp(min=1.8, max=28.0)
    return torch.stack([p10, p50_c, p90], dim=-1)


def run_cpcv_personalization(
    base_ckpt_path: str = "data/exports/physion_gnn_baseline.pth",
    anchor_ckpt_path: str = "data/exports/physion_gnn_anchor_immutable.pth",
    n_folds: int = 5,
    epochs: int = 16,
    batch_size: int = 64,
) -> dict:
    t0 = time.perf_counter()
    windows, tau_hat = build_real_physical_windows()
    logger.info(
        f"Extracted {len(windows)} causal physical 90m windows in {time.perf_counter() - t0:.1f}s | "
        f"Estimated personal tau_novo ≈ {tau_hat:.1f} min (using {CPU_THREADS} CPU threads)."
    )
    if len(windows) < MIN_REAL_WINDOWS_REQUIRED:
        logger.warning(
            f"Canary Gate Hold: Need >= {MIN_REAL_WINDOWS_REQUIRED} real windows "
            f"(currently {len(windows)}). Holding active production weights."
        )
        return {"status": "insufficient_real_history", "windows": len(windows), "estimated_tau_novo_min": tau_hat}

    # Preserve immutable anchor checkpoint on first run so nightly runs never chase/overfit their own tail
    if not os.path.exists(anchor_ckpt_path):
        pre_backup = "data/exports/pre_audit_backup_20261230/physion_gnn_baseline.pth"
        seed_src = pre_backup if os.path.exists(pre_backup) else base_ckpt_path
        if os.path.exists(seed_src):
            shutil.copy2(seed_src, anchor_ckpt_path)
            logger.info(f"Created immutable anchor checkpoint at {anchor_ckpt_path} from {seed_src}")

    anchor_load_path = anchor_ckpt_path if os.path.exists(anchor_ckpt_path) else base_ckpt_path
    anchor_ckpt = torch.load(anchor_load_path, map_location="cpu", weights_only=False) if os.path.exists(anchor_load_path) else {}
    anchor_sd = anchor_ckpt["model_state_dict"] if isinstance(anchor_ckpt, dict) and "model_state_dict" in anchor_ckpt else anchor_ckpt

    prod_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False) if os.path.exists(base_ckpt_path) else {}
    prod_sd = prod_ckpt["model_state_dict"] if isinstance(prod_ckpt, dict) and "model_state_dict" in prod_ckpt else prod_ckpt

    ref_model = PhysionSTGNN()
    if anchor_sd:
        ref_model.load_state_dict(anchor_sd, strict=False)

    t_enc = time.perf_counter()
    h_all, curr_g_all, y_hor_all = _precompute_frozen_spatial_sequences(ref_model, windows)
    roc10_all = torch.tensor([w["roc_10"] for w in windows], dtype=torch.float)
    logger.info(f"Pre-encoded all {len(windows)} causal spatial sequences in {time.perf_counter() - t_enc:.2f}s.")

    # Also evaluate current active production checkpoint on identical purged folds
    prod_model = PhysionSTGNN()
    if prod_sd:
        prod_model.load_state_dict(prod_sd, strict=False)
    prod_model.eval()

    fold_indices = np.array_split(np.arange(len(windows)), n_folds)
    prod_maes, persist_maes, kin_maes, tuned_maes = [], [], [], []
    oof_nonconf_scores = [[], [], []]  # Per-horizon [15m, 30m, 60m] max(p10 - y, y - p90)
    oof_y_list, oof_q_list, oof_kin_list = [], [], []
    fold_alphas = []

    horizons_f = [float(h) for h in FORECAST_HORIZONS_MIN]

    for f_id in range(n_folds):
        f_t0 = time.perf_counter()
        test_idx = fold_indices[f_id].tolist()
        t_test_start = windows[test_idx[0]]["anchor_utc"]
        t_test_end = windows[test_idx[-1]]["anchor_utc"]

        train_idx = [
            i for i in range(len(windows))
            if (windows[i]["anchor_utc"] < t_test_start - timedelta(minutes=EMBARGO_MINUTES))
            or (windows[i]["anchor_utc"] > t_test_end + timedelta(minutes=EMBARGO_MINUTES))
        ]
        if len(train_idx) < 30 or len(test_idx) < 5:
            continue

        # Fit 3-parameter Damped Kinematic Linear baseline strictly on train_idx
        f_alp = []
        kin_te_cols = []
        for h_i, h_m in enumerate(horizons_f):
            dg_tr = (y_hor_all[train_idx, h_i] - curr_g_all[train_idx]).numpy()
            v_tr = (roc10_all[train_idx] * h_m).numpy()
            a_h = float(np.clip(np.dot(v_tr, dg_tr) / (np.dot(v_tr, v_tr) + 1e-6), 0.0, 1.2))
            f_alp.append(a_h)
            kin_te_cols.append((curr_g_all[test_idx] + a_h * roc10_all[test_idx] * h_m).clamp(1.8, 28.0))
        fold_alphas.append(f_alp)
        kin_te = torch.stack(kin_te_cols, dim=-1)  # [N_te, 3]

        with torch.no_grad():
            q_prod = _gru_forecast_from_precomputed(prod_model, h_all[test_idx], curr_g_all[test_idx])
            p_mae = float((q_prod[:, 1, 1] - y_hor_all[test_idx, 1]).abs().mean().item())
            per_mae = float((curr_g_all[test_idx] - y_hor_all[test_idx, 1]).abs().mean().item())
            k_mae = float((kin_te[:, 1] - y_hor_all[test_idx, 1]).abs().mean().item())
        prod_maes.append(p_mae)
        persist_maes.append(per_mae)
        kin_maes.append(k_mae)

        model = PhysionSTGNN()
        if anchor_sd:
            model.load_state_dict(anchor_sd, strict=False)
        for name, param in model.named_parameters():
            param.requires_grad = any(k in name for k in ("node_gru", "forecast_head"))

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.8e-3, weight_decay=5e-4)
        model.train()
        train_perm = torch.tensor(train_idx, dtype=torch.long)
        for _ in range(epochs):
            shuf = train_perm[torch.randperm(len(train_perm))]
            for b_s in range(0, len(shuf), batch_size):
                b_ids = shuf[b_s : b_s + batch_size]
                opt.zero_grad()
                q_pred = _gru_forecast_from_precomputed(model, h_all[b_ids], curr_g_all[b_ids])
                loss = pinball_quantile_loss(q_pred, y_hor_all[b_ids])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                opt.step()

        model.eval()
        with torch.no_grad():
            q_tuned = _gru_forecast_from_precomputed(model, h_all[test_idx], curr_g_all[test_idx])
            blend_p50_30 = 0.80 * q_tuned[:, 1, 1] + 0.20 * kin_te[:, 1]
            t_mae = float((blend_p50_30 - y_hor_all[test_idx, 1]).abs().mean().item())
            raw_cov = float(
                ((y_hor_all[test_idx, 1] >= q_tuned[:, 1, 0]) & (y_hor_all[test_idx, 1] <= q_tuned[:, 1, 2]))
                .float().mean().item()
            )
            for h_i in range(len(horizons_f)):
                p10_h = q_tuned[:, h_i, 0]
                p50_h = q_tuned[:, h_i, 1]
                p90_h = q_tuned[:, h_i, 2]
                bp50_h = 0.80 * p50_h + 0.20 * kin_te[:, h_i]
                lo_h = bp50_h - (p50_h - p10_h)
                hi_h = bp50_h + (p90_h - p50_h)
                yh = y_hor_all[test_idx, h_i]
                scores_h = torch.maximum(lo_h - yh, yh - hi_h).numpy().tolist()
                oof_nonconf_scores[h_i].extend(scores_h)

            oof_y_list.append(y_hor_all[test_idx])
            oof_q_list.append(q_tuned)
            oof_kin_list.append(kin_te)

        tuned_maes.append(t_mae)
        logger.info(
            f"Fold {f_id + 1}/{n_folds} ({time.perf_counter() - f_t0:.2f}s) | "
            f"30m MAE: ActiveProd={p_mae:.3f} | Persist={per_mae:.3f} | DampedKin={k_mae:.3f} -> Candidate={t_mae:.3f} mmol/L | RawCov80={raw_cov*100:.1f}%"
        )

    # Compute Split Conformal 80% Quantile Offsets across all out-of-fold predictions
    conformal_offsets = []
    for h_i in range(len(horizons_f)):
        sc = np.array(oof_nonconf_scores[h_i], dtype=np.float64)
        n_sc = len(sc)
        q_lvl = min(0.95, math.ceil(0.80 * (n_sc + 1)) / max(1, n_sc))
        off_h = float(np.quantile(sc, q_lvl)) if n_sc > 10 else 0.0
        # Allow modest tightening or widening bounded safely to [-0.25, +2.50] mmol/L
        conformal_offsets.append(round(float(np.clip(off_h, -0.25, 2.50)), 3))

    # Verify post-conformal OOF 80% coverage at 30m
    oof_y = torch.cat(oof_y_list, dim=0)
    oof_q = torch.cat(oof_q_list, dim=0)
    oof_k = torch.cat(oof_kin_list, dim=0)
    bp50_30 = 0.80 * oof_q[:, 1, 1] + 0.20 * oof_k[:, 1]
    cal_lo_30 = (bp50_30 - ((oof_q[:, 1, 1] - oof_q[:, 1, 0]) + conformal_offsets[1])).clamp(1.8, 28.0)
    cal_hi_30 = (bp50_30 + ((oof_q[:, 1, 2] - oof_q[:, 1, 1]) + conformal_offsets[1])).clamp(1.8, 28.0)
    cal_cov_30 = float(((oof_y[:, 1] >= cal_lo_30) & (oof_y[:, 1] <= cal_hi_30)).float().mean().item())

    mean_prod = float(np.mean(prod_maes)) if prod_maes else 99.0
    mean_persist = float(np.mean(persist_maes)) if persist_maes else 99.0
    mean_kin = float(np.mean(kin_maes)) if kin_maes else 99.0
    mean_tuned = float(np.mean(tuned_maes)) if tuned_maes else 99.0
    mean_alphas = [round(float(x), 3) for x in np.mean(np.array(fold_alphas), axis=0)] if fold_alphas else [0.345, 0.285, 0.165]

    logger.info(
        f"5-Fold Purged CPCV Summary ({time.perf_counter() - t0:.1f}s) | "
        f"30m MAE: ActiveProd={mean_prod:.3f} | Persist={mean_persist:.3f} | DampedKin={mean_kin:.3f} | Candidate={mean_tuned:.3f} mmol/L | "
        f"Conformal Offsets={conformal_offsets} -> Calibrated 30m 80% Cov={cal_cov_30 * 100:.1f}%"
    )

    # Dual Canary Gate: Candidate must beat Persistence & either beat ActiveProd or repair uncalibrated productioncheckpoint
    was_uncalibrated = not (isinstance(prod_ckpt, dict) and "conformal_q80_offsets_mmol" in prod_ckpt)
    passes_mae = (mean_tuned < mean_persist) and ((mean_tuned <= mean_prod + 0.005) or was_uncalibrated)
    passes_cov = 0.72 <= cal_cov_30 <= 0.90

    if passes_mae and passes_cov:
        # Chronological 85%/15% (90m embargo) early-stopped final fit so we never blindly overfit 100% of windows
        val_cut = int(len(windows) * 0.85)
        t_val_anchor = windows[val_cut]["anchor_utc"]
        tr_final = [i for i in range(val_cut) if windows[i]["anchor_utc"] <= t_val_anchor - timedelta(minutes=EMBARGO_MINUTES)]
        va_final = list(range(val_cut, len(windows)))

        final_model = PhysionSTGNN()
        if anchor_sd:
            final_model.load_state_dict(anchor_sd, strict=False)
        for name, param in final_model.named_parameters():
            param.requires_grad = any(k in name for k in ("node_gru", "forecast_head"))
        opt = torch.optim.AdamW([p for p in final_model.parameters() if p.requires_grad], lr=1.6e-3, weight_decay=5e-4)

        best_val_loss = float("inf")
        best_sd = {k: v.clone() for k, v in final_model.state_dict().items()}
        tr_perm = torch.tensor(tr_final, dtype=torch.long)

        for _ in range(epochs):
            final_model.train()
            shuf = tr_perm[torch.randperm(len(tr_perm))]
            for b_s in range(0, len(shuf), batch_size):
                b_ids = shuf[b_s : b_s + batch_size]
                opt.zero_grad()
                q_pred = _gru_forecast_from_precomputed(final_model, h_all[b_ids], curr_g_all[b_ids])
                loss = pinball_quantile_loss(q_pred, y_hor_all[b_ids])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(final_model.parameters(), max_norm=2.0)
                opt.step()

            if len(va_final) >= 10:
                final_model.eval()
                with torch.no_grad():
                    qv = _gru_forecast_from_precomputed(final_model, h_all[va_final], curr_g_all[va_final])
                    v_loss = float(pinball_quantile_loss(qv, y_hor_all[va_final]).item())
                if not math.isnan(v_loss) and v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_sd = {k: v.clone() for k, v in final_model.state_dict().items()}
            else:
                best_sd = {k: v.clone() for k, v in final_model.state_dict().items()}

        if os.path.exists(base_ckpt_path):
            shutil.copy2(base_ckpt_path, "data/exports/physion_gnn_prev.pth")

        meta = dict(anchor_ckpt) if isinstance(anchor_ckpt, dict) else {}
        meta.update(
            {
                "model_version": "PhysionSTGNN-v4.2-Causal-Conformal",
                "model_state_dict": best_sd,
                "is_calibrated": True,
                "cpcv_prod_mae_30m": round(mean_prod, 3),
                "cpcv_persist_mae_30m": round(mean_persist, 3),
                "cpcv_kinematic_mae_30m": round(mean_kin, 3),
                "cpcv_tuned_mae_30m": round(mean_tuned, 3),
                "cpcv_p10_p90_coverage_30m": round(cal_cov_30, 3),
                "conformal_q80_offsets_mmol": conformal_offsets,
                "kinematic_alphas": mean_alphas,
                "kinematic_blend_weight": 0.20,
                "estimated_personal_tau_novo_min": tau_hat,
            }
        )
        torch.save(meta, base_ckpt_path)
        logger.info(
            f"Dual Canary Gate PASSED -> Promoted PhysionSTGNN-v4.2-Causal-Conformal to {base_ckpt_path} "
            f"(30m MAE={mean_tuned:.3f} vs Persist={mean_persist:.3f}, Calibrated 80% Cov={cal_cov_30*100:.1f}%)!"
        )
        return {
            "status": "promoted_v4_2",
            "prod_mae": mean_prod,
            "persist_mae": mean_persist,
            "kinematic_mae": mean_kin,
            "tuned_mae": mean_tuned,
            "cov80": cal_cov_30,
            "conformal_offsets": conformal_offsets,
            "tau_novo": tau_hat,
        }

    logger.info(
        f"Dual Canary Gate HELD -> Candidate (MAE={mean_tuned:.3f}, Cov80={cal_cov_30*100:.1f}%) "
        f"did not clear ActiveProd ({mean_prod:.3f}) / Persist ({mean_persist:.3f}) gates."
    )
    return {
        "status": "held_production",
        "prod_mae": mean_prod,
        "persist_mae": mean_persist,
        "tuned_mae": mean_tuned,
        "cov80": cal_cov_30,
        "tau_novo": tau_hat,
    }


if __name__ == "__main__":
    run_cpcv_personalization()
