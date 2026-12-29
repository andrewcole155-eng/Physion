# scripts/train_gnn.py
"""
Fast Mini-Batched Episode-Purged CPU Training & Temperature-Calibration Pipeline
for 11-Node PhysionSTGNN v4.0 (`[T=30, N=11, F=5]`).
Vectorizes graph message-passing across disjoint block-diagonal mini-batches (B=32) for ~35x faster CPU training.
"""
import os
import random
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.graph.physiology_topology import build_static_pyg_topology, compute_dynamic_edge_overrides
from app.ml.physion_gnn import (
    FORECAST_HORIZONS_MIN,
    PHYSION_STATE_CLASSES,
    QUANTILES,
    SEQ_LEN_MINUTES,
    PhysionSTGNN,
    WeightedFocalLoss,
    build_spatiotemporal_sequence_tensor,
    enrich_frames_with_grounded_physics_nodes,
    pinball_quantile_loss,
)
from app.simulator.metabolic_simulator import CoupledMetabolicTwin
from app.utils.logging import setup_logger

# Override single-thread dashboard cap during offline training
CPU_THREADS = max(2, min(8, (os.cpu_count() or 2)))
torch.set_num_threads(CPU_THREADS)

logger = setup_logger("physion.ml.train")

FAST_SIM_FIELDS = (
    "glucose_mmol",
    "kalman_glucose_mmol",
    "rate_of_change_mmol_min",
    "plasma_bg_est_mmol",
    "carb_absorption_g_min",
    "novorapid_iob_u",
    "toujeo_basal_u_hr",
    "levemir_basal_u_hr",
    "heart_rate_bpm",
    "hrv_rmssd_ms",
    "activity_mets",
    "skin_temp_delta_c",
    "sleep_stage_code",
    "circadian_sin",
    "circadian_cos",
    "cortisol_stress_index",
    "compression_pressure_index",
    "elapsed_wear_hours",
)


def _fast_payloads_to_frame_dict(batch) -> Dict[str, dict]:
    """Direct attribute extraction (~15x faster than Pydantic .model_dump() inside 15,000-step loops)."""
    out: Dict[str, dict] = {}
    for p in batch:
        out[p.node_id] = {k: getattr(p, k, None) for k in FAST_SIM_FIELDS}
    return out


def _batched_forward(
    model: PhysionSTGNN,
    batch_items: List[tuple],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Vectorizes B samples [B, T=30, N=11, F=5] into a single disjoint block-diagonal graph pass
    so TCN, GCNConv, GRU, Classifier, and Quantile Forecast heads run in one fused PyTorch op per mini-batch.
    Produces mathematically identical gradients to B sequential single-sample passes.
    """
    bsz = len(batch_items)
    t_steps, n_nodes, n_feat = batch_items[0][0].shape
    h_dim = model.hidden_dim

    # Stack sequences -> [B, T, N, F] -> [B*N, T, F] for TCN1 & GRU
    x_stack = torch.stack([it[0] for it in batch_items], dim=0)  # [B, T, N, F]
    x_bntf = x_stack.permute(0, 2, 1, 3).reshape(bsz * n_nodes, t_steps, n_feat)

    # Build disjoint block-diagonal edge_index across all B * T * N node-time slots
    ei_blocks = []
    ew_blocks = []
    for b_idx, it in enumerate(batch_items):
        ei_b, ew_b = model._tile_graph_across_time(it[1], it[2], t_steps, n_nodes)
        offset = b_idx * (t_steps * n_nodes)
        ei_blocks.append(ei_b + offset)
        ew_blocks.append(ew_b)
    big_ei = torch.cat(ei_blocks, dim=1)
    big_ew = torch.cat(ew_blocks, dim=0)

    # Layer 1: TCN1 -> GCN1 -> LayerNorm
    h_ntc = model.tcn1(x_bntf)  # [B*N, T, H]
    h_btnh = h_ntc.view(bsz, n_nodes, t_steps, h_dim).permute(0, 2, 1, 3).reshape(bsz * t_steps * n_nodes, h_dim)
    g1 = F.gelu(model.gcn1(h_btnh, big_ei, edge_weight=big_ew))
    h_ntc = (
        model.spatial_norm1(h_btnh + g1)
        .view(bsz, t_steps, n_nodes, h_dim)
        .permute(0, 2, 1, 3)
        .reshape(bsz * n_nodes, t_steps, h_dim)
    )

    # Layer 2: TCN2 -> GCN2 -> LayerNorm
    h_ntc = model.tcn2(h_ntc)
    h_btnh2 = h_ntc.view(bsz, n_nodes, t_steps, h_dim).permute(0, 2, 1, 3).reshape(bsz * t_steps * n_nodes, h_dim)
    g2 = F.gelu(model.gcn2(h_btnh2, big_ei, edge_weight=big_ew))
    h_ntc = (
        model.spatial_norm2(h_btnh2 + g2)
        .view(bsz, t_steps, n_nodes, h_dim)
        .permute(0, 2, 1, 3)
        .reshape(bsz * n_nodes, t_steps, h_dim)
    )

    # Node GRU -> [B, N, H]
    _, h_last = model.node_gru(h_ntc)
    h_nodes = h_last.squeeze(0).view(bsz, n_nodes, h_dim)

    cgm_h = h_nodes[:, 0]
    plasma_h = h_nodes[:, 1]
    novo_h = h_nodes[:, 3]
    hep_h = h_nodes[:, 8]
    qa_h = h_nodes[:, 9]
    kin_h = h_nodes[:, 10]
    global_h = h_nodes.mean(dim=1)

    readout = torch.cat([cgm_h, plasma_h, novo_h, hep_h, qa_h, kin_h, global_h], dim=-1)  # [B, 7*H]
    logits = model.classifier_head(readout)  # [B, C]

    raw_deltas = model.forecast_head(readout).view(bsz, len(FORECAST_HORIZONS_MIN), len(QUANTILES))
    curr_g_t = torch.tensor([it[3] for it in batch_items], dtype=torch.float).view(bsz, 1)
    p50 = curr_g_t + raw_deltas[:, :, 1]
    lower_spread = F.softplus(raw_deltas[:, :, 0]) + 0.15
    upper_spread = F.softplus(raw_deltas[:, :, 2]) + 0.15

    p10 = (p50 - lower_spread).clamp(min=1.8, max=28.0)
    p50_c = p50.clamp(min=1.8, max=28.0)
    p90 = (p50 + upper_spread).clamp(min=1.8, max=28.0)
    q_pred = torch.stack([p10, p50_c, p90], dim=-1)  # [B, 3, 3]

    y_cls = torch.tensor([it[4] for it in batch_items], dtype=torch.long)
    y_hor = torch.cat([it[5] for it in batch_items], dim=0)  # [B, 3]
    return logits, q_pred, y_cls, y_hor


def generate_episode_purged_physion_datasets(
    train_episodes_per_regime: int = 16,
    val_episodes_per_regime: int = 5,
    seed: int = 42,
) -> Tuple[List[tuple], List[tuple]]:
    rng = random.Random(seed)
    train_samples: List[tuple] = []
    val_samples: List[tuple] = []
    total_eps = train_episodes_per_regime + val_episodes_per_regime

    for regime_idx, regime in enumerate(PHYSION_STATE_CLASSES):
        for ep in range(total_eps):
            is_val_episode = ep >= train_episodes_per_regime
            ep_seed = seed + regime_idx * 1000 + ep

            if regime == "DAWN_PHENOMENON":
                t0 = datetime(2026, 12, 20, 20, 0, 0, tzinfo=timezone.utc)
                basal = rng.uniform(5.8, 6.6)
            elif regime == "IMPENDING_HYPO_30M":
                t0 = datetime(2026, 12, 20, 15, 30, 0, tzinfo=timezone.utc)
                basal = rng.uniform(4.2, 4.9)
            elif regime == "SENSOR_COMPRESSION_ARTIFACT":
                t0 = datetime(2026, 12, 20, 15, 30, 0, tzinfo=timezone.utc)
                basal = rng.uniform(5.0, 5.8)
            else:
                t0 = datetime(2026, 12, 21, 2, 0, 0, tzinfo=timezone.utc)
                basal = rng.uniform(4.05, 6.5)

            twin = CoupledMetabolicTwin(
                seed=ep_seed,
                start_time_utc=t0,
                initial_wear_hours=rng.uniform(12.0, 348.0),
                basal_glucose_mmol=basal,
            )

            if regime == "EUGLYCEMIC_STABLE":
                if ep % 3 == 1:
                    elevated_start = rng.uniform(6.8, 8.5)
                    twin.plasma_bg_mmol = elevated_start
                    twin.isf_bg_mmol = elevated_start + 0.25
                elif ep % 3 == 2:
                    low_normal = rng.uniform(4.12, 4.55)
                    twin.basal_glucose_mmol = low_normal
                    twin.plasma_bg_mmol = low_normal + 0.10
                    twin.isf_bg_mmol = low_normal + 0.15

            raw_frames: List[Dict[str, dict]] = []
            for minute in range(115):
                if minute == 25:
                    if regime == "POSTPRANDIAL_SPIKE":
                        carbs = rng.uniform(55.0, 85.0)
                        twin.ingest_meal(
                            carbs_g=carbs,
                            gi_class="HIGH_GI",
                            accompanying_insulin_u=carbs / rng.uniform(14.0, 20.0),
                        )
                    elif regime == "IMPENDING_HYPO_30M":
                        twin.trigger_true_hypoglycemia(excess_insulin_u=rng.uniform(4.5, 7.0))
                        if ep % 2 == 0:
                            twin.trigger_exercise(intensity_mets=rng.uniform(5.0, 7.5), duration_minutes=25.0)
                    elif regime == "SENSOR_COMPRESSION_ARTIFACT":
                        twin.trigger_compression_low(
                            pressure_index=rng.uniform(0.75, 0.96),
                            duration_minutes=28.0,
                        )
                    elif regime == "DAWN_PHENOMENON":
                        twin.external_stress_boost = rng.uniform(0.22, 0.38)

                batch = twin.step_8_node_frame(dt_minutes=1.0)
                raw_frames.append(_fast_payloads_to_frame_dict(batch))

            frames = enrich_frames_with_grounded_physics_nodes(raw_frames)

            for offset in (36, 40, 44):
                anchor_t = offset + 10 if regime == "POSTPRANDIAL_SPIKE" else offset
                window_30m = frames[anchor_t - (SEQ_LEN_MINUTES - 1) : anchor_t + 1]
                latest = window_30m[-1]

                curr_g = float(latest["NODE-01"]["glucose_mmol"] or basal)
                g_15 = float(frames[anchor_t + 15]["NODE-01"]["glucose_mmol"] or curr_g)
                g_30 = float(frames[anchor_t + 30]["NODE-01"]["glucose_mmol"] or curr_g)
                g_60 = float(frames[anchor_t + 60]["NODE-01"]["glucose_mmol"] or curr_g)

                x_seq = build_spatiotemporal_sequence_tensor(window_30m, seq_len=SEQ_LEN_MINUTES)
                overrides = compute_dynamic_edge_overrides(latest)
                _, edge_index, edge_weight = build_static_pyg_topology(overrides)
                y_horizons = torch.tensor([[g_15, g_30, g_60]], dtype=torch.float)

                sample = (x_seq, edge_index, edge_weight, curr_g, regime_idx, y_horizons)
                if is_val_episode:
                    val_samples.append(sample)
                else:
                    train_samples.append(sample)

    rng.shuffle(train_samples)
    return train_samples, val_samples


def _fit_temperature_and_brier(val_logits: torch.Tensor, val_targets: torch.Tensor, num_classes: int) -> Tuple[float, float]:
    log_temp = nn.Parameter(torch.zeros(1))
    opt_t = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def _closure():
        opt_t.zero_grad()
        t_val = torch.exp(log_temp).clamp(min=0.35, max=6.0)
        loss = F.cross_entropy(val_logits / t_val, val_targets)
        loss.backward()
        return loss

    opt_t.step(_closure)
    best_t = float(torch.exp(log_temp).clamp(min=0.35, max=6.0).item())

    with torch.no_grad():
        probs = torch.softmax(val_logits / best_t, dim=-1)
        one_hot = F.one_hot(val_targets, num_classes=num_classes).float()
        brier = float(((probs - one_hot) ** 2).sum(dim=-1).mean().item())
    return best_t, brier


def train_physion_gnn(
    epochs: int = 35,
    batch_size: int = 32,
    export_path: str = "data/exports/physion_gnn_baseline.pth",
) -> dict:
    t_start = time.perf_counter()
    torch.manual_seed(42)
    logger.info(
        f"Building episode-purged 11-Node [T=30, N=11, F=5] dataset using {CPU_THREADS} CPU threads..."
    )
    train_set, val_set = generate_episode_purged_physion_datasets(
        train_episodes_per_regime=16, val_episodes_per_regime=5, seed=42
    )
    logger.info(
        f"Dataset ready in {time.perf_counter() - t_start:.1f}s "
        f"(train={len(train_set)}, purged_val={len(val_set)}, batch_size={batch_size})."
    )

    model = PhysionSTGNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-4)
    class_weights = torch.tensor([1.0, 1.45, 1.15, 1.15, 1.45], dtype=torch.float)
    focal_loss_fn = WeightedFocalLoss(class_weights=class_weights, gamma=2.0)

    rng = random.Random(42)
    model.train()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        rng.shuffle(train_set)
        total_loss = 0.0
        n_batches = 0

        for b_start in range(0, len(train_set), batch_size):
            batch_items = train_set[b_start : b_start + batch_size]
            optimizer.zero_grad()
            logits, q_pred, y_cls, y_hor = _batched_forward(model, batch_items)
            loss = focal_loss_fn(logits, y_cls) + 0.55 * pinball_quantile_loss(q_pred, y_hor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            logger.info(
                f"Epoch {epoch:02d}/{epochs} ({time.perf_counter() - ep_t0:.2f}s) | "
                f"Joint Focal+Quantile Loss: {total_loss / max(1, n_batches):.4f}"
            )

    model.eval()
    with torch.no_grad():
        val_logits_t, val_q_t, val_targets_t, val_hor_t = _batched_forward(model, val_set)

    preds = val_logits_t.argmax(dim=-1)
    val_acc = float((preds == val_targets_t).float().mean().item())
    mae_30m = float((val_q_t[:, 1, 1] - val_hor_t[:, 1]).abs().mean().item())
    cov_80 = float(
        ((val_hor_t[:, 1] >= val_q_t[:, 1, 0]) & (val_hor_t[:, 1] <= val_q_t[:, 1, 2])).float().mean().item()
    )

    per_class_recall = {}
    for i, cls_name in enumerate(PHYSION_STATE_CLASSES):
        mask = val_targets_t == i
        per_class_recall[cls_name] = round(
            float((preds[mask] == i).float().mean().item()) if mask.any() else 0.0, 4
        )

    best_temp, brier_score = _fit_temperature_and_brier(val_logits_t, val_targets_t, len(PHYSION_STATE_CLASSES))
    model.temperature.fill_(best_temp)

    logger.info(
        f"DONE in {time.perf_counter() - t_start:.1f}s | Purged Val Acc: {val_acc:.4f} | "
        f"30m MAE: {mae_30m:.3f} mmol/L | p10-p90 Cov: {cov_80:.3f} | "
        f"Calibrated T={best_temp:.3f} | Brier: {brier_score:.4f}"
    )
    logger.info(f"Per-Class Recall: {per_class_recall}")

    os.makedirs(os.path.dirname(export_path), exist_ok=True)
    torch.save(
        {
            "model_version": "PhysionSTGNN-v4.0-11Node-Physics-Calibrated",
            "seq_len_minutes": SEQ_LEN_MINUTES,
            "num_nodes": 11,
            "is_calibrated": True,
            "temperature_T": best_temp,
            "val_brier_score": round(brier_score, 4),
            "model_state_dict": model.state_dict(),
            "classes": PHYSION_STATE_CLASSES,
            "val_accuracy": val_acc,
            "per_class_recall": per_class_recall,
            "mae_30m_mmol": mae_30m,
            "p10_p90_coverage_30m": cov_80,
        },
        export_path,
    )
    return {
        "val_accuracy": val_acc,
        "val_brier_score": brier_score,
        "temperature_T": best_temp,
        "mae_30m_mmol": mae_30m,
        "export_path": export_path,
    }


if __name__ == "__main__":
    train_physion_gnn()
