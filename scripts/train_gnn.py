# scripts/train_gnn.py
"""
CPU-Optimized Sequence-Level Training Pipeline for 8-Node PhysionSTGNN v3.0 (`[T=30, N=8, F=5]`).
"""
import os
import random
import sys
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.graph.physiology_topology import build_static_pyg_topology, compute_dynamic_edge_overrides
from app.ml.physion_gnn import (
    PHYSION_STATE_CLASSES,
    SEQ_LEN_MINUTES,
    PhysionSTGNN,
    WeightedFocalLoss,
    build_spatiotemporal_sequence_tensor,
    pinball_quantile_loss,
)
from app.simulator.metabolic_simulator import CoupledMetabolicTwin
from app.utils.logging import setup_logger

logger = setup_logger("physion.ml.train")


def _payloads_to_frame_dict(batch) -> Dict[str, dict]:
    return {p.node_id: p.model_dump() for p in batch}


def generate_balanced_physion_dataset(
    episodes_per_regime: int = 18,
    seed: int = 42,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int, torch.Tensor]]:
    rng = random.Random(seed)
    samples = []

    regimes = [
        "EUGLYCEMIC_STABLE",
        "IMPENDING_HYPO_30M",
        "POSTPRANDIAL_SPIKE",
        "DAWN_PHENOMENON",
        "SENSOR_COMPRESSION_ARTIFACT",
    ]

    for regime_idx, regime in enumerate(regimes):
        for ep in range(episodes_per_regime):
            ep_seed = seed + regime_idx * 1000 + ep
            if regime == "DAWN_PHENOMENON":
                t0 = datetime(2026, 12, 20, 20, 0, 0, tzinfo=timezone.utc)  # 06:00 AEST
                basal = rng.uniform(5.8, 6.6)
            elif regime == "IMPENDING_HYPO_30M":
                t0 = datetime(2026, 12, 20, 15, 30, 0, tzinfo=timezone.utc)
                basal = rng.uniform(4.2, 4.9)
            elif regime == "SENSOR_COMPRESSION_ARTIFACT":
                t0 = datetime(2026, 12, 20, 15, 30, 0, tzinfo=timezone.utc)
                basal = rng.uniform(5.0, 5.8)
            else:
                # Span full euglycemic range (4.05 - 6.5 mmol/L) so flat 4.3-4.5 mmol/L is EUGLYCEMIC_STABLE
                t0 = datetime(2026, 12, 21, 2, 0, 0, tzinfo=timezone.utc)
                basal = rng.uniform(4.05, 6.5)

            twin = CoupledMetabolicTwin(
                seed=ep_seed,
                start_time_utc=t0,
                initial_wear_hours=rng.uniform(24.0, 310.0),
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

            frames: List[Dict[str, dict]] = []
            for minute in range(145):
                if minute == 25:
                    if regime == "POSTPRANDIAL_SPIKE":
                        carbs = rng.uniform(55.0, 85.0)
                        # Slight under-bolus or fast GI lag creating postprandial excursion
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
                frames.append(_payloads_to_frame_dict(batch))

            for offset in (39, 43, 47):
                anchor_t = offset + 14 if regime == "POSTPRANDIAL_SPIKE" else offset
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

                samples.append((x_seq, edge_index, edge_weight, curr_g, regime_idx, y_horizons))

    rng.shuffle(samples)
    return samples


def train_physion_gnn(
    epochs: int = 40,
    episodes_per_regime: int = 18,
    export_path: str = "data/exports/physion_gnn_baseline.pth",
) -> dict:
    torch.manual_seed(42)
    logger.info("Building balanced 5-regime [T=30, N=8, F=5] 3-Insulin + Fitbit STGNN dataset...")
    samples = generate_balanced_physion_dataset(episodes_per_regime=episodes_per_regime, seed=42)

    split = int(len(samples) * 0.8)
    train_set = samples[:split]
    val_set = samples[split:]

    model = PhysionSTGNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0035, weight_decay=1e-4)
    class_weights = torch.tensor([1.0, 1.45, 1.15, 1.15, 1.45], dtype=torch.float)
    focal_loss_fn = WeightedFocalLoss(class_weights=class_weights, gamma=2.0)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for x_seq, ei, ew, curr_g, y_cls, y_hor in train_set:
            optimizer.zero_grad()
            logits, q_pred = model(x_seq, ei, ew, current_glucose_mmol=curr_g)
            target_cls = torch.tensor([y_cls], dtype=torch.long)
            loss = focal_loss_fn(logits, target_cls) + 0.55 * pinball_quantile_loss(q_pred, y_hor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.item())

        if epoch % 10 == 0 or epoch == 1:
            logger.info(f"Epoch {epoch:02d}/{epochs} | Avg Joint Focal+Quantile Loss: {total_loss / len(train_set):.4f}")

    model.eval()
    correct = 0
    class_hits = {i: 0 for i in range(len(PHYSION_STATE_CLASSES))}
    class_totals = {i: 0 for i in range(len(PHYSION_STATE_CLASSES))}
    mae_30m_sum = 0.0

    with torch.no_grad():
        for x_seq, ei, ew, curr_g, y_cls, y_hor in val_set:
            logits, q_pred = model(x_seq, ei, ew, current_glucose_mmol=curr_g)
            pred_cls = int(logits.argmax(dim=-1).item())
            class_totals[y_cls] += 1
            if pred_cls == y_cls:
                correct += 1
                class_hits[y_cls] += 1
            mae_30m_sum += abs(float(q_pred[0, 1, 1].item()) - float(y_hor[0, 1].item()))

    val_acc = correct / max(1, len(val_set))
    mae_30m = mae_30m_sum / max(1, len(val_set))
    per_class_recall = {
        PHYSION_STATE_CLASSES[i]: round(class_hits[i] / max(1, class_totals[i]), 4)
        for i in range(len(PHYSION_STATE_CLASSES))
    }

    logger.info(f"Validation Accuracy: {val_acc:.4f} | 30-Min Forecast MAE: {mae_30m:.3f} mmol/L")
    logger.info(f"Per-Class Recall: {per_class_recall}")

    os.makedirs(os.path.dirname(export_path), exist_ok=True)
    torch.save(
        {
            "model_version": "PhysionSTGNN-v3.0-8Node-3Ins-Fitbit",
            "seq_len_minutes": SEQ_LEN_MINUTES,
            "model_state_dict": model.state_dict(),
            "classes": PHYSION_STATE_CLASSES,
            "val_accuracy": val_acc,
            "per_class_recall": per_class_recall,
            "mae_30m_mmol": mae_30m,
        },
        export_path,
    )
    return {
        "val_accuracy": val_acc,
        "per_class_recall": per_class_recall,
        "mae_30m_mmol": mae_30m,
        "export_path": export_path,
    }


if __name__ == "__main__":
    train_physion_gnn()