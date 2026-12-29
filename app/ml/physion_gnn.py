# app/ml/physion_gnn.py
"""
Sequence-Level CPU Spatio-Temporal Graph Neural Network (PhysionSTGNN v4.0 — 11-Node Grounded Physics + PK).
Fixes temporal graph-tiling bug (`* num_nodes`), enriches frames deterministically with NODE-09 (Hepatic),
NODE-10 (Filament & Jerk QA), and NODE-11 (Kinematic Velocity/Acceleration/Jerk), and supports Temperature Calibration.
Input tensor shape: [T=30, N=11, F=5] on a strict 1-minute causal grid.
"""
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.graph.physiology_topology import PHYSION_NODE_ORDER

torch.set_num_threads(1)

SEQ_LEN_MINUTES: int = 30
NUM_SEQ_FEATURES: int = 5

PHYSION_STATE_CLASSES: List[str] = [
    "EUGLYCEMIC_STABLE",
    "IMPENDING_HYPO_30M",
    "POSTPRANDIAL_SPIKE",
    "DAWN_PHENOMENON",
    "SENSOR_COMPRESSION_ARTIFACT",
]
STATE_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(PHYSION_STATE_CLASSES)}
FORECAST_HORIZONS_MIN: Tuple[int, int, int] = (15, 30, 60)
QUANTILES: Tuple[float, float, float] = (0.10, 0.50, 0.90)

NODE_HOMEOSTATIC_REF: Dict[str, Tuple[str, float, float]] = {
    "NODE-01": ("glucose_mmol", 5.5, 1.8),
    "NODE-02": ("plasma_bg_est_mmol", 5.5, 1.8),
    "NODE-03": ("carb_absorption_g_min", 0.0, 0.45),
    "NODE-04": ("novorapid_iob_u", 0.0, 2.0),
    "NODE-05": ("toujeo_basal_u_hr", 0.58, 0.15),
    "NODE-06": ("levemir_basal_u_hr", 0.12, 0.12),
    "NODE-07": ("heart_rate_bpm", 62.0, 15.0),
    "NODE-08": ("cortisol_stress_index", 0.25, 0.22),
    "NODE-09": ("hepatic_glucose_flux", 0.65, 0.35),
    "NODE-10": ("filament_qa_score", 0.90, 0.20),
    "NODE-11": ("accel_mmol_hr2", 0.0, 4.5),
}


def enrich_frames_with_grounded_physics_nodes(frames: List[Dict[str, dict]]) -> List[Dict[str, dict]]:
    """
    Deterministically populates missing NODE-02 (Fick Deconvolution) and derived grounded physics nodes
    NODE-09 (Hepatic Output), NODE-10 (Filament & Jerk QA), and NODE-11 (Kinematic Velocity/Accel/Jerk)
    across any 1-minute sequence of frames (works identically during simulator training and live PG16 inference).
    """
    if not frames:
        return frames

    # Causal smoothed glucose history (EMA alpha=0.35) to compute stable velocity, acceleration & jerk in mmol/L/hr^k
    g_raw_seq: List[float] = []
    for fr in frames:
        n1 = fr.get("NODE-01") or {}
        gv = n1.get("kalman_glucose_mmol") if n1.get("kalman_glucose_mmol") is not None else n1.get("glucose_mmol")
        g_raw_seq.append(float(gv) if gv is not None else (g_raw_seq[-1] if g_raw_seq else 5.5))

    g_ema: List[float] = [g_raw_seq[0]]
    alpha = 0.35
    for gv in g_raw_seq[1:]:
        g_ema.append(alpha * gv + (1.0 - alpha) * g_ema[-1])

    vel_hr_seq: List[float] = []
    for i in range(len(g_ema)):
        prev_i = max(0, i - 3)
        dt_h = max(1.0, float(i - prev_i)) / 60.0
        vel_hr_seq.append((g_ema[i] - g_ema[prev_i]) / dt_h if i > 0 else 0.0)

    acc_hr2_seq: List[float] = []
    for i in range(len(vel_hr_seq)):
        prev_i = max(0, i - 3)
        dt_h = max(1.0, float(i - prev_i)) / 60.0
        acc_hr2_seq.append((vel_hr_seq[i] - vel_hr_seq[prev_i]) / dt_h if i > 0 else 0.0)

    jerk_hr3_seq: List[float] = []
    for i in range(len(acc_hr2_seq)):
        prev_i = max(0, i - 2)
        dt_h = max(1.0, float(i - prev_i)) / 60.0
        jerk_hr3_seq.append((acc_hr2_seq[i] - acc_hr2_seq[prev_i]) / dt_h if i > 0 else 0.0)

    for i, fr in enumerate(frames):
        n1 = fr.setdefault("NODE-01", {})
        n2 = fr.setdefault("NODE-02", {})
        n3 = fr.setdefault("NODE-03", {})
        n5 = fr.setdefault("NODE-05", {})
        n6 = fr.setdefault("NODE-06", {})
        n8 = fr.setdefault("NODE-08", {})

        g_curr = g_raw_seq[i]
        roc_min = float(n1.get("rate_of_change_mmol_min") or (vel_hr_seq[i] / 60.0))
        n1["rate_of_change_mmol_min"] = roc_min

        # Backfill NODE-02 Fick vascular deconvolution (~8.5m lead) whenever missing on real-only DB queries
        if n2.get("plasma_bg_est_mmol") is None:
            n2["plasma_bg_est_mmol"] = max(1.8, min(28.0, g_curr + 8.5 * roc_min))

        wear_h = float(n1.get("elapsed_wear_hours") or n8.get("elapsed_wear_hours") or 72.0)
        n1["elapsed_wear_hours"] = wear_h
        n8["elapsed_wear_hours"] = wear_h

        cort = float(n8.get("cortisol_stress_index") if n8.get("cortisol_stress_index") is not None else 0.25)
        comp = float(n8.get("compression_pressure_index") or 0.0)
        carb_r = float(n3.get("carb_absorption_g_min") or 0.0)
        basal_tot = float(n5.get("toujeo_basal_u_hr") or 0.48) + float(n6.get("levemir_basal_u_hr") or 0.06)

        # NODE-09: Hepatic Endogenous Glucose Output
        fasting_mult = 1.0 if carb_r < 0.01 else max(0.25, 1.0 - min(0.75, carb_r * 1.5))
        basal_clamp = min(0.65, basal_tot * 0.55)
        hep_flux = max(0.15, min(1.85, (0.45 + 0.85 * cort) * fasting_mult - basal_clamp + 0.35))
        fr["NODE-09"] = {
            "hepatic_glucose_flux": hep_flux,
            "fasting_multiplier": fasting_mult,
            "circadian_cos": float(n8.get("circadian_cos") or 0.0),
        }

        # NODE-10: Biosensor Filament Wear & Jerk Compression QA
        wear_d = wear_h / 24.0
        age_pen = 0.25 if wear_d < 0.75 else (0.30 if wear_d > 13.8 else 0.04)
        j_abs = abs(jerk_hr3_seq[i])
        j_pen = min(1.0, j_abs / 180.0)
        qa_score = max(0.15, min(0.995, 1.0 - 0.45 * age_pen - 0.45 * max(comp, j_pen)))
        fr["NODE-10"] = {
            "filament_qa_score": qa_score,
            "jerk_mmol_hr3": jerk_hr3_seq[i],
            "elapsed_wear_hours": wear_h,
            "compression_pressure_index": comp,
        }

        # NODE-11: Kinematic Momentum & Braking Force
        fr["NODE-11"] = {
            "velocity_mmol_hr": vel_hr_seq[i],
            "speed_mmol_hr": abs(vel_hr_seq[i]),
            "accel_mmol_hr2": acc_hr2_seq[i],
            "jerk_mmol_hr3": jerk_hr3_seq[i],
        }

    return frames


class GCNConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        improved: bool = False,
        add_self_loops: bool = True,
        normalize: bool = True,
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.improved = improved
        self.add_self_loops = add_self_loops
        self.normalize = normalize

        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.lin.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        device = x.device
        dtype = x.dtype

        ew = (
            torch.ones((edge_index.size(1),), dtype=dtype, device=device)
            if edge_weight is None
            else edge_weight.to(device=device, dtype=dtype)
        )
        ei = edge_index.to(device=device, dtype=torch.long)

        if self.normalize:
            if self.add_self_loops:
                non_loop_mask = ei[0] != ei[1]
                ei_no_loops = ei[:, non_loop_mask]
                ew_no_loops = ew[non_loop_mask]

                loop_idx = torch.arange(0, num_nodes, dtype=torch.long, device=device)
                loop_ei = loop_idx.unsqueeze(0).repeat(2, 1)
                fill_val = 2.0 if self.improved else 1.0
                loop_weight = torch.full((num_nodes,), fill_val, dtype=dtype, device=device)

                existing_loops = ei[:, ~non_loop_mask]
                if existing_loops.numel() > 0:
                    loop_weight[existing_loops[0]] = ew[~non_loop_mask]

                ei = torch.cat([ei_no_loops, loop_ei], dim=1)
                ew = torch.cat([ew_no_loops, loop_weight], dim=0)

            row, col = ei[0], ei[1]
            deg = torch.zeros(num_nodes, dtype=dtype, device=device)
            deg.scatter_add_(0, col, ew)
            deg_inv_sqrt = deg.pow(-0.5)
            deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float("inf"), 0.0)
            norm = deg_inv_sqrt[row] * ew * deg_inv_sqrt[col]
        else:
            row, col = ei[0], ei[1]
            norm = ew

        h = self.lin(x)
        msg = h[row] * norm.unsqueeze(-1)
        out = torch.zeros((num_nodes, self.out_channels), dtype=h.dtype, device=device)
        out.index_add_(0, col, msg)

        if self.bias is not None:
            out = out + self.bias
        return out


def build_spatiotemporal_sequence_tensor(
    window_frames: List[Dict[str, dict]],
    seq_len: int = SEQ_LEN_MINUTES,
) -> torch.Tensor:
    """
    Converts a 1-minute resampled sequence of frames into [T=30, N=11, F=5].
    Automatically enriches NODE-09, NODE-10, and NODE-11 if not yet populated.
    """
    num_nodes = len(PHYSION_NODE_ORDER)
    if not window_frames:
        return torch.zeros((seq_len, num_nodes, NUM_SEQ_FEATURES), dtype=torch.float)

    enriched = enrich_frames_with_grounded_physics_nodes(list(window_frames))
    if len(enriched) >= seq_len:
        aligned = enriched[-seq_len:]
    else:
        aligned = [enriched[0]] * (seq_len - len(enriched)) + list(enriched)

    norm_levels: List[List[float]] = []
    sec_channels: List[List[float]] = []
    tert_channels: List[List[float]] = []

    for nid in PHYSION_NODE_ORDER:
        field_name, center, scale = NODE_HOMEOSTATIC_REF[nid]
        node_lvl: List[float] = []
        node_sec: List[float] = []
        node_tert: List[float] = []

        for fr in aligned:
            nd = fr.get(nid) or {}
            raw_v = nd.get(field_name)
            val = float(raw_v) if raw_v is not None else center
            node_lvl.append((val - center) / scale)

            if nid == "NODE-01":
                sec = float(nd.get("rate_of_change_mmol_min") or 0.0) * 10.0
                tert = (float(nd.get("elapsed_wear_hours") or 72.0) - 180.0) / 180.0
            elif nid == "NODE-07":
                hrv_n = (float(nd.get("hrv_rmssd_ms") or 52.0) - 52.0) / 18.0
                mets_n = (float(nd.get("activity_mets") or 1.0) - 1.0) / 2.5
                sec = hrv_n - mets_n
                skin_dt = float(nd.get("skin_temp_delta_c") or 0.0)
                sleep_st = float(nd.get("sleep_stage_code") or 0.0) / 3.0
                tert = skin_dt + sleep_st
            elif nid == "NODE-08":
                sec = float(nd.get("compression_pressure_index") or 0.0) * 2.5
                tert = float(nd.get("circadian_sin") or 0.0)
            elif nid == "NODE-09":
                sec = float(nd.get("fasting_multiplier") or 1.0) - 0.5
                tert = float(nd.get("circadian_cos") or 0.0)
            elif nid == "NODE-10":
                sec = float(nd.get("jerk_mmol_hr3") or 0.0) / 120.0
                tert = float(nd.get("compression_pressure_index") or 0.0) * 2.5
            elif nid == "NODE-11":
                sec = float(nd.get("velocity_mmol_hr") or 0.0) / 3.5
                tert = float(nd.get("speed_mmol_hr") or 0.0) / 3.5
            else:
                sec = node_lvl[-1] * 0.5
                tert = float(nd.get("circadian_cos") or 0.0)

            node_sec.append(sec)
            node_tert.append(tert)

        norm_levels.append(node_lvl)
        sec_channels.append(node_sec)
        tert_channels.append(node_tert)

    seq_data: List[List[List[float]]] = []
    for t in range(seq_len):
        t_prev = max(0, t - 1)
        t_prev2 = max(0, t - 2)
        frame_rows: List[List[float]] = []
        for n_idx in range(num_nodes):
            lvl_t = norm_levels[n_idx][t]
            lvl_p1 = norm_levels[n_idx][t_prev]
            lvl_p2 = norm_levels[n_idx][t_prev2]
            vel_t = (lvl_t - lvl_p1) * 5.0
            vel_p1 = (lvl_p1 - lvl_p2) * 5.0
            acc_t = (vel_t - vel_p1) * 2.0
            frame_rows.append([lvl_t, vel_t, acc_t, sec_channels[n_idx][t], tert_channels[n_idx][t]])
        seq_data.append(frame_rows)

    return torch.tensor(seq_data, dtype=torch.float)


build_temporal_node_feature_tensor = build_spatiotemporal_sequence_tensor


class GatedCausalTemporalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.causal_pad = (kernel_size - 1) * dilation
        self.filter_conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.gate_conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.res_proj = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x_ntc: torch.Tensor) -> torch.Tensor:
        x_nct = x_ntc.permute(0, 2, 1)
        x_pad = F.pad(x_nct, (self.causal_pad, 0))
        gated = torch.tanh(self.filter_conv(x_pad)) * torch.sigmoid(self.gate_conv(x_pad))
        out_nct = gated + self.res_proj(x_nct)
        return self.norm(out_nct.permute(0, 2, 1))


class WeightedFocalLoss(nn.Module):
    def __init__(self, class_weights: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        pt = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        log_pt = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        loss = -((1.0 - pt).clamp(min=0.0) ** self.gamma) * log_pt
        if self.class_weights is not None:
            loss = self.class_weights.to(logits.device)[targets] * loss
        return loss.mean()


def pinball_quantile_loss(
    pred_quantiles: torch.Tensor,
    target_horizons: torch.Tensor,
    quantiles: Tuple[float, float, float] = QUANTILES,
) -> torch.Tensor:
    losses = []
    for q_idx, q in enumerate(quantiles):
        err = target_horizons - pred_quantiles[:, :, q_idx]
        losses.append(torch.maximum(q * err, (q - 1.0) * err))
    return torch.stack(losses, dim=-1).mean()


class PhysionSTGNN(nn.Module):
    def __init__(
        self,
        num_nodes: int = len(PHYSION_NODE_ORDER),
        in_features: int = NUM_SEQ_FEATURES,
        hidden_dim: int = 32,
        num_classes: int = len(PHYSION_STATE_CLASSES),
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim

        self.tcn1 = GatedCausalTemporalConv1d(in_features, hidden_dim, kernel_size=3, dilation=1)
        self.gcn1 = GCNConv(hidden_dim, hidden_dim)
        self.spatial_norm1 = nn.LayerNorm(hidden_dim)

        self.tcn2 = GatedCausalTemporalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=2)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        self.spatial_norm2 = nn.LayerNorm(hidden_dim)

        self.node_gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)

        # Post-hoc temperature scaling buffer (calibrated on held-out validation episodes)
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float))

        # 7-compartment readout: CGM(0), Plasma(1), NovoRapid(3), Hepatic(8), FilamentQA(9), Kinematics(10) + Global Mean
        readout_dim = hidden_dim * 7
        self.classifier_head = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=0.10),
            nn.Linear(hidden_dim, num_classes),
        )
        self.forecast_head = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(FORECAST_HORIZONS_MIN) * len(QUANTILES)),
        )

    @staticmethod
    def _tile_graph_across_time(
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor],
        t_steps: int,
        num_nodes: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if t_steps == 1:
            return edge_index, edge_weight
        # FIXED: multiply time step index by num_nodes (`* num_nodes`) so each slice maps to its disjoint block
        offsets = (
            torch.arange(t_steps, device=edge_index.device, dtype=torch.long).view(1, t_steps, 1)
            * num_nodes
        )
        tiled_ei = (edge_index.unsqueeze(1) + offsets).reshape(2, -1)
        tiled_ew = edge_weight.repeat(t_steps) if edge_weight is not None else None
        return tiled_ei, tiled_ew

    def encode_spatiotemporal_nodes(
        self,
        x_seq: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x_seq.dim() == 2:
            x_seq = x_seq.unsqueeze(0)
        t_steps, n_nodes, _ = x_seq.shape
        tiled_ei, tiled_ew = self._tile_graph_across_time(edge_index, edge_weight, t_steps, n_nodes)

        h_ntc = self.tcn1(x_seq.permute(1, 0, 2))
        h_tnh = h_ntc.permute(1, 0, 2).reshape(t_steps * n_nodes, self.hidden_dim)
        g1 = F.gelu(self.gcn1(h_tnh, tiled_ei, edge_weight=tiled_ew))
        h_ntc = self.spatial_norm1((h_tnh + g1).view(t_steps, n_nodes, self.hidden_dim).permute(1, 0, 2))

        h_ntc = self.tcn2(h_ntc)
        h_tnh2 = h_ntc.permute(1, 0, 2).reshape(t_steps * n_nodes, self.hidden_dim)
        g2 = F.gelu(self.gcn2(h_tnh2, tiled_ei, edge_weight=tiled_ew))
        h_ntc = self.spatial_norm2((h_tnh2 + g2).view(t_steps, n_nodes, self.hidden_dim).permute(1, 0, 2))

        _, h_last = self.node_gru(h_ntc)
        return h_last.squeeze(0)

    def forward(
        self,
        x_seq: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        current_glucose_mmol: float = 5.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_nodes = self.encode_spatiotemporal_nodes(x_seq, edge_index, edge_weight)
        n_avail = h_nodes.size(0)
        cgm_h = h_nodes[0]
        plasma_h = h_nodes[1] if n_avail > 1 else cgm_h
        novo_h = h_nodes[3] if n_avail > 3 else cgm_h
        hep_h = h_nodes[8] if n_avail > 8 else h_nodes[-1]
        qa_h = h_nodes[9] if n_avail > 9 else h_nodes[-1]
        kin_h = h_nodes[10] if n_avail > 10 else cgm_h
        global_h = h_nodes.mean(dim=0)

        readout = torch.cat([cgm_h, plasma_h, novo_h, hep_h, qa_h, kin_h, global_h], dim=-1).unsqueeze(0)
        logits = self.classifier_head(readout)

        raw_deltas = self.forecast_head(readout).view(1, len(FORECAST_HORIZONS_MIN), len(QUANTILES))
        p50 = float(current_glucose_mmol) + raw_deltas[:, :, 1]
        lower_spread = F.softplus(raw_deltas[:, :, 0]) + 0.15
        upper_spread = F.softplus(raw_deltas[:, :, 2]) + 0.15

        p10 = (p50 - lower_spread).clamp(min=1.8, max=28.0)
        p50_clamped = p50.clamp(min=1.8, max=28.0)
        p90 = (p50 + upper_spread).clamp(min=1.8, max=28.0)

        return logits, torch.stack([p10, p50_clamped, p90], dim=-1)
