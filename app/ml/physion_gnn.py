# app/ml/physion_gnn.py
"""
Sequence-Level CPU Spatio-Temporal Graph Neural Network (PhysionSTGNN v3.0 — 8-Node 3-Insulin + Fitbit).
Pure-PyTorch GCNConv implementation: 100% state_dict compatible with PyTorch Geometric GCNConv
checkpoints (`lin.weight`, `bias`) while removing the heavy `torch-geometric` runtime dependency.
Input tensor shape: [T=30, N=8, F=5] on a strict 1-minute causal grid.
"""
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

# Homeostatic physiological centers & scales per compartment across the 8 grounded nodes
NODE_HOMEOSTATIC_REF: Dict[str, Tuple[str, float, float]] = {
    "NODE-01": ("glucose_mmol", 5.5, 1.8),
    "NODE-02": ("plasma_bg_est_mmol", 5.5, 1.8),
    "NODE-03": ("carb_absorption_g_min", 0.0, 0.45),
    "NODE-04": ("novorapid_iob_u", 0.0, 2.0),
    "NODE-05": ("toujeo_basal_u_hr", 0.58, 0.15),
    "NODE-06": ("levemir_basal_u_hr", 0.12, 0.12),
    "NODE-07": ("heart_rate_bpm", 62.0, 15.0),
    "NODE-08": ("cortisol_stress_index", 0.25, 0.22),
}


class GCNConv(nn.Module):
    """
    Pure-PyTorch Kipf & Welling Graph Convolutional Layer matching PyTorch Geometric's
    `torch_geometric.nn.GCNConv` forward pass (`edge_index` convention: source -> target)
    and exact `state_dict` parameter keys (`lin.weight`, `bias`).
    """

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

        # Matches PyG's `self.lin = Linear(in_channels, out_channels, bias=False)` -> `lin.weight`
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

        if edge_weight is None:
            ew = torch.ones((edge_index.size(1),), dtype=dtype, device=device)
        else:
            ew = edge_weight.to(device=device, dtype=dtype)

        ei = edge_index.to(device=device, dtype=torch.long)

        if self.normalize:
            if self.add_self_loops:
                # Match PyG add_remaining_self_loops(..., fill_value=1.0 or 2.0)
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

            row, col = ei[0], ei[1]  # source -> target (PyG default flow="source_to_target")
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
    Converts a 1-minute resampled sequence of 8-node frames into [T=30, N=8, F=5]:
      feat 0: normalized primary compartment level
      feat 1: 1-minute instantaneous velocity
      feat 2: 1-minute instantaneous curvature / acceleration
      feat 3: secondary multimodal channel (Kalman RoC on NODE-01, Fitbit HRV/METs on NODE-07, Compression on NODE-08)
      feat 4: tertiary multimodal channel (Fitbit Sleep/SkinTempDelta on NODE-07, Circadian sin on NODE-08, Wear on NODE-01)
    """
    num_nodes = len(PHYSION_NODE_ORDER)
    if not window_frames:
        return torch.zeros((seq_len, num_nodes, NUM_SEQ_FEATURES), dtype=torch.float)

    if len(window_frames) >= seq_len:
        aligned = window_frames[-seq_len:]
    else:
        aligned = [window_frames[0]] * (seq_len - len(window_frames)) + list(window_frames)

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
                # Pack Fitbit Versa multimodal channels: HRV + METs/Steps + Sleep/SkinTempDelta
                hrv_n = (float(nd.get("hrv_rmssd_ms") or 52.0) - 52.0) / 18.0
                mets_n = (float(nd.get("activity_mets") or 1.0) - 1.0) / 2.5
                sec = hrv_n - mets_n
                skin_dt = float(nd.get("skin_temp_delta_c") or 0.0)
                sleep_st = float(nd.get("sleep_stage_code") or 0.0) / 3.0
                tert = skin_dt + sleep_st
            elif nid == "NODE-08":
                sec = float(nd.get("compression_pressure_index") or 0.0) * 2.5
                tert = float(nd.get("circadian_sin") or 0.0)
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

        # Readout combines CGM (NODE-01), NovoRapid (NODE-04), Fitbit Versa (NODE-07), Circadian/Sensor (NODE-08) & global mean
        readout_dim = hidden_dim * 5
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
        cgm_h = h_nodes[0]       # NODE-01: CGM_ISF
        novo_h = h_nodes[3]      # NODE-04: NOVORAPID_BOLUS_IOB
        fitbit_h = h_nodes[6]    # NODE-07: FITBIT_VERSA_WEARABLE
        sensor_h = h_nodes[7]    # NODE-08: CIRCADIAN_SENSOR_STATE
        global_h = h_nodes.mean(dim=0)

        readout = torch.cat([cgm_h, novo_h, fitbit_h, sensor_h, global_h], dim=-1).unsqueeze(0)
        logits = self.classifier_head(readout)

        raw_deltas = self.forecast_head(readout).view(1, len(FORECAST_HORIZONS_MIN), len(QUANTILES))
        p50 = float(current_glucose_mmol) + raw_deltas[:, :, 1]
        lower_spread = F.softplus(raw_deltas[:, :, 0]) + 0.15
        upper_spread = F.softplus(raw_deltas[:, :, 2]) + 0.15

        p10 = (p50 - lower_spread).clamp(min=1.8, max=28.0)
        p50_clamped = p50.clamp(min=1.8, max=28.0)
        p90 = (p50 + upper_spread).clamp(min=1.8, max=28.0)

        return logits, torch.stack([p10, p50_clamped, p90], dim=-1)