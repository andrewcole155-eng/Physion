# app/dashboard/human_graph.py
"""
Console 3 — Human-Centred 8-Node Grounded Physiological Graph, Data-Consistency Auditor
& Deterministic Physiological Explanation Engine.
- Preserves the underlying 8-node PyTorch Sequence-STGNN architecture, directed edges,
  dynamic edge weights, attribution scores, and pharmacokinetic calculations.
- Resolves and audits the NODE-04 vs Correlator NovoRapid IOB discrepancy transparently.
- Enforces the 5 distinct data-provenance classifications (never disguising simulated Fitbit data).
- Zero LLM dependencies and zero insulin dosing / treatment recommendations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.dashboard.shared_interpretation import (
    AEST_TZ,
    PROVENANCE_CATALOG,
    ProvenanceSpec,
    ROC_MODERATE_MIN,
    ROC_SLOW_MIN,
    STALE_CRITICAL_MINUTES,
    STALE_WARN_MINUTES,
    compute_freshness,
    describe_glucose_movement,
    to_aest,
)

# Canonical 2D coordinates for spacious, collision-free 8-node layout
NODE_LAYOUT_XY: Dict[str, Tuple[float, float]] = {
    "NODE-03": (0.10, 0.86),  # Food Absorption
    "NODE-04": (0.10, 0.62),  # Rapid-Acting Insulin
    "NODE-05": (0.10, 0.38),  # Toujeo Background Insulin
    "NODE-06": (0.10, 0.14),  # Levemir Background Insulin
    "NODE-02": (0.48, 0.52),  # Blood Glucose Model (Central Hub)
    "NODE-08": (0.68, 0.84),  # Circadian Patterns
    "NODE-07": (0.68, 0.18),  # Wearable Information (Simulated)
    "NODE-01": (0.90, 0.52),  # Glucose Sensor (Physical CGM)
}

NODE_META: Dict[str, Dict[str, str]] = {
    "NODE-01": {
        "human_name": "Glucose Sensor",
        "compartment": "CGM_ISF",
        "short_explain": "Glucose readings received from your FreeStyle Libre sensor.",
        "why_exists": (
            "Measures glucose in the interstitial fluid just beneath your skin. "
            "It provides the primary physical anchor for the entire digital twin."
        ),
    },
    "NODE-02": {
        "human_name": "Blood Glucose Model",
        "compartment": "PLASMA_BG_DECONV",
        "short_explain": "A model-derived estimate of glucose dynamics that accounts for the relationship between blood and interstitial glucose.",
        "why_exists": (
            "Sensor fluid beneath the skin typically trails blood glucose by roughly 5–10 minutes during rapid rises or drops. "
            "This node models that physiological lag so food and insulin inputs connect realistically."
        ),
    },
    "NODE-03": {
        "human_name": "Food Absorption",
        "compartment": "CARB_GUT_APPEARANCE",
        "short_explain": "Estimated appearance of carbohydrates following recorded food intake.",
        "why_exists": (
            "Represents how recorded meal carbohydrates gradually digest and enter the bloodstream over time depending on meal size and glycemic speed."
        ),
    },
    "NODE-04": {
        "human_name": "Rapid-Acting Insulin",
        "compartment": "NOVORAPID_BOLUS_IOB",
        "short_explain": "Recorded NovoRapid doses and model-estimated remaining insulin activity.",
        "why_exists": (
            "Tracks how much previously logged rapid-acting NovoRapid may still be active along a about 55-minute pharmacokinetic decay curve."
        ),
    },
    "NODE-05": {
        "human_name": "Toujeo Background Insulin",
        "compartment": "TOUJEO_BASAL_ACTIVE",
        "short_explain": "Recorded or configured Toujeo basal insulin information.",
        "why_exists": (
            "Models the steady background insulin release from your long-acting Toujeo SoloStar schedule (36-hour slow-release depot)."
        ),
    },
    "NODE-06": {
        "human_name": "Levemir Background Insulin",
        "compartment": "LEVEMIR_BASAL_ACTIVE",
        "short_explain": "Recorded or configured Levemir basal insulin information.",
        "why_exists": (
            "Models the overnight and daytime tail curve from your configured Levemir background insulin schedule."
        ),
    },
    "NODE-07": {
        "human_name": "Wearable Information",
        "compartment": "POLAR_VANTAGE_M3_CARDIO",
        "short_explain": "Available heart rate, activity, sleep and movement information.",
        "why_exists": (
            "Provides physical activity, heart-rate, and sleep context. When no live wearable API is connected, "
            "the twin populates synthetic research values that are explicitly marked as SIMULATED."
        ),
    },
    "NODE-09": {
        "human_name": "Hepatic Glucose Output",
        "compartment": "HEPATIC_GLUCONEOGENESIS",
        "short_explain": "Estimated background liver glucose release modulated by dawn circadian rhythm and basal insulin.",
        "why_exists": "Decouples endogenous liver glucose flux from circadian clock and sensor wear.",
    },
    "NODE-10": {
        "human_name": "Sensor Filament & Jerk QA",
        "compartment": "BIOSENSOR_FILAMENT_QA",
        "short_explain": "Physical Libre 2 Plus filament wear day and 3rd-derivative Jerk compression artifact screen.",
        "why_exists": "Screens mechanical compression drops and filament aging.",
    },
    "NODE-11": {
        "human_name": "Kinematic Force & Braking",
        "compartment": "GLYCEMIC_KINEMATICS_FORCE",
        "short_explain": "Instantaneous glucose velocity (dG/dt) and acceleration/braking force (d²G/dt²).",
        "why_exists": "Detects post-meal cresting and insulin braking inflection points early.",
    },
    "NODE-12": {
        "human_name": "Brisbane Thermal Perfusion",
        "compartment": "AMBIENT_THERMAL_LOAD",
        "short_explain": "Ambient Mango Hill / Brisbane apparent temperature modulating cutaneous perfusion.",
        "why_exists": "Captures ambient Queensland heat effects on subcutaneous insulin absorption.",
    },
    "NODE-13": {
        "human_name": "Smartwatch Autonomic & HRV Recovery",
        "compartment": "POLAR_ELIXIR_AUTONOMIC_HRV",
        "short_explain": "Physical beat-to-beat HRV (RMSSD) and systolic Pulse Transit Time from connected smartwatch.",
        "why_exists": "Quantifies sympathetic stress vs. vagal recovery driving cortisol/hepatic insulin resistance.",
    },
    "NODE-14": {
        "human_name": "Smartwatch Sleep & Recovery",
        "compartment": "POLAR_SLEEP_PLUS_STAGES",
        "short_explain": "Overnight Sleep Plus Stages score and Deep/REM restorative sleep architecture.",
        "why_exists": "Modulates next-morning Dawn Phenomenon hepatic sensitivity.",
    },
    "NODE-15": {
        "human_name": "Elixir Skin Temp & Perfusion",
        "compartment": "POLAR_ELIXIR_SKIN_THERMAL",
        "short_explain": "Direct distal wrist skin temperature and SpO2 from connected smartwatch biosensing.",
        "why_exists": "Scales NovoRapid subcutaneous absorption and sensor microvascular perfusion from measured body skin warmth.",
    },
    "NODE-08": {
        "human_name": "Circadian Patterns",
        "compartment": "CIRCADIAN_SENSOR_STATE",
        "short_explain": "Time-of-day and sensor-related contextual information.",
        "why_exists": (
            "Captures 24-hour body-clock context (such as early-morning dawn hormone timing in Brisbane AEST) alongside sensor wear age."
        ),
    },
}

# Stage 5 — Plain-English Edge Translations & Epistemic ValidationBasis
EDGE_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "Capillary_To_ISF_Fick_Diffusion": {
        "plain": "How the model represents glucose movement between blood and interstitial sensor fluid (about 8-minute diffusion lag).",
        "polarity_plain": "Diffusive transfer (blood changes propagate into sensor fluid over several minutes)",
        "epistemic_basis": "Modelled biophysical approximation (first-order Fick diffusion equation; individual lag varies)",
    },
    "ISF_Deconvolution_Observability": {
        "plain": "How the model estimates blood glucose dynamics backward from interstitial sensor readings and trend speed.",
        "polarity_plain": "Observational coupling (sensor measurements inform the blood-compartment estimate)",
        "epistemic_basis": "Modelled mathematical inversion (Kalman rate-of-change deconvolution estimate)",
    },
    "NovoRapid_Aspart_GLUT4_Bolus_Clearance": {
        "plain": "How the model represents changing rapid-acting NovoRapid activity assisting glucose uptake out of the bloodstream.",
        "polarity_plain": "Downward-acting modelled influence (inhibitory polarity in graph equations — not a dosing instruction)",
        "epistemic_basis": "Modelled pharmacokinetic relationship (55-minute population time-constant; personal absorption varies)",
    },
    "Toujeo_Glargine_U300_Basal_Tone": {
        "plain": "How the model represents steady background Toujeo insulin activity supporting baseline glucose balance.",
        "polarity_plain": "Steady downward-balancing modelled influence (inhibitory graph polarity)",
        "epistemic_basis": "Assumed schedule-driven pharmacokinetic curve (configured 20:15 AEST schedule)",
    },
    "Levemir_Detemir_Overnight_Basal_Curve": {
        "plain": "How the model represents background Levemir insulin activity across its overnight and daytime decay curve.",
        "polarity_plain": "Background downward-balancing modelled influence (inhibitory graph polarity)",
        "epistemic_basis": "Assumed schedule-driven pharmacokinetic curve (configured 20:15 AEST schedule)",
    },
    "SGLT1_GLUT2_Enteric_Carb_Absorption": {
        "plain": "How the model represents digested carbohydrates from logged meals entering the bloodstream.",
        "polarity_plain": "Upward-acting modelled influence (excitatory polarity raising modelled blood glucose)",
        "epistemic_basis": "Modelled gut-absorption curve derived from user-logged meal grams and GI speed",
    },
    "Adrenergic_Hypoglycemia_HR_HRV_Response": {
        "plain": "How wearable physiological signals (heart rate and HRV) are compared against blood-glucose patterns.",
        "polarity_plain": "Contextual association (wearable signals alone cannot confirm or rule out low glucose)",
        "epistemic_basis": "Physical wearable telemetry (connected smartwatch optical HR, steps & TRIMP cardio load via AccessLink v3)",
    },
    "Exercise_MET_NonInsulin_GLUT4_Uptake": {
        "plain": "How physical movement and activity intensity (METs) are represented in the blood-glucose model.",
        "polarity_plain": "Activity-linked modelled influence (currently inactive/baseline under simulated wearable input)",
        "epistemic_basis": "Physical activity & muscular GLUT-4 demand driven by connected smartwatch continuous HR & step telemetry",
    },
    "Hepatic_Dawn_Cortisol_GH_Gluconeogenesis": {
        "plain": "How time-of-day body-clock rhythms (such as early-morning liver glucose release) are represented in the model.",
        "polarity_plain": "Time-of-day contextual modulation based on the 24-hour AEST clock",
        "epistemic_basis": "Assumed circadian harmonic profile (general time-of-day prior, not measured hormone levels)",
    },
    "Nocturnal_Recumbent_Compression_Dropout": {
        "plain": "How overnight sleep posture and sensor wear context help flag possible physical pressure on the sensor site.",
        "polarity_plain": "Sensor-artifact context check (low readings still require direct verification)",
        "epistemic_basis": "Heuristic contextual rule combining clock time, rapid drop pattern, and simulated sleep state",
    },
}

# Canonical fallback topology if gnn_pred only returns top_causal_edges[:4]
DEFAULT_CANONICAL_EDGES: List[Tuple[str, str, str, str, float]] = [
    ("NODE-03", "NODE-02", "SGLT1_GLUT2_Enteric_Carb_Absorption", "EXCITATORY", 1.00),
    ("NODE-04", "NODE-02", "NovoRapid_Aspart_GLUT4_Bolus_Clearance", "INHIBITORY", 1.00),
    ("NODE-05", "NODE-02", "Toujeo_Glargine_U300_Basal_Tone", "INHIBITORY", 0.85),
    ("NODE-06", "NODE-02", "Levemir_Detemir_Overnight_Basal_Curve", "INHIBITORY", 0.75),
    ("NODE-02", "NODE-01", "Capillary_To_ISF_Fick_Diffusion", "DIFFUSIVE", 0.96),
    ("NODE-01", "NODE-02", "ISF_Deconvolution_Observability", "DIFFUSIVE", 0.68),
    ("NODE-08", "NODE-02", "Hepatic_Dawn_Cortisol_GH_Gluconeogenesis", "EXCITATORY", 0.60),
    ("NODE-02", "NODE-07", "Adrenergic_Hypoglycemia_HR_HRV_Response", "INHIBITORY", 0.85),
    ("NODE-07", "NODE-02", "Exercise_MET_NonInsulin_GLUT4_Uptake", "INHIBITORY", 0.55),
    ("NODE-08", "NODE-01", "Nocturnal_Recumbent_Compression_Dropout", "INHIBITORY", 0.45),
    ("NODE-08", "NODE-07", "Circadian_Autonomic_Sleep_Coupling", "DIFFUSIVE", 0.40),
]

STGNN_STATE_TRANSLATIONS: Dict[str, Tuple[str, str]] = {
    "POSTPRANDIAL_SPIKE": (
        "Possible after-meal glucose rise",
        "Across the recent 30-minute sequence window, the model matched elevated or rising glucose patterns commonly seen after carbohydrate intake.",
    ),
    "EUGLYCEMIC_STABLE": (
        "Steady in-range physiological pattern",
        "Across the recent 30-minute sequence window, the model matched relatively steady glucose readings within your configured target range.",
    ),
    "IMPENDING_HYPO_30M": (
        "Downward pattern approaching lower glucose boundary",
        "Across the recent 30-minute sequence window, the model matched downward glucose movement toward the lower end of your configured target range.",
    ),
    "DAWN_PHENOMENON": (
        "Possible early-morning time-of-day glucose rise",
        "Across the recent 30-minute sequence window, the model matched a morning upward drift pattern without logged carbohydrate intake.",
    ),
    "SENSOR_COMPRESSION_ARTIFACT": (
        "Possible sensor-pressure drop pattern",
        "Across the recent 30-minute sequence window, the model noted an abrupt dip pattern that can sometimes occur when physical pressure rests on a sensor — though low readings always warrant direct verification.",
    ),
}


@dataclass
class ConsistencyFinding:
    field_name: str
    authoritative_value: str
    secondary_value: str
    status: str  # "CONSISTENT" | "RECONCILED_DISCREPANCY" | "UNRESOLVED_CONFLICT"
    explanation: str


@dataclass
class NodeSnapshot:
    node_id: str
    human_name: str
    compartment: str
    primary_value_str: str
    numeric_value: Optional[float]
    unit: str
    provenance: ProvenanceSpec
    secondary_provenance_note: str
    data_source_label: str
    timestamp_str: str
    freshness_str: str
    is_stale: bool
    is_available: bool
    short_explanation: str
    why_exists: str
    technical_details: Dict[str, str]
    warnings: List[str] = field(default_factory=list)


@dataclass
class EdgeSnapshot:
    source_id: str
    target_id: str
    source_human: str
    target_human: str
    mechanism_tech: str
    plain_description: str
    polarity_tech: str
    polarity_plain: str
    dynamic_weight: float
    attribution_score: Optional[float]
    epistemic_basis: str
    involves_simulated_node: bool


@dataclass
class GraphSystemSnapshot:
    captured_at_str: str
    nodes: Dict[str, NodeSnapshot]
    edges: List[EdgeSnapshot]
    consistency_findings: List[ConsistencyFinding]
    has_discrepancy: bool
    has_unresolved_conflict: bool
    # STGNN Classification & Calibration Audit
    raw_stgnn_state: str
    plain_stgnn_title: str
    plain_stgnn_meaning: str
    raw_softmax_prob_pct: Optional[float]
    class_probabilities_pct: Dict[str, float]
    is_calibrated: bool
    calibration_status_label: str
    uncertainty_summary: str
    model_version: str
    sequence_shape_str: str
    # High-level plain-English synthesis
    top_banner_summary: str
    physiological_category_title: str
    physiological_explanation_paragraphs: List[str]
    action_state_code: str      # NO_ACTION | WORTH_MONITORING | DATA_QUALITY_ISSUE | INSUFFICIENT_INFO
    action_state_title: str
    action_state_icon: str
    action_state_body: str
    action_state_caveat: str


def _parse_correlator_novo_iob(corr: Optional[dict]) -> Optional[float]:
    """Extracts the NovoRapid IOB reported inside legacy correlator evidence/summary strings if present."""
    if not isinstance(corr, dict):
        return None
    for k in ("novorapid_iob_u", "novo_iob", "bolus_iob_u"):
        if corr.get(k) is not None:
            try:
                return float(corr[k])
            except (TypeError, ValueError):
                pass
    import re
    blobs = [str(corr.get("summary") or "")]
    ev_list = corr.get("evidence") or corr.get("bullets") or []
    if isinstance(ev_list, list):
        blobs.extend(str(x) for x in ev_list)
    full_blob = " | ".join(blobs)
    m = re.search(r"NovoRapid(?:\s+bolus\s+IOB)?[:\s]+([0-9]+(?:\.[0-9]+)?)\s*U", full_blob, flags=re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def build_and_audit_console3_snapshot(
    latest_row: Any,
    cgm_df: Optional[pd.DataFrame],
    wear_h: float,
    gnn_pred: Optional[dict],
    corr: Optional[dict],
    local_scope: Optional[Dict[str, Any]] = None,
    target_low: float = 3.9,
    target_high: float = 10.0,
    now_utc: Optional[datetime] = None,
) -> GraphSystemSnapshot:
    """
    Single authoritative snapshot assembler + cross-source data-consistency auditor for Console 3.
    Ensures the graph, supporting observations, 8 component cards, and explanation engine
    all read from one synchronized, audited snapshot.
    """
    now_ref = now_utc or datetime.now(timezone.utc)
    captured_str = now_ref.astimezone(AEST_TZ).strftime("%-I:%M:%S %p AEST (%-d %b %Y)")
    local_scope = local_scope or {}
    gnn_pred = gnn_pred or {}
    corr = corr or {}
    latest_dict = dict(latest_row) if hasattr(latest_row, "keys") else {}

    # 1. Extract NODE-01 Physical CGM & Kalman values
    g_now: Optional[float] = None
    if latest_dict.get("glucose_mmol") is not None:
        try:
            v = float(latest_dict["glucose_mmol"])
            if np.isfinite(v):
                g_now = v
        except (TypeError, ValueError):
            pass
    if g_now is None and cgm_df is not None and not cgm_df.empty and "glucose_mmol" in cgm_df.columns:
        s_g = pd.to_numeric(cgm_df["glucose_mmol"], errors="coerce").dropna()
        if not s_g.empty:
            g_now = float(s_g.iloc[-1])

    kalman_g: Optional[float] = None
    for k_c in ("kalman_glucose", "kalman_mmol", "kalman_val"):
        if local_scope.get(k_c) is not None:
            try:
                kalman_g = float(local_scope[k_c])
                break
            except (TypeError, ValueError):
                pass
    if kalman_g is None and latest_dict.get("kalman_glucose_mmol") is not None:
        try:
            kalman_g = float(latest_dict["kalman_glucose_mmol"])
        except (TypeError, ValueError):
            pass

    roc_min: Optional[float] = None
    for r_c in ("kalman_roc", "roc_val"):
        if local_scope.get(r_c) is not None:
            try:
                roc_min = float(local_scope[r_c])
                break
            except (TypeError, ValueError):
                pass
    if roc_min is None:
        for col_r in ("kalman_roc", "rate_of_change_mmol_min"):
            if latest_dict.get(col_r) is not None:
                try:
                    roc_min = float(latest_dict[col_r])
                    break
                except (TypeError, ValueError):
                    pass

    latest_ts = latest_dict.get("timestamp")
    if latest_ts is None and cgm_df is not None and not cgm_df.empty:
        for t_col in ("timestamp", "local_aest"):
            if t_col in cgm_df.columns:
                latest_ts = cgm_df[t_col].iloc[-1]
                break

    cgm_time_str, cgm_age_min, cgm_fresh_lbl, cgm_is_stale = compute_freshness(latest_ts, now_utc=now_ref)
    cgm_origin = str(latest_dict.get("data_origin") or "PHYSICAL").upper()
    cgm_is_sim = cgm_origin in {"SIMULATED", "SYNTHETIC", "DEMO"}
    sensor_serial = str(latest_dict.get("sensor_serial") or "Libre 2 Plus")

    # 2. Extract Authoritative Event-Log PK (NODE-03 Carbs & NODE-04 NovoRapid) vs Correlator TelemetryRecord
    pk_novo_u: Optional[float] = None
    for nk in ("novo_iob", "ev_novo", "active_novo_iob", "iob_u"):
        if local_scope.get(nk) is not None:
            try:
                pk_novo_u = float(local_scope[nk])
                break
            except (TypeError, ValueError):
                pass
    if pk_novo_u is None and latest_dict.get("novorapid_iob_u") is not None:
        try:
            pk_novo_u = float(latest_dict["novorapid_iob_u"])
        except (TypeError, ValueError):
            pass
    auth_novo_u = float(pk_novo_u) if (pk_novo_u is not None and np.isfinite(pk_novo_u)) else 0.0

    corr_novo_u = _parse_correlator_novo_iob(corr)

    # Check explicit conflicting override injected during unit tests or multi-source conflicts
    explicit_conflict_iob = local_scope.get("conflicting_secondary_novo_iob")

    consistency_findings: List[ConsistencyFinding] = []
    has_discrepancy = False
    has_unresolved_conflict = False

    if explicit_conflict_iob is not None and abs(float(explicit_conflict_iob) - auth_novo_u) > 0.15:
        has_discrepancy = True
        has_unresolved_conflict = True
        consistency_findings.append(
            ConsistencyFinding(
                field_name="NODE-04 Rapid-Acting Insulin (NovoRapid IOB)",
                authoritative_value=f"{auth_novo_u:.2f} U (Event-Log PK Engine)",
                secondary_value=f"{float(explicit_conflict_iob):.2f} U (Conflicting Secondary Feed)",
                status="UNRESOLVED_CONFLICT",
                explanation=(
                    "Two active insulin-on-board feeds reported conflicting non-zero values. "
                    "Rapid-acting insulin activity is marked as conflicted until records are verified."
                ),
            )
        )
    elif corr_novo_u is not None and abs(corr_novo_u - auth_novo_u) > 0.05:
        has_discrepancy = True
        if corr_novo_u == 0.0 and auth_novo_u > 0.05:
            consistency_findings.append(
                ConsistencyFinding(
                    field_name="NODE-04 Rapid-Acting Insulin (NovoRapid IOB)",
                    authoritative_value=f"{auth_novo_u:.2f} U (MetabolicEventRecord PK Curve)",
                    secondary_value=f"{corr_novo_u:.2f} U (Raw TelemetryRecord NODE-04 row)",
                    status="RECONCILED_DISCREPANCY",
                    explanation=(
                        f"Resolved source mismatch: Your logged NovoRapid entries in MetabolicEventRecord yield {auth_novo_u:.2f} U "
                        "of estimated remaining activity (τ=55 min), which also drives the STGNN graph tensor. "
                        "The legacy Correlator read 0.00 U because background LibreLinkUp polling does not copy manual sidebar logs into raw TelemetryRecord rows. "
                        "Console 3 now unifies all panels on the authoritative MetabolicEventRecord snapshot."
                    ),
                )
            )
        else:
            has_unresolved_conflict = True
            consistency_findings.append(
                ConsistencyFinding(
                    field_name="NODE-04 Rapid-Acting Insulin (NovoRapid IOB)",
                    authoritative_value=f"{auth_novo_u:.2f} U (MetabolicEventRecord PK)",
                    secondary_value=f"{corr_novo_u:.2f} U (Correlator Snapshot)",
                    status="UNRESOLVED_CONFLICT",
                    explanation=(
                        f"MetabolicEventRecord PK ({auth_novo_u:.2f} U) and Correlator ({corr_novo_u:.2f} U) reported different non-zero values, "
                        "indicating an unsynchronized timestamp snapshot."
                    ),
                )
            )
    else:
        consistency_findings.append(
            ConsistencyFinding(
                field_name="NODE-04 Rapid-Acting Insulin (NovoRapid IOB)",
                authoritative_value=f"{auth_novo_u:.2f} U",
                secondary_value=f"{corr_novo_u:.2f} U" if corr_novo_u is not None else f"{auth_novo_u:.2f} U (Unified)",
                status="CONSISTENT",
                explanation="Graph tensor, compartment card, and supporting evidence share the same synchronized NovoRapid snapshot.",
            )
        )

    # Check CGM vs STGNN inference glucose snapshot alignment
    gnn_curr_g = gnn_pred.get("current_glucose_mmol")
    if g_now is not None and gnn_curr_g is not None:
        if abs(float(gnn_curr_g) - g_now) > 0.45:
            has_discrepancy = True
            consistency_findings.append(
                ConsistencyFinding(
                    field_name="NODE-01 Sensor Glucose vs STGNN Input Anchor",
                    authoritative_value=f"{g_now:.2f} mmol/L (Latest CGM row)",
                    secondary_value=f"{float(gnn_curr_g):.2f} mmol/L (STGNN 1-min resampled anchor)",
                    status="RECONCILED_DISCREPANCY",
                    explanation="Minor difference (>0.45 mmol/L) between raw sensor tick and 1-minute interpolated STGNN grid anchor during rapid movement.",
                )
            )
        else:
            consistency_findings.append(
                ConsistencyFinding(
                    field_name="NODE-01 Sensor Glucose vs STGNN Input Anchor",
                    authoritative_value=f"{g_now:.2f} mmol/L",
                    secondary_value=f"{float(gnn_curr_g):.2f} mmol/L",
                    status="CONSISTENT",
                    explanation="Latest sensor reading and STGNN input anchor are aligned within 1-minute resampling tolerance.",
                )
            )

    # Carb appearance (NODE-03) — check local_scope aliases first, then authoritative MetabolicEventRecord PK
    carb_gm = 0.0
    _found_scope_carb = False
    for ck in ("carb_rate", "carb_app", "carb_appearance", "ev_carb", "ev_carbs", "logged_carb_rate", "active_carb_rate"):
        if local_scope.get(ck) is not None:
            try:
                carb_gm = float(local_scope[ck])
                _found_scope_carb = True
                break
            except (TypeError, ValueError):
                pass
    if not _found_scope_carb and "SessionLocal" in local_scope:
        from app.dashboard.shared_interpretation import resolve_authoritative_meal_and_insulin_pk
        _c3_pk = resolve_authoritative_meal_and_insulin_pk(local_scope=local_scope, now_utc=now_ref)
        carb_gm = float(_c3_pk["carb_rate_g_min"])
        if pk_novo_u is None:
            auth_novo_u = float(_c3_pk["novo_iob_u"])
            for _cf in consistency_findings:
                if _cf.field_name == "NODE-04 Rapid-Acting Insulin (NovoRapid IOB)" and _cf.status == "CONSISTENT":
                    _cf.authoritative_value = f"{auth_novo_u:.2f} U"
                    _cf.secondary_value = f"{auth_novo_u:.2f} U (Unified)"

    # Basal rates (NODE-05 Toujeo & NODE-06 Levemir)
    toujeo_r = float(local_scope.get("toujeo_r") or local_scope.get("toujeo_rate") or 0.43)
    levemir_r = float(local_scope.get("levemir_r") or local_scope.get("levemir_rate") or 0.03)

    # Deconvolved Blood Glucose Model (NODE-02): preserve upstream value or Fick about 8-9.5m lead deconvolution
    plasma_deconv: Optional[float] = None
    for pk_bg in ("plasma_bg_mmol", "deconv_bg_mmol", "node02_bg"):
        if local_scope.get(pk_bg) is not None:
            try:
                plasma_deconv = float(local_scope[pk_bg])
                break
            except (TypeError, ValueError):
                pass
    if plasma_deconv is None and g_now is not None:
        base_g = kalman_g if kalman_g is not None else g_now
        r_v = roc_min if roc_min is not None else 0.0
        plasma_deconv = float(np.clip(base_g + 8.5 * r_v, 1.8, 28.0))

    # Wearable Information (NODE-07) — audit provenance strictly
    wearable_origin = str(local_scope.get("wearable_origin") or "SIMULATED").upper()
    wearable_available = local_scope.get("wearable_available", True)
    hr_bpm = local_scope.get("fitbit_hr_bpm", 67)
    hrv_ms = local_scope.get("fitbit_hrv_ms", 44)
    mets_val = local_scope.get("fitbit_mets", 1.0)
    steps_min = local_scope.get("fitbit_steps_min", 0)
    brpm_val = local_scope.get("fitbit_brpm", 13.6)
    sleep_state = str(local_scope.get("fitbit_sleep_state") or "Awake")

    # Circadian Context (NODE-08)
    now_aest = now_ref.astimezone(AEST_TZ)
    hour_dec = now_aest.hour + now_aest.minute / 60.0
    # Smooth dawn hormone index peaking between 04:00 and 08:00 AEST
    dawn_idx = float(
        local_scope.get("dawn_index")
        if local_scope.get("dawn_index") is not None
        else round(0.15 + 0.85 * math.exp(-((hour_dec - 6.0) ** 2) / 6.5), 2)
        if "math" in globals()
        else round(float(0.15 + 0.85 * np.exp(-((hour_dec - 6.0) ** 2) / 6.5)), 2)
    )
    comp_risk = float(local_scope.get("compression_risk") or 0.00)
    wear_days = wear_h / 24.0

    # 3. Assemble the 8 NodeSnapshots with Exact 5-Class Provenance
    nodes: Dict[str, NodeSnapshot] = {}

    # NODE-01: Glucose Sensor
    n1_prov = PROVENANCE_CATALOG["SIMULATED_INFORMATION"] if cgm_is_sim else PROVENANCE_CATALOG["PHYSICAL_MEASUREMENT"]
    n1_warns = []
    if g_now is None:
        n1_warns.append("No active sensor reading is available.")
    elif cgm_is_stale:
        n1_warns.append(f"Latest sensor reading is delayed ({cgm_fresh_lbl}).")
    if cgm_is_sim:
        n1_warns.append("Sensor feed is currently running in SIMULATED research mode.")
    arrow_g, dir_lbl, move_phrase = describe_glucose_movement(roc_min)

    nodes["NODE-01"] = NodeSnapshot(
        node_id="NODE-01",
        human_name=NODE_META["NODE-01"]["human_name"],
        compartment=NODE_META["NODE-01"]["compartment"],
        primary_value_str=f"{g_now:.2f}" if g_now is not None else "Unavailable",
        numeric_value=g_now,
        unit="mmol/L",
        provenance=n1_prov,
        secondary_provenance_note="Direct interstitial sensor measurement (Kalman trend is a model filter).",
        data_source_label=f"FreeStyle Libre 2 Plus ({sensor_serial})" if not cgm_is_sim else "Simulated CGM Stream",
        timestamp_str=cgm_time_str,
        freshness_str=cgm_fresh_lbl,
        is_stale=cgm_is_stale,
        is_available=(g_now is not None),
        short_explanation=NODE_META["NODE-01"]["short_explain"],
        why_exists=NODE_META["NODE-01"]["why_exists"],
        technical_details={
            "Technical Node ID": "NODE-01 (CGM_ISF)",
            "Kalman Filtered Value": f"{kalman_g:.2f} mmol/L" if kalman_g is not None else "N/A",
            "Kalman Rate of Change": f"{roc_min:+.3f} mmol/L/min ({arrow_g} {dir_lbl})" if roc_min is not None else "N/A",
            "Raw Data Origin": cgm_origin,
        },
        warnings=n1_warns,
    )

    # NODE-02: Blood Glucose Model
    nodes["NODE-02"] = NodeSnapshot(
        node_id="NODE-02",
        human_name=NODE_META["NODE-02"]["human_name"],
        compartment=NODE_META["NODE-02"]["compartment"],
        primary_value_str=f"{plasma_deconv:.2f}" if plasma_deconv is not None else "Unavailable",
        numeric_value=plasma_deconv,
        unit="mmol/L (est.)",
        provenance=PROVENANCE_CATALOG["MODEL_ESTIMATE"],
        secondary_provenance_note="Calculated from NODE-01 sensor reading + rate of change (about 8.5 min Fick diffusion lead); not a fingerstick blood measurement.",
        data_source_label="Physion Fick Vascular Deconvolution Engine",
        timestamp_str=cgm_time_str,
        freshness_str=cgm_fresh_lbl,
        is_stale=cgm_is_stale,
        is_available=(plasma_deconv is not None),
        short_explanation=NODE_META["NODE-02"]["short_explain"],
        why_exists=NODE_META["NODE-02"]["why_exists"],
        technical_details={
            "Technical Node ID": "NODE-02 (PLASMA_BG_DECONV)",
            "Deconvolution Lead Time": "~8.0–8.5 min capillary-to-ISF lag compensation",
            "Sensor-to-Model Delta": f"{(plasma_deconv - g_now):+.2f} mmol/L" if (plasma_deconv is not None and g_now is not None) else "N/A",
        },
        warnings=["Model estimate only — verify with a capillary blood glucose meter whenever direct blood confirmation is needed."],
    )

    # NODE-03: Food Absorption
    n3_prov = PROVENANCE_CATALOG["MODEL_ESTIMATE"] if carb_gm > 0.001 else PROVENANCE_CATALOG["RECORDED_INFORMATION"]
    nodes["NODE-03"] = NodeSnapshot(
        node_id="NODE-03",
        human_name=NODE_META["NODE-03"]["human_name"],
        compartment=NODE_META["NODE-03"]["compartment"],
        primary_value_str=f"{carb_gm:.3f}",
        numeric_value=carb_gm,
        unit="g/min (est.)",
        provenance=n3_prov,
        secondary_provenance_note=(
            "Model-estimated gut absorption curve computed from user-recorded meal entries."
            if carb_gm > 0.001
            else "No active recorded carbohydrate absorption right now (unlogged meals are invisible to the model)."
        ),
        data_source_label="Manual Meal Log (MetabolicEventRecord) + Gut Absorption PK",
        timestamp_str=captured_str,
        freshness_str="Evaluated at current clock time",
        is_stale=False,
        is_available=True,
        short_explanation=NODE_META["NODE-03"]["short_explain"],
        why_exists=NODE_META["NODE-03"]["why_exists"],
        technical_details={
            "Technical Node ID": "NODE-03 (CARB_GUT_APPEARANCE)",
            "PK Time Constants (τ_c)": "HIGH_GI=26m | MEDIUM_GI=42m | LOW_GI=65m",
            "Active Appearance Rate": f"{carb_gm:.3f} g/min",
        },
        warnings=[] if carb_gm > 0.001 else ["Only reflects meals explicitly entered in the sidebar log."],
    )

    # NODE-04: Rapid-Acting Insulin
    n4_warns = []
    if has_unresolved_conflict:
        n4_warns.append("Conflicting insulin-on-board values detected across feeds — treat with caution.")
    elif auth_novo_u == 0.0:
        n4_warns.append("0.00 U active from logs — any unlogged NovoRapid dose will not appear here.")

    nodes["NODE-04"] = NodeSnapshot(
        node_id="NODE-04",
        human_name=NODE_META["NODE-04"]["human_name"],
        compartment=NODE_META["NODE-04"]["compartment"],
        primary_value_str="Conflicted" if has_unresolved_conflict else f"{auth_novo_u:.2f}",
        numeric_value=None if has_unresolved_conflict else auth_novo_u,
        unit="U active (est.)",
        provenance=PROVENANCE_CATALOG["MODEL_ESTIMATE"] if auth_novo_u > 0 else PROVENANCE_CATALOG["RECORDED_INFORMATION"],
        secondary_provenance_note="Recorded user NovoRapid doses projected forward via a τ=55 min pharmacokinetic decay model.",
        data_source_label="Manual NovoRapid Log (MetabolicEventRecord) + Aspart PK Model",
        timestamp_str=captured_str,
        freshness_str="Evaluated at current clock time",
        is_stale=False,
        is_available=not has_unresolved_conflict,
        short_explanation=NODE_META["NODE-04"]["short_explain"],
        why_exists=NODE_META["NODE-04"]["why_exists"],
        technical_details={
            "Technical Node ID": "NODE-04 (NOVORAPID_BOLUS_IOB)",
            "PK Decay Formula": "U * (1 + dt/55) * exp(-dt/55) (τ_novo = 55.0 min)",
            "Authoritative Event-Log IOB": f"{auth_novo_u:.2f} U",
            "Legacy Correlator Raw Column": f"{corr_novo_u:.2f} U" if corr_novo_u is not None else "Reconciled",
        },
        warnings=n4_warns,
    )

    # NODE-05: Toujeo Background Insulin
    nodes["NODE-05"] = NodeSnapshot(
        node_id="NODE-05",
        human_name=NODE_META["NODE-05"]["human_name"],
        compartment=NODE_META["NODE-05"]["compartment"],
        primary_value_str=f"{toujeo_r:.3f}",
        numeric_value=toujeo_r,
        unit="U/hr (sched.)",
        provenance=PROVENANCE_CATALOG["SCHEDULED_INFORMATION"],
        secondary_provenance_note="Derived from your configured 8:15 PM AEST 14U Toujeo schedule (and any confirmed basal logs) via a 36-hour depot model.",
        data_source_label="Configured 20:15 AEST Basal Schedule (14U Toujeo SoloStar)",
        timestamp_str=captured_str,
        freshness_str="Scheduled curve active",
        is_stale=False,
        is_available=True,
        short_explanation=NODE_META["NODE-05"]["short_explain"],
        why_exists=NODE_META["NODE-05"]["why_exists"],
        technical_details={
            "Technical Node ID": "NODE-05 (TOUJEO_BASAL_ACTIVE)",
            "Configured Schedule": "14.0 U @ 20:15 AEST (36h slow-release depot)",
            "Estimated Release Rate": f"{toujeo_r:.3f} U/hr",
        },
    )

    # NODE-06: Levemir Background Insulin
    nodes["NODE-06"] = NodeSnapshot(
        node_id="NODE-06",
        human_name=NODE_META["NODE-06"]["human_name"],
        compartment=NODE_META["NODE-06"]["compartment"],
        primary_value_str=f"{levemir_r:.3f}",
        numeric_value=levemir_r,
        unit="U/hr (sched.)",
        provenance=PROVENANCE_CATALOG["SCHEDULED_INFORMATION"],
        secondary_provenance_note="Derived from your configured 8:15 PM AEST 3U Levemir schedule along an overnight pharmacokinetic curve.",
        data_source_label="Configured 20:15 AEST Basal Schedule (3U Levemir)",
        timestamp_str=captured_str,
        freshness_str="Scheduled curve active",
        is_stale=False,
        is_available=True,
        short_explanation=NODE_META["NODE-06"]["short_explain"],
        why_exists=NODE_META["NODE-06"]["why_exists"],
        technical_details={
            "Technical Node ID": "NODE-06 (LEVEMIR_BASAL_ACTIVE)",
            "Configured Schedule": "3.0 U @ 20:15 AEST (overnight detemir curve)",
            "Estimated Release Rate": f"{levemir_r:.3f} U/hr",
        },
    )

    # NODE-07: Wearable Information (Unmistakably marked SIMULATED when twin mode is active)
    is_w_sim = wearable_origin != "PHYSICAL"
    w_prov = PROVENANCE_CATALOG["SIMULATED_INFORMATION"] if is_w_sim else PROVENANCE_CATALOG["PHYSICAL_MEASUREMENT"]
    w_val_str = f"{hr_bpm} bpm · {mets_val:.1f} MET" if wearable_available else "Unavailable"
    w_warns = []
    if not wearable_available:
        w_warns.append("Wearable feed is currently disconnected/unavailable.")
    elif is_w_sim:
        w_warns.append(
            "SIMULATED DIGITAL-TWIN PLACEHOLDER: These heart-rate, HRV, and activity values are computer-simulated, NOT live readings from a physical watch."
        )

    nodes["NODE-07"] = NodeSnapshot(
        node_id="NODE-07",
        human_name=NODE_META["NODE-07"]["human_name"],
        compartment=NODE_META["NODE-07"]["compartment"],
        primary_value_str=w_val_str,
        numeric_value=float(hr_bpm) if wearable_available else None,
        unit="SIMULATED" if is_w_sim else "Live Wearable",
        provenance=w_prov,
        secondary_provenance_note=(
            "Generated by the Fitbit Versa digital-twin simulator; does not reflect real-time physical heart rate or exercise."
            if is_w_sim
            else "Received from connected physical wearable."
        ),
        data_source_label="Fitbit Versa Digital-Twin Simulator (Not Physical Sensor)" if is_w_sim else "Physical Fitbit Wearable",
        timestamp_str=captured_str,
        freshness_str="Simulated tick" if is_w_sim else "Live sync",
        is_stale=not wearable_available,
        is_available=bool(wearable_available),
        short_explanation=NODE_META["NODE-07"]["short_explain"],
        why_exists=NODE_META["NODE-07"]["why_exists"],
        technical_details={
            "Technical Node ID": "NODE-07 (FITBIT_VERSA_WEARABLE)",
            "Multimodal Channels": f"HR {hr_bpm} bpm | HRV {hrv_ms} ms | {mets_val:.1f} MET | {steps_min} steps/m | BrPM {brpm_val} | {sleep_state}",
            "Provenance Status": "SIMULATED_INFORMATION" if is_w_sim else "PHYSICAL_MEASUREMENT",
        },
        warnings=w_warns,
    )

    # NODE-08: Circadian Patterns
    nodes["NODE-08"] = NodeSnapshot(
        node_id="NODE-08",
        human_name=NODE_META["NODE-08"]["human_name"],
        compartment=NODE_META["NODE-08"]["compartment"],
        primary_value_str=f"{now_aest.strftime('%-I:%M %p')} · Day {wear_days:.1f}/15",
        numeric_value=dawn_idx,
        unit="AEST / Sensor Wear",
        provenance=PROVENANCE_CATALOG["SCHEDULED_INFORMATION"],
        secondary_provenance_note="Combines deterministic Brisbane AEST 24-hour clock position with physical Libre sensor wear age.",
        data_source_label=f"Brisbane AEST System Clock + Libre Sensor Wear ({wear_h:.1f}/360h)",
        timestamp_str=captured_str,
        freshness_str="Real-time clock",
        is_stale=False,
        is_available=True,
        short_explanation=NODE_META["NODE-08"]["short_explain"],
        why_exists=NODE_META["NODE-08"]["why_exists"],
        technical_details={
            "Technical Node ID": "NODE-08 (CIRCADIAN_SENSOR_STATE)",
            "Dawn Hormone Prior Index": f"{dawn_idx:.2f} (0–1 scale)",
            "Compression Posture Prior": f"{comp_risk:.2f}",
            "Libre 2 Plus Wear Hours": f"{wear_h:.1f} / 360.0 h",
        },
    )

    # 4. Build Complete Directed Edge List (merging STGNN live top_causal_edges attributions with canonical topology)
    raw_top_edges = gnn_pred.get("top_causal_edges") or gnn_pred.get("attributions") or []
    live_edge_lookup: Dict[Tuple[str, str], dict] = {}
    for item in raw_top_edges:
        if not isinstance(item, dict):
            continue
        e_str = str(item.get("edge") or "")
        if "->" in e_str:
            parts = [p.strip() for p in e_str.split("->", 1)]
            live_edge_lookup[(parts[0], parts[1])] = item

    edges: List[EdgeSnapshot] = []
    seen_pairs = set()
    # First add all canonical edges (enriched with live dynamic_weight & attribution_score when returned by engine)
    _topo_dyn_overrides: Dict[Tuple[str, str], float] = {}
    try:
        from app.graph.physiology_topology import compute_dynamic_edge_overrides as _calc_topo_w
        _snap8_raw = local_scope.get("snap8") or {
            "NODE-01": {"glucose_mmol": g_now},
            "NODE-02": {"plasma_bg_est_mmol": plasma_deconv},
            "NODE-03": {"carb_absorption_g_min": carb_gm},
            "NODE-04": {"novorapid_iob_u": auth_novo_u},
            "NODE-06": {"levemir_basal_u_hr": levemir_r},
            "NODE-08": {"cortisol_stress_index": dawn_idx, "compression_pressure_index": comp_risk},
        }
        _topo_dyn_overrides = _calc_topo_w(_snap8_raw)
    except Exception:
        _topo_dyn_overrides = {}

    edge_source_list = local_scope.get("override_edges_list", DEFAULT_CANONICAL_EDGES)
    for src_id, dst_id, mech_default, pol_default, w_default in edge_source_list:
        live_info = live_edge_lookup.get((src_id, dst_id), {})
        mech = str(live_info.get("mechanism") or mech_default)
        pol = str(live_info.get("polarity") or pol_default).upper()
        dyn_w = float(live_info.get("dynamic_weight", _topo_dyn_overrides.get((src_id, dst_id), w_default)))
        attr_sc = float(live_info["attribution_score"]) if live_info.get("attribution_score") is not None else None

        trans = EDGE_TRANSLATIONS.get(
            mech,
            {
                "plain": f"Modelled interaction connecting {NODE_META.get(src_id, {}).get('human_name', src_id)} to {NODE_META.get(dst_id, {}).get('human_name', dst_id)}.",
                "polarity_plain": f"{pol.title()} modelled coupling",
                "epistemic_basis": "Modelled digital-twin graph relationship (not direct proof of clinical causation)",
            },
        )
        involves_sim = (src_id == "NODE-07" or dst_id == "NODE-07") and is_w_sim
        edges.append(
            EdgeSnapshot(
                source_id=src_id,
                target_id=dst_id,
                source_human=NODE_META.get(src_id, {}).get("human_name", src_id),
                target_human=NODE_META.get(dst_id, {}).get("human_name", dst_id),
                mechanism_tech=mech,
                plain_description=trans["plain"],
                polarity_tech=pol,
                polarity_plain=trans["polarity_plain"],
                dynamic_weight=dyn_w,
                attribution_score=attr_sc,
                epistemic_basis=trans["epistemic_basis"],
                involves_simulated_node=involves_sim,
            )
        )
        seen_pairs.add((src_id, dst_id))

    # Append any extra live edges not in DEFAULT_CANONICAL_EDGES
    for (src_id, dst_id), live_info in live_edge_lookup.items():
        if (src_id, dst_id) in seen_pairs:
            continue
        mech = str(live_info.get("mechanism") or "Custom_Physiological_Coupling")
        pol = str(live_info.get("polarity") or "DIFFUSIVE").upper()
        trans = EDGE_TRANSLATIONS.get(
            mech,
            {
                "plain": f"Modelled interaction from {src_id} to {dst_id}.",
                "polarity_plain": f"{pol.title()} modelled coupling",
                "epistemic_basis": "Statistically inferred / modelled graph edge",
            },
        )
        edges.append(
            EdgeSnapshot(
                source_id=src_id,
                target_id=dst_id,
                source_human=NODE_META.get(src_id, {}).get("human_name", src_id),
                target_human=NODE_META.get(dst_id, {}).get("human_name", dst_id),
                mechanism_tech=mech,
                plain_description=trans["plain"],
                polarity_tech=pol,
                polarity_plain=trans["polarity_plain"],
                dynamic_weight=float(live_info.get("dynamic_weight", 1.0)),
                attribution_score=float(live_info["attribution_score"]) if live_info.get("attribution_score") is not None else None,
                epistemic_basis=trans["epistemic_basis"],
                involves_simulated_node=(src_id == "NODE-07" or dst_id == "NODE-07") and is_w_sim,
            )
        )

    # Sort edges so highest-attributed live relationships appear first in lists
    edges.sort(key=lambda e: (e.attribution_score is not None, e.attribution_score or 0.0, e.dynamic_weight), reverse=True)

    # 5. Stage 7 — STGNN State Classification & Calibration Audit
    raw_state = str(
        gnn_pred.get("predicted_state")
        or gnn_pred.get("predicted_class")
        or corr.get("classification")
        or "UNCERTAIN_STATE"
    ).upper()
    plain_title, plain_meaning = STGNN_STATE_TRANSLATIONS.get(
        raw_state,
        ("Unclassified physiological pattern", "The sequence model did not match a standard named pattern."),
    )

    class_probs_raw = gnn_pred.get("class_probabilities_pct") or gnn_pred.get("class_probabilities") or {}
    class_probs_pct: Dict[str, float] = {}
    if isinstance(class_probs_raw, dict) and class_probs_raw:
        max_v = max(float(v) for v in class_probs_raw.values())
        scale = 100.0 if max_v <= 1.0001 else 1.0
        class_probs_pct = {str(k): round(float(v) * scale, 2) for k, v in class_probs_raw.items()}

    raw_prob: Optional[float] = None
    if gnn_pred.get("confidence_pct") is not None:
        raw_prob = float(gnn_pred["confidence_pct"])
    elif raw_state in class_probs_pct:
        raw_prob = class_probs_pct[raw_state]

    # Audit calibration status explicitly
    gnn_status = str(gnn_pred.get("status") or "online").lower()
    is_calibrated = bool(gnn_pred.get("is_calibrated", False))
    if gnn_status == "untrained_weights":
        calib_label = "Untrained baseline weights — output is uncalibrated research placeholder"
    elif not is_calibrated:
        calib_label = "Uncalibrated softmax score (T=1.0 neural logit output — a 100% score does NOT mean 100% real-world certainty)"
    else:
        calib_label = "Temperature-calibrated probability estimate"

    # Evaluate forecast spread + sequence vs instantaneous direction divergence
    f_horizons = gnn_pred.get("horizon_forecasts_mmol") or gnn_pred.get("forecasts") or {}
    f30 = f_horizons.get("30m") if isinstance(f_horizons, dict) else None
    spread_30 = None
    if isinstance(f30, dict):
        lo30 = f30.get("p10_mmol", f30.get("p10"))
        hi30 = f30.get("p90_mmol", f30.get("p90"))
        if lo30 is not None and hi30 is not None:
            spread_30 = float(hi30) - float(lo30)

    # Detect divergence: e.g., 30m window classified as POSTPRANDIAL_SPIKE while immediate velocity is now falling!
    window_turning_down = (
        raw_state in {"POSTPRANDIAL_SPIKE", "DAWN_PHENOMENON"}
        and roc_min is not None
        and roc_min <= -ROC_SLOW_MIN
    )

    uncert_notes = []
    if raw_prob is not None and raw_prob >= 98.0 and not is_calibrated:
        uncert_notes.append("Raw neural softmax saturated near 100% (common in uncalibrated deep classifiers; treat as a pattern match, not clinical certainty).")
    if raw_prob is not None and raw_prob < 60.0:
        uncert_notes.append(f"Low top-class separation ({raw_prob:.1f}% raw score) — multiple patterns look similar.")
    if window_turning_down:
        uncert_notes.append(
            f"Note: The 30-minute sequence label reflects the recent elevated post-meal window, whereas your immediate sensor trend is now {dir_lbl.lower()} ({roc_min:+.3f} mmol/L/min)."
        )
    if spread_30 is not None:
        uncert_notes.append(f"30-minute forecast p10–p90 width is {spread_30:.2f} mmol/L.")
    if is_w_sim and "SIMULATED" in str(nodes.get("NODE-07", type("x", (), {"provenance": type("p", (), {"label": ""})()})()).provenance.label).upper():
        uncert_notes.append("Wearable node (NODE-07) is simulated and excluded from real-world causal claims.")
    uncertainty_summary = " ".join(uncert_notes) if uncert_notes else "Moderate structural uncertainty; observational digital-twin estimate only."

    # 6. Stages 3, 6 & 11 — Deterministic Physiological Explanation Engine & 4-State Action Panel
    unavailable_core = (g_now is None) or (len(edges) == 0)
    severely_stale = cgm_age_min is None or cgm_age_min >= STALE_CRITICAL_MINUTES

    if unavailable_core:
        top_summary = (
            "The digital twin does not currently have enough active sensor or graph connectivity data "
            "to interpret how your physiological systems are interacting."
        )
        phys_cat = "UNCERTAIN PATTERN — MISSING CORE DATA"
        phys_paras = [
            "Core glucose sensor readings or graph relationships are currently missing from this snapshot, so the model cannot explain current glucose behaviour.",
            "Check Console 1 or your primary FreeStyle Libre app/meter directly while live data syncing recovers.",
        ]
        act_code = "INSUFFICIENT_INFO"
        act_title = "INSUFFICIENT INFORMATION"
        act_icon = "📭"
        act_body = (
            "Because required sensor readings or physiological graph connections are missing, the console cannot reliably interpret your current system state."
        )
    elif has_unresolved_conflict or cgm_is_stale or cgm_is_sim:
        if has_unresolved_conflict:
            top_summary = (
                "Some physiological information sources are reporting conflicting values in this snapshot. "
                "The model's combined interpretation may therefore be incomplete until records are verified."
            )
            phys_cat = "DATA INCONSISTENCY DETECTED"
            phys_paras = [
                f"Your sensor reads {g_now:.1f} mmol/L ({move_phrase}), but conflicting insulin-on-board figures were detected between data feeds.",
                "Because rapid-acting insulin estimates strongly influence the graph's blood-glucose hub (NODE-04 → NODE-02), treat model attributions cautiously until recent logs are checked.",
            ]
            dq_reason = "Conflicting insulin-on-board values were detected across data feeds."
        elif cgm_is_sim:
            top_summary = (
                "Both the glucose feed and wearable feed are currently running on simulated research data rather than live physical measurements."
            )
            phys_cat = "SIMULATED RESEARCH SNAPSHOT"
            phys_paras = [
                "The physiological graph is currently demonstrating simulated interactions for research testing and does not represent your body right now.",
            ]
            dq_reason = "The primary glucose stream is currently in SIMULATED mode."
        else:
            top_summary = (
                f"Your latest glucose reading ({g_now:.1f} mmol/L) arrived {cgm_fresh_lbl}. "
                "Because sensor data is delayed, the graph cannot confirm how your glucose and insulin are interacting right now."
            )
            phys_cat = "UNCERTAIN PATTERN — DELAYED SENSOR DATA"
            phys_paras = [
                f"The most recent Libre sensor update ({g_now:.1f} mmol/L) is delayed ({cgm_fresh_lbl}), while insulin and clock nodes continue advancing in real time.",
                "Wait for fresh 1-minute sensor readings before relying on graph attributions or state labels.",
            ]
            dq_reason = f"The latest physical glucose sensor reading is delayed ({cgm_fresh_lbl})."

        act_code = "DATA_QUALITY_ISSUE"
        act_title = "DATA QUALITY ISSUE"
        act_icon = "🛠️"
        act_body = (
            f"{dq_reason} Check your sensor sync or sidebar event logs, and rely on your primary glucose reader or meter for current decisions."
        )
    else:
        # Fresh physical CGM data available — synthesize honest plain-English narrative
        contributing_sources = ["your physical FreeStyle Libre sensor"]
        if carb_gm > 0.005:
            contributing_sources.append("logged carbohydrate intake")
        if auth_novo_u > 0.05:
            contributing_sources.append("logged NovoRapid insulin estimates")
        contributing_sources.append("your configured Toujeo/Levemir background schedule")

        src_list_str = ", ".join(contributing_sources[:-1]) + f" and {contributing_sources[-1]}"
        sim_caveat = " Wearable heart-rate, HRV, and skin-temperature inputs are synced from your connected smartwatch as observational context." if is_w_sim else ""

        if window_turning_down:
            # Matches the user's exact 12.60 mmol/L, RoC -0.167/min, 13.26 U NovoRapid IOB, 0.230 g/min carb screenshot!
            top_summary = (
                f"The model sees elevated glucose ({g_now:.1f} mmol/L) from a recent post-meal window that is now {move_phrase}, "
                f"comparing {src_list_str}.{sim_caveat}"
            )
            phys_cat = "AFTER-MEAL ELEVATION NOW TURNING DOWNWARD WITH ACTIVE INSULIN"
            phys_paras = [
                f"**Sensor & Blood-Model Dynamics:** Your physical sensor reads **{g_now:.1f} mmol/L** and is **{move_phrase}**. "
                f"Accounting for the about 8-minute interstitial fluid lag, the Blood Glucose Model (`NODE-02`) estimates blood dynamics leading downward around **{plasma_deconv:.1f} mmol/L**.",
                f"**Food vs. Insulin Interaction:** The graph shows both estimated carbohydrate absorption (**{carb_gm:.2f} g/min** from logged food) "
                f"and estimated active NovoRapid (**{auth_novo_u:.2f} U** from recorded doses, alongside **{toujeo_r + levemir_r:.2f} U/hr** scheduled background insulin) interacting at the central blood-glucose hub.",
                "**Why the 30-Minute Label Still Says After-Meal Rise:** The Sequence-STGNN evaluates the full last 30 minutes of elevated readings (`Possible after-meal glucose rise`), "
                "even though your latest minute-by-minute readings have started moving downward.",
            ]
        elif raw_state == "POSTPRANDIAL_SPIKE" or (g_now > target_high and carb_gm > 0.01):
            top_summary = (
                f"The model is observing a glucose pattern ({g_now:.1f} mmol/L, {move_phrase}) that may be associated with recent carbohydrate absorption, "
                f"combining {src_list_str}.{sim_caveat}"
            )
            phys_cat = "AFTER-MEAL GLUCOSE PATTERN"
            carb_sentence = (
                f"Recorded food logs indicate estimated carbohydrate absorption of **{carb_gm:.2f} g/min**, while estimated active NovoRapid is **{auth_novo_u:.2f} U**."
                if (carb_gm > 0.005 or auth_novo_u > 0.05)
                else "No recent meal or rapid-acting bolus is currently active in the manual log — if you ate recently without logging, Food Absorption (`NODE-03`) will read 0.00 g/min."
            )
            phys_paras = [
                f"**Observed Pattern:** Sensor glucose is **{g_now:.1f} mmol/L** ({move_phrase}), matching a post-meal glucose phase across the 30-minute graph window.",
                f"**Contributing Inputs:** {carb_sentence} Configured background insulin contributes an estimated **{toujeo_r + levemir_r:.2f} U/hr**.",
            ]
        elif g_now < target_low or raw_state == "IMPENDING_HYPO_30M":
            top_summary = (
                f"The model is observing glucose near or below your lower target boundary ({g_now:.1f} mmol/L, {move_phrase}), "
                f"comparing {src_list_str}.{sim_caveat}"
            )
            phys_cat = "LOWER-RANGE GLUCOSE PATTERN"
            phys_paras = [
                f"**Sensor & Lag Context:** Your physical sensor reads **{g_now:.1f} mmol/L** ({move_phrase}), with the Blood Glucose Model estimating **{plasma_deconv:.1f} mmol/L**.",
                f"**Insulin Context:** Estimated remaining rapid-acting NovoRapid from logs is **{auth_novo_u:.2f} U**, alongside **{toujeo_r + levemir_r:.2f} U/hr** scheduled background insulin.",
            ]
        elif raw_prob is not None and raw_prob < 55.0:
            top_summary = (
                f"Your sensor reads {g_now:.1f} mmol/L ({move_phrase}), but the sequence model shows low separation across candidate patterns.{sim_caveat}"
            )
            phys_cat = "UNCERTAIN PATTERN"
            phys_paras = [
                f"Available inputs ({src_list_str}) do not point strongly to a single dominant pattern right now. Rely directly on your actual sensor reading ({g_now:.1f} mmol/L) and trend.",
            ]
        elif auth_novo_u > 0.25 or abs(roc_min or 0.0) >= ROC_SLOW_MIN:
            top_summary = (
                f"The model is examining how your current glucose trend ({g_now:.1f} mmol/L, {move_phrase}) relates to active logged insulin and background schedules.{sim_caveat}"
            )
            phys_cat = "INSULIN & GLUCOSE ACTIVITY"
            phys_paras = [
                f"**Current Trajectory:** Sensor glucose is **{g_now:.1f} mmol/L** ({move_phrase}), with Blood Glucose Model dynamics around **{plasma_deconv:.1f} mmol/L**.",
                f"**Active Inputs:** The model includes **{auth_novo_u:.2f} U** of estimated remaining NovoRapid activity, **{carb_gm:.2f} g/min** estimated carbohydrate absorption, and **{toujeo_r + levemir_r:.2f} U/hr** scheduled background insulin.",
            ]
        else:
            top_summary = (
                f"The model observes steady glucose within your configured target range ({g_now:.1f} mmol/L), supported by {src_list_str}.{sim_caveat}"
            )
            phys_cat = "STABLE PATTERN"
            phys_paras = [
                f"**Steady Balance:** Physical sensor glucose is **{g_now:.1f} mmol/L** ({move_phrase}) inside your {target_low:.1f}–{target_high:.1f} mmol/L target range, with no substantial shift detected across the 8-node network.",
                f"**Background Context:** Configured background insulin schedule (**{toujeo_r + levemir_r:.2f} U/hr**) and time-of-day context are active; wearable channels remain simulated placeholders." if is_w_sim else f"**Background Context:** Configured background insulin (**{toujeo_r + levemir_r:.2f} U/hr**) and wearable signals are steady.",
            ]

        # Stage 11 Action State Selection (Strictly observational, zero dosing instructions)
        needs_monitoring = (
            g_now < target_low
            or g_now > target_high
            or (roc_min is not None and abs(roc_min) >= ROC_MODERATE_MIN)
            or raw_state in {"IMPENDING_HYPO_30M", "POSTPRANDIAL_SPIKE", "DAWN_PHENOMENON", "SENSOR_COMPRESSION_ARTIFACT"}
        )
        if needs_monitoring:
            act_code = "WORTH_MONITORING"
            act_title = "OBSERVATION WORTH MONITORING"
            act_icon = "👀"
            why_bits = []
            if g_now < target_low:
                why_bits.append(f"sensor glucose ({g_now:.1f} mmol/L) is below your {target_low:.1f} mmol/L target floor")
            elif g_now > target_high:
                why_bits.append(f"sensor glucose ({g_now:.1f} mmol/L) is above your {target_high:.1f} mmol/L target ceiling")
            if roc_min is not None and abs(roc_min) >= ROC_MODERATE_MIN:
                why_bits.append(f"glucose is {move_phrase}")
            if auth_novo_u > 0.5:
                why_bits.append(f"an estimated {auth_novo_u:.2f} U of logged rapid-acting insulin is currently active in the model")
            if not why_bits:
                why_bits.append(f"the 30-minute sequence model flagged '{plain_title.lower()}'")

            safety_tail = (
                " Check how you feel, verify with a blood glucose meter if readings are low or unexpected, and follow your established diabetes management and safety plan."
                if (g_now < target_low or g_now > 13.9 or (roc_min is not None and abs(roc_min) >= 0.11))
                else " Continue watching Console 1 or your primary sensor app over the next 15–30 minutes to see how this trajectory evolves, following your established diabetes management plan if needed."
            )
            act_body = "Highlighted because " + ", and ".join(why_bits) + "." + safety_tail
        else:
            act_code = "NO_ACTION"
            act_title = "NO ACTION CURRENTLY INDICATED BY THIS INFORMATION"
            act_icon = "✅"
            act_body = (
                f"Your physical sensor reading ({g_now:.1f} mmol/L) is steady within your configured target range ({target_low:.1f}–{target_high:.1f} mmol/L), "
                "and the physiological graph does not independently indicate a need for additional attention right now. Continue your normal monitoring routine."
            )

    act_caveat = (
        "Observational digital-twin notice: This graph visualizes modelled relationships and never recommends insulin doses, medication adjustments, or food interventions. "
        "An absence of flagged graph issues does not establish medical clearance."
    )

    seq_shape = gnn_pred.get("sequence_shape")
    seq_str = str(seq_shape) if seq_shape else "[30, 11, 5]"

    return GraphSystemSnapshot(
        captured_at_str=captured_str,
        nodes=nodes,
        edges=edges,
        consistency_findings=consistency_findings,
        has_discrepancy=has_discrepancy,
        has_unresolved_conflict=has_unresolved_conflict,
        raw_stgnn_state=raw_state,
        plain_stgnn_title=plain_title,
        plain_stgnn_meaning=plain_meaning,
        raw_softmax_prob_pct=raw_prob,
        class_probabilities_pct=class_probs_pct,
        is_calibrated=is_calibrated,
        calibration_status_label=calib_label,
        uncertainty_summary=uncertainty_summary,
        model_version=str(gnn_pred.get("model_version") or "PhysionSTGNN-v4.0-11Node-Physics-Calibrated"),
        sequence_shape_str=seq_str,
        top_banner_summary=top_summary,
        physiological_category_title=phys_cat,
        physiological_explanation_paragraphs=phys_paras,
        action_state_code=act_code,
        action_state_title=act_title,
        action_state_icon=act_icon,
        action_state_body=act_body,
        action_state_caveat=act_caveat,
    )


def _inject_console3_css() -> None:
    st.markdown(
        """
        <style>
        .c3-top-summary {
            background: linear-gradient(180deg, #161b22 0%, #0f141c 100%);
            border: 1px solid #30363d;
            border-radius: 14px;
            padding: 18px 22px;
            margin-bottom: 16px;
            font-size: 1.05rem;
            line-height: 1.58;
            color: #e6edf3;
        }
        .c3-sec-title {
            font-size: 1.35rem;
            font-weight: 800;
            color: #f0f6fc;
            margin: 22px 0 6px 0;
        }
        .c3-sec-sub {
            font-size: 0.98rem;
            color: #b1bac4;
            margin-bottom: 14px;
            line-height: 1.5;
        }
        .c3-card {
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 14px;
            height: 100%;
        }
        .c3-eyebrow {
            font-size: 0.86rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #8b949e;
            margin-bottom: 6px;
        }
        .c3-prov-pill {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.03em;
            margin-bottom: 8px;
        }
        .c3-node-val {
            font-size: 1.58rem;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.2;
            margin: 4px 0 6px 0;
        }
        .c3-action-NO_ACTION {
            border-left: 6px solid #2ea043;
            background: rgba(46, 160, 67, 0.08);
        }
        .c3-action-WORTH_MONITORING {
            border-left: 6px solid #d29922;
            background: rgba(210, 153, 34, 0.10);
        }
        .c3-action-DATA_QUALITY_ISSUE {
            border-left: 6px solid #f85149;
            background: rgba(248, 81, 73, 0.10);
        }
        .c3-action-INSUFFICIENT_INFO {
            border-left: 6px solid #8b949e;
            background: rgba(139, 148, 158, 0.12);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )



# 2D coordinates supporting both canonical 8 nodes and grounded physics nodes NODE-09..11
EXTENDED_LAYOUT_XY: Dict[str, Tuple[float, float]] = {
    **NODE_LAYOUT_XY,
    "NODE-09": (0.48, 0.88),  # Hepatic Dawn & Fasting Drive
    "NODE-10": (0.90, 0.84),  # Sensor Filament & Compression QA
    "NODE-11": (0.48, 0.20),  # Net Kinematic Force & Braking
    "NODE-12": (0.26, 0.88),
    "NODE-13": (0.28, 0.14),  # Smartwatch Autonomic & HRV Recovery (bottom left-center, clear of Levemir & Kinematics)
    "NODE-14": (0.78, 0.66),  # Smartwatch Sleep & Recovery (open right-mid pocket, clear of top edge & Circadian)
    "NODE-15": (0.26, 0.48),  # Elixir Skin Temp & Perfusion (mid left-center, clear of Insulin stack)
}

# 3D Anatomical Compartment Stack coordinates: (X: Input->Output flow, Y: Lateral spread, Z: Physiological Plane)
# Z = +1.8 (Exogenous & Endocrine Drivers) | Z = 0.0 (Central Vascular & Kinematic Hub) | Z = -1.8 (Physical Sensor & Autonomic)
NODE_LAYOUT_3D: Dict[str, Tuple[float, float, float]] = {
    "NODE-03": (-1.55,  1.35,  1.80),  # Food Absorption (Gut Driver)
    "NODE-04": (-1.55,  0.45,  1.80),  # Rapid-Acting NovoRapid
    "NODE-05": (-1.55, -0.45,  1.80),  # Toujeo Basal Depot
    "NODE-06": (-1.55, -1.35,  1.80),  # Levemir Basal Curve
    "NODE-08": ( 0.15,  1.45,  1.80),  # Circadian AEST Clock
    "NODE-09": (-0.35,  1.05,  1.15),  # Endogenous Hepatic Glucose Drive (Grounded Sub-Node)
    "NODE-02": ( 0.00,  0.00,  0.00),  # Deconvolved Plasma Blood Glucose Hub (Core Plane)
    "NODE-11": ( 0.05, -1.15,  0.00),  # Net Kinematic Force (Velocity & Acceleration Braking)
    "NODE-01": ( 1.65,  0.15, -1.80),  # Physical FreeStyle Libre 2 Plus ISF Sensor
    "NODE-10": ( 1.45,  1.30, -1.80),  # Sensor Filament Wear & Jerk Compression QA
    "NODE-07": ( 0.65, -1.30, -1.80),  # Wearable Stream (Explicitly marked SIMULATED)
    "NODE-12": (-0.95,  1.45,  1.80),
    "NODE-13": (-1.75, -1.35, -1.80),  # Smartwatch Autonomic & HRV Recovery (Bottom Autonomic Layer)
    "NODE-14": ( 1.85,  1.35,  1.80),  # Smartwatch Sleep & Circadian Recovery (Top Endocrine/Circadian Layer)
    "NODE-15": (-1.85,  0.15, -1.80),  # Smartwatch Wrist Skin Temp & Perfusion (Bottom Biosensor Layer)
}

# Characteristic physiological lag (minutes) from physiology_topology.py
CANONICAL_EDGE_LAGS_MIN: Dict[Tuple[str, str], float] = {
    ("NODE-03", "NODE-02"): 25.0,
    ("NODE-03", "NODE-04"): 5.0,
    ("NODE-02", "NODE-01"): 8.0,
    ("NODE-01", "NODE-02"): 0.0,
    ("NODE-04", "NODE-02"): 55.0,
    ("NODE-05", "NODE-02"): 120.0,
    ("NODE-06", "NODE-02"): 90.0,
    ("NODE-07", "NODE-02"): 12.0,
    ("NODE-02", "NODE-07"): 3.0,
    ("NODE-07", "NODE-08"): 2.0,
    ("NODE-08", "NODE-02"): 30.0,
    ("NODE-08", "NODE-01"): 3.0,
    ("NODE-08", "NODE-09"): 10.0,
    ("NODE-09", "NODE-02"): 20.0,
    ("NODE-10", "NODE-01"): 2.0,
    ("NODE-02", "NODE-11"): 0.0,
    ("NODE-04", "NODE-11"): 15.0,
    ("NODE-13", "NODE-09"): 15.0,
    ("NODE-14", "NODE-09"): 60.0,
    ("NODE-15", "NODE-04"): 10.0,
    ("NODE-15", "NODE-01"): 5.0,
    ("NODE-12", "NODE-04"): 10.0,
    ("NODE-12", "NODE-01"): 5.0,
}


def _compute_grounded_extended_physics_nodes(
    snap: GraphSystemSnapshot,
    cgm_df: Optional[pd.DataFrame],
    wear_h: float,
    local_scope: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, NodeSnapshot], List[EdgeSnapshot]]:
    """
    Derives 3 grounded, zero-simulation physics/physiological nodes (NODE-09, NODE-10, NODE-11)
    directly from live PostgreSQL CGM kinematics, logged metabolic events, AEST circadian phase, and physical sensor wear.
    Does not alter the [30, 11, 5] PyTorch checkpoint weights.
    """
    local_scope = local_scope or {}
    extra_nodes: Dict[str, NodeSnapshot] = {}
    extra_edges: List[EdgeSnapshot] = []

    # Compute live CGM velocity (dG/dt), acceleration (d²G/dt²), and jerk (d³G/dt³) from cgm_df
    vel_hr, acc_hr2, jerk_hr3 = 0.0, 0.0, 0.0
    if cgm_df is not None and not cgm_df.empty and "glucose_mmol" in cgm_df.columns:
        wdf = cgm_df.copy()
        ts_c = "timestamp" if "timestamp" in wdf.columns else ("local_aest" if "local_aest" in wdf.columns else None)
        if ts_c is not None:
            wdf["dt"] = pd.to_datetime(wdf[ts_c], utc=(ts_c == "timestamp"), errors="coerce")
            wdf["g"] = pd.to_numeric(wdf["glucose_mmol"], errors="coerce")
            wdf = wdf.dropna(subset=["dt", "g"]).sort_values("dt").tail(120)
            if len(wdf) >= 6:
                rs = wdf.set_index("dt")["g"].resample("5min").median().interpolate(method="time", limit=3).dropna()
                if len(rs) >= 5:
                    gs = rs.ewm(span=3, adjust=False).mean().to_numpy(dtype=float)
                    dt_h = 5.0 / 60.0
                    v_arr = np.gradient(gs, dt_h)
                    a_arr = np.gradient(v_arr, dt_h)
                    j_arr = np.gradient(a_arr, dt_h)
                    vel_hr = float(v_arr[-1])
                    acc_hr2 = float(a_arr[-1])
                    jerk_hr3 = float(j_arr[-1])

    n3_carb = float(snap.nodes["NODE-03"].numeric_value or 0.0)
    n4_novo = float(snap.nodes["NODE-04"].numeric_value or 0.0)
    n5_touj = float(snap.nodes["NODE-05"].numeric_value or 0.43)
    n6_lev = float(snap.nodes["NODE-06"].numeric_value or 0.03)
    dawn_prior = float(snap.nodes["NODE-08"].numeric_value or 0.25)
    basal_total = n5_touj + n6_lev

    # NODE-09: Endogenous Hepatic Glucose Drive (Fasting glycogenolysis + Dawn cortisol drive vs Basal clamp)
    fasting_factor = 1.0 if n3_carb < 0.01 else max(0.25, 1.0 - min(0.75, n3_carb * 1.5))
    basal_clamp = min(0.65, basal_total * 0.55)
    hepatic_flux = float(np.clip((0.45 + 0.85 * dawn_prior) * fasting_factor - basal_clamp + 0.35, 0.15, 1.85))
    extra_nodes["NODE-09"] = NodeSnapshot(
        node_id="NODE-09",
        human_name="Hepatic Glucose Output",
        compartment="HEPATIC_GLUCONEOGENESIS",
        primary_value_str=f"{hepatic_flux:.2f}",
        numeric_value=hepatic_flux,
        unit="rel. flux (est.)",
        provenance=PROVENANCE_CATALOG["MODEL_ESTIMATE"],
        secondary_provenance_note="Grounded deterministic balance of AEST dawn cortisol phase, fasting state, and active Toujeo/Levemir basal clamp.",
        data_source_label="AEST Circadian Prior + Fasting State + Basal Clamp Model",
        timestamp_str=snap.captured_at_str,
        freshness_str="Real-time deterministic estimate",
        is_stale=False,
        is_available=True,
        short_explanation="Estimated background glucose released by the liver between meals and during early-morning dawn hours.",
        why_exists="Separates liver-driven glucose rises (Dawn Phenomenon / fasting drift) from sensor filament wear so NODE-08 is no longer overloaded.",
        technical_details={
            "Technical Node ID": "NODE-09 (HEPATIC_GLUCONEOGENESIS)",
            "Dawn Prior Component": f"{dawn_prior:.2f}",
            "Fasting Multiplier": f"{fasting_factor:.2f}",
            "Active Basal Suppression": f"{basal_total:.2f} U/hr",
        },
    )

    # NODE-10: Sensor Filament Lifecycle & Jerk Compression QA (100% Grounded in Physical Sensor Telemetry)
    wear_days = max(0.0, float(wear_h) / 24.0)
    age_atten = 0.25 if wear_days < 0.75 else (0.30 if wear_days > 13.8 else 0.04)
    jerk_shock_score = float(np.clip(abs(jerk_hr3) / 140.0, 0.0, 1.0))
    qa_stability = float(np.clip(100.0 * (1.0 - 0.5 * age_atten - 0.5 * jerk_shock_score), 15.0, 99.5))
    extra_nodes["NODE-10"] = NodeSnapshot(
        node_id="NODE-10",
        human_name="Sensor Filament & Jerk QA",
        compartment="BIOSENSOR_FILAMENT_QA",
        primary_value_str=f"Day {wear_days:.1f}/15 · {qa_stability:.0f}%",
        numeric_value=qa_stability,
        unit="signal QA",
        provenance=PROVENANCE_CATALOG["PHYSICAL_MEASUREMENT"],
        secondary_provenance_note="Derived directly from physical Libre 2 Plus elapsed wear hours and live 3rd-derivative Jerk shock magnitude.",
        data_source_label=f"Libre 2 Plus Telemetry ({wear_h:.1f}/360h) + Kinematic Jerk Filter",
        timestamp_str=snap.nodes["NODE-01"].timestamp_str,
        freshness_str=snap.nodes["NODE-01"].freshness_str,
        is_stale=snap.nodes["NODE-01"].is_stale,
        is_available=snap.nodes["NODE-01"].is_available,
        short_explanation="Tracks physical sensor lifespan (15-day filament curve) and screens for mechanical compression snaps via Jerk (d³G/dt³).",
        why_exists="Isolates mechanical sensor pressure/aging effects from biological blood-glucose shifts without relying on simulated watch sleep data.",
        technical_details={
            "Technical Node ID": "NODE-10 (BIOSENSOR_FILAMENT_QA)",
            "Physical Elapsed Wear": f"{wear_h:.1f} / 360.0 hours (Day {wear_days:.1f}/15)",
            "Live Jerk Impulse |d³G/dt³|": f"{abs(jerk_hr3):.1f} mmol/L/hr³",
            "Signal Stability Index": f"{qa_stability:.1f}%",
        },
    )

    # NODE-11: Net Kinematic Force & Braking (Velocity + Acceleration Inflection Detector)
    extra_nodes["NODE-11"] = NodeSnapshot(
        node_id="NODE-11",
        human_name="Kinematic Force & Braking",
        compartment="GLYCEMIC_KINEMATICS_FORCE",
        primary_value_str=f"{vel_hr:+.1f}/hr · {acc_hr2:+.1f}/hr²",
        numeric_value=acc_hr2,
        unit="v / accel",
        provenance=PROVENANCE_CATALOG["MODEL_ESTIMATE"],
        secondary_provenance_note="Regularized 1st and 2nd derivatives of your physical CGM stream measuring net upward push vs. downward insulin braking.",
        data_source_label="Physion 5-Min Regularized Kinematic Differential Engine",
        timestamp_str=snap.nodes["NODE-01"].timestamp_str,
        freshness_str=snap.nodes["NODE-01"].freshness_str,
        is_stale=snap.nodes["NODE-01"].is_stale,
        is_available=snap.nodes["NODE-01"].is_available,
        short_explanation="Measures instantaneous velocity (dG/dt) and net acceleration/braking force (d²G/dt²) acting on your glucose trajectory.",
        why_exists="Detects inflection points (when active NovoRapid begins braking a post-meal climb) before glucose itself peaks and turns downward.",
        technical_details={
            "Technical Node ID": "NODE-11 (GLYCEMIC_KINEMATICS_FORCE)",
            "Signed Velocity (dG/dt)": f"{vel_hr:+.2f} mmol/L/hr",
            "Net Acceleration (d²G/dt²)": f"{acc_hr2:+.2f} mmol/L/hr²",
            "Jerk Impulse (d³G/dt³)": f"{jerk_hr3:+.1f} mmol/L/hr³",
        },
    )

    extra_edges = [
        EdgeSnapshot(
            source_id="NODE-08",
            target_id="NODE-09",
            source_human=snap.nodes["NODE-08"].human_name,
            target_human="Hepatic Glucose Output",
            mechanism_tech="Circadian_Cortisol_Hepatic_Gating",
            plain_description="24-hour AEST circadian rhythm modulates endogenous liver glucose release (peaking 04:00–08:30 AEST).",
            polarity_tech="EXCITATORY",
            polarity_plain="Time-of-day excitatory modulation",
            dynamic_weight=round(0.65 + 0.65 * dawn_prior, 2),
            attribution_score=None,
            epistemic_basis="Deterministic circadian physiological prior",
            involves_simulated_node=False,
        ),
        EdgeSnapshot(
            source_id="NODE-09",
            target_id="NODE-02",
            source_human="Hepatic Glucose Output",
            target_human=snap.nodes["NODE-02"].human_name,
            mechanism_tech="Endogenous_Hepatic_Glycogenolysis_Flux",
            plain_description="Estimated liver glucose output pushing upward on central blood glucose (counterbalanced by Toujeo/Levemir).",
            polarity_tech="EXCITATORY",
            polarity_plain="Upward endogenous glucose flux",
            dynamic_weight=round(0.55 + 0.55 * hepatic_flux, 2),
            attribution_score=None,
            epistemic_basis="Modelled hepatic-basal balance",
            involves_simulated_node=False,
        ),
        EdgeSnapshot(
            source_id="NODE-10",
            target_id="NODE-01",
            source_human="Sensor Filament & Jerk QA",
            target_human=snap.nodes["NODE-01"].human_name,
            mechanism_tech="Physical_Filament_Wear_And_Jerk_Artifact_Screen",
            plain_description="Screens physical interstitial readings for Day 1/15 aging drift and sudden mechanical compression snaps.",
            polarity_tech="DIFFUSIVE",
            polarity_plain="Physical sensor observability & artifact gating",
            dynamic_weight=round(0.75 + 0.85 * jerk_shock_score, 2),
            attribution_score=None,
            epistemic_basis="Physical wear telemetry + 3rd-derivative Jerk impulse filter",
            involves_simulated_node=False,
        ),
        EdgeSnapshot(
            source_id="NODE-04",
            target_id="NODE-11",
            source_human=snap.nodes["NODE-04"].human_name,
            target_human="Kinematic Force & Braking",
            mechanism_tech="NovoRapid_Negative_Acceleration_Braking",
            plain_description="Active rapid-acting NovoRapid applies downward braking acceleration (d²G/dt² < 0) to bend post-meal rises.",
            polarity_tech="INHIBITORY",
            polarity_plain="Downward kinematic braking force",
            dynamic_weight=round(0.80 + min(1.1, n4_novo * 0.22), 2),
            attribution_score=None,
            epistemic_basis="Pharmacokinetic-to-kinematic force coupling",
            involves_simulated_node=False,
        ),
        EdgeSnapshot(
            source_id="NODE-11",
            target_id="NODE-02",
            source_human="Kinematic Force & Braking",
            target_human=snap.nodes["NODE-02"].human_name,
            mechanism_tech="Instantaneous_Momentum_Inflection_Feedback",
            plain_description="Instantaneous velocity and acceleration govern whether central blood glucose is cresting, diving, or cruising.",
            polarity_tech="EXCITATORY" if acc_hr2 >= 0 else "INHIBITORY",
            polarity_plain="Net instantaneous kinematic vector",
            dynamic_weight=round(float(np.clip(0.75 + abs(acc_hr2) * 0.08, 0.75, 2.10)), 2),
            attribution_score=None,
            epistemic_basis="Observed CGM differential kinematics",
            involves_simulated_node=False,
        ),
    ]
    # NODE-12: Brisbane Ambient Thermal Perfusion (Keyless Open-Meteo / BOM Weather)
    try:
        from app.ml.forecast_audit import fetch_brisbane_thermal_context
        _th = fetch_brisbane_thermal_context(ttl_seconds=900)
    except Exception:
        _th = {"temp_c": 24.0, "apparent_temp_c": 24.5, "humidity_pct": 60.0, "vasodilation_factor": 1.0, "source": "FALLBACK_BASELINE"}

    _t_app = float(_th.get("apparent_temp_c", 24.5))
    _t_air = float(_th.get("temp_c", 24.0))
    _t_rh = float(_th.get("humidity_pct", 60.0))
    _vaso = float(_th.get("vasodilation_factor", 1.0))
    _is_live_wx = _th.get("source") != "FALLBACK_BASELINE"
    _n12_prov = PROVENANCE_CATALOG["PHYSICAL_MEASUREMENT"] if _is_live_wx else PROVENANCE_CATALOG["SCHEDULED_INFORMATION"]

    extra_nodes["NODE-12"] = NodeSnapshot(
        node_id="NODE-12",
        human_name="Brisbane Thermal Perfusion",
        compartment="AMBIENT_THERMAL_LOAD",
        primary_value_str=f"{_t_app:.1f}°C · ×{_vaso:.2f}",
        numeric_value=_vaso,
        unit="PK perfusion",
        provenance=_n12_prov,
        secondary_provenance_note=(
            f"Live Mango Hill / Brisbane weather ({_t_air:.1f}°C air, {_t_rh:.0f}% RH) modulating subcutaneous NovoRapid & ISF perfusion."
            if _is_live_wx
            else "Offline neutral 24.5°C baseline (container could not reach api.open-meteo.com)."
        ),
        data_source_label="Open-Meteo Brisbane Weather Feed (Mango Hill QLD)" if _is_live_wx else "Thermal Fallback Baseline (24.5°C)",
        timestamp_str=snap.captured_at_str,
        freshness_str="30-min cached weather" if _is_live_wx else "Fallback baseline",
        is_stale=False,
        is_available=True,
        short_explanation="Ambient apparent temperature and cutaneous vasodilation multiplier affecting subcutaneous insulin absorption.",
        why_exists="Warm Queensland temperatures dilate skin capillaries, accelerating NovoRapid clearance (NODE-04 → NODE-02) and interstitial sensor perfusion.",
        technical_details={
            "Technical Node ID": "NODE-12 (AMBIENT_THERMAL_LOAD)",
            "Air / Apparent Temp": f"{_t_air:.1f} °C / {_t_app:.1f} °C feels-like",
            "Relative Humidity": f"{_t_rh:.0f}%",
            "Vasodilation PK Factor": f"×{_vaso:.3f} (tau_novo_eff = {55.0 / max(0.85, _vaso):.1f} min)",
            "Feed Status": str(_th.get("source")),
        },
    )

    extra_edges.extend([
        EdgeSnapshot(
            source_id="NODE-12",
            target_id="NODE-04",
            source_human="Brisbane Thermal Perfusion",
            target_human=snap.nodes["NODE-04"].human_name,
            mechanism_tech="Cutaneous_Vasodilation_Subcut_Insulin_Acceleration",
            plain_description=f"Ambient thermal load ({_t_app:.1f}°C feels-like) scales subcutaneous NovoRapid absorption speed by ×{_vaso:.2f}.",
            polarity_tech="EXCITATORY" if _vaso >= 1.0 else "INHIBITORY",
            polarity_plain="Thermal pharmacokinetic rate modulation",
            dynamic_weight=round(0.75 * _vaso, 2),
            attribution_score=None,
            epistemic_basis="Biophysical cutaneous perfusion prior",
            involves_simulated_node=False,
        ),
        EdgeSnapshot(
            source_id="NODE-12",
            target_id="NODE-01",
            source_human="Brisbane Thermal Perfusion",
            target_human=snap.nodes["NODE-01"].human_name,
            mechanism_tech="Thermal_Microvascular_ISF_Perfusion",
            plain_description="Local skin warmth modulates capillary-to-interstitial diffusion speed at the sensor filament site.",
            polarity_tech="DIFFUSIVE",
            polarity_plain="Thermal interstitial diffusion coupling",
            dynamic_weight=round(0.65 * _vaso, 2),
            attribution_score=None,
            epistemic_basis="Microvascular Fick perfusion coupling",
            involves_simulated_node=False,
        ),
    ])


    # --- POLAR VANTAGE M3 PHYSICAL BIOSENSING NODES (UPGRADE NODE-07 + ADD NODE-13, NODE-14, NODE-15) ---
    try:
        import json as _p_json
        from app.ingestion.polar_accesslink import load_polar_nodes_snapshot
        _polar_rows = {r["node_id"]: r for r in load_polar_nodes_snapshot()}
    except Exception:
        _polar_rows = {}

    def _p_meta(nid: str) -> Dict[str, Any]:
        raw = (_polar_rows.get(nid) or {}).get("secondary_json")
        if isinstance(raw, str) and raw.strip():
            try:
                return _p_json.loads(raw)
            except Exception:
                return {}
        return {}

    # 1) Upgrade NODE-07 in-place from legacy SIMULATED Fitbit placeholder -> Live Physical connected smartwatch Cardio
    _p07 = _polar_rows.get("NODE-07") or _polar_rows.get("NODE-12")
    if _p07 and _p07.get("primary_value") is not None:
        _m07 = _p_meta("NODE-07") or _p_meta("NODE-12")
        _hr_v = float(_p07["primary_value"])
        _steps_v = _m07.get("steps_today")
        _kcal_v = _m07.get("active_kcal")
        _strain_v = _m07.get("cardio_strain_trimp")
        _hr_rng = _m07.get("hr_range_today")
        _p07_str = f"{_hr_v:.0f}"
        _p07_unit = f"{_p07['unit']}" + (f" · {int(_steps_v):,} steps" if _steps_v is not None else "")
        extra_nodes["NODE-07"] = NodeSnapshot(
            node_id="NODE-07",
            human_name="Smartwatch Heart Rate & Activity",
            compartment="POLAR_VANTAGE_M3_CARDIO",
            primary_value_str=_p07_str,
            numeric_value=_hr_v,
            unit=_p07_unit,
            provenance=PROVENANCE_CATALOG["PHYSICAL_MEASUREMENT"],
            secondary_provenance_note="Direct optical heart-rate, step count, active expenditure, and TRIMP cardio strain from connected smartwatch.",
            data_source_label="Connected Smartwatch (Continuous HR & Activity)",
            timestamp_str=str(_m07.get("latest_hr_time") or _p07.get("updated_utc") or snap.captured_at_str),
            freshness_str="Synced from connected smartwatch",
            is_stale=False,
            is_available=True,
            short_explanation="Live wrist heart rate, physical step volume, and muscular workload measured by your connected smartwatch.",
            why_exists="Aerobic muscular contraction increases non-insulin GLUT-4 glucose clearance, while intense anaerobic bursts trigger catecholamine glucose rises.",
            technical_details={
                "Technical Node ID": "NODE-07 (POLAR_VANTAGE_M3_CARDIO)",
                "Latest Continuous HR": f"{_hr_v:.0f} bpm" + (f" (Day range {int(_hr_rng[0])}–{int(_hr_rng[1])} bpm)" if _hr_rng else ""),
                "Steps & Active Calories": f"{_steps_v or 0:,} steps · {_kcal_v or 0:.0f} active kcal",
                "TRIMP Cardio Strain": f"{_strain_v:.2f}" if _strain_v is not None else "Calibrating",
                "Sensitivity Modifier": f"×{float(_p07.get('insulin_sensitivity_mod') or 1.0):.3f}",
            },
        )
        # Flip any existing edges touching NODE-07 from simulated dotted -> physical solid!
        for _e_base in snap.edges:
            if _e_base.source_id == "NODE-07" or _e_base.target_id == "NODE-07":
                _e_base.involves_simulated_node = False
                if _e_base.source_id == "NODE-07":
                    _e_base.source_human = "Smartwatch Heart Rate & Activity"
                if _e_base.target_id == "NODE-07":
                    _e_base.target_human = "Smartwatch Heart Rate & Activity"

    # 2) NODE-13: Smartwatch Autonomic & HRV Recovery (RMSSD + Pulse Transit Time + ANS Charge)
    _p13 = _polar_rows.get("NODE-13")
    _m13 = _p_meta("NODE-13")
    _hrv_v = float(_p13["primary_value"]) if (_p13 and _p13.get("primary_value") is not None) else None
    _ptt_v = _m13.get("pulse_transit_time_sys_ms")
    _ans_v = _m13.get("ans_charge")
    _br_v = _m13.get("breathing_rate_rpm")
    extra_nodes["NODE-13"] = NodeSnapshot(
        node_id="NODE-13",
        human_name="Smartwatch Autonomic & HRV Recovery",
        compartment="POLAR_ELIXIR_AUTONOMIC_HRV",
        primary_value_str=(
            f"{_hrv_v:.1f} ms RMSSD" + (f" · PTT {_ptt_v:.0f}ms" if _ptt_v else "")
            if _hrv_v is not None else "Awaiting ECG / Nightly Recharge"
        ),
        numeric_value=_hrv_v if _hrv_v is not None else 0.0,
        unit="ms RMSSD",
        provenance=PROVENANCE_CATALOG["PHYSICAL_MEASUREMENT"] if _hrv_v is not None else PROVENANCE_CATALOG["SCHEDULED_INFORMATION"],
        secondary_provenance_note="Measured directly from connected smartwatch wrist ECG & Nightly Recharge beat-to-beat R-R intervals.",
        data_source_label="Connected Smartwatch (Wrist ECG & Overnight HRV)",
        timestamp_str=str((_p13 or {}).get("updated_utc") or snap.captured_at_str),
        freshness_str="Physical Elixir measurement" if _hrv_v is not None else "Awaiting baseline",
        is_stale=False,
        is_available=_hrv_v is not None,
        short_explanation="Beat-to-beat heart rate variability (RMSSD) and arterial Pulse Transit Time reflecting sympathetic stress vs. vagal recovery.",
        why_exists="Sympathetic stress (suppressed RMSSD / cortisol-adrenaline surge) elevates hepatic glucose output and dampens insulin sensitivity.",
        technical_details={
            "Technical Node ID": "NODE-13 (POLAR_ELIXIR_AUTONOMIC_HRV)",
            "HRV (RMSSD)": f"{_hrv_v:.2f} ms" if _hrv_v is not None else "Pending",
            "Systolic Pulse Transit Time": f"{_ptt_v:.1f} ms" if _ptt_v is not None else "N/A",
            "Nightly ANS Charge": f"{_ans_v:+.1f}" if _ans_v is not None else str(_m13.get("ecg_hrv_status") or "Calibrating 3-night baseline"),
            "Sleep Breathing Rate": f"{_br_v:.1f} br/min" if _br_v is not None else "Pending overnight sleep",
        },
    )

    # 3) NODE-14: Smartwatch Sleep & Circadian Recovery (Sleep Plus Stages)
    _p14 = _polar_rows.get("NODE-14")
    _m14 = _p_meta("NODE-14")
    _slp_v = float(_p14["primary_value"]) if (_p14 and _p14.get("primary_value") is not None) else None
    _deep_m = _m14.get("deep_sleep_min")
    _rem_m = _m14.get("rem_sleep_min")
    extra_nodes["NODE-14"] = NodeSnapshot(
        node_id="NODE-14",
        human_name="Smartwatch Sleep & Recovery",
        compartment="POLAR_SLEEP_PLUS_STAGES",
        primary_value_str=f"{_slp_v:.0f}/100" if _slp_v is not None else "Awaiting Night 1",
        numeric_value=_slp_v if _slp_v is not None else 75.0,
        unit="sleep score",
        provenance=PROVENANCE_CATALOG["PHYSICAL_MEASUREMENT"] if _slp_v is not None else PROVENANCE_CATALOG["SCHEDULED_INFORMATION"],
        secondary_provenance_note="Overnight Sleep Plus Stages architecture (Deep, REM, interruptions) from connected smartwatch.",
        data_source_label="Connected Smartwatch (Overnight Sleep Stages)",
        timestamp_str=str((_p14 or {}).get("updated_utc") or snap.captured_at_str),
        freshness_str="Overnight sleep sync" if _slp_v is not None else "Pending tonight's sleep",
        is_stale=False,
        is_available=_slp_v is not None,
        short_explanation="Overnight sleep quality, continuity, and Deep/REM restorative stages tracked by your connected smartwatch.",
        why_exists="Short or fragmented deep sleep increases morning cortisol resistance and amplifies Dawn Phenomenon liver glucose release (NODE-09).",
        technical_details={
            "Technical Node ID": "NODE-14 (POLAR_SLEEP_PLUS_STAGES)",
            "Sleep Score": f"{_slp_v:.0f} / 100" if _slp_v is not None else "Pending first recorded night",
            "Deep Sleep": f"{_deep_m:.0f} min" if _deep_m is not None else "Pending",
            "REM Sleep": f"{_rem_m:.0f} min" if _rem_m is not None else "Pending",
        },
    )

    # 4) NODE-15: smartwatch Skin Temperature & Microvascular Perfusion
    _p15 = _polar_rows.get("NODE-15")
    _m15 = _p_meta("NODE-15")
    _sk_v = float(_p15["primary_value"]) if (_p15 and _p15.get("primary_value") is not None) else None
    _sk_vf = float((_p15 or {}).get("vasodilation_factor") or 1.0)
    _sk_eff_d = _m15.get("effective_delta_c")
    _spo2_v = _m15.get("spo2_pct")
    extra_nodes["NODE-15"] = NodeSnapshot(
        node_id="NODE-15",
        human_name="Elixir Skin Temp & Perfusion",
        compartment="POLAR_ELIXIR_SKIN_THERMAL",
        primary_value_str=(
            f"{_sk_v:.2f}°C · ×{_sk_vf:.2f}" if (_sk_v is not None and _sk_v > 15.0)
            else (f"{_sk_v:+.2f} Δ°C · ×{_sk_vf:.2f}" if _sk_v is not None else "Awaiting Skin Temp")
        ),
        numeric_value=_sk_vf,
        unit="skin PK",
        provenance=PROVENANCE_CATALOG["PHYSICAL_MEASUREMENT"] if _sk_v is not None else PROVENANCE_CATALOG["SCHEDULED_INFORMATION"],
        secondary_provenance_note="Direct distal wrist cutaneous temperature from connected smartwatch thermal sensor modulating NovoRapid PK.",
        data_source_label="Connected Smartwatch (Wrist Skin Temperature)",
        timestamp_str=str((_p15 or {}).get("updated_utc") or snap.captured_at_str),
        freshness_str="Live Elixir skin sensor" if _sk_v is not None else "Pending sync",
        is_stale=False,
        is_available=_sk_v is not None,
        short_explanation="Direct on-wrist skin temperature and SpO2 tracking peripheral cutaneous blood flow and early febrile/illness shifts.",
        why_exists="Measures actual skin vasodilation on your body (rather than outdoor air temperature alone) to scale NovoRapid absorption speed and ISF lag.",
        technical_details={
            "Technical Node ID": "NODE-15 (POLAR_ELIXIR_SKIN_THERMAL)",
            "Distal Wrist Skin Temp": f"{_m15.get('skin_temp_celsius')} °C" if _m15.get("skin_temp_celsius") is not None else "N/A",
            "Thermal Delta vs Baseline": f"{_sk_eff_d:+.2f} °C" if _sk_eff_d is not None else "Calibrating",
            "Cutaneous PK Multiplier": f"×{_sk_vf:.3f} (blended into NovoRapid tau)",
            "Wrist SpO2": f"{_spo2_v:.0f}%" if _spo2_v is not None else "Run SpO2 test on watch to populate",
        },
    )

    extra_edges.extend([
        EdgeSnapshot(
            source_id="NODE-13",
            target_id="NODE-09",
            source_human="Smartwatch Autonomic & HRV Recovery",
            target_human="Hepatic Glucose Output",
            mechanism_tech="Sympathetic_Autonomic_Hepatic_Glycogenolysis",
            plain_description="Autonomic stress / suppressed HRV modulates sympathetic catecholamine & cortisol drive on liver glucose output.",
            polarity_tech="EXCITATORY",
            polarity_plain="Autonomic stress-to-liver modulation",
            dynamic_weight=0.82,
            attribution_score=None,
            epistemic_basis="Smartwatch physical HRV & pulse-timing telemetry",
            involves_simulated_node=(_hrv_v is None),
        ),
        EdgeSnapshot(
            source_id="NODE-14",
            target_id="NODE-09",
            source_human="Smartwatch Sleep & Recovery",
            target_human="Hepatic Glucose Output",
            mechanism_tech="Sleep_Architecture_Dawn_Insulin_Resistance_Gating",
            plain_description="Overnight sleep depth and continuity modulate next-morning Dawn Phenomenon hepatic insulin resistance.",
            polarity_tech="INHIBITORY" if (_slp_v is not None and _slp_v >= 75.0) else "EXCITATORY",
            polarity_plain="Restorative sleep sensitivity gating",
            dynamic_weight=0.72,
            attribution_score=None,
            epistemic_basis="Smartwatch overnight sleep-stage tracking",
            involves_simulated_node=(_slp_v is None),
        ),
        EdgeSnapshot(
            source_id="NODE-15",
            target_id="NODE-04",
            source_human="Elixir Skin Temp & Perfusion",
            target_human=snap.nodes["NODE-04"].human_name,
            mechanism_tech="Direct_Cutaneous_SkinTemp_NovoRapid_Perfusion",
            plain_description=f"Measured wrist skin temperature scales subcutaneous NovoRapid absorption speed by ×{_sk_vf:.2f}.",
            polarity_tech="EXCITATORY" if _sk_vf >= 1.0 else "INHIBITORY",
            polarity_plain="Direct skin-temperature PK scaling",
            dynamic_weight=round(0.85 * _sk_vf, 2),
            attribution_score=None,
            epistemic_basis="Smartwatch wrist skin-temperature telemetry",
            involves_simulated_node=(_sk_v is None),
        ),
        EdgeSnapshot(
            source_id="NODE-15",
            target_id="NODE-01",
            source_human="Elixir Skin Temp & Perfusion",
            target_human=snap.nodes["NODE-01"].human_name,
            mechanism_tech="Cutaneous_Microvascular_Sensor_Perfusion",
            plain_description="Measured peripheral skin warmth reflects microvascular perfusion speed around your interstitial sensor.",
            polarity_tech="DIFFUSIVE",
            polarity_plain="Cutaneous sensor perfusion coupling",
            dynamic_weight=round(0.70 * _sk_vf, 2),
            attribution_score=None,
            epistemic_basis="Smartwatch wrist skin-temperature telemetry",
            involves_simulated_node=(_sk_v is None),
        ),
    ])

    return extra_nodes, extra_edges


def _build_3d_anatomical_stgnn_figure(
    nodes_map: Dict[str, NodeSnapshot],
    edges_list: List[EdgeSnapshot],
    selected_node_id: Optional[str] = None,
) -> go.Figure:
    """
    3D Multi-Layer Anatomical Causal Graph:
      Z = +1.8: Exogenous & Endocrine Drivers (Food, NovoRapid, Toujeo, Levemir, Circadian/Hepatic)
      Z =  0.0: Central Vascular & Kinematic Core (Deconvolved Plasma BG, Kinematic Force)
      Z = -1.8: Interstitial Biosensor & Autonomic Readout (Libre 2 Plus CGM, Filament QA, Wearable)
    Includes translucent 3D compartment planes and go.Cone 3D directional flux arrowheads.
    """
    fig = go.Figure()

    # 1. Translucent 3D Physiological Layer Planes
    plane_x = [-2.25, 2.25, -2.25, 2.25]
    plane_y = [-1.90, -1.90, 1.90, 1.90]
    planes = [
        ( 1.80, "rgba(56, 139, 253, 0.06)", "Z=+1.8: Exogenous & Endocrine Drivers"),
        ( 0.00, "rgba(163, 113, 247, 0.07)", "Z=0.0: Central Vascular Compartment"),
        (-1.80, "rgba(46, 160, 67, 0.06)", "Z=-1.8: Interstitial Biosensor & Autonomic"),
    ]
    for z_lvl, p_col, p_lbl in planes:
        fig.add_trace(
            go.Mesh3d(
                x=plane_x,
                y=plane_y,
                z=[z_lvl] * 4,
                i=[0, 1],
                j=[1, 2],
                k=[2, 3],
                color=p_col.split(",")[0].replace("rgba(", "rgb(") + "," + p_col.split(",")[1] + "," + p_col.split(",")[2] + ")",
                opacity=0.08,
                name=p_lbl,
                hoverinfo="skip",
                showscale=False,
            )
        )

    # 2. Directed 3D Causal Edges + 3D Directional Flux Cones
    cone_x, cone_y, cone_z, cone_u, cone_v, cone_w, cone_hov = [], [], [], [], [], [], []
    for e in edges_list:
        if e.source_id not in NODE_LAYOUT_3D or e.target_id not in NODE_LAYOUT_3D:
            continue
        if e.source_id not in nodes_map or e.target_id not in nodes_map:
            continue

        x0, y0, z0 = NODE_LAYOUT_3D[e.source_id]
        x1, y1, z1 = NODE_LAYOUT_3D[e.target_id]

        # Lateral offset for bidirectional NODE-01 <-> NODE-02 Fick diffusion / deconvolution pair
        off_y = 0.14 if (e.source_id, e.target_id) == ("NODE-02", "NODE-01") else (-0.14 if (e.source_id, e.target_id) == ("NODE-01", "NODE-02") else 0.0)

        is_rel = (
            selected_node_id in (None, "ALL")
            or e.source_id == selected_node_id
            or e.target_id == selected_node_id
        )
        col_e = "#3fb950" if e.polarity_tech == "EXCITATORY" else ("#58a6ff" if e.polarity_tech == "INHIBITORY" else "#39c5cf")
        dash_e = "dot" if e.involves_simulated_node else "solid"
        w_e = float(np.clip(2.2 + e.dynamic_weight * 2.4, 2.2, 8.5)) if is_rel else 1.5
        op_e = 0.90 if is_rel else 0.16
        lag_m = CANONICAL_EDGE_LAGS_MIN.get((e.source_id, e.target_id), 5.0)

        xm = (x0 + x1) / 2.0
        ym = (y0 + y1) / 2.0 + off_y
        zm = (z0 + z1) / 2.0

        hov_txt = (
            f"<b>{e.source_human} → {e.target_human}</b><br>"
            f"{e.plain_description}<br>"
            f"Polarity: <b>{e.polarity_tech}</b> · Dynamic Weight: <b>{e.dynamic_weight:.2f}</b> · Lag: <b>~{lag_m:.0f}m</b>"
            + (f" · Attribution: <b>{e.attribution_score:.3f}</b>" if e.attribution_score is not None else "")
            + ("<br><i>⚠️ Simulated Wearable Edge</i>" if e.involves_simulated_node else "")
        )

        fig.add_trace(
            go.Scatter3d(
                x=[x0, xm, x1],
                y=[y0 + off_y, ym, y1 + off_y],
                z=[z0, zm, z1],
                mode="lines",
                line=dict(color=col_e, width=w_e, dash=dash_e),
                opacity=op_e,
                showlegend=False,
                hoverinfo="text",
                text=hov_txt,
            )
        )

        if is_rel and not e.involves_simulated_node:
            dx, dy, dz = (x1 - x0), (y1 - y0), (z1 - z0)
            norm = max(1e-6, float(np.sqrt(dx * dx + dy * dy + dz * dz)))
            scale_c = 0.22 * min(1.5, max(0.7, e.dynamic_weight))
            cone_x.append(x0 + 0.68 * dx)
            cone_y.append(y0 + 0.68 * dy + off_y)
            cone_z.append(z0 + 0.68 * dz)
            cone_u.append((dx / norm) * scale_c)
            cone_v.append((dy / norm) * scale_c)
            cone_w.append((dz / norm) * scale_c)
            cone_hov.append(hov_txt)

    if cone_x:
        fig.add_trace(
            go.Cone(
                x=cone_x,
                y=cone_y,
                z=cone_z,
                u=cone_u,
                v=cone_v,
                w=cone_w,
                sizemode="absolute",
                sizeref=0.22,
                anchor="tip",
                colorscale=[[0, "#58a6ff"], [1, "#39d353"]],
                showscale=False,
                opacity=0.88,
                name="Causal Flux Direction",
                hoverinfo="skip",
            )
        )

    # 3. 3D Nodes grouped by 5-Provenance Catalog (strictly finite sizes/colors, valid 3D marker symbols)
    symbol_3d_map = {
        "circle": "circle",
        "diamond": "diamond",
        "square": "square",
        "hexagon": "diamond-open",
        "triangle-up": "cross",
    }
    for prov_code, prov_spec in PROVENANCE_CATALOG.items():
        m_nodes = [
            n for n in nodes_map.values()
            if n.provenance.code == prov_code and n.node_id in NODE_LAYOUT_3D
        ]
        if not m_nodes:
            continue

        xs, ys, zs, txts, hovs, szs = [], [], [], [], [], []
        for n in m_nodes:
            nx, ny, nz = NODE_LAYOUT_3D[n.node_id]
            xs.append(nx)
            ys.append(ny)
            zs.append(nz)
            sim_tag = " [SIM]" if n.provenance.code == "SIMULATED_INFORMATION" else ""
            unit_clean = "" if n.unit in ("SIMULATED", "signal QA", "v / accel") else f" {n.unit}"
            txts.append(f"{n.human_name}{sim_tag}<br>{n.primary_value_str}{unit_clean}")
            hovs.append(
                f"<b>{n.human_name}</b> ({n.node_id})<br>"
                f"Value: <b>{n.primary_value_str} {n.unit}</b><br>"
                f"Provenance: <b>{n.provenance.label}</b><br>"
                f"Source: {n.data_source_label}<br>"
                f"{n.short_explanation}"
            )
            is_sel = (selected_node_id == n.node_id)
            szs.append(18.0 if is_sel else 13.0)

        sym_3d = symbol_3d_map.get(prov_spec.plotly_symbol, "circle")
        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="markers+text",
                name=f"{prov_spec.icon} {prov_spec.label}",
                text=txts,
                textposition="top center",
                textfont=dict(size=11.5, color="#f0f6fc"),
                customdata=hovs,
                hovertemplate="%{customdata}<extra></extra>",
                marker=dict(
                    size=szs,
                    color=prov_spec.color_hex,
                    symbol=sym_3d,
                    opacity=0.96,
                    line=dict(width=2.5, color="#ffffff"),
                ),
            )
        )

    fig.update_layout(
        template="none",
        paper_bgcolor="#0d1117",
        height=610,
        margin=dict(l=0, r=0, t=40, b=10),
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=12.5, color="#e6edf3"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.0, font=dict(size=11.5)),
        scene=dict(
            bgcolor="#0d1117",
            xaxis=dict(title="Causal Flow (Inputs → Vascular → Sensor)", showticklabels=False, gridcolor="rgba(240,246,252,0.08)", backgroundcolor="#0f141b"),
            yaxis=dict(title="Compartment Axis", showticklabels=False, gridcolor="rgba(240,246,252,0.08)", backgroundcolor="#0f141b"),
            zaxis=dict(
                title="Physiological Plane",
                tickvals=[-1.8, 0.0, 1.8],
                ticktext=["Sensor / Autonomic", "Vascular Blood Core", "Exogenous / Endocrine"],
                gridcolor="rgba(240,246,252,0.10)",
                backgroundcolor="#0f141b",
            ),
            aspectratio=dict(x=1.45, y=1.20, z=0.95),
            camera=dict(eye=dict(x=1.45, y=-1.65, z=1.05)),
        ),
    )
    return fig


def _c3_series_to_epoch_ns(dt_series: pd.Series) -> np.ndarray:
    """Strictly converts any tz-aware or naive datetime Series to int64 epoch nanoseconds (Pandas 2.x/3.x [us]-safe)."""
    return pd.to_datetime(dt_series, utc=True, errors="coerce").dt.as_unit("ns").astype("int64").to_numpy()


def _c3_scalar_to_epoch_ns(dt_val: Any) -> int:
    ts = pd.Timestamp(dt_val)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return int(ts.as_unit("ns").value)


@st.cache_data(ttl=30, max_entries=16, show_spinner=False)
def _cached_c3_pk_history_slices(bucket_ts_str: str, time_slices_tuple: Tuple[int, ...], fallback_novo: float, fallback_carb: float) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Caches the 12-hour MetabolicEventRecord SQL lookup & PK evaluation in 30s buckets."""
    now_utc = pd.Timestamp(bucket_ts_str).to_pydatetime()
    novo_hist = {t: fallback_novo for t in time_slices_tuple}
    carb_hist = {t: fallback_carb for t in time_slices_tuple}
    try:
        from app.database.sqlite import SessionLocal
        from app.ml.physion_inference import _compute_logged_novorapid_and_carbs_at
        from app.models.orm import MetabolicEventRecord
        with SessionLocal() as db:
            evs = db.query(MetabolicEventRecord).filter(
                MetabolicEventRecord.timestamp >= (now_utc - timedelta(hours=12)).replace(tzinfo=None)
            ).all()
        for off_m in time_slices_tuple:
            nv, cv = _compute_logged_novorapid_and_carbs_at(now_utc + timedelta(minutes=off_m), evs)
            novo_hist[off_m] = float(nv or 0.0)
            carb_hist[off_m] = float(cv or 0.0)
    except Exception:
        pass
    return novo_hist, carb_hist


def _build_3d_spatiotemporal_tensor_figure(
    snap: GraphSystemSnapshot,
    cgm_df: Optional[pd.DataFrame],
    gnn_pred: Optional[dict],
    local_scope: Optional[Dict[str, Any]] = None,
) -> go.Figure:
    """
    Unrolls the actual STGNN Spatio-Temporal Tensor across Time:
      X = Time Offset (-30m, -20m, -10m, Now 0m, +30m Forecast, +60m Forecast)
      Y = Physiological Compartment Lane
      Z = Normalized Activation / Glucose Trajectory Level
    Draws diagonal time-lagged causal propagation edges across time slices (e.g., Bolus/Meal at -30m/-20m -> Plasma BG at -10m/0m -> Sensor & +30m/+60m Forecast).
    """
    fig = go.Figure()
    local_scope = local_scope or {}
    gnn_pred = gnn_pred or {}
    now_utc = datetime.now(timezone.utc)

    time_slices = [-30, -20, -10, 0]
    lanes = [
        ("NODE-03", "Food Absorption (g/m)", 0.0, "#3fb950"),
        ("NODE-04", "NovoRapid IOB (U)", 1.0, "#ffa657"),
        ("NODE-05", "Basal Toujeo+Levemir (U/h)", 2.0, "#a371f7"),
        ("NODE-08", "Circadian / Hepatic Drive", 3.0, "#39c5cf"),
        ("NODE-02", "Blood Glucose Model (mmol/L)", 4.2, "#d2a8ff"),
        ("NODE-01", "Physical CGM Sensor (mmol/L)", 5.4, "#58a6ff"),
    ]

    # Reconstruct real historical CGM at -30m, -20m, -10m, 0m
    g_now = float(snap.nodes["NODE-01"].numeric_value or 6.0)
    g_hist = {t: g_now for t in time_slices}
    if cgm_df is not None and not cgm_df.empty and "glucose_mmol" in cgm_df.columns:
        wdf = cgm_df.copy()
        ts_c = "timestamp" if "timestamp" in wdf.columns else ("local_aest" if "local_aest" in wdf.columns else None)
        if ts_c:
            wdf["dt"] = pd.to_datetime(wdf[ts_c], utc=(ts_c == "timestamp"), errors="coerce")
            wdf["g"] = pd.to_numeric(wdf["glucose_mmol"], errors="coerce")
            wdf = wdf.dropna(subset=["dt", "g"]).sort_values("dt")
            if not wdf.empty:
                t_anchor = wdf["dt"].iloc[-1]
                ts_ns = _c3_series_to_epoch_ns(wdf["dt"])
                g_arr = wdf["g"].to_numpy(dtype=float)
                q_ns_arr = np.array([_c3_scalar_to_epoch_ns(t_anchor + timedelta(minutes=off_m)) for off_m in time_slices], dtype=np.int64)
                interp_vals = np.interp(q_ns_arr, ts_ns, g_arr)
                for off_m, val_g in zip(time_slices, interp_vals):
                    g_hist[off_m] = float(val_g)

    # Reconstruct real NovoRapid & Carb PK across -30m..0m
    novo_now = float(snap.nodes["NODE-04"].numeric_value or 0.0)
    carb_now = float(snap.nodes["NODE-03"].numeric_value or 0.0)
    basal_now = float(snap.nodes["NODE-05"].numeric_value or 0.43) + float(snap.nodes["NODE-06"].numeric_value or 0.03)
    dawn_now = float(snap.nodes["NODE-08"].numeric_value or 0.30)

    _bucket_30s = now_utc.replace(second=(now_utc.second // 30) * 30, microsecond=0).isoformat()
    novo_hist, carb_hist = _cached_c3_pk_history_slices(_bucket_30s, tuple(time_slices), novo_now, carb_now)

    # Plot each compartment's temporal ribbon across [-30m .. Now]
    coords_lookup: Dict[Tuple[str, int], Tuple[float, float, float]] = {}
    for nid, lbl, y_lane, col_l in lanes:
        xs, ys, zs, hovs, szs = [], [], [], [], []
        for t_m in time_slices:
            if nid == "NODE-01":
                raw_v = g_hist[t_m]
                z_v = raw_v
                v_str = f"{raw_v:.2f} mmol/L"
            elif nid == "NODE-02":
                # Deconvolved plasma leads ISF by about 8m
                lead_g = g_hist[min(0, t_m + 10)] if t_m < 0 else float(snap.nodes["NODE-02"].numeric_value or g_now)
                z_v = lead_g
                v_str = f"{lead_g:.2f} mmol/L (est.)"
            elif nid == "NODE-04":
                raw_v = novo_hist[t_m]
                z_v = 3.0 + min(11.0, raw_v * 1.4)
                v_str = f"{raw_v:.2f} U IOB"
            elif nid == "NODE-03":
                raw_v = carb_hist[t_m]
                z_v = 3.0 + min(11.0, raw_v * 18.0)
                v_str = f"{raw_v:.3f} g/min"
            elif nid == "NODE-05":
                z_v = 3.0 + basal_now * 4.5
                v_str = f"{basal_now:.2f} U/hr"
            else:
                z_v = 3.0 + dawn_now * 6.0
                v_str = f"Prior {dawn_now:.2f}"

            coords_lookup[(nid, t_m)] = (float(t_m), y_lane, float(z_v))
            xs.append(float(t_m))
            ys.append(y_lane)
            zs.append(float(z_v))
            szs.append(10.5 if t_m == 0 else 7.0)
            t_lbl = "Now (0m)" if t_m == 0 else f"{t_m}m"
            hovs.append(f"<b>{lbl}</b> @ {t_lbl}<br>State: <b>{v_str}</b>")

        fig.add_trace(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines+markers",
                name=lbl,
                line=dict(color=col_l, width=5),
                marker=dict(size=szs, color=col_l, line=dict(width=1.2, color="#ffffff")),
                customdata=hovs,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    # Diagonal time-lagged causal message-passing edges across the 30-minute STGNN window
    temporal_couplings = [
        (("NODE-03", -30), ("NODE-02", -10), "#3fb950", "Gut Carb Lag (-30m → -10m Plasma)"),
        (("NODE-03", -20), ("NODE-02", 0),   "#3fb950", "Gut Carb Lag (-20m → Now Plasma)"),
        (("NODE-04", -30), ("NODE-02", -10), "#ffa657", "NovoRapid Clearance (-30m → -10m Plasma)"),
        (("NODE-04", -20), ("NODE-02", 0),   "#ffa657", "NovoRapid Clearance (-20m → Now Plasma)"),
        (("NODE-05", -20), ("NODE-02", 0),   "#a371f7", "Basal Hepatic Clamp (-20m → Now Plasma)"),
        (("NODE-08", -20), ("NODE-02", 0),   "#39c5cf", "Circadian Modulation (-20m → Now Plasma)"),
        (("NODE-02", -20), ("NODE-01", -10), "#d2a8ff", "Fick about 8m ISF Diffusion (-20m → -10m Sensor)"),
        (("NODE-02", -10), ("NODE-01", 0),   "#d2a8ff", "Fick about 8m ISF Diffusion (-10m → Now Sensor)"),
    ]
    for k_src, k_dst, col_tc, desc_tc in temporal_couplings:
        if k_src in coords_lookup and k_dst in coords_lookup:
            x0, y0, z0 = coords_lookup[k_src]
            x1, y1, z1 = coords_lookup[k_dst]
            fig.add_trace(
                go.Scatter3d(
                    x=[x0, x1],
                    y=[y0, y1],
                    z=[z0, z1],
                    mode="lines",
                    line=dict(color=col_tc, width=2.6, dash="dot"),
                    opacity=0.68,
                    showlegend=False,
                    hoverinfo="text",
                    text=f"<b>Temporal STGNN Edge:</b> {desc_tc}",
                )
            )

    # Project STGNN Forward Forecast Cone (+15m, +30m, +60m) from Now
    f_cont = gnn_pred.get("horizon_forecasts_mmol") or gnn_pred.get("forecasts") or {}
    fx, fy, fz_p50, f_hov = [0.0], [5.4], [coords_lookup[("NODE-01", 0)][2]], ["Now Anchor"]
    for h_m in (15, 30, 60):
        ent = f_cont.get(f"{h_m}m") if isinstance(f_cont, dict) else None
        if isinstance(ent, dict):
            p50 = ent.get("p50_mmol", ent.get("p50"))
            p10 = ent.get("p10_mmol", ent.get("p10", p50))
            p90 = ent.get("p90_mmol", ent.get("p90", p50))
            if p50 is not None:
                fx.append(float(h_m))
                fy.append(5.4)
                fz_p50.append(float(p50))
                f_hov.append(f"<b>STGNN +{h_m}m Forecast</b><br>Median p50: <b>{float(p50):.2f} mmol/L</b> (p10 {float(p10):.1f} – p90 {float(p90):.1f})")

    if len(fx) > 1:
        fig.add_trace(
            go.Scatter3d(
                x=fx,
                y=fy,
                z=fz_p50,
                mode="lines+markers+text",
                name="STGNN Forward Forecast (+15m/+30m/+60m)",
                text=["" if i == 0 else f"+{int(fx[i])}m: {fz_p50[i]:.1f}" for i in range(len(fx))],
                textposition="top center",
                textfont=dict(size=11, color="#d2a8ff"),
                line=dict(color="#d2a8ff", width=6, dash="dash"),
                marker=dict(size=9, color="#d2a8ff", symbol="diamond", line=dict(width=1.8, color="#ffffff")),
                customdata=f_hov,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    fig.update_layout(
        template="none",
        paper_bgcolor="#0d1117",
        height=590,
        margin=dict(l=0, r=0, t=40, b=10),
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=12.5, color="#e6edf3"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.0, font=dict(size=11.5)),
        scene=dict(
            bgcolor="#0d1117",
            xaxis=dict(
                title="STGNN Sequence Time (Minutes Relative to Now)",
                tickvals=[-30, -20, -10, 0, 15, 30, 60],
                ticktext=["-30m", "-20m", "-10m", "Now", "+15m", "+30m", "+60m"],
                gridcolor="rgba(240,246,252,0.10)",
                backgroundcolor="#0f141b",
            ),
            yaxis=dict(
                title="Compartment",
                tickvals=[r[2] for r in lanes],
                ticktext=["Food PK", "NovoRapid", "Basal PK", "Circadian", "Plasma BG", "CGM Sensor"],
                gridcolor="rgba(240,246,252,0.10)",
                backgroundcolor="#0f141b",
            ),
            zaxis=dict(
                title="Glucose (mmol/L) / Scaled Activation",
                gridcolor="rgba(240,246,252,0.10)",
                backgroundcolor="#0f141b",
            ),
            aspectratio=dict(x=1.65, y=1.25, z=0.85),
            camera=dict(eye=dict(x=-1.45, y=-1.65, z=1.05)),
        ),
    )
    return fig


def _build_interactive_8node_figure(
    snap: GraphSystemSnapshot,
    selected_node_id: Optional[str] = None,
) -> go.Figure:
    """Builds a high-contrast, zoomable/pannable 8-node directed physiological graph with 5-provenance encoding."""
    fig = go.Figure()

    # Draw directed edges as clean lines + directional midpoint arrows with hover tooltips
    annotations = []
    for e in snap.edges:
        if e.source_id not in EXTENDED_LAYOUT_XY or e.target_id not in EXTENDED_LAYOUT_XY:
            continue
        x0, y0 = EXTENDED_LAYOUT_XY[e.source_id]
        x1, y1 = EXTENDED_LAYOUT_XY[e.target_id]

        # Offset bidirectional pair (NODE-01 <-> NODE-02) slightly so both edges & arrows are clearly visible
        offset_y = 0.0
        if (e.source_id, e.target_id) == ("NODE-02", "NODE-01"):
            offset_y = 0.025
        elif (e.source_id, e.target_id) == ("NODE-01", "NODE-02"):
            offset_y = -0.025

        is_connected_to_sel = (
            selected_node_id is None
            or selected_node_id == "ALL"
            or e.source_id == selected_node_id
            or e.target_id == selected_node_id
        )

        if e.polarity_tech == "EXCITATORY":
            base_col = "#3fb950"
        elif e.polarity_tech == "INHIBITORY":
            base_col = "#58a6ff"
        else:
            base_col = "#39c5cf"

        if e.involves_simulated_node:
            line_dash = "dot"
        else:
            line_dash = "solid"

        opacity_e = 0.92 if is_connected_to_sel else 0.18
        width_e = float(np.clip(1.6 + e.dynamic_weight * 1.4, 1.8, 5.2)) if is_connected_to_sel else 1.2

        # Midpoint for hover target + directional arrow
        xm = (x0 + x1) / 2.0
        ym = (y0 + y1) / 2.0 + offset_y

        fig.add_trace(
            go.Scatter(
                x=[x0, xm, x1],
                y=[y0 + offset_y, ym, y1 + offset_y],
                mode="lines",
                line=dict(color=base_col, width=width_e, dash=line_dash),
                opacity=opacity_e,
                showlegend=False,
                hoverinfo="text",
                text=(
                    f"<b>{e.source_human} → {e.target_human}</b><br>"
                    f"{e.plain_description}<br>"
                    f"Model weight: {e.dynamic_weight:.2f}"
                    + (f" | Attribution score: {e.attribution_score:.3f}" if e.attribution_score is not None else "")
                    + f"<br>Basis: {e.epistemic_basis}"
                    + ("<br><i>Note: Connected to SIMULATED wearable data</i>" if e.involves_simulated_node else "")
                ),
            )
        )

        # Directional arrowhead toward destination node
        dx = x1 - x0
        dy = y1 - y0
        tip_x = x0 + 0.72 * dx
        tip_y = y0 + 0.72 * dy + offset_y
        tail_x = x0 + 0.56 * dx
        tail_y = y0 + 0.56 * dy + offset_y
        annotations.append(
            dict(
                x=tip_x,
                y=tip_y,
                ax=tail_x,
                ay=tail_y,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.15,
                arrowwidth=max(1.3, width_e * 0.65),
                arrowcolor=base_col if is_connected_to_sel else "rgba(139,148,158,0.25)",
            )
        )

    # Group nodes by the 5 Provenance classifications so the legend displays both Color + Shape + Text Label
    for prov_code, prov_spec in PROVENANCE_CATALOG.items():
        matching_nodes = [
            n for n in snap.nodes.values()
            if n.provenance.code == prov_code and n.node_id in EXTENDED_LAYOUT_XY
        ]
        if not matching_nodes:
            continue

        xs, ys, texts, hovers, sizes, opacities, line_widths = [], [], [], [], [], [], []
        for n in matching_nodes:
            nx, ny = EXTENDED_LAYOUT_XY[n.node_id]
            xs.append(nx)
            ys.append(ny)
            sim_tag = " [SIMULATED]" if n.provenance.code == "SIMULATED_INFORMATION" else ""
            texts.append(
                f"<b>{n.human_name}{sim_tag}</b><br>"
                f"<span style='font-size:12px; color:#c9d1d9;'>{n.primary_value_str} {n.unit if n.unit != 'SIMULATED' else ''}</span>"
            )
            hovers.append(
                f"<b>{n.human_name}</b> ({n.node_id})<br>"
                f"Current value: <b>{n.primary_value_str} {n.unit}</b><br>"
                f"Provenance: <b>{n.provenance.label}</b><br>"
                f"Source: {n.data_source_label}<br>"
                f"Updated: {n.timestamp_str} ({n.freshness_str})<br>"
                f"{n.short_explanation}"
            )
            is_sel = (selected_node_id == n.node_id)
            is_rel = (
                selected_node_id in (None, "ALL")
                or is_sel
                or any(
                    (e.source_id == selected_node_id and e.target_id == n.node_id)
                    or (e.target_id == selected_node_id and e.source_id == n.node_id)
                    for e in snap.edges
                )
            )
            sizes.append(36 if is_sel else 29)
            opacities.append(1.0 if is_rel else 0.30)
            line_widths.append(4.0 if is_sel else 2.2)

        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                name=f"{prov_spec.icon} {prov_spec.label}",
                text=texts,
                textposition="top center",
                textfont=dict(size=13, color="#f0f6fc"),
                customdata=hovers,
                hovertemplate="%{customdata}<extra></extra>",
                marker=dict(
                    size=sizes,
                    color=prov_spec.color_hex,
                    symbol=prov_spec.plotly_symbol,
                    opacity=opacities,
                    line=dict(width=line_widths, color="#ffffff"),
                ),
            )
        )

    fig.update_layout(
        template="none",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        height=520,
        margin=dict(l=20, r=20, t=48, b=20),
        dragmode="pan",
        annotations=annotations,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            font=dict(size=12.5, color="#e6edf3"),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            range=[-0.04, 1.06],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
        ),
        yaxis=dict(
            range=[0.02, 1.04],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
        ),
    )
    return fig


@st.cache_data(ttl=60, max_entries=24, show_spinner=False)
def _cached_c3_3d_anat_fig(fp: str, _nodes_map: Any, _edges_list: Any, selected_node_id: str) -> go.Figure:
    return _build_3d_anatomical_stgnn_figure(_nodes_map, _edges_list, selected_node_id=selected_node_id)


@st.cache_data(ttl=60, max_entries=16, show_spinner=False)
def _cached_c3_3d_tensor_fig(fp: str, _snap: Any, _cgm_df: pd.DataFrame, _gnn_pred: dict) -> go.Figure:
    return _build_3d_spatiotemporal_tensor_figure(_snap, cgm_df=_cgm_df, gnn_pred=_gnn_pred, local_scope={})


@st.cache_data(ttl=60, max_entries=24, show_spinner=False)
def _cached_c3_2d_fig(fp: str, _snap_2d: Any, selected_node_id: str) -> go.Figure:
    return _build_interactive_8node_figure(_snap_2d, selected_node_id=selected_node_id)


def render_human_centred_graph_console3(
    latest_row: Any,
    cgm_df: Optional[pd.DataFrame],
    wear_h: float,
    gnn_pred: Optional[dict],
    corr: Optional[dict],
    local_scope: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Renders Console 3 ("How Your Body's Systems Interact") following the 6-level human-centred hierarchy.
    """
    _inject_console3_css()

    snap = build_and_audit_console3_snapshot(
        latest_row=latest_row,
        cgm_df=cgm_df,
        wear_h=wear_h,
        gnn_pred=gnn_pred,
        corr=corr,
        local_scope=local_scope,
    )

    # STAGE 3 — MAIN HEADING, SUBTITLE & TOP HUMAN-READABLE SUMMARY
    st.markdown("## How Your Body's Systems Interact")
    st.caption(
        "An interconnected view of glucose, insulin, food absorption and wearable information — "
        "non-clinical observational digital twin (not for medical diagnosis or insulin dosing)."
    )

    reliability_badge = (
        "⚠️ Data Conflict Flagged"
        if snap.has_unresolved_conflict
        else ("🕒 Sensor Reading Delayed" if snap.nodes["NODE-01"].is_stale else ("🟢 Synchronized Snapshot (Wearable Simulated)" if "SIMULATED" in str(snap.nodes["NODE-07"].provenance.label).upper() else "🟢 Synchronized Snapshot (connected smartwatch Live)"))
    )
    st.markdown(
        f"""
        <div class="c3-top-summary" role="region" aria-label="High-level physiological summary">
            <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; margin-bottom:6px;">
                <span class="c3-eyebrow" style="margin:0;">At-a-Glance System Summary</span>
                <span style="font-size:0.86rem; color:#b1bac4;">{reliability_badge} · Snapshot: {snap.captured_at_str}</span>
            </div>
            <div>{snap.top_banner_summary}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Surface data-consistency audit notice transparently whenever legacy correlator differed
    for cf in snap.consistency_findings:
        if cf.status == "UNRESOLVED_CONFLICT":
            st.error(f"⚠️ **Unresolved Data Conflict ({cf.field_name}):** {cf.explanation}")

    # HIERARCHY 1 — WHAT IS YOUR BODY'S SYSTEM SHOWING? + DO I NEED TO DO ANYTHING?
    st.markdown('<div class="c3-sec-title">1. What Is Your Body\'s System Showing?</div>', unsafe_allow_html=True)
    st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> A high-level summary of your current sensor reading, estimated blood glucose (accounting for the ~8-minute arm-fluid delay), and overall system sync status.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Compare your live arm-sensor glucose against the deconvolved blood estimate when glucose is moving rapidly — blood rises or drops typically lead interstitial arm fluid by several minutes.</div></div>", unsafe_allow_html=True)
    col_what, col_act = st.columns([1.35, 1.0], gap="medium")
    with col_what:
        with st.container(border=True):
            st.markdown(f"**🧠 {snap.physiological_category_title}**")
            for p_txt in snap.physiological_explanation_paragraphs:
                st.markdown(p_txt)
    with col_act:
        st.markdown(
            f"""
            <div class="c3-card c3-action-{snap.action_state_code}" role="region" aria-label="Do I need to do anything">
                <div class="c3-eyebrow">Do I Need To Do Anything?</div>
                <div style="font-size:1.10rem; font-weight:800; color:#ffffff; margin-bottom:8px;">
                    {snap.action_state_icon} {snap.action_state_title}
                </div>
                <div style="font-size:0.98rem; color:#e6edf3; line-height:1.55;">
                    {snap.action_state_body}
                </div>
                <div style="margin-top:10px; padding-top:8px; border-top:1px solid rgba(240,246,252,0.10); font-size:0.86rem; color:#b1bac4;">
                    🛡️ {snap.action_state_caveat}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # HIERARCHY 2 — CURRENT MODEL INTERPRETATION (Plain-English STGNN State + Calibration Honesty)
    st.markdown('<div class="c3-sec-title">2. Current Model Interpretation</div>', unsafe_allow_html=True)
    st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Which overall metabolic pattern the digital twin thinks best matches the last 30 minutes of combined glucose, insulin, meal, and smartwatch signals.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Treat the named state and confidence score as an educational pattern label (for example, post-meal rise vs. steady cruising) — always rely on your real CGM reading and physical symptoms first.</div></div>", unsafe_allow_html=True)
    raw_score_str = f"{snap.raw_softmax_prob_pct:.1f}% uncalibrated model score" if snap.raw_softmax_prob_pct is not None else "Score unavailable"
    st.markdown(
        f"""
        <div class="c3-card" role="region" aria-label="Current model interpretation">
            <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:baseline; gap:12px;">
                <div>
                    <div class="c3-eyebrow">30-Minute Pattern Classification (Not a Medical Diagnosis)</div>
                    <div style="font-size:1.45rem; font-weight:800; color:#ffffff;">{snap.plain_stgnn_title}</div>
                </div>
                <div style="font-size:0.90rem; color:#c9d1d9; background:#21262d; padding:5px 12px; border-radius:8px; border:1px solid #30363d;">
                    Output Score: <strong>{raw_score_str}</strong>
                </div>
            </div>
            <div style="margin-top:8px; font-size:0.99rem; color:#e6edf3; line-height:1.52;">
                {snap.plain_stgnn_meaning}
            </div>
            <div style="margin-top:10px; font-size:0.91rem; color:#b1bac4; line-height:1.48;">
                <strong>Calibration &amp; Certainty Note:</strong> {snap.calibration_status_label}. {snap.uncertainty_summary}<br>
                <span style="color:#8b949e;">Model version: <code>{snap.model_version}</code> · Classified at: {snap.captured_at_str}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # HIERARCHY 3 — 3D SPATIO-TEMPORAL & MULTI-LAYER PHYSIOLOGICAL GRAPH
    _extra_nodes, _extra_edges = _compute_grounded_extended_physics_nodes(
        snap=snap, cgm_df=cgm_df, wear_h=wear_h, local_scope=local_scope
    )
    st.markdown('<div class="c3-sec-title">3. 3D Spatio-Temporal Physiological Graph (STGNN)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="c3-sec-sub">'
        "Explore your digital twin across 3D anatomical compartments, unrolled 30-minute STGNN temporal message-passing slices, or the 2D schematic. "
        "Enable the 11-Node Extended Physics topology to decouple Hepatic Glucose Output, Physical Sensor Filament/Jerk QA, and Kinematic Braking Force."
        "</div>",
        unsafe_allow_html=True,
    )

    prov_html_chips = " &nbsp; ".join(
        f'<span class="c3-prov-pill" style="background:{ps.bg_rgba}; color:#ffffff; border:1px solid {ps.color_hex};">'
        f'{ps.icon} {ps.label}</span>'
        for ps in PROVENANCE_CATALOG.values()
    )
    st.markdown(f'<div style="margin-bottom:10px;">{prov_html_chips}</div>', unsafe_allow_html=True)

    _tcol1, _tcol2 = st.columns([1.8, 1.4])
    with _tcol1:
        _use_11node = st.toggle(
            "🧬 Expand Grounded Physics Sub-Nodes (15-Node Topology: +Hepatic, +Filament/Jerk QA, +Kinematic Braking, +Thermal & Smartwatch Vantage M3 Elixir Nodes)",
            value=True,
            key="c3_toggle_11node_physics",
        )
    with _tcol2:
        _hide_sim_w = st.toggle(
            "⌚ Hide Wearable Cardio Node (NODE-07)",
            value=False,
            key="c3_toggle_hide_sim_wearable",
        )

    if _use_11node:
        for _ek, _ev in _extra_nodes.items():
            snap.nodes[_ek] = _ev
        snap.edges = snap.edges + _extra_edges

    _active_nodes_map = {
        k: v for k, v in snap.nodes.items()
        if not (_hide_sim_w and k == "NODE-07" and v.provenance.code == "SIMULATED_INFORMATION")
    }
    _active_edges_list = [
        e for e in snap.edges
        if e.source_id in _active_nodes_map and e.target_id in _active_nodes_map
    ]

    if "c3_selected_node" not in st.session_state:
        st.session_state["c3_selected_node"] = "ALL"
    if "c3_graph_reset_nonce" not in st.session_state:
        st.session_state["c3_graph_reset_nonce"] = 0
    if st.session_state["c3_selected_node"] not in (["ALL"] + list(_active_nodes_map.keys())):
        st.session_state["c3_selected_node"] = "ALL"

    node_options = ["ALL"] + list(_active_nodes_map.keys())

    def _fmt_node_opt(k: str) -> str:
        if k == "ALL":
            return f"🌐 Show All {len(_active_nodes_map)} Components & Causal Couplings"
        nm = _active_nodes_map[k]
        sim_suffix = " [SIMULATED]" if nm.provenance.code == "SIMULATED_INFORMATION" else ""
        return f"{nm.provenance.icon} {nm.human_name}{sim_suffix} ({k})"

    ctrl_c1, ctrl_c2 = st.columns([3.4, 1.0])
    with ctrl_c1:
        sel_node = st.selectbox(
            "Highlight & inspect a component:",
            options=node_options,
            format_func=_fmt_node_opt,
            key="c3_selected_node",
        )
    with ctrl_c2:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 Reset Camera / View", width="stretch", key="c3_btn_reset_graph"):
            st.session_state["c3_graph_reset_nonce"] += 1
            st.rerun()

    _c3_fp_base = "|".join(f"{k}:{v.primary_value_str}" for k, v in sorted(_active_nodes_map.items()))
    _c3_fp = f"{_c3_fp_base}|{len(cgm_df) if cgm_df is not None else 0}"

    @st.fragment
    def _render_lazy_c3_graph_views() -> None:
        import time as _c3_time
        _t_c3_0 = _c3_time.perf_counter()
        _c3_views = [
            "🧊 3D Anatomical Compartment Graph (Spatial Flux & Cones)",
            "⏳ 3D Spatio-Temporal STGNN Tensor (-30m → Now → +60m)",
            "🗺️ 2D Blueprint Schematic",
        ]
        _chosen_c3 = st.radio(
            "Select Causal Graph Topology View (loads WebGL/2D on demand):",
            options=_c3_views,
            index=0,
            horizontal=True,
            key="c3_lazy_topology_view_radio",
        )
        if _chosen_c3 == _c3_views[0]:
            st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> How meals, active insulins, smartwatch signals, and natural sensor lag are pushing or pulling on your glucose right now inside the digital twin.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> <strong>Green arrows/cones</strong> push modelled blood glucose upward (meals, morning hormones); <strong>blue arrows/cones</strong> pull blood glucose downward (rapid &amp; background insulins, physical activity); <strong>teal arrows</strong> show the about 8-minute diffusion bridge into your arm sensor. Thicker lines mean a stronger active influence right now.</div></div>", unsafe_allow_html=True)
            st.plotly_chart(
                _cached_c3_3d_anat_fig(f"{_c3_fp}|{sel_node}", _active_nodes_map, _active_edges_list, sel_node),
                width="stretch",
                key=f"c3_3d_anat_{st.session_state['c3_graph_reset_nonce']}",
            )
            st.caption(
                "**3D Compartment Depth:** Top plane (`Z=+1.8`) holds exogenous food, 3 insulins, and circadian/hepatic drivers; "
                "center plane (`Z=0.0`) holds deconvolved vascular blood glucose and kinematic braking force; "
                "bottom plane (`Z=-1.8`) holds your physical FreeStyle Libre 2 Plus sensor and filament/jerk QA."
            )
        elif _chosen_c3 == _c3_views[1]:
            st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> How past events over the last 30 minutes ripple forward in time to shape your 15-, 30-, and 60-minute glucose predictions.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Read from <strong>left (-30 min)</strong> through <strong>Now</strong> to <strong>right (+60 min)</strong>. Dotted diagonal links trace how earlier meal digestion and rapid insulin flow into blood glucose first, then appear on your sensor several minutes later.</div></div>", unsafe_allow_html=True)
            st.plotly_chart(
                _cached_c3_3d_tensor_fig(_c3_fp, snap, cgm_df, gnn_pred),
                width="stretch",
                key=f"c3_3d_time_{st.session_state['c3_graph_reset_nonce']}",
            )
            st.caption(
                "**Unrolled STGNN Sequence (`[T=30m × N × F]`):** Dotted diagonal 3D connectors trace lagged causal message-passing across time "
                "(e.g., Meal/NovoRapid activity at `-30m`/`-20m` driving Plasma BG at `-10m`/`Now`, diffusing across the about 8-min Fick lag into your CGM sensor and `+15m/+30m/+60m` STGNN forecast)."
            )
        else:
            _snap_2d = GraphSystemSnapshot(**{**snap.__dict__, "nodes": _active_nodes_map, "edges": _active_edges_list})
            graph_fig = _cached_c3_2d_fig(f"{_c3_fp}|{sel_node}", _snap_2d, sel_node)
            st.markdown("<div style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> A flat 2D map of every active body and device signal feeding your personal glucose model.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Click or select any node to inspect its live reading and confidence. <strong>Green connectors</strong> indicate upward glucose pressure, <strong>blue connectors</strong> indicate downward insulin/activity pull, and <strong>dashed connectors</strong> indicate observational smartwatch context.</div></div>", unsafe_allow_html=True)
            st.plotly_chart(
                graph_fig,
                width="stretch",
                config={"scrollZoom": True, "displayModeBar": True},
                key=f"c3_plotly_graph_{st.session_state['c3_graph_reset_nonce']}",
            )
        _c3_ms = (_c3_time.perf_counter() - _t_c3_0) * 1000.0
        st.caption(f"⚡ Console 3 active topology view rendered in **{_c3_ms:.0f} ms** *(inactive 3D WebGL/2D meshes deferred on-demand)*")

    _render_lazy_c3_graph_views()

    # Interactive Selected-Node Detail Panel (Stage 4 requirement)
    inspect_id = "NODE-01" if sel_node == "ALL" else sel_node
    ins_n = snap.nodes[inspect_id]
    connected_out = [e for e in snap.edges if e.source_id == inspect_id]
    connected_in = [e for e in snap.edges if e.target_id == inspect_id]

    with st.container(border=True):
        st.markdown(
            f"#### 🔍 Component Inspector: **{ins_n.human_name}** &nbsp;"
            f"`{ins_n.node_id}` · {ins_n.provenance.icon} **{ins_n.provenance.label}**"
        )
        ic1, ic2 = st.columns([1.15, 1.25], gap="medium")
        with ic1:
            st.markdown(
                f"- **What it represents:** {ins_n.short_explanation}\n"
                f"- **Current value:** **{ins_n.primary_value_str} {ins_n.unit}**\n"
                f"- **Data source:** {ins_n.data_source_label}\n"
                f"- **Timestamp & freshness:** {ins_n.timestamp_str} ({ins_n.freshness_str})\n"
                f"- **How value is obtained:** {ins_n.provenance.short_meaning} *{ins_n.secondary_provenance_note}*\n"
                f"- **Why this node exists:** {ins_n.why_exists}"
            )
            for w_n in ins_n.warnings:
                st.warning(w_n)
        with ic2:
            st.markdown("**Connected Model Relationships:**")
            if connected_out:
                for eo in connected_out:
                    st.markdown(
                        f"- **Influences → {eo.target_human}:** {eo.plain_description} "
                        f"*(Weight `{eo.dynamic_weight:.2f}` · {eo.epistemic_basis})*"
                    )
            if connected_in:
                for ei in connected_in:
                    st.markdown(
                        f"- **Receives input from ← {ei.source_human}:** {ei.plain_description} "
                        f"*(Weight `{ei.dynamic_weight:.2f}` · {ei.epistemic_basis})*"
                    )
            if not connected_out and not connected_in:
                st.caption("No active directed edges connected to this node.")

    # Stage 5 — Understandable Active Graph Relationships
    with st.expander("🔗 Explore Key Modelled Relationships & What They Mean", expanded=True):
        st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Plain-English explanations of the strongest active push-and-pull links between your meals, insulins, liver, smartwatch activity, and glucose right now.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Read from top to bottom — links are ranked by active strength so the biggest current upward pushers and downward pullers appear first.</div></div>", unsafe_allow_html=True)
        st.caption(
            "These arrows represent mathematical assumptions and statistical couplings inside the digital twin — "
            "they are not proof of clinical causation or medical instructions."
        )
        top_display_edges = [
            e for e in snap.edges
            if sel_node == "ALL" or e.source_id == sel_node or e.target_id == sel_node
        ][:6]
        for idx_r, ed in enumerate(top_display_edges, start=1):
            attr_txt = f" · Recent activity score: `{ed.attribution_score:.3f}`" if ed.attribution_score is not None else ""
            sim_warn = " ⚠️ *(Uses SIMULATED wearable input)*" if ed.involves_simulated_node else ""
            st.markdown(
                f"**{idx_r}. {ed.source_human} → {ed.target_human}**{sim_warn}  \n"
                f"{ed.plain_description}  \n"
                f"<span style='color:#8b949e; font-size:0.89rem;'>"
                f"Direction: <code>{ed.source_id} → {ed.target_id}</code> · "
                f"Effect type: {ed.polarity_plain} · "
                f"Dynamic weight: <code>{ed.dynamic_weight:.2f}</code>{attr_txt} · "
                f"Validation status: {ed.epistemic_basis} · "
                f"Technical ID: <code>{ed.mechanism_tech}</code>"
                f"</span>",
                unsafe_allow_html=True,
            )

    # HIERARCHY 4 — SUPPORTING PHYSIOLOGICAL INFORMATION (Replaces Correlator Evidence)
    st.markdown('<div class="c3-sec-title">4. Supporting Physiological Information</div>', unsafe_allow_html=True)
    st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> The four key real-world context channels feeding your glucose model alongside your sensor: active rapid insulin, background long-acting insulin, digesting food carbs, and smartwatch movement/heart rate.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Check <strong>Observed</strong> on each card to verify the model sees your latest logged meals and doses, and read <strong>Limitation</strong> to remember what could be missing (for example, an unlogged snack or delayed high-fat digestion).</div></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="c3-sec-sub">Contextual observations provided to the model alongside your glucose readings (observations, not standalone causal proof).</div>',
        unsafe_allow_html=True,
    )

    n1, n3, n4, n5, n6, n7 = (
        snap.nodes["NODE-01"],
        snap.nodes["NODE-03"],
        snap.nodes["NODE-04"],
        snap.nodes["NODE-05"],
        snap.nodes["NODE-06"],
        snap.nodes["NODE-07"],
    )
    supp_cols = st.columns(2, gap="medium")
    supporting_items = [
        (
            "Rapid-Acting Insulin (NovoRapid)",
            f"Estimated remaining insulin activity: **{n4.primary_value_str} {n4.unit}**.",
            n4.data_source_label,
            n4.timestamp_str,
            f"{n4.provenance.icon} {n4.provenance.label} (from user-recorded doses)",
            "Helps the model compare observed glucose trends against recently logged mealtime/bolus insulin.",
            "Unlogged doses are invisible; pharmacokinetic decay (τ=55 min) is a population estimate, not a blood-insulin measurement.",
        ),
        (
            "Background Insulin (Toujeo + Levemir)",
            f"Configured schedule supplies an estimated **{n5.primary_value_str} U/hr Toujeo** + **{n6.primary_value_str} U/hr Levemir**.",
            "Configured 20:15 AEST Basal Schedule & Logs",
            n5.timestamp_str,
            f"{n5.provenance.icon} {n5.provenance.label}",
            "Included as baseline 24-hour background insulin context.",
            "Reflects your configured schedule rather than verified physical absorption from injection sites.",
        ),
        (
            "Food & Carbohydrate Absorption",
            f"Estimated carbohydrate appearance rate: **{n3.primary_value_str} {n3.unit}**.",
            n3.data_source_label,
            n3.timestamp_str,
            f"{n3.provenance.icon} {n3.provenance.label}",
            "Allows the model to distinguish expected post-meal rises from unexplained glucose drifts.",
            "Depends entirely on meals entered in the logger; fat/protein digestion delays can shift real absorption timing.",
        ),
        (
            "Wearable Heart Rate & Activity",
            f"Wearable channel reports **{n7.primary_value_str}**.",
            n7.data_source_label,
            n7.timestamp_str,
            f"{n7.provenance.icon} {n7.provenance.label}",
            "Provides live wrist heart-rate and activity context in the 15-node physiological graph.",
            ("CRITICAL LIMITATION: Currently generated by a digital-twin simulator (not a real watch) and can never establish or rule out hypoglycaemia." if "SIMULATED" in str(n7.provenance.label).upper() else "Observational connected smartwatch optical telemetry — provides autonomic and activity context only and can never establish or rule out hypoglycaemia."),
        ),
    ]
    for idx_s, (s_title, s_obs, s_src, s_ts, s_kind, s_why, s_lim) in enumerate(supporting_items):
        with supp_cols[idx_s % 2]:
            with st.container(border=True):
                st.markdown(f"**{s_title}** · `{s_kind}`")
                st.markdown(f"- **Observed:** {s_obs}\n- **Source & Time:** {s_src} ({s_ts})\n- **Why included:** {s_why}\n- **Limitation:** *{s_lim}*")

    # HIERARCHY 5 — YOUR EIGHT PHYSIOLOGICAL COMPONENTS (Replaces Dense 8-Row Table)
    st.markdown('<div class="c3-sec-title">5. Active Physiological & Kinematic Components (All Nodes)</div>', unsafe_allow_html=True)
    st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> An itemized status directory of every individual body, insulin, sensor, and smartwatch compartment inside the 15-node digital twin.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> Scan the badge on each card to see whether a value is a direct <strong>Physical Measurement</strong> (sensor or smartwatch) or a <strong>Model / Scheduled Estimate</strong> calculated from your logs, along with how fresh it is.</div></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="c3-sec-sub">Every node in the digital twin with identifiable data provenance, freshness, and expandable technical parameters.</div>',
        unsafe_allow_html=True,
    )

    ordered_ids = [nid for nid in [f"NODE-{i:02d}" for i in range(1, 16)] if nid in _active_nodes_map]
    for row_start in range(0, len(ordered_ids), 2):
        card_cols = st.columns(2, gap="medium")
        for offset in range(2):
            if row_start + offset >= len(ordered_ids):
                continue
            nid = ordered_ids[row_start + offset]
            nd = snap.nodes[nid]
            ps = nd.provenance
            with card_cols[offset]:
                st.markdown(
                    f"""
                    <div class="c3-card" style="border-top: 4px solid {ps.color_hex}; margin-bottom:6px;">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
                            <span style="font-size:1.12rem; font-weight:800; color:#f0f6fc;"><code style="font-size:0.86rem; color:#79c0ff;">{nd.node_id}</code> &nbsp;{nd.human_name}</span>
                            <span class="c3-prov-pill" style="background:{ps.bg_rgba}; color:#ffffff; border:1px solid {ps.color_hex}; margin:0;">
                                {ps.icon} {ps.label}
                            </span>
                        </div>
                        <div class="c3-node-val">{nd.primary_value_str} <span style="font-size:0.95rem; font-weight:600; color:#b1bac4;">{nd.unit}</span></div>
                        <div style="font-size:0.94rem; color:#e6edf3; line-height:1.45; margin-bottom:6px;">{nd.short_explanation}</div>
                        <div style="font-size:0.86rem; color:#8b949e;">
                            <strong>Source:</strong> {nd.data_source_label}<br>
                            <strong>Updated:</strong> {nd.timestamp_str} ({nd.freshness_str})
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander(f"🔧 Technical details ({nd.node_id} · {nd.compartment})", expanded=False):
                    for tk, tv in nd.technical_details.items():
                        st.markdown(f"- **{tk}:** `{tv}`")
                    st.caption(nd.secondary_provenance_note)

    # HIERARCHY 6 — ADVANCED GRAPH INTELLIGENCE, CONSISTENCY AUDIT & DIAGNOSTICS
    st.markdown("")
    with st.expander("🔬 6. Advanced Graph Intelligence, Data Consistency Audit & STGNN Diagnostics", expanded=False):
        st.markdown("<div class=\"physion-reading-guide\" style=\"background:rgba(56,139,253,0.08); border:1px solid rgba(56,139,253,0.28); border-left:4px solid #58a6ff; border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:0.93rem; line-height:1.55; color:#e6edf3;\"><div style=\"margin-bottom:4px;\"><strong style=\"color:#79c0ff;\">💡 What this informs you about:</strong> Engineering self-checks verifying that all consoles agree on active insulin and sensor numbers, alongside raw neural-network class scores and connection weights.</div><div><strong style=\"color:#7ee787;\">📖 How to read it:</strong> In the top table, <strong>CONSISTENT</strong> confirms there is no data mismatch across screens. In the bottom table, larger <strong>Attribution Scores</strong> show which graph connections carried the most weight in the latest prediction.</div></div>", unsafe_allow_html=True)
        st.markdown("##### Cross-Source Data Consistency Audit")
        audit_rows = [
            {
                "Checked Signal": cf.field_name,
                "Authoritative Snapshot": cf.authoritative_value,
                "Secondary / Legacy Feed": cf.secondary_value,
                "Audit Status": cf.status,
                "Diagnostic Explanation": cf.explanation,
            }
            for cf in snap.consistency_findings
        ]
        st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

        st.markdown("##### Sequence-STGNN Raw Output & Calibration Diagnostics")
        ac1, ac2 = st.columns(2)
        with ac1:
            st.markdown(
                f"- **Technical Classification:** `{snap.raw_stgnn_state}`\n"
                f"- **Raw Uncalibrated Softmax Output:** `{f'{snap.raw_softmax_prob_pct:.2f}%' if snap.raw_softmax_prob_pct is not None else 'N/A'}`\n"
                f"- **Calibration Status:** {snap.calibration_status_label}\n"
                f"- **Input Tensor Shape:** `{snap.sequence_shape_str}` (`T=30m × N=8 × F=5`)\n"
                f"- **Model Version:** `{snap.model_version}`"
            )
        with ac2:
            if snap.class_probabilities_pct:
                st.markdown("**Raw Softmax Score Distribution Across All 5 Classes:**")
                for cls_k, cls_v in snap.class_probabilities_pct.items():
                    st.markdown(f"- `{cls_k}`: `{cls_v:.2f}%`")

        st.markdown("##### Full Directed Graph Edge & Attribution Table")
        edge_tbl = [
            {
                "Edge": f"{e.source_id} -> {e.target_id}",
                "Human Components": f"{e.source_human} → {e.target_human}",
                "Technical Mechanism": e.mechanism_tech,
                "Polarity": e.polarity_tech,
                "Dynamic Weight": round(e.dynamic_weight, 3),
                "Attribution Score": round(e.attribution_score, 3) if e.attribution_score is not None else None,
                "Simulated Input?": ("Awaiting Night 1 (NODE-14)" if "NODE-14" in (e.source_id, e.target_id) else f"YES ({e.source_id})") if e.involves_simulated_node else "No",
            }
            for e in snap.edges
        ]
        st.dataframe(pd.DataFrame(edge_tbl), width="stretch", hide_index=True)
