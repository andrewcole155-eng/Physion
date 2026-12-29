# app/graph/physiology_topology.py
"""
Directed 11-Node Physiological, 3-Insulin PK, Hepatic, Kinematic & Biosensor QA Causal Topology for Physion v4.0.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from neo4j import Driver, ManagedTransaction

from app.utils.logging import setup_logger

logger = setup_logger("physion.graph.physiology_topology")

NODE_PHYSIO = "PhysiologicalNode"
REL_CAUSAL = "CAUSAL_COUPLING"


@dataclass(frozen=True)
class PhysiologicalCausalEdge:
    source: str
    target: str
    mechanism: str
    polarity: str          # EXCITATORY (+), INHIBITORY (-), DIFFUSIVE (~), ARTIFACT (!)
    base_weight: float
    characteristic_lag_min: float


PHYSION_NODE_ORDER: List[str] = [f"NODE-{i:02d}" for i in range(1, 12)]

CANONICAL_CAUSAL_EDGES: List[PhysiologicalCausalEdge] = [
    # Gut Carb Appearance -> Plasma BG & Bolus Coupling
    PhysiologicalCausalEdge("NODE-03", "NODE-02", "SGLT1_GLUT2_Enteric_Carb_Absorption", "EXCITATORY", 0.94, 25.0),
    PhysiologicalCausalEdge("NODE-03", "NODE-04", "Meal_Carb_1U_Per_10g_Bolus_Coupling", "EXCITATORY", 0.72, 5.0),
    # Vascular <-> Interstitial Fick Diffusion
    PhysiologicalCausalEdge("NODE-02", "NODE-01", "Capillary_To_ISF_Fick_Diffusion", "DIFFUSIVE", 0.96, 8.0),
    PhysiologicalCausalEdge("NODE-01", "NODE-02", "ISF_Deconvolution_Observability", "DIFFUSIVE", 0.68, 0.0),
    # 3 Distinct Injected Insulins -> Plasma Glucose Clearance / Hepatic Clamp
    PhysiologicalCausalEdge("NODE-04", "NODE-02", "NovoRapid_Aspart_GLUT4_Bolus_Clearance", "INHIBITORY", 0.92, 55.0),
    PhysiologicalCausalEdge("NODE-05", "NODE-02", "Toujeo_Glargine_U300_Basal_Tone", "INHIBITORY", 0.78, 120.0),
    PhysiologicalCausalEdge("NODE-06", "NODE-02", "Levemir_Detemir_Overnight_Basal_Curve", "INHIBITORY", 0.74, 90.0),
    # Wearable Multimodal Stream
    PhysiologicalCausalEdge("NODE-07", "NODE-02", "Exercise_MET_NonInsulin_GLUT4_Uptake", "INHIBITORY", 0.80, 12.0),
    PhysiologicalCausalEdge("NODE-02", "NODE-07", "Adrenergic_Hypoglycemia_HR_HRV_Response", "INHIBITORY", 0.85, 3.0),
    PhysiologicalCausalEdge("NODE-07", "NODE-08", "Circadian_Autonomic_Sleep_Coupling", "ARTIFACT", 0.55, 2.0),
    # Circadian AEST Clock -> Endogenous Hepatic Drive -> Plasma BG
    PhysiologicalCausalEdge("NODE-08", "NODE-09", "Circadian_Cortisol_Hepatic_Gating", "EXCITATORY", 0.82, 15.0),
    PhysiologicalCausalEdge("NODE-09", "NODE-02", "Endogenous_Hepatic_Glycogenolysis_Flux", "EXCITATORY", 0.84, 20.0),
    PhysiologicalCausalEdge("NODE-05", "NODE-09", "Toujeo_Hepatic_Gluconeogenesis_Clamp", "INHIBITORY", 0.76, 60.0),
    # Biosensor Filament Lifecycle & Jerk Compression QA -> Physical CGM Sensor
    PhysiologicalCausalEdge("NODE-10", "NODE-01", "Physical_Filament_Wear_And_Jerk_Artifact_Screen", "ARTIFACT", 0.90, 2.0),
    PhysiologicalCausalEdge("NODE-08", "NODE-10", "Nocturnal_Recumbent_Compression_Prior", "ARTIFACT", 0.62, 3.0),
    # Kinematic Momentum & Braking Force <-> Insulin & Central Plasma BG
    PhysiologicalCausalEdge("NODE-04", "NODE-11", "NovoRapid_Negative_Acceleration_Braking", "INHIBITORY", 0.86, 15.0),
    PhysiologicalCausalEdge("NODE-11", "NODE-02", "Instantaneous_Momentum_Inflection_Feedback", "DIFFUSIVE", 0.88, 0.0),
]


def build_static_pyg_topology(
    dynamic_overrides: Optional[Dict[Tuple[str, str], float]] = None,
) -> Tuple[Dict[str, int], torch.Tensor, torch.Tensor]:
    node_to_idx = {nid: idx for idx, nid in enumerate(PHYSION_NODE_ORDER)}
    overrides = dynamic_overrides or {}

    sources: List[int] = []
    targets: List[int] = []
    weights: List[float] = []

    for e in CANONICAL_CAUSAL_EDGES:
        if e.source not in node_to_idx or e.target not in node_to_idx:
            continue
        w = float(overrides.get((e.source, e.target), e.base_weight))
        w = max(0.05, min(2.5, w))
        sources.append(node_to_idx[e.source])
        targets.append(node_to_idx[e.target])
        weights.append(w)

    edge_index = torch.tensor([sources, targets], dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float)
    return node_to_idx, edge_index, edge_weight


def compute_dynamic_edge_overrides(latest_by_node: Dict[str, dict]) -> Dict[Tuple[str, str], float]:
    overrides: Dict[Tuple[str, str], float] = {}

    n08 = latest_by_node.get("NODE-08", {})
    comp_load = max(0.0, float(n08.get("compression_pressure_index") or 0.0))
    cort = max(0.0, float(n08.get("cortisol_stress_index") or 0.25))

    n03 = latest_by_node.get("NODE-03", {})
    carb_rate = max(0.0, float(n03.get("carb_absorption_g_min") or 0.0))
    overrides[("NODE-03", "NODE-02")] = 0.94 + min(1.0, carb_rate * 0.85)

    n04 = latest_by_node.get("NODE-04", {})
    novo_iob = max(0.0, float(n04.get("novorapid_iob_u") or 0.0))
    overrides[("NODE-04", "NODE-02")] = 0.92 + min(1.1, novo_iob * 0.22)
    overrides[("NODE-04", "NODE-11")] = 0.86 + min(1.0, novo_iob * 0.20)

    n06 = latest_by_node.get("NODE-06", {})
    lev_rate = max(0.0, float(n06.get("levemir_basal_u_hr") or 0.0))
    overrides[("NODE-06", "NODE-02")] = 0.74 + min(0.8, lev_rate * 1.8)

    n09 = latest_by_node.get("NODE-09", {})
    hep_flux = max(0.0, float(n09.get("hepatic_glucose_flux") or (0.45 + 0.7 * cort)))
    overrides[("NODE-08", "NODE-09")] = 0.82 + max(0.0, cort - 0.30) * 1.10
    overrides[("NODE-09", "NODE-02")] = 0.75 + min(0.95, hep_flux * 0.55)

    n10 = latest_by_node.get("NODE-10", {})
    jerk_abs = abs(float(n10.get("jerk_mmol_hr3") or 0.0))
    overrides[("NODE-10", "NODE-01")] = 0.90 + min(1.25, comp_load * 1.1 + (jerk_abs / 150.0) * 0.85)

    n11 = latest_by_node.get("NODE-11", {})
    acc_abs = abs(float(n11.get("accel_mmol_hr2") or 0.0))
    overrides[("NODE-11", "NODE-02")] = 0.88 + min(1.10, acc_abs * 0.08)

    n02 = latest_by_node.get("NODE-02", {})
    n01 = latest_by_node.get("NODE-01", {})
    bg = n02.get("plasma_bg_est_mmol") or n01.get("glucose_mmol") or 5.4
    hypo_deficit = max(0.0, 4.1 - float(bg))
    overrides[("NODE-02", "NODE-07")] = 0.85 + min(1.2, hypo_deficit * 0.75)

    return overrides


def _seed_physion_neo4j_tx(tx: ManagedTransaction) -> None:
    tx.run(f"MATCH (n:{NODE_PHYSIO}) DETACH DELETE n")
    nodes_param = [
        {"id": "NODE-01", "code": "CGM_ISF", "zone": "INTERSTITIAL"},
        {"id": "NODE-02", "code": "PLASMA_BG_DECONV", "zone": "VASCULAR"},
        {"id": "NODE-03", "code": "CARB_GUT_APPEARANCE", "zone": "GASTROINTESTINAL"},
        {"id": "NODE-04", "code": "NOVORAPID_BOLUS_IOB", "zone": "ENDOCRINE_RAPID"},
        {"id": "NODE-05", "code": "TOUJEO_BASAL_ACTIVE", "zone": "ENDOCRINE_BASAL"},
        {"id": "NODE-06", "code": "LEVEMIR_BASAL_ACTIVE", "zone": "ENDOCRINE_BASAL"},
        {"id": "NODE-07", "code": "FITBIT_VERSA_WEARABLE", "zone": "WEARABLE_AUTONOMIC"},
        {"id": "NODE-08", "code": "CIRCADIAN_CLOCK_STATE", "zone": "CIRCADIAN_CONTEXT"},
        {"id": "NODE-09", "code": "HEPATIC_GLUCONEOGENESIS", "zone": "HEPATIC_ENDOGENOUS"},
        {"id": "NODE-10", "code": "BIOSENSOR_FILAMENT_QA", "zone": "BIOSENSOR_DIAGNOSTIC"},
        {"id": "NODE-11", "code": "GLYCEMIC_KINEMATICS_FORCE", "zone": "KINEMATIC_PHYSICS"},
    ]
    tx.run(
        f"UNWIND $nodes AS nd CREATE (p:{NODE_PHYSIO} {{id: nd.id, compartment: nd.code, zone: nd.zone}})",
        nodes=nodes_param,
    )
    edges_param = [
        {
            "src": e.source,
            "tgt": e.target,
            "mechanism": e.mechanism,
            "polarity": e.polarity,
            "weight": e.base_weight,
            "lag_min": e.characteristic_lag_min,
        }
        for e in CANONICAL_CAUSAL_EDGES
    ]
    tx.run(
        f"""
        UNWIND $edges AS ed
        MATCH (s:{NODE_PHYSIO} {{id: ed.src}}), (t:{NODE_PHYSIO} {{id: ed.tgt}})
        CREATE (s)-[:{REL_CAUSAL} {{
            mechanism: ed.mechanism,
            polarity: ed.polarity,
            base_weight: ed.weight,
            dynamic_weight: ed.weight,
            lag_minutes: ed.lag_min
        }}]->(t)
        """,
        edges=edges_param,
    )


def initialize_physiology_graph(driver: Driver) -> None:
    with driver.session() as session:
        session.execute_write(_seed_physion_neo4j_tx)
    logger.info("Initialized 11-node Physion v4.0 physiological causal graph in Neo4j.")


def update_dynamic_glycemic_coupling(
    driver: Driver, source_id: str, target_id: str, raw_weight: float
) -> None:
    query = f"""
    MATCH (s:{NODE_PHYSIO} {{id: $src}})-[r:{REL_CAUSAL}]->(t:{NODE_PHYSIO} {{id: $tgt}})
    WITH r,
         CASE
             WHEN $val < 0.05 THEN 0.05
             WHEN $val > 2.50 THEN 2.50
             ELSE $val
         END AS clamped_w
    SET r.dynamic_weight = round(clamped_w, 4)
    """
    with driver.session() as session:
        session.run(query, src=source_id, tgt=target_id, val=float(raw_weight))
