# app/graph/physiology_topology.py
"""
Directed 8-Node Physiological, 3-Insulin PK & Fitbit Versa Causal Topology for Physion.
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


PHYSION_NODE_ORDER: List[str] = [f"NODE-{i:02d}" for i in range(1, 9)]

CANONICAL_CAUSAL_EDGES: List[PhysiologicalCausalEdge] = [
    # Gut Carb Appearance -> Plasma BG & Carb-coupled NovoRapid Bolus (1U : 10g)
    PhysiologicalCausalEdge("NODE-03", "NODE-02", "Gastric_Intestinal_Glucose_Appearance", "EXCITATORY", 0.94, 25.0),
    PhysiologicalCausalEdge("NODE-03", "NODE-04", "Meal_Carb_1U_Per_10g_Bolus_Coupling", "EXCITATORY", 0.72, 5.0),
    # Vascular <-> Interstitial Diffusion
    PhysiologicalCausalEdge("NODE-02", "NODE-01", "Capillary_To_ISF_Fick_Diffusion", "DIFFUSIVE", 0.96, 8.0),
    PhysiologicalCausalEdge("NODE-01", "NODE-02", "ISF_Deconvolution_Observability", "DIFFUSIVE", 0.68, 0.0),
    # 3 Distinct Injected Insulins -> Plasma Glucose Clearance / Hepatic Suppression
    PhysiologicalCausalEdge("NODE-04", "NODE-02", "NovoRapid_Aspart_GLUT4_Bolus_Clearance", "INHIBITORY", 0.92, 55.0),
    PhysiologicalCausalEdge("NODE-05", "NODE-02", "Toujeo_U300_14U_2015_Basal_Hepatic_Clamp", "INHIBITORY", 0.78, 120.0),
    PhysiologicalCausalEdge("NODE-06", "NODE-02", "Levemir_3U_2015_Nocturnal_Hepatic_Suppression", "INHIBITORY", 0.74, 90.0),
    # Fitbit Versa Multimodal Wearable -> Exercise Uptake, Adrenergic Hypo Corroboration & Sleep Posture
    PhysiologicalCausalEdge("NODE-07", "NODE-02", "Fitbit_AZM_Steps_AMPK_Glucose_Uptake", "INHIBITORY", 0.80, 12.0),
    PhysiologicalCausalEdge("NODE-02", "NODE-07", "Adrenergic_Hypoglycemia_HR_HRV_Response", "INHIBITORY", 0.85, 3.0),
    PhysiologicalCausalEdge("NODE-07", "NODE-08", "Fitbit_SleepStage_SkinTemp_Posture_Context", "ARTIFACT", 0.64, 2.0),
    # Circadian AEST Clock & Biosensor Wear/Compression State -> Dawn Hepatic Output & ISF Artifact
    PhysiologicalCausalEdge("NODE-08", "NODE-02", "AEST_Circadian_Dawn_Hepatic_Drive", "EXCITATORY", 0.80, 30.0),
    PhysiologicalCausalEdge("NODE-08", "NODE-01", "Filament_Wear_And_Compression_Hypoxia_Artifact", "ARTIFACT", 0.92, 3.0),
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
    cort = max(0.0, float(n08.get("cortisol_stress_index") or 0.0))
    overrides[("NODE-08", "NODE-01")] = 0.92 + 1.15 * comp_load
    overrides[("NODE-08", "NODE-02")] = 0.80 + max(0.0, cort - 0.35) * 1.25

    n03 = latest_by_node.get("NODE-03", {})
    carb_rate = max(0.0, float(n03.get("carb_absorption_g_min") or 0.0))
    overrides[("NODE-03", "NODE-02")] = 0.94 + min(1.0, carb_rate * 0.85)

    n04 = latest_by_node.get("NODE-04", {})
    novo_iob = max(0.0, float(n04.get("novorapid_iob_u") or 0.0))
    overrides[("NODE-04", "NODE-02")] = 0.92 + min(1.1, novo_iob * 0.22)

    n06 = latest_by_node.get("NODE-06", {})
    lev_rate = max(0.0, float(n06.get("levemir_basal_u_hr") or 0.0))
    overrides[("NODE-06", "NODE-02")] = 0.74 + min(0.8, lev_rate * 1.8)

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
        {"id": "NODE-08", "code": "CIRCADIAN_SENSOR_STATE", "zone": "BIOSENSOR_DIAGNOSTIC"},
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
    logger.info("Initialized 8-node Physion physiological & 3-insulin causal graph in Neo4j.")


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