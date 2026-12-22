# app/ml/features.py
import torch
from neo4j import Driver
from sqlalchemy.orm import Session
from app.models.orm import TelemetryRecord


def fetch_graph_topology(neo4j_driver: Driver) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """
    Queries Neo4j to build PyTorch edge_index, node mapping, and dynamic physics-informed edge weights.
    """
    query = """
    MATCH (n:MonitoringNode)-[r1:NEAR|LOCATED_IN]-(mid)-[r2:NEAR|LOCATED_IN]-(m:MonitoringNode)
    WHERE n.id <> m.id
    WITH n.id AS source, m.id AS target,
         MAX(COALESCE(r1.slip_tendency, 0.0) + COALESCE(r2.slip_tendency, 0.0)) AS max_slip,
         MAX(COALESCE(r1.permeability_md, 0.0) + COALESCE(r2.permeability_md, 0.0)) AS max_perm
    RETURN source, target, (max_slip * 2.5) + (max_perm / 150.0) + 0.1 AS dynamic_weight
    """

    nodes = set()
    edges = []
    weights = []

    with neo4j_driver.session() as session:
        result = session.run(query)
        for record in result:
            src = record["source"]
            tgt = record["target"]
            weight = float(record["dynamic_weight"])
            nodes.add(src)
            nodes.add(tgt)
            edges.append((src, tgt))
            weights.append(weight)

    node_list = sorted(list(nodes))
    node_to_idx = {node: idx for idx, node in enumerate(node_list)}

    if not edges:
        return node_to_idx, torch.zeros((2, 0), dtype=torch.long), torch.zeros((0,), dtype=torch.float)

    source_indices = [node_to_idx[e[0]] for e in edges]
    target_indices = [node_to_idx[e[1]] for e in edges]

    edge_index = torch.tensor([source_indices, target_indices], dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float)

    return node_to_idx, edge_index, edge_weight


def extract_node_features(
    db: Session, node_to_idx: dict, tenant_id: str = "DEMO-ORG"
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Extracts latest pressure & acoustic features scoped strictly to tenant_id,
    normalizing across active nodes that report both pressure and seismic channels.
    """
    num_nodes = len(node_to_idx)
    x = torch.zeros((num_nodes, 2), dtype=torch.float)
    y = torch.zeros(num_nodes, dtype=torch.long)
    has_data = torch.zeros(num_nodes, dtype=torch.bool)

    for node_id, idx in node_to_idx.items():
        record = (
            db.query(TelemetryRecord)
            .filter(
                TelemetryRecord.tenant_id == tenant_id,
                TelemetryRecord.node_id == node_id,
            )
            .order_by(TelemetryRecord.timestamp.desc())
            .first()
        )

        if record and record.pressure_psi is not None and record.seismic_noise_db is not None:
            x[idx, 0] = float(record.pressure_psi)
            x[idx, 1] = float(record.seismic_noise_db)
            y[idx] = 1 if record.simulation_state in ("LEAK", "CAPROCK_BREACH") else 0
            has_data[idx] = True

    if has_data.sum() >= 2:
        active_x = x[has_data]
        x_mean = active_x.mean(dim=0, keepdim=True)
        x_std = active_x.std(dim=0, keepdim=True) + 1e-6
        x[has_data] = (active_x - x_mean) / x_std

    return x, y