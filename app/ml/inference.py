# app/ml/inference.py
import os
import torch
from app.ml.features import extract_node_features, fetch_graph_topology
from app.ml.gnn import SubsurfaceGCN
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.ml.inference")


class GNNInferenceEngine:
    def __init__(self):
        self.model_path = "data/exports/gnn_baseline.pth"
        self.model = SubsurfaceGCN(num_node_features=2, num_classes=2)
        self._loaded_mtime = None
        self._reload_if_needed()

    def _reload_if_needed(self):
        if os.path.exists(self.model_path):
            mtime = os.path.getmtime(self.model_path)
            if mtime != self._loaded_mtime:
                self.model.load_state_dict(torch.load(self.model_path, weights_only=True))
                self.model.eval()
                self._loaded_mtime = mtime
                logger.info("GNN weights loaded into singleton cache.")

    def predict(self, db_session, neo4j_driver, tenant_id: str = "DEMO-ORG") -> dict:
        self._reload_if_needed()
        if not os.path.exists(self.model_path):
            return {"status": "offline", "reason": "Model weights missing."}

        topology_result = fetch_graph_topology(neo4j_driver)
        if len(topology_result) == 3:
            node_to_idx, edge_index, edge_weight = topology_result
        else:
            node_to_idx, edge_index = topology_result
            edge_weight = None

        if not node_to_idx:
            return {"status": "error", "reason": "Graph topology missing."}

        x, _ = extract_node_features(db_session, node_to_idx, tenant_id=tenant_id)
        idx_to_node = {idx: node for node, idx in node_to_idx.items()}

        with torch.no_grad():
            class GraphView:
                def __init__(self, x_t, ei_t, ew_t):
                    self.x = x_t
                    self.edge_index = ei_t
                    self.edge_weight = ew_t

            out = self.model(GraphView(x, edge_index, edge_weight))
            probabilities = torch.exp(out)

        predictions = {}
        for idx, prob in enumerate(probabilities):
            node_id = idx_to_node[idx]
            anomaly_prob = prob[1].item()
            p_feat = x[idx, 0].item()
            s_feat = x[idx, 1].item()

            contributing = []
            if abs(p_feat) > 1.0:
                contributing.append("Subsurface Pore Pressure Deviation")
            if abs(s_feat) > 1.0:
                contributing.append("Acoustic / Microseismic Emission Variance")
            if not contributing:
                contributing.append("Spatial Graph Propagation (Fault Transmissibility)")

            predictions[node_id] = {
                "is_anomalous": anomaly_prob > 0.5,
                "confidence_score": round(max(prob[0].item(), prob[1].item()) * 100, 2),
                "anomaly_probability": round(anomaly_prob * 100, 2),
                "contributing_features": contributing,
            }

        return {
            "status": "online",
            "model_version": "GCN-v2.0 (Physics-Informed)",
            "predictions": predictions,
        }