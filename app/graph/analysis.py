# app/graph/analysis.py
from neo4j import Driver
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.graph.analysis")


class GraphAnalyzer:
    def __init__(self, neo4j_driver: Driver):
        self.driver = neo4j_driver

    def trace_propagation_path(self, anomalous_node_id: str) -> dict:
        """
        Traverses stratified geological structures, fault conduits, and vertical migration pathways
        from an anomalous monitoring node to identify plausible containment pathways.
        """
        query = """
        MATCH path = (start:MonitoringNode {id: $node_id})-[:NEAR|LOCATED_IN|MIGRATION_PATHWAY|OVERLIES*1..3]-(connected)
        WHERE start <> connected
        WITH path, nodes(path) AS path_nodes
        ORDER BY length(path) ASC
        RETURN [n IN path_nodes | {id: n.id, labels: labels(n)}] AS trace_path
        LIMIT 20
        """

        paths = []
        with self.driver.session() as session:
            result = session.run(query, node_id=anomalous_node_id)
            for record in result:
                trace = record["trace_path"]
                path_string = " → ".join([node.get("id", "Unknown") for node in trace])
                if path_string not in paths:
                    paths.append(path_string)

        has_fault_or_cap = any(("F-01" in str(p) or "LAYER-CAP" in str(p)) for p in paths)
        return {
            "origin_node": anomalous_node_id,
            "suspected_paths": paths,
            "confidence": 85.0 if has_fault_or_cap else 45.0,
        }