# app/api/deps.py
from typing import Optional
from app.database.neo4j_client import Neo4jClient, get_neo4j_client
from app.ml.inference import GNNInferenceEngine

_neo4j_singleton: Optional[Neo4jClient] = None
_gnn_singleton: Optional[GNNInferenceEngine] = None


def init_api_singletons():
    global _neo4j_singleton, _gnn_singleton
    if _neo4j_singleton is None:
        client = get_neo4j_client()
        client.connect()
        _neo4j_singleton = client
    if _gnn_singleton is None:
        _gnn_singleton = GNNInferenceEngine()


def close_api_singletons():
    global _neo4j_singleton
    if _neo4j_singleton is not None:
        _neo4j_singleton.close()
        _neo4j_singleton = None


def get_shared_neo4j_driver():
    global _neo4j_singleton
    if _neo4j_singleton is None or _neo4j_singleton.driver is None:
        init_api_singletons()
    return _neo4j_singleton.driver


def get_shared_gnn_engine() -> GNNInferenceEngine:
    global _gnn_singleton
    if _gnn_singleton is None:
        _gnn_singleton = GNNInferenceEngine()
    return _gnn_singleton