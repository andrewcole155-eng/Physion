# app/api/routes_graph.py
from fastapi import APIRouter, Depends, HTTPException
from app.api.deps import get_shared_neo4j_driver
from app.graph.analysis import GraphAnalyzer

router = APIRouter(prefix="/graph", tags=["Graph Analysis"])


@router.get("/path/{node_id}")
async def get_propagation_path(node_id: str, neo4j_driver=Depends(get_shared_neo4j_driver)):
    analyzer = GraphAnalyzer(neo4j_driver)
    try:
        return analyzer.trace_propagation_path(node_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))