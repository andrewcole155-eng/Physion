# scripts/seed_neo4j.py
import sys
import os

# Add the project root to the Python path to allow running as a script
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.database.neo4j_client import get_neo4j_client
from app.graph.topology import initialize_subsurface_graph

if __name__ == "__main__":
    client = get_neo4j_client()
    try:
        client.connect()
        initialize_subsurface_graph(client.driver)
    finally:
        client.close()