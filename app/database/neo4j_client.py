# app/database/neo4j_client.py
from neo4j import GraphDatabase
from app.config.settings import settings
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.neo4j_client")

class Neo4jClient:
    """Client wrapper for Neo4j database connections."""
    
    def __init__(self, uri: str, user: str, password: str):
        self.uri = uri
        self.user = user
        self.password = password
        self.driver = None

    def connect(self):
        """Initialises the driver and verifies connectivity to the graph database."""
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            self.driver.verify_connectivity()
            logger.info(f"Successfully connected to Neo4j at {self.uri}")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise

    def close(self):
        """Safely closes the connection driver."""
        if self.driver is not None:
            self.driver.close()
            logger.info("Closed Neo4j connection.")

def get_neo4j_client() -> Neo4jClient:
    """Factory function to instantiate a configured Neo4j client."""
    return Neo4jClient(
        uri=settings.NEO4J_URI,
        user=settings.NEO4J_USER,
        password=settings.NEO4J_PASSWORD
    )

def get_neo4j_driver():
    """Convenience helper that returns an active Neo4j driver instance."""
    client = get_neo4j_client()
    if getattr(client, "driver", None) is None:
        client.connect()
    return client.driver