# app/ingestion/rabbitmq.py
import pika
from app.config.settings import settings
from app.utils.logging import setup_logger

logger = setup_logger("ccs_mrv.rabbitmq")

class RabbitMQClient:
    """Client wrapper for RabbitMQ message broker connections."""
    
    def __init__(self, host: str, port: int, user: str, password: str):
        self.host = host
        self.port = port
        self.credentials = pika.PlainCredentials(user, password)
        self.connection = None
        self.channel = None

    def connect(self):
        """Initialises a blocking connection and channel to RabbitMQ."""
        try:
            parameters = pika.ConnectionParameters(
                host=self.host,
                port=self.port,
                credentials=self.credentials
            )
            self.connection = pika.BlockingConnection(parameters)
            self.channel = self.connection.channel()
            logger.info(f"Successfully connected to RabbitMQ at {self.host}:{self.port}")
        except Exception as e:
            logger.error(f"Failed to connect to RabbitMQ: {e}")
            raise

    def close(self):
        """Safely closes the channel and connection."""
        if self.connection is not None and self.connection.is_open:
            self.connection.close()
            logger.info("Closed RabbitMQ connection.")

def get_rabbitmq_client() -> RabbitMQClient:
    """Factory function to instantiate a configured RabbitMQ client."""
    return RabbitMQClient(
        host=settings.RABBITMQ_HOST,
        port=settings.RABBITMQ_PORT,
        user=settings.RABBITMQ_USER,
        password=settings.RABBITMQ_PASSWORD
    )