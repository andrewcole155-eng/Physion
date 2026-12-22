# app/config/settings.py
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Application Base (Non-Clinical Personal Telemetry & EDA Research Only)
    APP_NAME: str = "Physion"
    APP_VERSION: str = "0.3.0"
    APP_ENV: Literal["development", "testing", "production"] = "development"
    DEBUG: bool = False
    TZ: str = "Australia/Brisbane"
    RESEARCH_DISCLAIMER: str = (
        "NON-CLINICAL RESEARCH & PERSONAL TELEMETRY EDA ONLY. "
        "Observational digital-twin logging only — not for medical diagnosis or insulin dosing decisions."
    )

    # Security & Multi-Tenancy (JWT)
    SECRET_KEY: str = "CHANGE_THIS_TO_A_SECURE_RANDOM_STRING_IN_PRODUCTION"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 120

    # API Server
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # Messaging (RabbitMQ + Mosquitto MQTT)
    RABBITMQ_HOST: str = "localhost"
    RABBITMQ_PORT: int = 5672
    RABBITMQ_USER: str = "guest"
    RABBITMQ_PASSWORD: str = "guest"

    MQTT_BROKER_HOST: str = ""
    MQTT_BROKER_PORT: int = 1883
    MQTT_TOPIC: str = "physion/telemetry/#"
    MQTT_TOPIC_REAL: str = "physion/telemetry/real"
    MQTT_TOPIC_SIM: str = "physion/telemetry/sim"

    # Graph Database (Neo4j)
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "local_development_password"

    # Relational Data (SQLite locally or PostgreSQL)
    DATABASE_URL: str = "sqlite:///./data/physion.db"

    # Australian Clinical Glucose Display & Threshold Constants (mmol/L)
    MMOL_TO_MGDL_FACTOR: float = 18.0182
    GLUCOSE_URGENT_HYPO_MMOL: float = 3.0
    GLUCOSE_HYPO_MMOL: float = 3.9
    GLUCOSE_TIGHT_HIGH_MMOL: float = 7.8
    GLUCOSE_TARGET_HIGH_MMOL: float = 10.0
    GLUCOSE_SEVERE_HYPER_MMOL: float = 13.9
    LIBRE2_PLUS_MAX_WEAR_DAYS: int = 15

    # Personal Observational Regimen Priors (Used to project logged/scheduled PK curves)
    TOUJEO_DAILY_UNITS: float = 14.0
    LEVEMIR_DAILY_UNITS: float = 3.0
    BASAL_SCHEDULE_HOUR_AEST: int = 20        # 20:15 AEST (8:15 PM)
    BASAL_SCHEDULE_MINUTE_AEST: int = 15
    NOVORAPID_CARB_RATIO_G_PER_U: float = 10.0  # Observational log default: 1 U per 10g carbs

    # LibreLinkUp Follower Ingestion Bridge
    LLU_EMAIL: str = ""
    LLU_PASSWORD: str = ""
    LLU_REGION: str = "au"
    LLU_CLIENT_VERSION: str = "4.16.0"
    LLU_PRODUCT: str = "llu.android"
    LLU_POLL_INTERVAL_SECONDS: int = 60
    LOCAL_WEBHOOK_SHARED_SECRET: str = ""

    # Fitbit Versa Web API Readiness (Optional until hardware is paired)
    FITBIT_CLIENT_ID: str = ""
    FITBIT_ACCESS_TOKEN: str = ""

    # Legacy Simulation Settings (retained for legacy test compatibility)
    SIMULATION_INTERVAL_SECONDS: float = 1.0
    SIMULATION_SPEED_MULTIPLIER: float = 1.0
    SIMULATION_RANDOM_SEED: int = 42
    SIMULATION_WELL_COUNT: int = 1
    SIMULATION_OBSERVATION_WELLS: int = 4
    SIMULATION_NODES_PER_WELL: int = 5

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


def get_settings() -> Settings:
    return Settings()


settings = get_settings()