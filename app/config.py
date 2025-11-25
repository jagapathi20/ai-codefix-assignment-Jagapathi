# app/config.py

from __future__ import annotations

from pathlib import Path


class Settings:
    """
    Central configuration for the service.
    """

    # Path to local Qwen model directory (already downloaded)
    MODEL_PATH: Path = Path("qwen1.5b")

    # Default generation parameters
    MAX_NEW_TOKENS_DEFAULT: int = 512
    TEMPERATURE_DEFAULT: float = 0.2
    TOP_P_DEFAULT: float = 0.95

    # RAG / recipes configuration
    RECIPES_DIR: Path = Path("recipes")

    # SentenceTransformers model for embeddings
    # You can change to another small model if you like.
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"


settings = Settings()
