"""Configuración central del proyecto — Versión CPU."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Configuración global del proyecto Carga Procesal."""

    # Rutas
    DATA_RAW_PATH: Path = Field(default=Path(r"C:\proyecto\Data_Carga_Procesal.csv"))
    DATA_PROCESSED_DIR: Path = Field(default=Path("data/processed"))
    CORPUS_PJ_DIR: Path = Field(default=Path("data/corpus_pj"))

    # Chronos — FORZADO A CPU
    CHRONOS_MODEL_ID: str = "amazon/chronos-t5-small"
    CHRONOS_DEVICE: str = "cpu"  # ← Cambiado
    CHRONOS_DTYPE: Literal["float32", "float16", "bfloat16"] = "float32"
    CHRONOS_NUM_SAMPLES: int = 64  # ← Reducido para velocidad en CPU

    # Partición
    TRAIN_START: str = "2012-01"
    TRAIN_END: str = "2024-12"
    VAL_START: str = "2025-01"
    VAL_END: str = "2025-12"
    TEST_START: str = "2026-01"
    TEST_END: str = "2026-10"
    SEASON: int = 12

    # Fine-tuning — Reducido para CPU
    FT_EPOCHS: int = 2  # ← Reducido de 5 a 2
    FT_LR: float = 5e-5
    FT_BATCH_SIZE: int = 16  # ← Reducido de 32 a 16
    FT_MIN_PAST: int = 24
    FT_WARMUP_RATIO: float = 0.1

    # RAG
    RAG_EMBEDDING_MODEL: str = "BAAI/bge-m3"
    RAG_INDEX_PATH: Path = Field(default=Path("data/rag/faiss_index"))
    RAG_TOP_K: int = 5
    RAG_SIMILARITY_THRESHOLD: float = 0.75

    # LLM
    LLM_PROVIDER: Literal["groq", "local"] = "groq"
    GROQ_API_KEY: str = ""
    LLM_MODEL: str = "llama-3.1-8b-instant"
    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_TOKENS: int = 512

    # General
    RANDOM_SEED: int = 42
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()


def apply_seed() -> None:
    """Fija semillas para reproducibilidad."""
    import random
    import numpy as np
    import torch

    random.seed(settings.RANDOM_SEED)
    np.random.seed(settings.RANDOM_SEED)
    torch.manual_seed(settings.RANDOM_SEED)
    # No forzar CUDA si no está disponible
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings.RANDOM_SEED)

