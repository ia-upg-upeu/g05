"""Partición temporal sin fuga de datos.

Implementa el protocolo cronológico definido en el CP1:
- Train: ene-2012 → dic-2024 (156 meses)
- Val:   ene-2025 → dic-2025 (12 meses)
- Test:  ene-2026 → oct-2026 (10 meses, nunca vistos)

La función `context_for` fuerza con `assert` que el contexto histórico
nunca incluya datos futuros.
"""
from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import pandas as pd

from src.config import settings

logger = logging.getLogger(__name__)


def split_partitions(s: pd.Series) -> Dict[str, pd.Series]:
    """Corta la serie en las tres particiones del protocolo."""
    tr = s.loc[settings.TRAIN_START : settings.TRAIN_END]
    va = s.loc[settings.VAL_START : settings.VAL_END]
    te = s.loc[settings.TEST_START : settings.TEST_END]

    assert len(tr) == 156, f"Train tiene {len(tr)} meses (esperado 156)"
    assert len(va) == 12, f"Val tiene {len(va)} meses (esperado 12)"
    assert len(te) == 10, f"Test tiene {len(te)} meses (esperado 10)"

    return {"train": tr, "val": va, "test": te}


def context_for(s: pd.Series, cutoff: str) -> np.ndarray:
    """Contexto histórico estrictamente anterior al cutoff (sin fuga).

    Para validar 2025 el modelo solo ve 2012–2024.
    Para predecir ene–oct 2026, solo ve 2012–2025.
    """
    cutoff_period = pd.Period(cutoff, freq="M")
    ctx = s.loc[: cutoff_period - 1]
    assert ctx.index.max() < cutoff_period, "Fuga de datos: el contexto incluye el cutoff"
    return ctx.to_numpy(dtype=np.float32)


def build_partitions(series_dict: Dict[str, pd.Series]) -> Dict[str, Dict[str, pd.Series]]:
    """Construye particiones para todas las series."""
    partitions = {name: split_partitions(s) for name, s in series_dict.items()}

    # Auto-check anti-fuga
    for name, p in partitions.items():
        assert p["train"].index.max() < p["val"].index.min()
        assert p["val"].index.max() < p["test"].index.min()
    logger.info("Particiones construidas sin fuga para %d series", len(partitions))
    return partitions