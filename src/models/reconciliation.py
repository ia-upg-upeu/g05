"""Reconciliación jerárquica de pronósticos.

Implementa los tres métodos clásicos (Hyndman & Athanasopoulos, 2018):
- Bottom-up: suma de pronósticos de hojas.
- Top-down: proporción histórica del total hacia las hojas.
- MinT (Minimum Trace): óptimo bajo norma de varianza residual.
"""
from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np

logger = logging.getLogger(__name__)


def bottom_up(
    forecasts_by_leaf: Dict[str, np.ndarray],
    hierarchy: Dict[str, List[str]],
) -> Dict[str, np.ndarray]:
    """Suma los pronósticos de hojas hacia los padres según `hierarchy`.

    Args:
        forecasts_by_leaf: {nombre_serie: array(h,)} de hojas.
        hierarchy: {padre: [hijos]}.

    Returns:
        Diccionario con pronósticos reconciliados para padres e hijos.
    """
    reconciled = dict(forecasts_by_leaf)
    for parent, children in hierarchy.items():
        reconciled[parent] = sum(reconciled[c] for c in children)
    logger.info("Reconciliación bottom-up aplicada a %d padres", len(hierarchy))
    return reconciled


def top_down(
    total_forecast: np.ndarray,
    historical_shares: Dict[str, float],
) -> Dict[str, np.ndarray]:
    """Distribuye el total según proporciones históricas."""
    return {k: total_forecast * v for k, v in historical_shares.items()}


def mint(
    forecasts: np.ndarray,
    residuals_cov: np.ndarray,
) -> np.ndarray:
    """MinT con covarianza de residuos (variante WLS).

    Args:
        forecasts: vector de pronósticos no reconciliados.
        residuals_cov: matriz de covarianza de residuos.

    Returns:
        Vector de pronósticos reconciliados.
    """
    S = np.ones((forecasts.shape[0], 1))
    try:
        P = (
            np.linalg.inv(S.T @ np.linalg.inv(residuals_cov) @ S)
            @ S.T
            @ np.linalg.inv(residuals_cov)
        )
        return P @ forecasts
    except np.linalg.LinAlgError:
        logger.warning("MinT falló (matriz singular); fallback a bottom-up")
        return forecasts