"""Métricas de evaluación: WAPE, MASE, WQL, CRPS, cobertura."""
from __future__ import annotations

import numpy as np


def wape(y: np.ndarray, m: np.ndarray) -> float:
    """Weighted Absolute Percentage Error (robusta a ceros)."""
    return float(np.abs(y - m).sum() / max(np.abs(y).sum(), 1e-9))


def mase_scale(train: np.ndarray, season: int = 12) -> float:
    """Denominador MASE: MAE del ingenuo estacional a 1 paso, SOLO en train."""
    d = np.abs(train[season:] - train[:-season])
    return float(d.mean()) if len(d) and d.mean() > 0 else 1.0


def mase(y: np.ndarray, m: np.ndarray, scale: float) -> float:
    """Mean Absolute Scaled Error."""
    return float(np.abs(y - m).mean() / max(scale, 1e-9))


def quantile_metrics(
    y: np.ndarray,
    Q: np.ndarray,
    taus: np.ndarray,
    idx_lo: int = 0,
    idx_hi: int = 8,
):
    """Retorna (CRPS, WQL, cobertura_80).

    Pinball: L_tau = max(tau*(y-q), (tau-1)*(y-q)).
    CRPS ≈ (2/K)·Σ_tau L_tau (integral numérica).
    WQL = 2·ΣΣ L_tau / (K·Σ|y|) (robusta a ceros).
    Cobertura 80%: fracción de y dentro de [P10, P90].
    """
    pl = np.maximum(taus * (y[:, None] - Q), (taus - 1) * (y[:, None] - Q))
    crps = float(2.0 * pl.mean(axis=1).mean())
    wql = float(2.0 * pl.sum() / (len(taus) * max(np.abs(y).sum(), 1e-9)))
    cov = float(np.mean((y >= Q[:, idx_lo]) & (y <= Q[:, idx_hi])))
    return crps, wql, cov


def score_partition(
    series_names, actuals, medians, quantiles=None, partitions=None
):
    """Agrega métricas sobre todas las series de la partición."""
    taus = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    sum_ae = sum_y = sum_pl = sum_cov = n_cov = 0.0
    mases = []

    for name in series_names:
        y, m = actuals[name], medians[name]
        sum_ae += np.abs(y - m).sum()
        sum_y += np.abs(y).sum()
        scale = mase_scale(partitions[name]["train"].to_numpy()) if partitions else 1.0
        mases.append(mase(y, m, scale))

        if quantiles is not None:
            Q = quantiles[name]
            pl = np.maximum(taus * (y[:, None] - Q), (taus - 1) * (y[:, None] - Q))
            sum_pl += pl.sum()
            sum_cov += np.sum((y >= Q[:, 0]) & (y <= Q[:, -1]))
            n_cov += len(y)

    res = {"WAPE": sum_ae / max(sum_y, 1e-9), "MASE": float(np.mean(mases))}
    if quantiles is not None:
        K = len(taus)
        res["CRPS~"] = 2.0 * sum_pl / (K * n_cov)
        res["WQL"] = 2.0 * sum_pl / (K * max(sum_y, 1e-9))
        res["Cob80"] = sum_cov / n_cov
    return res