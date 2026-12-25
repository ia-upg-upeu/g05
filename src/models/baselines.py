"""Líneas base clásicas: Seasonal Naive, ETS, ARIMA."""
from __future__ import annotations

import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA


def seasonal_naive_forecast(
    context: np.ndarray, h: int, season: int = 12
) -> np.ndarray:
    """Predicción ingenua estacional: y_hat[t] = y[t - season]."""
    return np.array(
        [context[len(context) - season + (i % season)] for i in range(h)],
        dtype=float,
    )


def mase_scale(train: np.ndarray, season: int = 12) -> float:
    """Denominador MASE: MAE del ingenuo estacional a 1 paso, SOLO en train."""
    d = np.abs(train[season:] - train[:-season])
    return float(d.mean()) if len(d) and d.mean() > 0 else 1.0


def ets_forecast(train: np.ndarray, h: int, season: int = 12) -> np.ndarray:
    """Pronóstico ETS con estacionalidad aditiva."""
    model = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=season
    ).fit()
    return model.forecast(h).to_numpy()


def arima_forecast(train: np.ndarray, h: int) -> np.ndarray:
    """Pronóstico ARIMA(1,1,1)."""
    model = ARIMA(train, order=(1, 1, 1)).fit()
    return model.forecast(h).to_numpy()