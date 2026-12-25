"""Módulo de ingesta y limpieza del CSV de Carga Procesal.

Responsabilidades:
- Cargar el CSV crudo.
- Sanea tipos numéricos (PERIODO, MES, CARGA).
- Detecta columnas categóricas candidatas a definir series.
- Construye un diccionario {nombre_serie: pd.Series con PeriodIndex mensual 'M'}.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.config import settings

logger = logging.getLogger(__name__)


def load_raw(path: Path | str) -> pd.DataFrame:
    """Carga el CSV y sanea tipos numéricos.

    Returns:
        DataFrame con PERIODO (Int64), MES (Int64), CARGA (float64)
        y las categóricas originales sin modificar.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV no encontrado: {path}")

    df = pd.read_csv(path)
    numeric_cols = {"PERIODO": "Int64", "MES": "Int64", "CARGA": "float64"}

    for col, dtype in numeric_cols.items():
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(dtype)

    n_bad = int(df[list(numeric_cols)].isna().any(axis=1).sum())
    if n_bad:
        logger.warning("%d filas con valores no numéricos eliminadas", n_bad)
        df = df.dropna(subset=list(numeric_cols))

    logger.info("CSV cargado: %d filas, %d columnas", len(df), df.shape[1])
    return df


def detect_grouping_cols(
    df: pd.DataFrame,
    exclude: Tuple[str, ...] = ("PERIODO", "MES", "CARGA"),
) -> List[str]:
    """Detecta columnas categóricas candidatas a definir series independientes."""
    return [c for c in df.columns if df[c].dtype == object and c not in exclude]


def to_monthly_index(df: pd.DataFrame) -> pd.DataFrame:
    """Añade columna `ds` como Timestamp mensual a partir de PERIODO y MES."""
    df = df.copy()
    df["ds"] = pd.to_datetime({"year": df["PERIODO"], "month": df["MES"], "day": 1})
    return df


def build_series_dict(
    df: pd.DataFrame,
    mode: str = "total",
    panel_cols: List[str] | None = None,
    max_panel_series: int = 30,
) -> Dict[str, pd.Series]:
    """Construye diccionario {nombre: Series con PeriodIndex mensual 'M'}.

    Args:
        mode: "total" agrega toda la carga; "panel" crea una serie por
              combinación de `panel_cols`.
        panel_cols: columnas de agrupación (ej. ["DISTRITO_JUDICIAL"]).
        max_panel_series: tope por volumen acumulado en modo panel.

    Returns:
        Diccionario de series reindexadas al rango completo train→test,
        con meses faltantes rellenados a 0.
    """
    expected = pd.period_range(settings.TRAIN_START, settings.TEST_END, freq="M")
    df = to_monthly_index(df)

    if mode == "total" or not panel_cols:
        agg = df.groupby("ds", as_index=False)["CARGA"].sum()
        s = agg.set_index(pd.PeriodIndex(agg["ds"], freq="M"))["CARGA"]
        series: Dict[str, pd.Series] = {"TOTAL": s}
    else:
        keys = list(panel_cols) + ["ds"]
        agg = df.groupby(keys, as_index=False)["CARGA"].sum()
        wide = agg.pivot_table(index="ds", columns=panel_cols, values="CARGA", aggfunc="sum")
        wide.columns = [
            " | ".join(map(str, c)) if isinstance(c, tuple) else str(c)
            for c in wide.columns
        ]
        keep = wide.sum().sort_values(ascending=False).head(max_panel_series).index
        logger.info("%d series detectadas → se conservan %d", wide.shape[1], len(keep))
        series = {k: wide[k] for k in keep}

    out: Dict[str, pd.Series] = {}
    for name, s in series.items():
        s = s[~s.index.duplicated(keep="first")]
        fuera = s.index.difference(expected)
        if len(fuera):
            logger.warning("'%s': %d meses fuera del protocolo → excluidos", name, len(fuera))
        s = s.reindex(expected).astype(float).fillna(0.0)
        if len(s) != len(expected):
            raise ValueError(f"'{name}' no tiene {len(expected)} meses")
        out[name] = s

    logger.info("Series construidas: %d", len(out))
    return out


def sanity_checks(df: pd.DataFrame, panel_cols: List[str] | None = None) -> None:
    """Informes de integridad: duplicados, rangos y ceros."""
    subset = ["PERIODO", "MES"] + (panel_cols or [])
    dup = int(df.duplicated(subset=subset).sum())
    logger.info("Filas duplicadas en %s: %d", subset, dup)
    logger.info(
        "Rango PERIODO: %s–%s | MES: %s–%s",
        df.PERIODO.min(), df.PERIODO.max(), df.MES.min(), df.MES.max(),
    )
    logger.info("%% ceros en CARGA: %.2f%%", 100 * (df.CARGA == 0).mean())
    logger.info("Columnas de agrupación detectadas: %s", detect_grouping_cols(df))