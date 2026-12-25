"""Widgets Streamlit reutilizables."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


def plot_pronostico(distrito, horizonte, SERIES, PART, PRED_STORE):
    """Genera gráfico matplotlib con histórico + pronóstico + intervalo 80%."""
    if distrito not in SERIES:
        return None
    s = SERIES[distrito]
    p = PART[distrito][horizonte]
    cutoff = p.index[0]
    hist = s.loc[: cutoff - 1].tail(48)

    modelo_key = ("Chronos-T5 Fine-Tuned", horizonte)
    if modelo_key not in PRED_STORE or distrito not in PRED_STORE[modelo_key]["median"]:
        return None
    med = PRED_STORE[modelo_key]["median"][distrito]
    Q = PRED_STORE[modelo_key]["quantiles"][distrito]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    x_h = np.arange(len(hist))
    x_f = np.arange(len(hist), len(hist) + len(med))

    ax.plot(x_h, hist.values, "o-", color="steelblue", lw=1.8, label="Histórico real", zorder=3)
    ax.fill_between(x_f, Q[:, 0], Q[:, -1], color="tomato", alpha=0.25, label="Intervalo 80% (P10-P90)")
    ax.plot(x_f, med, "o-", color="tomato", lw=1.8, label="Pronóstico mediana", zorder=3)
    if horizonte == "val":
        ax.plot(x_f, p.values, "s-", color="black", lw=1.5, label="Real (validación)", zorder=2)
    else:
        ax.plot(x_f, p.values, "s-", color="gray", lw=1.2, alpha=0.6, label="Real (ciego)", zorder=2)
    ax.axvline(len(hist) - 0.5, color="gray", ls="--", lw=1, alpha=0.5)

    ax.set_title(f"{distrito} · {horizonte.upper()}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mes (relativo)")
    ax.set_ylabel("CARGA procesal")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig