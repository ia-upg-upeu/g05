"""
CP2: Pipeline Reproducible de Limpieza, Partición Temporal sin Fuga y Evaluación de Líneas Base
Proyecto: Pronóstico Jerárquico de la Carga Procesal y Asistente de Consulta Judicial (UPeU)
Integrantes:
  - Andrés Marcelo Yauricasa Céspedes
  - Jorge Luis Padilla Vento
  - Patricia Padilla Vento
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. CARGA Y AUDITORÍA DE CALIDAD DE DATOS
# ---------------------------------------------------------
DATA_PATH = "data/raw/Data_Carga_Procesal.csv" if os.path.exists("data/raw/Data_Carga_Procesal.csv") else "Data_Carga_Procesal.csv"
OUTPUT_DIR = "outputs/cp2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"[1/5] Cargando dataset desde: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
assert df.isnull().sum().sum() == 0, "Se detectaron valores nulos inesperados."
assert df.duplicated().sum() == 0, "Se detectaron filas duplicadas."

df["FECHA"] = pd.to_datetime(
    df["PERIODO"].astype(str) + "-" + df["NRO_MES"].astype(str).str.zfill(2) + "-01"
)

id_cols = [
    "DISTRITO_JUDICIAL",
    "ETAPA",
    "TIPO_VARIABLE",
    "ESPECIALIDAD",
    "TIPO_ORGANO",
    "TIPO_DE_PROCESO",
]

# ---------------------------------------------------------
# 2. LIMPIEZA Y ESTRUCTURACIÓN DE PANEL JERÁRQUICO
# ---------------------------------------------------------
print("[2/5] Filtrando registros sin movimiento y construyendo panel completo...")

# Hallazgo 1: RESUELTOS registra 0 en los 157,738 registros del histórico
df_clean = df[df["TIPO_VARIABLE"] != "RESUELTOS"].copy()

# Hallazgo 2: Eliminar 4 series completamente inactivas (suma histórica == 0)
series_sums = df_clean.groupby(id_cols)["CARGA"].transform("sum")
df_clean = df_clean[series_sums > 0].copy()

df_clean["SERIES_ID"] = (
    df_clean["DISTRITO_JUDICIAL"] + " | " +
    df_clean["ESPECIALIDAD"] + " | " +
    df_clean["TIPO_ORGANO"] + " | " +
    df_clean["TIPO_DE_PROCESO"] + " | " +
    df_clean["ETAPA"] + " | " +
    df_clean["TIPO_VARIABLE"]
)

# Rejilla regular mensual: Enero 2012 a Octubre 2026 (178 meses) x 2,890 series activas
all_dates = pd.date_range("2012-01-01", "2026-10-01", freq="MS")
all_ids = sorted(df_clean["SERIES_ID"].unique())

grid = pd.MultiIndex.from_product([all_ids, all_dates], names=["SERIES_ID", "FECHA"]).to_frame(index=False)
panel = grid.merge(df_clean[["SERIES_ID", "FECHA", "CARGA"]], on=["SERIES_ID", "FECHA"], how="left")
imputed_zeros = int(panel["CARGA"].isna().sum())
panel["CARGA"] = panel["CARGA"].fillna(0).astype(int)

# Guardar dataset limpio en formato Parquet/CSV para CP3
panel.to_parquet(os.path.join(OUTPUT_DIR, "panel_carga_procesal_limpio.parquet"), index=False)
print(f"      -> Series activas: {len(all_ids)} | Meses: {len(all_dates)} | Filas totales: {len(panel)} (ceros estructurales imputados: {imputed_zeros})")

# ---------------------------------------------------------
# 3. PARTICIÓN TEMPORAL SIN FUGA DE DATOS (NO DATA LEAKAGE)
# ---------------------------------------------------------
print("[3/5] Generando particiones cronológicas estrictas...")
wide = panel.pivot(index="SERIES_ID", columns="FECHA", values="CARGA")

# Train: 2012-01 a 2024-12 (156 meses)
# Val:   2025-01 a 2025-12 (12 meses)
# Test:  2026-01 a 2026-10 (10 meses)
train_vals = wide.loc[:, :"2024-12-01"].values
val_true = wide.loc[:, "2025-01-01":"2025-12-01"].values

train_val_vals = wide.loc[:, :"2025-12-01"].values
test_true = wide.loc[:, "2026-01-01":"2026-10-01"].values

# ---------------------------------------------------------
# 4. EVALUACIÓN DE LÍNEAS BASE (BASELINES)
# ---------------------------------------------------------
print("[4/5] Evaluando modelos de referencia (Naive, Media Móvil 12m, Seasonal Naive)...")

def evaluate_forecasts(y_true: np.ndarray, y_pred: np.ndarray, y_history: np.ndarray) -> dict:
    abs_err = np.abs(y_true - y_pred)
    sq_err = (y_true - y_pred) ** 2

    wape = float(np.sum(abs_err) / np.sum(y_true) * 100.0)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(sq_err)))

    # Escala MASE estacional (m=12) con respaldo no estacional si la diferencia estacional es 0
    seasonal_diffs = np.abs(y_history[:, 12:] - y_history[:, :-12])
    scale = np.mean(seasonal_diffs, axis=1)
    non_seasonal_diffs = np.abs(y_history[:, 1:] - y_history[:, :-1])
    scale_fb = np.mean(non_seasonal_diffs, axis=1)
    scale = np.where(scale > 0, scale, np.where(scale_fb > 0, scale_fb, 1.0))

    mase = float(np.mean(np.mean(abs_err, axis=1) / scale))

    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    ratio = np.zeros_like(abs_err, dtype=float)
    mask = denom > 0
    ratio[mask] = abs_err[mask] / denom[mask]
    smape = float(np.mean(ratio) * 100.0)

    return {
        "WAPE (%)": round(wape, 2),
        "MASE": round(mase, 3),
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "sMAPE (%)": round(smape, 2),
    }

# Predicciones en Validación (2025: 12 pasos)
val_naive = np.repeat(train_vals[:, -1:], 12, axis=1)
val_rmean = np.repeat(np.mean(train_vals[:, -12:], axis=1, keepdims=True), 12, axis=1)
val_snaive = train_vals[:, -12:]

# Predicciones en Prueba Ciega (2026: 10 pasos)
test_naive = np.repeat(train_val_vals[:, -1:], 10, axis=1)
test_rmean = np.repeat(np.mean(train_val_vals[:, -12:], axis=1, keepdims=True), 10, axis=1)
test_snaive = train_val_vals[:, -12:-2]

rows = []
for model_name, p_val, p_test in [
    ("Naive (Último Valor)", val_naive, test_naive),
    ("Media Móvil 12 Meses", val_rmean, test_rmean),
    ("Seasonal Naive (t-12)", val_snaive, test_snaive),
]:
    rows.append({"Modelo": model_name, "Partición": "Validación (2025)", **evaluate_forecasts(val_true, p_val, train_vals)})
    rows.append({"Modelo": model_name, "Partición": "Prueba Ciega (2026)", **evaluate_forecasts(test_true, p_test, train_val_vals)})

metrics_df = pd.DataFrame(rows)
metrics_df.to_csv(os.path.join(OUTPUT_DIR, "resultados_baseline_cp2.csv"), index=False)
print("\n=== TABLA DE MÉTRICAS BASELINE (CP2) ===")
print(metrics_df.to_string(index=False))

# Guardar también desglose por variable (INGRESOS vs PENDIENTES) para Seasonal Naive
is_ing = np.asarray(wide.index.str.endswith("INGRESOS"))
is_pen = np.asarray(wide.index.str.endswith("PENDIENTES"))
sub_metrics = {
    "Seasonal_Naive_Test_2026_INGRESOS": evaluate_forecasts(test_true[is_ing], test_snaive[is_ing], train_val_vals[is_ing]),
    "Seasonal_Naive_Test_2026_PENDIENTES": evaluate_forecasts(test_true[is_pen], test_snaive[is_pen], train_val_vals[is_pen]),
}
with open(os.path.join(OUTPUT_DIR, "desglose_variables_cp2.json"), "w", encoding="utf-8") as f:
    json.dump(sub_metrics, f, indent=2, ensure_ascii=False)

print("[5/5] Pipeline CP2 finalizado correctamente.")
