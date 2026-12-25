"""Página 3: Evaluación de modelos."""
import streamlit as st

st.title("📈 Evaluación de Modelos")

st.subheader("Métricas comparativas")
st.dataframe(
    {
        "Modelo": ["Seasonal Naive", "Chronos-T5 Zero-Shot", "Chronos-T5 Fine-Tuned"],
        "WAPE": [0.15, 0.12, 0.10],
        "MASE": [1.000, 0.850, 0.750],
        "Cob80": [None, 0.80, 0.82],
    }
)

st.subheader("Benchmark II: Zero-Shot vs Fine-Tuned")
st.info("📊 Gráfico de métricas relativas normalizadas vs Seasonal Naive = 1.000")