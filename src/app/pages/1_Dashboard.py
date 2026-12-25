"""Página 1: Dashboard con filtros y gráfico."""
import streamlit as st

st.title("📊 Dashboard de Pronóstico")

# Filtros
col1, col2 = st.columns(2)
with col1:
    distrito = st.selectbox("📍 Distrito Judicial", ["TOTAL", "Lima", "Lambayeque", "Arequipa"])
with col2:
    horizonte = st.radio("📅 Horizonte", ["val", "test"], horizontal=True)

st.subheader(f"Pronóstico: {distrito} · {horizonte.upper()}")

# Placeholder hasta integrar datos reales
st.info("⚠️ Esta página mostrará el gráfico de pronóstico cuando se integren los artefactos del fine-tuning.")

# Métricas de ejemplo
col1, col2, col3 = st.columns(3)
col1.metric("Carga histórica media", "45,000", "exp/mes")
col2.metric("Meses de histórico", "156", "2012-2024")
col3.metric("Meses de pronóstico", "10", "ene-oct 2026")

# Tabla reconciliada (ejemplo)
st.subheader("Tabla reconciliada (bottom-up)")
st.dataframe(
    {
        "Nivel": ["Nacional", "Lima", "Lambayeque", "Arequipa"],
        "Carga proyectada": [150_000, 80_000, 35_000, 35_000],
        "Coherencia": ["✅", "✅", "✅", "✅"],
    }
)