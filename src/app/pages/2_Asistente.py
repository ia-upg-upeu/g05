"""Página 2: Asistente conversacional."""
import streamlit as st

st.title("💬 Asistente de Consulta")

pregunta = st.text_area(
    "Pregunta en lenguaje natural",
    placeholder="Ej: ¿Cuánto crecerá la carga en Lima el próximo trimestre?",
    height=100,
)

col1, col2 = st.columns(2)
with col1:
    distrito = st.selectbox("Distrito", ["TOTAL", "Lima", "Lambayeque"])
with col2:
    horizonte = st.radio("Horizonte", ["val", "test"], horizontal=True)

if st.button("🔍 Consultar", type="primary"):
    if pregunta:
        st.info("Procesando consulta...")
        st.success("✅ Respuesta generada (requiere integración con el motor de pronóstico)")
    else:
        st.warning("⚠️ Escribe una pregunta primero")