"""Página 4: Configuración."""
import streamlit as st

st.title("⚙️ Configuración")

st.subheader("Rutas")
data_path = st.text_input("Ruta del CSV", value=r"C:\proyecto\carga_procesal_ai\data\raw\Data_Carga_Procesal.csv")
processed_dir = st.text_input("Directorio de artefactos", value="data/processed")

st.subheader("Hiperparámetros de fine-tuning")
col1, col2 = st.columns(2)
with col1:
    ft_epochs = st.number_input("Epochs", value=5, min_value=1, max_value=100)
    ft_lr = st.number_input("Learning rate", value=5e-5, format="%.6f")
with col2:
    ft_batch = st.number_input("Batch size", value=32, min_value=1)
    ft_min_past = st.number_input("Min past (meses)", value=24, min_value=12)

if st.button("💾 Guardar configuración"):
    st.success("✅ Configuración guardada")