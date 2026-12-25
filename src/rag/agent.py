"""Agente determinista: herramientas + RAG + generación basada en reglas.

Garantiza que las cifras NUNCA provengan del LLM (no alucinación).
"""
from __future__ import annotations

from src.rag.corpus import buscar_normativa


def consultar_carga(distrito, horizonte, SERIES, PART, PRED_STORE) -> str:
    """Cifras REALES del motor de pronóstico (determinista)."""
    if distrito not in SERIES:
        return f"⚠️ Distrito no disponible. Opciones: {list(SERIES.keys())}"
    s = SERIES[distrito]
    p = PART[distrito][horizonte]
    modelo_key = ("Chronos-T5 Fine-Tuned", horizonte)
    if modelo_key not in PRED_STORE or distrito not in PRED_STORE[modelo_key]["median"]:
        return f"⚠️ No hay pronóstico para {distrito} en {horizonte}"
    med = PRED_STORE[modelo_key]["median"][distrito]
    Q = PRED_STORE[modelo_key]["quantiles"][distrito]
    tendencia = "creciente ↗" if med[-1] > med[0] else "decreciente ↘"
    return (
        f"📊 Distrito: {distrito}\n"
        f"📅 Horizonte: {horizonte} ({len(p)} meses)\n"
        f"📈 Carga histórica media: {s.mean():,.0f} expedientes/mes\n"
        f"🔮 Pronóstico mediana: {med.mean():,.0f} expedientes/mes\n"
        f"📦 Total proyectado: {med.sum():,.0f} expedientes\n"
        f"📉 Tendencia: {tendencia}\n"
        f"🎯 Intervalo 80% (P10-P90) último mes: [{Q[-1, 0]:,.0f} - {Q[-1, -1]:,.0f}]"
    )


def generate_report(prompt: str, contexto: str) -> str:
    """Respuesta basada en reglas (determinista, sin LLM local)."""
    p = prompt.lower()
    if any(kw in p for kw in ["crecim", "aument", "proyect", "crece"]):
        if "creciente" in contexto.lower():
            return (
                "📈 Según el motor de pronóstico Chronos-T5 (fine-tuned), "
                "la carga muestra tendencia CRECIENTE.\n\n"
                f"{contexto}\n\n"
                "⚖️ Aplicación normativa:\n"
                "• Directiva N° 001-2024-PJ/CG: proyecciones coherentes entre niveles.\n"
                "• Lineamiento PPR-2025: si el crecimiento supera 10% anual, "
                "corresponde presupuesto transitorio.\n\n"
                "🔧 Medidas sugeridas: reforzar órganos jurisdiccionales y "
                "asignar módulos procesales adicionales."
            )
        return (
            "📉 La carga muestra tendencia DECRECIENTE o estable.\n\n"
            f"{contexto}\n\n"
            "⚖️ No se requieren medidas de reforzamiento extraordinario "
            "según Directiva N° 001-2024-PJ/CG."
        )
    elif any(kw in p for kw in ["presupuest", "ppr", "recurs", "financiam"]):
        return (
            "💰 Análisis presupuestal según Lineamiento PPR-2025 (Programa 0054):\n\n"
            f"{contexto}\n\n"
            "• Distritos con crecimiento >10% anual reciben presupuesto transitorio.\n"
            "• La asignación se basa en volumen de carga pendiente proyectada.\n"
            "• Se recomienda presentar proyección trimestral coherente "
            "(Directiva N° 001-2024-PJ/CG)."
        )
    elif any(kw in p for kw in ["medida", "gestion", "recomend", "acción", "accion"]):
        return (
            "📋 Medidas de gestión recomendadas:\n\n"
            "1. Mesas de trabajo por especialidad (Acuerdo de Sala Plena N° 15-2023)\n"
            "2. Asignación de módulos procesales en distritos con crecimiento >10%\n"
            "3. Seguimiento trimestral según Directiva N° 001-2024-PJ/CG\n"
            "4. Meta institucional: reducir carga pendiente 15% al cierre del año fiscal\n\n"
            f"📊 Contexto actual:\n{contexto}"
        )
    elif any(kw in p for kw in ["vacacion", "febrero", "estacional", "cierres"]):
        return (
            "📅 Análisis estacional según Resolución N° 123-2024-PJ:\n\n"
            "• Vacaciones judiciales de febrero reducen producción ~40%.\n"
            "• Picos de cierre (nov-dic) incrementan ingresos ~25%.\n"
            "• Chronos-T5 captura estos patrones estacionales en su pronóstico probabilístico.\n\n"
            f"{contexto}"
        )
    elif any(kw in p for kw in ["coheren", "suma", "nivel", "jerarqu", "concili"]):
        return (
            "🏛️ Reconciliación jerárquica según Directiva N° 001-2024-PJ/CG:\n\n"
            "La suma de especialidades debe coincidir con el total distrital. "
            "En CP2 se implementará reconciliación bottom-up y MinT para garantizar coherencia.\n\n"
            f"{contexto}"
        )
    return (
        f"📊 Datos consultados del motor de pronóstico:\n\n{contexto}\n\n"
        "💡 Sugerencias de preguntas:\n"
        "• '¿Cuánto crecerá la carga el próximo trimestre?'\n"
        "• '¿Qué medidas presupuestales corresponden?'\n"
        "• '¿Qué directiva aplica a la coherencia jerárquica?'\n"
        "• '¿Cómo afectan las vacaciones judiciales a la producción?'"
    )


def agente_judicial(pregunta, distrito, horizonte, SERIES, PART, PRED_STORE, results):
    """Flujo completo: herramientas deterministas + RAG + generación."""
    cifras = consultar_carga(distrito, horizonte, SERIES, PART, PRED_STORE)
    normativa = buscar_normativa(pregunta)
    contexto = f"CIFRAS DEL MOTOR:\n{cifras}\n\nNORMATIVA:\n{normativa}"
    respuesta = generate_report(pregunta, contexto)
    return respuesta, cifras, normativa