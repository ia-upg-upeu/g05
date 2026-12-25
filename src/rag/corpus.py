"""Corpus normativo del PJ con búsqueda por keywords (RAG simulado).

En CP2 se reemplazará por FAISS + bge-m3.
"""
from __future__ import annotations

from typing import List, Tuple

CORPUS_PJ: List[Tuple[str, str]] = [
    (
        "Directiva N° 001-2024-PJ/CG",
        "Los distritos judiciales deben presentar proyecciones trimestrales "
        "de carga procesal coherentes entre niveles jerárquicos. "
        "La suma de especialidades debe coincidir con el total distrital.",
    ),
    (
        "Lineamiento PPR-2025 (Programa 0054)",
        "El Programa Presupuestal 'Acceso a la Justicia' asigna recursos según "
        "volumen de carga pendiente. Distritos con crecimiento >10% anual "
        "reciben presupuesto transitorio de reforzamiento.",
    ),
    (
        "Resolución Administrativa N° 123-2024-PJ",
        "Las vacaciones judiciales de febrero reducen la producción en ~40%. "
        "Los picos de cierre de año (nov-dic) incrementan ingresos en ~25%.",
    ),
    (
        "Acuerdo de Sala Plena N° 15-2023",
        "Meta institucional: reducir la carga pendiente en 15% al cierre de "
        "cada año fiscal, mediante mesas de trabajo por especialidad y "
        "asignación de módulos procesales.",
    ),
]

KEYWORDS = {
    "presupuest": ["presupuest", "ppr", "recurs", "financiam", "programa 0054"],
    "carga": ["carga", "expedient", "pendient", "ingres"],
    "vacacion": ["vacacion", "febrero", "produccion", "cierres"],
    "trimestr": ["trimestr", "proyeccion", "reporte", "boletin"],
    "coheren": ["coheren", "suma", "nivel", "jerarqu", "concili"],
    "crecim": ["crecim", "aument", "increment", "10%", "crece"],
    "medida": ["medida", "gestion", "meta", "reducir", "módulo", "modulo"],
}


def buscar_normativa(query: str) -> str:
    """Búsqueda por palabras clave sobre el corpus normativo."""
    q = query.lower()
    relevantes = []
    for doc, texto in CORPUS_PJ:
        for kw_list in KEYWORDS.values():
            if any(kw in q for kw in kw_list):
                relevantes.append((doc, texto))
                break
    if not relevantes:
        return "📚 No se encontraron directivas específicas. Consulta el corpus completo del PJ en CP2."
    return "\n\n".join([f"📜 [{doc}]:\n{texto}" for doc, texto in relevantes])