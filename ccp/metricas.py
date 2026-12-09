"""Métricas de recuperación (MRR, Recall@K) y línea base TF-IDF."""

import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def metricas_ranking(similitudes: np.ndarray, codigos_catalogo: list,
                     codigos_correctos: list, k: int = 5) -> dict:
    """Calcula el MRR (con corte en k) y Recall@1, @3 y @k.

    similitudes: matriz (n_consultas x n_rubros).
    Una consulta suma 1/rango si el código correcto aparece en las k primeras
    posiciones; si no aparece, suma 0.
    """
    codigos = np.asarray(codigos_catalogo)
    # Orden estable: los empates exactos (frecuentes en TF-IDF) se resuelven por el orden del
    # catálogo, así el resultado es el mismo en cualquier equipo y versión de numpy.
    orden = np.argsort(-similitudes, axis=1, kind="stable")[:, :k]
    rangos = []
    for fila, correcto in zip(orden, codigos_correctos):
        aciertos = np.flatnonzero(codigos[fila] == correcto)
        rangos.append(aciertos[0] + 1 if aciertos.size else None)

    n = len(rangos)
    return {
        "MRR": sum(1 / r for r in rangos if r) / n,
        "Recall@1": sum(1 for r in rangos if r and r <= 1) / n,
        "Recall@3": sum(1 for r in rangos if r and r <= 3) / n,
        f"Recall@{k}": sum(1 for r in rangos if r) / n,
    }


def normalizar_tfidf(texto) -> str:
    """Minúsculas, sin tildes ni símbolos, espacios simples."""
    if pd.isna(texto):
        return ""
    texto = unicodedata.normalize("NFKD", str(texto).lower()).encode("ASCII", "ignore").decode("utf-8")
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def similitudes_tfidf(textos_catalogo: list, consultas: list) -> np.ndarray:
    """Línea base léxica (v0): TF-IDF sobre la ruta normalizada."""
    vectorizador = TfidfVectorizer()
    matriz = vectorizador.fit_transform([normalizar_tfidf(t) for t in textos_catalogo])
    vectores = vectorizador.transform([normalizar_tfidf(c) for c in consultas])
    return cosine_similarity(vectores, matriz)