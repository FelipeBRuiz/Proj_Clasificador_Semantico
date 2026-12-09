"""Construcción de los textos que se codifican para cada rubro y cada consulta."""

import pandas as pd

from ccp.config import Version


def _valor(fila: pd.Series, columna: str):
    valor = fila.get(columna, pd.NA)
    if pd.isna(valor) or str(valor).strip() == "":
        return None
    return valor


def construir_texto(fila: pd.Series, version: Version) -> str:
    """Arma el texto de un rubro según la receta de la versión."""
    ruta = fila.get("texto_normalizado", "")
    contexto = _valor(fila, "contexto") if version.contexto else None
    definicion = _valor(fila, "descripcion_pdf") if version.definicion else None

    if not (version.contexto or version.definicion):
        contenido = ruta
    else:
        contenido = f"ruta: {ruta}"
        if contexto is not None:
            contenido += f" contexto: {contexto}"
        if definicion is not None:
            contenido += f" definicion: {definicion}"

    nombre = fila.get("nombre", "none")
    return f"title: {nombre} | text: {contenido}"


def construir_textos(catalogo: pd.DataFrame, version: Version) -> list:
    return [construir_texto(fila, version) for _, fila in catalogo.iterrows()]


def normalizar_consulta(texto: str) -> str:
    """Minúsculas y espacios simples. El prefijo de consulta lo agrega encode_query."""
    return " ".join(str(texto).lower().split())