"""Configuración central: rutas, modelo y definición de cada versión de embeddings."""

from dataclasses import dataclass
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_DATOS = RAIZ / "datos"
DIR_RESULTADOS = RAIZ / "resultados"

MODELO = "google/embeddinggemma-300m"
TOP_K = 5

DOMINIOS = {
    "gastos": {
        "catalogo": DIR_DATOS / "catalogo" / "gastos.csv",
        "consultas": DIR_DATOS / "evaluacion" / "consultas_gastos.csv",
        "version_final": "v3",
    },
    "ingresos": {
        "catalogo": DIR_DATOS / "catalogo" / "ingresos.csv",
        "consultas": DIR_DATOS / "evaluacion" / "consultas_ingresos.csv",
        "version_final": "v3",
    },
}


@dataclass(frozen=True)
class Version:
    """Receta para construir el texto de cada rubro antes de codificarlo.

    El texto parte siempre de la ruta normalizada (columna 'texto_normalizado').

    definicion: True agrega la definición del manual (columna 'descripcion_pdf').
    contexto:   True agrega la descripción de uso del rubro (columna 'contexto').

    Si la versión no agrega definición ni contexto, el contenido es la ruta sola.
    Si agrega alguno, se arma como "ruta: ... contexto: ... definicion: ...".
    El documento final sigue el formato de EmbeddingGemma
    "title: {nombre} | text: {contenido}" y se codifica con encode() y normalización L2.
    """

    descripcion: str
    definicion: bool = False
    contexto: bool = False


VERSIONES = {
    "gastos": {
        "v1": Version("Ruta normalizada"),
        "v2": Version("Ruta normalizada + definición", definicion=True),
        "v3": Version("Ruta normalizada + contexto + definición", definicion=True, contexto=True),
    },
    "ingresos": {
        "v1": Version("Ruta normalizada"),
        "v2": Version("Ruta normalizada + definición", definicion=True),
        "v3": Version("Ruta normalizada + contexto + definición", definicion=True, contexto=True),
    },
}