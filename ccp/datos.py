"""Carga de catálogos y consultas de evaluación."""

import pandas as pd

from ccp.config import DOMINIOS


def cargar_catalogo(dominio: str) -> pd.DataFrame:
    """Rubros hoja del CCP, uno por fila, en el mismo orden que las matrices."""
    return pd.read_csv(DOMINIOS[dominio]["catalogo"], encoding="utf-8", dtype=str)


def cargar_consultas(dominio: str) -> pd.DataFrame:
    """Conjunto de evaluación con columnas 'consulta' y 'codigo_correcto'."""
    df = pd.read_csv(DOMINIOS[dominio]["consultas"], encoding="utf-8", dtype=str)
    df["codigo_correcto"] = df["codigo_correcto"].str.strip()
    return df
