"""Carga única de EmbeddingGemma."""

from functools import lru_cache

import torch
from sentence_transformers import SentenceTransformer

from ccp.config import MODELO


@lru_cache(maxsize=1)
def cargar_modelo() -> SentenceTransformer:
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cargando {MODELO} en {dispositivo}...")
    return SentenceTransformer(MODELO, device=dispositivo)


def codificar_consultas(consultas: list) -> torch.Tensor:
    """Codifica consultas con encode_query, que antepone 'task: search result | query: '.

    batch_size=1 reproduce la codificación consulta por consulta de los experimentos.
    """
    modelo = cargar_modelo()
    return modelo.encode_query(consultas, convert_to_tensor=True, batch_size=1).cpu()
