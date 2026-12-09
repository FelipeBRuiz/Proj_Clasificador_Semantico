"""Generación y carga de las matrices de embeddings.

Cada versión se guarda en el formato original del proyecto:

    <dominio>_embeddings/embeddings_<version>/embeddings_hojas.pt          tensor (n_rubros x 768)
    <dominio>_embeddings/embeddings_<version>/embeddings_hojas_codigos.pt  lista de códigos, en el mismo orden

Una matriz guardada se reutiliza si su lista de códigos coincide con la del catálogo.
"""

import torch

from ccp import modelo
from ccp.config import RAIZ, VERSIONES
from ccp.datos import cargar_catalogo
from ccp.textos import construir_textos


def rutas_matriz(dominio: str, version: str):
    carpeta = RAIZ / f"{dominio}_embeddings" / f"embeddings_{version}"
    return carpeta / "embeddings_hojas.pt", carpeta / "embeddings_hojas_codigos.pt"


def cargar_guardada(dominio: str, version: str):
    """Devuelve la matriz guardada si existe y corresponde al catálogo actual; si no, None."""
    ruta_emb, ruta_cod = rutas_matriz(dominio, version)
    if not (ruta_emb.exists() and ruta_cod.exists()):
        return None
    codigos = cargar_catalogo(dominio)["codigo_str"].tolist()
    if torch.load(ruta_cod) != codigos:
        return None
    return torch.load(ruta_emb, map_location="cpu")


def codificar_rubros(textos: list) -> torch.Tensor:
    """Codifica los textos tal cual, con normalización L2. El prefijo ya viene en el texto."""
    m = modelo.cargar_modelo()
    return m.encode(textos, convert_to_tensor=True, normalize_embeddings=True).cpu()


def obtener_embeddings(dominio: str, version: str, forzar: bool = False) -> torch.Tensor:
    """Devuelve la matriz de la versión pedida. La calcula y guarda si no existe o si forzar=True."""
    if not forzar:
        matriz = cargar_guardada(dominio, version)
        if matriz is not None:
            return matriz

    receta = VERSIONES[dominio][version]
    catalogo = cargar_catalogo(dominio)
    textos = construir_textos(catalogo, receta)

    print(f"Calculando embeddings {dominio}/{version} ({len(textos)} rubros)...")
    matriz = codificar_rubros(textos)

    ruta_emb, ruta_cod = rutas_matriz(dominio, version)
    ruta_emb.parent.mkdir(parents=True, exist_ok=True)
    torch.save(matriz, ruta_emb)
    torch.save(catalogo["codigo_str"].tolist(), ruta_cod)
    print(f"Guardado en {ruta_emb.parent}")
    return matriz
