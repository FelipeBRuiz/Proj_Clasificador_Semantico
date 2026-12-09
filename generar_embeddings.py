"""Genera las matrices de embeddings de una o varias versiones.

Ejemplos:
    python generar_embeddings.py                         # todas las versiones de ambos dominios
    python generar_embeddings.py --dominio gastos --versiones v3
    python generar_embeddings.py --dominio ingresos --versiones final
    python generar_embeddings.py --forzar                # recalcula aunque exista caché
"""

import argparse

from ccp.config import DOMINIOS, VERSIONES
from ccp.embeddings import obtener_embeddings


def resolver_versiones(dominio: str, pedidas: list) -> list:
    if not pedidas:
        return list(VERSIONES[dominio])
    if pedidas == ["final"]:
        return [DOMINIOS[dominio]["version_final"]]
    desconocidas = [v for v in pedidas if v not in VERSIONES[dominio]]
    if desconocidas:
        raise SystemExit(f"Versiones no definidas para {dominio}: {desconocidas}. "
                         f"Disponibles: {list(VERSIONES[dominio])}")
    return pedidas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dominio", choices=["gastos", "ingresos", "todos"], default="todos")
    parser.add_argument("--versiones", nargs="*", default=[],
                        help="Lista de versiones (v1 v2 ...) o 'final'. Por defecto, todas.")
    parser.add_argument("--forzar", action="store_true", help="Recalcula aunque exista caché válida.")
    args = parser.parse_args()

    dominios = list(DOMINIOS) if args.dominio == "todos" else [args.dominio]
    for dominio in dominios:
        for version in resolver_versiones(dominio, args.versiones):
            matriz = obtener_embeddings(dominio, version, forzar=args.forzar)
            print(f"{dominio}/{version}: {tuple(matriz.shape)}")


if __name__ == "__main__":
    main()
