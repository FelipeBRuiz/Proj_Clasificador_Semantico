"""Busca los rubros del CCP más cercanos a una descripción en lenguaje natural.

Ejemplos:
    python buscar.py gastos "pago de nómina de supernumerarios"
    python buscar.py ingresos "recaudo del impuesto predial" --top 10
    python buscar.py gastos "compra de papelería" --version v3
"""

import argparse

from ccp import modelo
from ccp.config import DOMINIOS, VERSIONES
from ccp.datos import cargar_catalogo
from ccp.embeddings import obtener_embeddings
from ccp.textos import normalizar_consulta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dominio", choices=list(DOMINIOS))
    parser.add_argument("consulta")
    parser.add_argument("--version", default=None, help="Por defecto, la versión final del dominio.")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    version = args.version or DOMINIOS[args.dominio]["version_final"]
    if version not in VERSIONES[args.dominio]:
        raise SystemExit(f"Versión no definida: {version}")

    catalogo = cargar_catalogo(args.dominio)
    matriz = obtener_embeddings(args.dominio, version)
    consulta = modelo.codificar_consultas([normalizar_consulta(args.consulta)])
    similitudes = modelo.cargar_modelo().similarity(consulta, matriz)[0].numpy()

    resultados = catalogo.assign(similitud=similitudes).nlargest(args.top, "similitud")
    print(f"\nConsulta: {args.consulta}  ({args.dominio}, {version})\n")
    for i, (_, fila) in enumerate(resultados.iterrows(), start=1):
        print(f"{i}. {fila['codigo_str']}  ({fila['similitud']:.3f})  {fila['nombre']}")
        print(f"   {fila['ruta_completa']}\n")


if __name__ == "__main__":
    main()
