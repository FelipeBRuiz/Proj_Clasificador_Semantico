"""Evalúa la línea base TF-IDF (v0) y las versiones de embeddings contra el conjunto de prueba.

Calcula MRR, Recall@1, Recall@3 y Recall@5.
Las matrices que no existan se generan antes de evaluar.

Ejemplos:
    python evaluar.py                                   # ambos dominios, todas las versiones
    python evaluar.py --dominio gastos --versiones v1 v3
"""

import argparse

import pandas as pd

from ccp import modelo
from ccp.config import DIR_RESULTADOS, DOMINIOS, TOP_K, VERSIONES
from ccp.datos import cargar_catalogo, cargar_consultas
from ccp.embeddings import obtener_embeddings
from ccp.metricas import metricas_ranking, similitudes_tfidf
from ccp.textos import normalizar_consulta
from generar_embeddings import resolver_versiones


def evaluar_dominio(dominio: str, versiones: list) -> pd.DataFrame:
    catalogo = cargar_catalogo(dominio)
    consultas = cargar_consultas(dominio)
    codigos = catalogo["codigo_str"].tolist()
    correctos = consultas["codigo_correcto"].tolist()

    sim_tfidf = similitudes_tfidf(catalogo["texto_normalizado"].tolist(), consultas["consulta"].tolist())
    filas = [{"version": "v0", "descripcion": "TF-IDF (línea base léxica)",
              **metricas_ranking(sim_tfidf, codigos, correctos, TOP_K)}]

    emb_consultas = modelo.codificar_consultas([normalizar_consulta(c) for c in consultas["consulta"]])
    m = modelo.cargar_modelo()

    for version in versiones:
        matriz = obtener_embeddings(dominio, version)
        similitudes = m.similarity(emb_consultas, matriz).numpy()
        filas.append({
            "version": version,
            "descripcion": VERSIONES[dominio][version].descripcion,
            **metricas_ranking(similitudes, codigos, correctos, TOP_K),
        })

    return pd.DataFrame(filas)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dominio", choices=["gastos", "ingresos", "todos"], default="todos")
    parser.add_argument("--versiones", nargs="*", default=[])
    args = parser.parse_args()

    DIR_RESULTADOS.mkdir(exist_ok=True)
    dominios = list(DOMINIOS) if args.dominio == "todos" else [args.dominio]

    for dominio in dominios:
        resultados = evaluar_dominio(dominio, resolver_versiones(dominio, args.versiones))
        salida = DIR_RESULTADOS / f"metricas_{dominio}.csv"
        resultados.to_csv(salida, index=False, encoding="utf-8", float_format="%.4f")

        print(f"\n{'=' * 70}\nResultados {dominio.upper()} ({len(cargar_consultas(dominio))} consultas)\n{'=' * 70}")
        print(resultados.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()