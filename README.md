# Clasificador semántico del CCP

Busca el rubro presupuestal que corresponde a una descripción en lenguaje natural dentro del Catálogo de Clasificación Presupuestal (CCP) de Colombia. Cubre los catálogos de gastos e ingresos.

Cada rubro hoja del catálogo se representa como un vector con [EmbeddingGemma-300m](https://huggingface.co/google/embeddinggemma-300m). Una consulta como "pago de nómina de supernumerarios" se codifica con el mismo modelo y se ordenan los rubros por similitud coseno.

El repositorio incluye una interfaz de escritorio para hacer búsquedas, los catálogos procesados, el conjunto de evaluación, las matrices de las tres mejores representaciones de cada catálogo y el código para recalcular las métricas frente a una línea base TF-IDF o regenerarlas.

## Resultados

Evaluación sobre el conjunto de prueba anotado. El MRR suma 1/rango cuando el código correcto aparece entre los primeros resultados.

Gastos (60 consultas, versión final: v3)

| Versión | Texto codificado | MRR | Recall@1 | Recall@3 | Recall@5 |
|---|---|---|---|---|---|
| v0 | TF-IDF (línea base léxica) | 0.3442 | 0.2500 | 0.4000 | 0.4833 |
| v1 | Ruta normalizada | 0.5453 | 0.4667 | 0.6167 | 0.7000 |
| v2 | Ruta normalizada + definición | 0.6375 | 0.5500 | 0.7000 | 0.7500 |
| v3 | Ruta normalizada + contexto + definición | 0.7208 | 0.6667 | 0.7833 | 0.8000 |

Ingresos (60 consultas, versión final: v3)

| Versión | Texto codificado | MRR | Recall@1 | Recall@3 | Recall@5 |
|---|---|---|---|---|---|
| v0 | TF-IDF (línea base léxica) | 0.2344 | 0.1667 | 0.2833 | 0.3500 |
| v1 | Ruta normalizada | 0.5192 | 0.3833 | 0.6333 | 0.7167 |
| v2 | Ruta normalizada + definición | 0.6011 | 0.5000 | 0.6667 | 0.7667 |
| v3 | Ruta normalizada + contexto + definición | 0.6411 | 0.5000 | 0.7500 | 0.8500 |

Las tablas completas están en `resultados/metricas_gastos.csv` y `resultados/metricas_ingresos.csv`.

## Instalación

Requiere Python 3.11 o superior (pandas 3 no es compatible con versiones anteriores).

```bash
git clone https://github.com/FelipeBRuiz/Proj_Clasificador_Semantico
cd clasificador-ccp
python -m venv .venv
```

Activar el entorno:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux o macOS
source .venv/bin/activate
```

En Linux, la interfaz necesita Tkinter, que se instala aparte (`sudo apt install python3-tk` en Ubuntu o Debian). En Windows y macOS viene con Python.

Si tienes GPU NVIDIA, instala primero PyTorch con soporte CUDA usando el comando que indica [pytorch.org](https://pytorch.org/get-started/locally/). Sin GPU, el modelo corre en CPU y este paso se omite. Luego:

```bash
pip install -r requirements.txt
```

## Acceso al modelo en Hugging Face

EmbeddingGemma tiene acceso restringido: hay que aceptar los términos de uso de Gemma una sola vez.

1. Crea una cuenta en [huggingface.co](https://huggingface.co/join).
2. Entra a [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m) y acepta la licencia.
3. Crea un token de lectura en [Settings > Access Tokens](https://huggingface.co/settings/tokens).
4. Inicia sesión desde la terminal, con el entorno activado:

```bash
hf auth login
```

El modelo (unos 1,2 GB) se descarga automáticamente la primera vez que se ejecuta cualquier script y queda en la caché de Hugging Face.

## Uso

### Interfaz

```bash
python app.py
```

Elige el módulo (Gastos o Ingresos) y escribe una descripción en lenguaje natural, por ejemplo "compra de papelería y útiles de oficina". La app muestra los 8 rubros más cercanos con su código, nombre y ruta. El botón "Copiar código" lo copia al portapapeles y "Ver descripción" muestra un resumen de la definición del rubro.

También se puede buscar por código. Si la consulta es un código con hasta 4 palabras alrededor (por ejemplo `01-02-01`), la app devuelve ese rubro y sus hijos sin pasar por el modelo. Los códigos se comparan sin ceros a la izquierda, así que `1-2-1` y `01-02-001` son equivalentes.

La interfaz usa la versión final de cada dominio (v3 en gastos e ingresos).

### Terminal

Buscar rubros con la versión final de cada catálogo:

```bash
python buscar.py gastos "compra de papelería y útiles de oficina"
python buscar.py ingresos "recaudo del impuesto predial" --top 10
```

## Replicar los resultados

Las matrices vienen incluidas en el repositorio, así que no hace falta generarlas. Cada versión ocupa una carpeta con dos archivos:

```text
gastos_embeddings/embeddings_v1/
├── embeddings_hojas.pt            # tensor (rubros x 768)
└── embeddings_hojas_codigos.pt    # códigos de los rubros, en el mismo orden
```

Recalcular las métricas de todas las versiones con las matrices incluidas:

```bash
python evaluar.py
python evaluar.py --dominio ingresos --versiones v1 v3
```

Regenerar matrices desde cero. Una matriz guardada se reutiliza si su lista de códigos coincide con la del catálogo; `--forzar` la recalcula y la sobrescribe:

```bash
python generar_embeddings.py --dominio gastos --versiones v1 --forzar
```

Si una matriz no existe, `generar_embeddings.py`, `evaluar.py`, `buscar.py` y `app.py` la calculan y la guardan en ese mismo formato.

## Versiones evaluadas

Todas las versiones se definen en `ccp/config.py`. El texto de cada rubro parte de la ruta normalizada (`texto_normalizado`: la ruta jerárquica en minúsculas, sin tildes ni separadores) y puede agregar:

- Definición: texto del manual para el rubro (`descripcion_pdf`).
- Contexto: descripción breve de uso del rubro, redactada a mano (`contexto`).

Si una versión no agrega definición ni contexto, el contenido es solo la ruta. Si agrega alguno, se arma como `ruta: ... contexto: ... definicion: ...`. En todas las versiones el documento sigue el formato de EmbeddingGemma, `title: {nombre del rubro} | text: {contenido}`, y se codifica con `encode` y normalización L2. Las consultas se codifican con `encode_query`, que antepone `task: search result | query: `.

La línea base v0 no usa embeddings: vectoriza la ruta normalizada con TF-IDF y compara por similitud coseno.

| Versión | Definición | Contexto |
|---|---|---|
| v1 | | |
| v2 | Sí | |
| v3 | Sí | Sí |

Las tres versiones son iguales en gastos e ingresos.

Ejemplos del texto que se codifica para el rubro 01-01-01-001-001 de gastos:

```text
v1: title: SUELDO BÁSICO | text: gastos de personal planta de personal permanente salario factores salariales comunes sueldo basico
v3: title: SUELDO BÁSICO | text: ruta: gastos de personal planta de personal permanente salario factores salariales comunes sueldo basico contexto: Asignación básica mensual fijada por escala salarial o decreto legal. ... definicion: Corresponde a la parte del salario que se mantiene fija ...
```

Estas son las tres mejores representaciones de cada catálogo entre las que se probaron durante el desarrollo. Las demás variantes (ruta en mayúsculas con separadores, otros prefijos de EmbeddingGemma) obtuvieron peores resultados y no se incluyen.

Para probar una variante nueva basta con agregar una entrada al diccionario `VERSIONES` y ejecutar `python evaluar.py --versiones <nueva>`.

## Datos

```text
datos/
├── catalogo/
│   ├── gastos.csv          # rubros hoja de gastos
│   └── ingresos.csv        # rubros hoja de ingresos
└── evaluacion/
   ├── consultas_gastos.csv
   └── consultas_ingresos.csv

```

Columnas principales de los catálogos:

| Columna | Contenido |
|---|---|
| codigo_str | Código del rubro, p. ej. `01-01-01-001-001` |
| nombre | Nombre del rubro |
| ruta_completa | Ruta jerárquica en mayúsculas, separada por `>` |
| texto_normalizado | Ruta en minúsculas, sin tildes ni separadores |
| descripcion_pdf | Definición extraída del manual; vacía si el rubro no tiene |
| contexto | Descripción breve de uso del rubro |
| descripcion_resumida | Resumen de la definición que muestra la interfaz; no entra en ninguna matriz |
| Cuenta, Subcuenta, ... | Niveles de la jerarquía (gastos); `Niv_Rentistico`, `SubNiv_Rentistico` (ingresos) |

Los conjuntos de evaluación tienen dos columnas: `consulta` (descripción en lenguaje natural) y `codigo_correcto`.


## Estructura del repositorio

```text
├── app.py                   # interfaz de escritorio
├── buscar.py                # búsqueda desde la terminal
├── evaluar.py               # métricas de todas las versiones
├── generar_embeddings.py    # genera matrices por versión
├── ccp/
│   ├── config.py            # rutas, modelo y definición de versiones
│   ├── datos.py             # carga de catálogos y consultas
│   ├── textos.py            # construcción de los textos a codificar
│   ├── modelo.py            # carga de EmbeddingGemma
│   ├── embeddings.py        # generación y carga de matrices
│   └── metricas.py          # MRR, Recall@K y TF-IDF
├── datos/
├── resultados/
├── gastos_embeddings/       # matrices v1 a v3
└── ingresos_embeddings/     # matrices v1 a v3
```

## Licencias

EmbeddingGemma está sujeto a los [términos de uso de Gemma](https://ai.google.dev/gemma/terms). El manual y el catálogo CCP son documentos públicos del Ministerio de Hacienda y Crédito Público de Colombia.