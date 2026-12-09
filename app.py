"""Interfaz gráfica para buscar rubros del CCP (gastos e ingresos).

Uso:
    python app.py

Escribe una descripción en lenguaje natural ("compra de papelería") o un código
(con hasta 4 palabras alrededor) y la app muestra los rubros más cercanos.
Usa la versión final de cada dominio definida en ccp/config.py.
"""

import re
import tkinter as tk
from tkinter.font import Font
from tkinter.scrolledtext import ScrolledText

import pandas as pd
import ttkbootstrap as ttk

from ccp import modelo
from ccp.config import DOMINIOS
from ccp.datos import cargar_catalogo
from ccp.embeddings import obtener_embeddings
from ccp.textos import normalizar_consulta

TOP_N = 8
SIN_DESCRIPCION = "No hay descripción disponible para este rubro."
MODULOS = {"Gastos": "gastos", "Ingresos": "ingresos"}

# =============================================================================
# Búsqueda
# =============================================================================


def normalizar_codigo(codigo) -> str:
    """'01-02-001' -> '1-2-1'. Permite comparar códigos escritos con o sin ceros."""
    if not isinstance(codigo, str):
        return ""
    return "-".join(str(int(p)) for p in codigo.split("-") if p.isdigit())


def extraer_codigo(texto: str):
    """Devuelve el código normalizado si la consulta es un código con pocas palabras alrededor."""
    coincidencias = re.findall(r"\b\d+(?:-\d+)+\b", texto)
    if not coincidencias:
        return None
    sobrante = texto.replace(coincidencias[0], "").strip()
    if len(sobrante.split()) > 4:
        return None
    return normalizar_codigo(coincidencias[0])


def cargar_dominio(dominio: str) -> dict:
    catalogo = cargar_catalogo(dominio)
    if "descripcion_resumida" not in catalogo.columns:
        catalogo["descripcion_resumida"] = SIN_DESCRIPCION
    catalogo["descripcion_resumida"] = catalogo["descripcion_resumida"].fillna(SIN_DESCRIPCION)
    catalogo["codigo_norm"] = catalogo["codigo_str"].apply(normalizar_codigo)
    version = DOMINIOS[dominio]["version_final"]
    return {"catalogo": catalogo, "matriz": obtener_embeddings(dominio, version)}


def clasificar(texto: str, datos: dict, top_n: int = TOP_N) -> pd.DataFrame:
    catalogo = datos["catalogo"]

    # 1. Búsqueda por código: el rubro exacto primero y luego sus hijos.
    codigo = extraer_codigo(texto)
    if codigo:
        exacto = catalogo["codigo_norm"] == codigo
        hijos = catalogo["codigo_norm"].str.startswith(codigo + "-")
        encontrados = catalogo[exacto | hijos].copy()
        if not encontrados.empty:
            encontrados["es_exacto"] = exacto
            encontrados["similitud"] = 1.0
            return encontrados.sort_values("es_exacto", ascending=False).head(top_n)

    # 2. Búsqueda semántica.
    consulta = modelo.codificar_consultas([normalizar_consulta(texto)])
    similitudes = modelo.cargar_modelo().similarity(consulta, datos["matriz"])[0].numpy()
    return catalogo.assign(similitud=similitudes).sort_values("similitud", ascending=False).head(top_n)


# =============================================================================
# Interfaz
# =============================================================================


class AppClasificador(ttk.Window):
    def __init__(self, datos: dict):
        super().__init__(themename="cosmo")
        self.datos = datos
        self.title("Buscador de Rubros Presupuestales CCP")
        self.geometry("950x750")
        self.minsize(700, 500)

        self.base_size = 11
        self.font_normal = Font(family="Segoe UI", size=self.base_size)
        self.font_bold = Font(family="Segoe UI", size=self.base_size, weight="bold")
        self.font_title = Font(family="Segoe UI", size=self.base_size + 2, weight="bold")
        self.font_small = Font(family="Segoe UI", size=self.base_size - 1)

        self.crear_interfaz()
        self.actualizar_fuentes()

    def crear_interfaz(self):
        # Selector de módulo y tamaño de letra
        frame_controles = ttk.Frame(self, padding=(20, 15, 20, 5))
        frame_controles.pack(fill="x")

        self.tipo_var = tk.StringVar(value="Gastos")
        ttk.Label(frame_controles, text="Módulo:", font=self.font_bold).pack(side="left", padx=(0, 10))
        for modulo in MODULOS:
            ttk.Radiobutton(frame_controles, text=modulo, variable=self.tipo_var, value=modulo,
                            bootstyle="primary-toolbutton").pack(side="left", padx=5)

        ttk.Button(frame_controles, text="A+", bootstyle="secondary-outline",
                   command=self.aumentar_letra).pack(side="right", padx=5)
        ttk.Button(frame_controles, text="A-", bootstyle="secondary-outline",
                   command=self.reducir_letra).pack(side="right", padx=5)
        ttk.Label(frame_controles, text="Tamaño de letra:", font=self.font_normal).pack(side="right", padx=10)

        # Barra de búsqueda
        frame_busqueda = ttk.Frame(self, padding=(20, 10, 20, 15))
        frame_busqueda.pack(fill="x")

        self.entry = ttk.Entry(frame_busqueda, font=self.font_normal)
        self.entry.pack(side="left", fill="x", expand=True, ipady=5)
        self.entry.bind("<Return>", lambda e: self.buscar())
        self.entry.focus_set()

        ttk.Button(frame_busqueda, text="Buscar rubro", bootstyle="success",
                   command=self.buscar).pack(side="left", padx=(10, 0), ipady=3, ipadx=10)

        # Área de resultados con scroll
        self.canvas_frame = ttk.Frame(self)
        self.canvas_frame.pack(fill="both", expand=True, padx=20, pady=(0, 20))

        self.canvas = tk.Canvas(self.canvas_frame, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self.canvas_frame, orient="vertical", command=self.canvas.yview)
        self.frame_resultados = ttk.Frame(self.canvas)

        self.frame_resultados.bind(
            "<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas_window = self.canvas.create_window((0, 0), window=self.frame_resultados, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)  # Windows y macOS
        self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-1, "units"))  # Linux
        self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(1, "units"))

        self.labels_ruta = []

    # Tamaño de letra
    def aumentar_letra(self):
        if self.base_size < 18:
            self.base_size += 1
            self.actualizar_fuentes()

    def reducir_letra(self):
        if self.base_size > 9:
            self.base_size -= 1
            self.actualizar_fuentes()

    def actualizar_fuentes(self):
        self.font_normal.configure(size=self.base_size)
        self.font_bold.configure(size=self.base_size)
        self.font_title.configure(size=self.base_size + 2)
        self.font_small.configure(size=self.base_size - 1)

        style = ttk.Style()
        for estilo in [".", "TButton", "Toolbutton", "success.TButton"]:
            style.configure(estilo, font=("Segoe UI", self.base_size))

    # Eventos
    def _on_canvas_resize(self, event):
        self.canvas.itemconfig(self.canvas_window, width=event.width)
        nuevo_wrap = max(event.width - 180, 200)
        for lbl in self.labels_ruta:
            lbl.configure(wraplength=nuevo_wrap)

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def copiar_portapapeles(self, codigo, boton):
        self.clipboard_clear()
        self.clipboard_append(codigo)
        self.update()
        texto, fondo, color = boton.cget("text"), boton.cget("bg"), boton.cget("fg")
        boton.configure(text="¡Copiado!", bg="#28a745", fg="white")
        self.after(1500, lambda: boton.configure(text=texto, bg=fondo, fg=color))

    def mostrar_descripcion(self, nombre, codigo, descripcion):
        top = ttk.Toplevel(self)
        top.title(f"Detalle del rubro: {codigo}")
        top.geometry("600x400")
        top.position_center()

        ttk.Label(top, text=f"{codigo} - {nombre}", font=self.font_title,
                  wraplength=550).pack(pady=(20, 10), padx=20, anchor="w")

        txt = ScrolledText(top, font=self.font_normal, wrap="word", padx=10, pady=10)
        txt.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        txt.insert("1.0", descripcion)
        txt.configure(state="disabled")

    # Resultados
    def buscar(self):
        texto = self.entry.get().strip()
        for widget in self.frame_resultados.winfo_children():
            widget.destroy()
        self.labels_ruta = []
        if not texto:
            return

        resultados = clasificar(texto, self.datos[MODULOS[self.tipo_var.get()]])
        wrap = max(self.canvas.winfo_width() - 180, 200)

        for _, fila in resultados.iterrows():
            bloque = ttk.Frame(self.frame_resultados, relief="solid", borderwidth=1)
            bloque.pack(fill="x", padx=5, pady=8)
            contenedor = ttk.Frame(bloque, padding=15)
            contenedor.pack(fill="x")

            # Código, similitud y botón copiar
            frame_sup = ttk.Frame(contenedor)
            frame_sup.pack(fill="x", pady=(0, 5))

            btn_copiar = tk.Button(frame_sup, text="Copiar código", font=self.font_small, cursor="hand2",
                                   bg="white", fg="#0056b3", relief="solid", bd=1, padx=6, pady=2)
            btn_copiar.configure(command=lambda c=fila["codigo_str"], b=btn_copiar: self.copiar_portapapeles(c, b))
            btn_copiar.pack(side="right", anchor="e")

            ttk.Label(frame_sup, text=f"Código: {fila['codigo_str']}", font=self.font_bold,
                      foreground="#0056b3").pack(side="left")
            ttk.Label(frame_sup, text=f" (Similitud: {fila['similitud']:.2f})", font=self.font_small,
                      foreground="gray").pack(side="left")

            # Nombre del rubro
            ttk.Label(contenedor, text=fila["nombre"], font=self.font_title,
                      wraplength=wrap).pack(anchor="w", pady=(5, 10))

            # Ruta y botón de descripción
            frame_inf = ttk.Frame(contenedor)
            frame_inf.pack(fill="x")

            tk.Button(frame_inf, text="Ver descripción", font=self.font_normal, cursor="hand2",
                      bg="#17a2b8", fg="white", relief="flat", padx=10, pady=4,
                      command=lambda n=fila["nombre"], c=fila["codigo_str"], d=fila["descripcion_resumida"]:
                      self.mostrar_descripcion(n, c, d)).pack(side="right", anchor="center", padx=(10, 0))

            lbl_ruta = ttk.Label(frame_inf, text=fila["ruta_completa"], font=self.font_normal,
                                 foreground="#555555", wraplength=wrap)
            lbl_ruta.pack(side="left", fill="x", expand=True, anchor="w")
            self.labels_ruta.append(lbl_ruta)


def main():
    modelo.cargar_modelo()
    datos = {dominio: cargar_dominio(dominio) for dominio in MODULOS.values()}
    print("Datos y matrices cargados.")
    AppClasificador(datos).mainloop()


if __name__ == "__main__":
    main()
