"""
Telco · Centro de retención
App de Streamlit con dos ventanas:
  1. Perfiles de clientes (9 perfiles del clustering, agrupados por prioridad)
  2. Predicción de fuga (Random Forest), con el perfil y la jugada de cada cliente

Para abrirla en el computador:
    streamlit run app.py
"""

from html import escape

import pandas as pd
import streamlit as st

import modelo as m
import perfiles as pf

st.set_page_config(
    page_title="Telco · Centro de retención",
    page_icon=":material/cell_tower:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

AZUL, CIAN = "#10204A", "#00A3C4"
GRIS, TEXTO2, TEXTO = "var(--gris)", "var(--texto2)", "var(--texto)"


# ----------------------------------------------------------------- Datos base

@st.cache_resource(show_spinner="Cargando el modelo…")
def obtener_modelo():
    return m.cargar_modelo()


modelo, se_reentreno = obtener_modelo()
metricas = m.cargar_metricas() or {}


@st.cache_data(show_spinner=False)
def resumen_base():
    """Clientes de la base por perfil y fuga general (se calcula una sola vez)."""
    base = pd.read_csv(m.RUTA_DATOS, dtype=str)
    X, _ = m.preparar(base, modelo)
    conteo = pd.Series(pf.asignar(X, base.loc[X.index, m.OBJETIVO])).value_counts().to_dict()
    return len(base), float((base[m.OBJETIVO] == "Yes").mean()), conteo


TOTAL, FUGA_GENERAL, CONTEO = resumen_base()


def miles(n):
    return f"{int(n):,}".replace(",", ".")


def pct(x, d=0):
    return f"{x * 100:.{d}f} %".replace(".", ",")


def html(texto):
    st.markdown(texto, unsafe_allow_html=True)


# ------------------------------------------------------------------- Estilos

PALETAS = {
    "claro": {
        "fondo": "#F5F7FA", "superficie": "#FFFFFF", "chip": "#F5F7FA", "campo": "#EEF1F6",
        "borde": "#E1E6EE", "borde-fuerte": "#C9D1DE", "texto": "#10204A", "texto2": "#46557A",
        "gris": "#5A6888", "jugada": "#10204A", "jugada2": "#1B2E63",
        "primario-bg": "#10204A", "primario-fg": "#FFFFFF", "sombra": "rgba(16,32,74,.10)",
        "ya-fg": "#9A3A06", "ya-bg": "#FCE9DC", "vigilar-fg": "#7A4E0F", "vigilar-bg": "#FBF1DF",
        "cuidar-fg": "#006A82", "cuidar-bg": "#E2F4F8",
    },
    "oscuro": {
        "fondo": "#0B1430", "superficie": "#131E42", "chip": "#1B2850", "campo": "#1B2850",
        "borde": "#2A3866", "borde-fuerte": "#3A4A7E", "texto": "#E8EDF8", "texto2": "#B9C4DE",
        "gris": "#98A6C6", "jugada": "#1B2E63", "jugada2": "#26407F",
        "primario-bg": "#00A3C4", "primario-fg": "#0B1430", "sombra": "rgba(0,0,0,.35)",
        "ya-fg": "#F4A672", "ya-bg": "rgba(194,78,12,.22)", "vigilar-fg": "#F2C66D", "vigilar-bg": "rgba(217,154,43,.20)",
        "cuidar-fg": "#6FD3E8", "cuidar-bg": "rgba(0,163,196,.20)",
    },
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@700;800&display=swap');
:root { __VARS__ }
html, body, .stApp, .stMarkdown, button, input, select, textarea { font-family: Inter, system-ui, sans-serif; }
.stApp { background: var(--fondo); color: var(--texto); }
[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], footer { display: none !important; }
.block-container { padding: 0 40px 16px !important; max-width: 100% !important; }
[data-testid="stMainBlockContainer"] { padding-top: 0 !important; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] h4, [data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label p, [data-testid="stFileUploaderFileName"] { color: var(--texto); }
[data-testid="stCaptionContainer"], [data-testid="stFileUploaderDropzoneInstructions"] small { color: var(--gris) !important; }
.t-titulo { font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; letter-spacing: -.02em; color: var(--texto); margin: 0; }
.t-sobre { font-size: 12px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; }
/* Barra de marca */
.st-key-barra { background: #10204A; margin: 0 -40px 22px; padding: 0 40px; min-height: 64px; width: calc(100% + 80px) !important; max-width: none !important; box-sizing: border-box; border-bottom: 1px solid var(--borde); }
.st-key-barra [data-testid="stHorizontalBlock"] { min-height: 64px; align-items: center; }
.st-key-nav_on a, .st-key-nav_off a { background: transparent !important; border-radius: 0; padding: 18px 6px 15px !important; }
.st-key-nav_on a { border-bottom: 3px solid #00A3C4; }
.st-key-nav_on a p { color: #fff !important; font-weight: 600; font-size: 15px; }
.st-key-nav_off a { border-bottom: 3px solid transparent; }
.st-key-nav_off a p { color: #B9C6E4 !important; font-size: 15px; }
.st-key-nav_off a:hover p { color: #fff !important; }
.st-key-modo label p { color: #fff !important; font-size: 14px; }
.st-key-modo [data-baseweb="checkbox"]:has(input:checked) > div:first-child { background: #00A3C4 !important; }
/* Botones */
button[kind="primary"] { background: var(--primario-bg) !important; color: var(--primario-fg) !important; border-color: var(--primario-bg) !important; }
button[kind="primary"] p { color: var(--primario-fg) !important; }
button[kind="secondary"], [data-testid="stPopoverButton"], [data-testid="stBaseButton-secondary"] { background: var(--superficie) !important; color: var(--texto) !important; border-color: var(--borde-fuerte) !important; }
button[kind="secondary"] p, [data-testid="stPopoverButton"] p { color: var(--texto) !important; }
/* Botones de perfil */
[class*="st-key-perfil_"] button { justify-content: flex-start; text-align: left; min-height: 96px; border-radius: 14px; background: var(--superficie) !important; border: 1px solid var(--borde) !important; padding: 14px 20px; margin-bottom: 4px; }
[class*="st-key-perfil_"] button p { font-size: 17px; line-height: 1.45; text-align: left; margin: 0; color: var(--texto) !important; }
__REGLAS__
/* Pestañas tipo píldora */
.stTabs [data-baseweb="tab-list"] { gap: 8px; background: transparent; }
.stTabs [data-baseweb="tab"] { border: 1px solid var(--borde-fuerte); border-radius: 999px; padding: 8px 20px; background: var(--superficie); height: auto; }
.stTabs [data-baseweb="tab"] p { color: var(--texto2); }
.stTabs [data-baseweb="tab"][aria-selected="true"] { background: var(--primario-bg); border-color: var(--primario-bg); }
.stTabs [data-baseweb="tab"][aria-selected="true"] p { color: var(--primario-fg); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
/* Tarjetas y campos */
.st-key-tarjeta_form, .st-key-tarjeta_csv, .st-key-tarjeta_tabla { background: var(--superficie); border-radius: 16px; border-color: var(--borde) !important; }
[data-testid="stRadio"] label p { font-size: 15px; }
[data-baseweb="radio"] > div:first-child { border: 2px solid var(--gris) !important; background: transparent !important; }
[data-baseweb="radio"]:has(input:checked) > div:first-child { background: var(--primario-bg) !important; border-color: var(--primario-bg) !important; }
[data-baseweb="radio"]:has(input:checked) > div:first-child > div { background: var(--superficie) !important; }
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div { background: var(--campo) !important; border-color: var(--borde) !important; }
[data-baseweb="input"] input, [data-baseweb="select"] div { color: var(--texto) !important; -webkit-text-fill-color: var(--texto); }
[data-testid="stNumberInputContainer"], [data-testid="stNumberInputContainer"] > div { border-color: var(--borde) !important; }
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] { background: var(--campo) !important; color: var(--texto) !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-testid="stPopoverBody"] { background: var(--superficie) !important; color: var(--texto) !important; }
[data-baseweb="popover"] li:hover { background: var(--chip) !important; }
[data-testid="stFileUploaderDropzone"] { background: var(--campo) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] span { color: var(--texto) !important; }
[data-testid="stFileUploaderFile"] * { color: var(--texto); }
/* Tablas */
.tabla-caja { overflow: auto; border: 1px solid var(--borde); border-radius: 10px; }
.tabla-telco { border-collapse: collapse; width: 100%; font-size: 13px; color: var(--texto); }
.tabla-telco th { position: sticky; top: 0; background: var(--chip); color: var(--gris); font-weight: 600; text-align: left; padding: 9px 12px; white-space: nowrap; border-bottom: 1px solid var(--borde); }
.tabla-telco td { padding: 8px 12px; border-bottom: 1px solid var(--borde); white-space: nowrap; background: var(--superficie); }
</style>
"""


def oscuro():
    if "oscuro" not in st.session_state:  # al recargar la página se lee de la dirección (?modo=oscuro)
        st.session_state.oscuro = st.query_params.get("modo") == "oscuro"
    return st.session_state.oscuro


def cambiar_modo():
    st.session_state.oscuro = st.session_state["_modo_oscuro"]
    st.query_params["modo"] = "oscuro" if st.session_state.oscuro else "claro"


def estilos():
    paleta = PALETAS["oscuro" if oscuro() else "claro"]
    variables = " ".join(f"--{k}: {v};" for k, v in paleta.items())
    reglas = "".join(
        f".st-key-perfil_{pid} button[kind='primary']{{border:2px solid {pf.GRUPOS[f['grupo']]['linea']} !important;"
        f"box-shadow:0 4px 14px var(--sombra)}}"
        f".st-key-perfil_{pid} button:hover{{border-color:{pf.GRUPOS[f['grupo']]['linea']} !important}}"
        for pid, f in pf.FICHAS.items())
    html(CSS.replace("__VARS__", variables).replace("__REGLAS__", reglas))


def tabla_html(df, altura, max_filas=500):
    """Tabla con los colores de la app (sirve en modo claro y oscuro)."""
    nota = ""
    if len(df) > max_filas:
        nota = (f'<p style="margin:6px 0 0;font-size:12px;color:var(--gris)">Se muestran {max_filas} de '
                f'{miles(len(df))} filas; el archivo descargado trae todas.</p>')
    cuerpo = df.head(max_filas).to_html(index=False, classes="tabla-telco", border=0, na_rep="", escape=True)
    return f'<div class="tabla-caja" style="max-height:{altura}px">{cuerpo}</div>{nota}'


# --------------------------------------------------------------- Componentes

def barra(activa):
    with st.container(key="barra"):
        c1, c2, c3, c4, c5 = st.columns([2.4, 1.15, 1.15, 2.2, 1.1], vertical_alignment="center")
        with c1:
            html(f"""
<div style="display:flex;align-items:center;gap:12px;height:64px">
  <svg width="34" height="34" viewBox="0 0 34 34" role="img" aria-label="Logo Telco"><circle cx="17" cy="17" r="17" fill="{CIAN}"/><path d="M7 19c3-5 6-5 10 0s7 5 10 0" fill="none" stroke="#fff" stroke-width="2.6" stroke-linecap="round"/><path d="M7 13c3-5 6-5 10 0s7 5 10 0" fill="none" stroke="#fff" stroke-opacity=".55" stroke-width="2.6" stroke-linecap="round"/></svg>
  <span style="font-family:'Plus Jakarta Sans',sans-serif;font-size:22px;font-weight:800;color:#fff;letter-spacing:-.02em">telco</span>
  <span style="font-size:13px;color:#9FB0D6;padding-left:12px;border-left:1px solid #2E3E6E">Centro de retención</span>
</div>""")
        with c2:
            with st.container(key="nav_on" if activa == "perfiles" else "nav_off"):
                st.page_link(PAGINA_PERFILES, label="Perfiles de clientes")
        with c3:
            with st.container(key="nav_on" if activa == "prediccion" else "nav_off"):
                st.page_link(PAGINA_PREDICCION, label="Predicción de fuga")
        with c4:
            html(f'<div style="text-align:right;font-size:13px;color:#9FB0D6">{miles(TOTAL)} clientes · '
                 'Desarrollado por Rafael Benjumea y Mauricio Ruiz</div>')
        with c5:
            with st.container(key="modo"):
                st.toggle(":material/dark_mode: Modo oscuro", value=oscuro(), key="_modo_oscuro",
                          on_change=cambiar_modo)
    if se_reentreno:
        st.info("El archivo del modelo no se pudo abrir con esta versión de las librerías; "
                "se volvió a entrenar con los datos originales.")


def encabezado(titulo, subtitulo, cifras):
    bloques = "".join(
        f'<div style="display:flex;flex-direction:column;gap:2px"><span style="font-size:13px;color:{GRIS}">{escape(k)}</span>'
        f'<strong style="font-family:\'Plus Jakarta Sans\',sans-serif;font-size:32px;color:{TEXTO}">{escape(v)}</strong>'
        + (f'<span style="font-size:12px;color:{GRIS}">{escape(n)}</span>' if n else "") + "</div>"
        for k, v, n in cifras)
    html(f"""
<div style="display:flex;justify-content:space-between;align-items:flex-end;gap:32px;margin-bottom:24px">
  <div style="display:flex;flex-direction:column;gap:6px">
    <h1 class="t-titulo" style="font-size:40px;padding:0">{escape(titulo)}</h1>
    <p style="margin:0;font-size:18px;color:{TEXTO2}">{escape(subtitulo)}</p>
  </div>
  <div style="display:flex;gap:40px;align-items:flex-end">{bloques}</div>
</div>""")


def jugada_html(f, compacta=False, grande=False):
    t = 13 if compacta else (16 if grande else 14)
    tit, mis, pad = (26, 18, "26px 28px") if grande else (21, 15, "20px 22px")
    cajas = "".join(
        f'<div style="background:var(--jugada2);border-radius:10px;padding:12px 14px;display:flex;flex-direction:column;gap:4px">'
        f'<span style="font-size:12px;font-weight:600;color:#7FD6E8">{k}</span>'
        f'<span style="font-size:{t}px;line-height:1.4;color:#fff">{escape(v)}</span></div>'
        for k, v in [("Cuándo", f["cuando"]), ("Qué ofrecer", f["oferta"]), ("A cambio de", f["cambio"])])
    return f"""
<div style="background:var(--jugada);border-radius:14px;padding:{pad};display:flex;flex-direction:column;gap:14px">
  <div style="display:flex;align-items:center;gap:12px">
    <span style="width:40px;height:40px;border-radius:12px;background:{CIAN};display:flex;align-items:center;justify-content:center;flex:none">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{AZUL}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 20l6-6"/><path d="M14 4l6 6-8 8-6-6z"/><path d="M17 7l2-2"/></svg>
    </span>
    <div style="display:flex;flex-direction:column;gap:2px">
      <span class="t-sobre" style="color:#7FD6E8">La jugada</span>
      <strong style="font-family:'Plus Jakarta Sans',sans-serif;font-size:{tit}px;font-weight:800;color:#fff">{escape(f["jugada"])}</strong>
    </div>
  </div>
  <p style="margin:0;font-size:{mis}px;line-height:1.5;color:#E4EAF7;font-style:italic">“{escape(f["mision"])}”</p>
  <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px">{cajas}</div>
</div>"""


def detalle_perfil_html(pid):
    f = pf.ficha(pid)
    g = f["grupo_info"]
    datos = "".join(
        f'<div style="background:var(--chip);border-radius:10px;padding:14px 16px;display:flex;flex-direction:column;gap:4px">'
        f'<span style="font-size:12px;color:{GRIS}">{escape(k)}</span><strong style="font-size:16px;line-height:1.3;color:{TEXTO}">{escape(v)}</strong></div>'
        for k, v in f["datos"])
    n = CONTEO.get(pid, 0)
    return f"""
<div style="background:var(--superficie);border:1px solid var(--borde);border-radius:16px;padding:30px 32px;display:flex;flex-direction:column;gap:22px">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <span style="font-size:13px;font-weight:600;color:{GRIS}">{f["cluster"]} · {miles(n)} clientes ({pct(n / TOTAL, 1)})</span>
    <span style="font-size:13px;font-weight:600;padding:4px 12px;border-radius:999px;background:var(--{f["grupo"]}-bg);color:var(--{f["grupo"]}-fg)">{g["titulo"]}</span>
  </div>
  <div style="display:flex;align-items:flex-end;justify-content:space-between;gap:16px">
    <h2 class="t-titulo" style="font-size:34px;line-height:1.2;padding:0">{escape(f["nombre"])}</h2>
    <div style="display:flex;flex-direction:column;align-items:flex-end;flex:none">
      <strong style="font-family:'Plus Jakarta Sans',sans-serif;font-size:48px;line-height:1;color:var(--{f["grupo"]}-fg)">{f["fuga"]} %</strong>
      <span style="font-size:13px;color:{TEXTO2}">se va</span>
    </div>
  </div>
  <p style="margin:0;font-size:18px;line-height:1.55;color:var(--texto)">{escape(f["quienes"])}</p>
  <div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px">{datos}</div>
  {jugada_html(f, grande=True)}
</div>"""


# ------------------------------------------------------------ Ventana 1

def pagina_perfiles():
    estilos()
    barra("perfiles")
    encabezado(
        "Perfiles de clientes",
        "9 perfiles agrupados por prioridad. Elija uno para ver quiénes son y cómo retenerlos.",
        [("Clientes", miles(TOTAL), ""), ("Fuga general", pct(FUGA_GENERAL, 1), ""), ("Perfiles", "9", "")],
    )
    sel = st.session_state.setdefault("perfil_sel", 4)
    columnas = st.columns([1, 1, 1, 1.75], gap="medium")
    for col, clave in zip(columnas[:3], ["ya", "vigilar", "cuidar"]):
        g = pf.GRUPOS[clave]
        ids = sorted([p for p, f in pf.FICHAS.items() if f["grupo"] == clave], key=lambda p: -pf.FICHAS[p]["fuga"])
        with col:
            html(f"""
<div style="display:flex;flex-direction:column;gap:4px;padding-bottom:12px;border-bottom:3px solid {g["linea"]};margin-bottom:10px">
  <span class="t-sobre" style="color:var(--{clave}-fg)">Prioridad {g["orden"]}</span>
  <h2 class="t-titulo" style="font-size:26px;padding:0">{g["titulo"]}</h2>
  <span style="font-size:15px;color:{GRIS}">{g["rango"]}</span>
</div>""")
            for pid in ids:
                f = pf.FICHAS[pid]
                etiqueta = f"**{f['nombre']}**  \n{f['fuga']} % se va · {f['jugada']}"
                if st.button(etiqueta, key=f"perfil_{pid}", type="primary" if pid == sel else "secondary",
                             width="stretch", help=f"Clúster {pid} · {f['jugada']}"):
                    st.session_state.perfil_sel = pid
                    st.rerun()
    with columnas[3]:
        html(detalle_perfil_html(sel))


# ------------------------------------------------------------ Ventana 2

def resultado_html(prediccion, datos):
    se_va = prediccion == m.CLASE_POSITIVA
    precision, cobertura = metricas.get("precision"), metricas.get("recall")
    if se_va:
        cab_bg, cab_fg, titulo = "var(--ya-bg)", "var(--ya-fg)", "Probablemente se va"
        nota = f"De cada 10 alertas así, cerca de {round(precision * 10)} se cumplen." if precision else ""
    else:
        cab_bg, cab_fg, titulo = "var(--cuidar-bg)", "var(--cuidar-fg)", "Probablemente se queda"
        nota = (f"Al modelo se le escapan cerca de {10 - round(cobertura * 10)} de cada 10 clientes que se van."
                if cobertura else "")
    valores = []
    orden = ["SeniorCitizen", "Partner", "Dependents", "PaperlessBilling", "tenure", "MonthlyCharges",
             "Contract", "PaymentMethod", "OnlineSecurity"]
    for col in orden:
        v = datos[col]
        if col == "tenure":
            v = f"{int(v)} meses"
        elif col == "MonthlyCharges":
            v = f"${v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
        valores.append((m.DESCRIPCION[col].strip("¿?"), str(v)))
    tarjetas = "".join(
        f'<div style="background:var(--chip);border-radius:10px;padding:10px 14px;display:flex;flex-direction:column;gap:3px">'
        f'<span style="font-size:12px;color:{GRIS}">{escape(k)}</span>'
        f'<strong style="font-size:15px;line-height:1.3;color:{TEXTO}">{escape(v)}</strong></div>'
        for k, v in valores)
    return f"""
<div style="background:var(--superficie);border:1px solid var(--borde);border-radius:16px;overflow:hidden">
  <div style="background:{cab_bg};padding:24px 26px;display:flex;flex-direction:column;gap:6px">
    <span class="t-sobre" style="color:{cab_fg}">Resultado</span>
    <strong style="font-family:'Plus Jakarta Sans',sans-serif;font-size:34px;font-weight:800;color:{cab_fg}">{titulo}</strong>
    <span style="font-size:15px;color:{cab_fg}">{nota}</span>
  </div>
  <div style="padding:22px 26px;display:flex;flex-direction:column;gap:14px">
    <span class="t-sobre" style="color:{GRIS}">Datos del cliente</span>
    <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px">{tarjetas}</div>
  </div>
</div>"""


def formulario():
    datos = {}
    with st.container(border=True, key="tarjeta_form"):
        st.write("Llena los datos del cliente y presiona **Predecir**.")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            for col in ["SeniorCitizen", "Partner", "Dependents", "PaperlessBilling"]:
                datos[col] = st.radio(m.DESCRIPCION[col], list(m.SI_NO), horizontal=True, key=f"f_{col}")
            datos["OnlineSecurity"] = st.radio(m.DESCRIPCION["OnlineSecurity"], list(m.SERVICIO),
                                               horizontal=True, key="f_OnlineSecurity")
        with c2:
            datos["tenure"] = st.number_input(m.DESCRIPCION["tenure"], 0, 120, 12, 1, key="f_tenure")
            datos["MonthlyCharges"] = st.number_input(m.DESCRIPCION["MonthlyCharges"], 0.0, 500.0, 70.0, 1.0,
                                                      format="%.2f", key="f_MonthlyCharges")
            datos["Contract"] = st.selectbox(m.DESCRIPCION["Contract"], list(m.OPCIONES["Contract"]), key="f_Contract")
            datos["PaymentMethod"] = st.selectbox(m.DESCRIPCION["PaymentMethod"], list(m.OPCIONES["PaymentMethod"]),
                                                  key="f_PaymentMethod")
        avisos = []
        for col in m.NUMERICAS:
            minimo, maximo = m.RANGOS[col]
            if not minimo <= datos[col] <= maximo:
                avisos.append(f"{m.DESCRIPCION[col]} está fuera del rango de los datos de entrenamiento "
                              f"({minimo} a {maximo}); la predicción puede ser menos confiable.")
        for a in avisos:
            st.caption(f":orange[{a}]")
        clic = st.button("Predecir", type="primary", width="stretch", icon=":material/query_stats:")
    return datos, clic


def resultados_csv(archivo):
    try:
        tabla, separador = m.leer_csv(archivo.getvalue())
    except Exception:
        st.error("No se pudo leer el archivo. Revisa que sea un CSV.")
        return
    if tabla.empty:
        st.error("El archivo no tiene clientes.")
        return
    try:
        X, errores = m.preparar(tabla, modelo)
    except ValueError as error:
        st.error(str(error))
        return

    izq, der = st.columns([1, 2.4], gap="large")
    if len(X):
        prediccion = m.predecir(modelo, X)
        perfil = pf.asignar(X, prediccion)  # Churn desconocido: se usa la predicción
        fichas = [pf.ficha(p) for p in perfil]
        resultado = tabla.copy()
        nuevas = pd.DataFrame({
            "Churn_predicho": prediccion,
            "Perfil": [f["nombre"] for f in fichas],
            "Cluster": [f["perfil"] for f in fichas],
            "Prioridad": [f["grupo_info"]["titulo"] for f in fichas],
            "Jugada": [f["jugada"] for f in fichas],
        }, index=X.index)
        resultado = pd.concat([nuevas, resultado], axis=1)
        resultado["Churn_predicho"] = resultado["Churn_predicho"].fillna("Revisar datos")
        resultado[["Perfil", "Prioridad", "Jugada"]] = resultado[["Perfil", "Prioridad", "Jugada"]].fillna("")
        resultado["Cluster"] = resultado["Cluster"].astype("Int64").astype(str).replace("<NA>", "")
        se_van = int((prediccion == m.CLASE_POSITIVA).sum())
        por_grupo = pd.Series([f["grupo"] for f, p in zip(fichas, prediccion) if p == m.CLASE_POSITIVA]).value_counts()
        filas = "".join(
            f'<div style="display:flex;justify-content:space-between;align-items:center;font-size:15px;color:{TEXTO}">'
            f'<span style="display:flex;align-items:center;gap:10px"><span style="width:12px;height:12px;border-radius:3px;background:{g["linea"]}"></span>{g["titulo"]}</span>'
            f'<strong>{int(por_grupo.get(k, 0))}</strong></div>'
            for k, g in pf.GRUPOS.items())
        precision = metricas.get("precision")
        esperado = (f'<span style="font-size:14px;color:{TEXTO2}">Por la precisión del modelo, se esperaría que cerca de '
                    f'{round(se_van * precision)} {"se vaya" if round(se_van * precision) == 1 else "se vayan"} de verdad.</span>') if precision and se_van else ""
        with izq:
            html(f"""
<div style="background:var(--superficie);border:1px solid var(--borde);border-radius:16px;padding:22px 24px;display:flex;flex-direction:column;gap:16px">
  <div style="display:flex;flex-direction:column;gap:4px">
    <span style="font-size:13px;color:{GRIS}">De {miles(len(X))} clientes analizados</span>
    <strong style="font-family:'Plus Jakarta Sans',sans-serif;font-size:38px;font-weight:800;color:var(--ya-fg)">{miles(se_van)} se van</strong>
    {esperado}
  </div>
  <div style="display:flex;flex-direction:column;gap:10px;border-top:1px solid var(--borde);padding-top:16px">
    <span class="t-sobre" style="color:{GRIS}">Los que se van, por prioridad</span>
    {filas}
  </div>
</div>""")
        with der:
            with st.container(border=True, key="tarjeta_tabla"):
                t1, t2 = st.columns([2, 1], vertical_alignment="center")
                t1.markdown("#### Resultado por cliente")
                t2.download_button(
                    "Descargar resultados",
                    data=resultado.to_csv(index=False, sep=separador).encode("utf-8-sig"),
                    file_name="resultados_churn.csv", mime="text/csv", type="primary",
                    icon=":material/download:", on_click="ignore", width="stretch",
                )
                html(tabla_html(resultado.rename(columns={"Churn_predicho": "Predicción", "Cluster": "Clúster"}), 360))
    if len(errores):
        with izq:
            st.warning(f"{errores['Fila'].nunique()} cliente(s) con datos que no se pudieron leer:")
            html(tabla_html(errores, 150))


def pagina_prediccion():
    estilos()
    barra("prediccion")
    cifras = []
    if metricas:
        cifras = [("Detecta", f"{round(metricas['recall'] * 10)} de 10", f"que se van ({pct(metricas['recall'])})"),
                  ("Acierta", f"{round(metricas['precision'] * 10)} de 10", f"alertas ({pct(metricas['precision'])})")]
    encabezado("Predicción de fuga",
               "Sepa qué clientes probablemente se van, uno por uno o con un archivo.", cifras)

    uno, varios = st.tabs(["Un cliente", "Varios clientes (CSV)"])
    with uno:
        izq, der = st.columns([1.55, 1], gap="large")
        with izq:
            datos, clic = formulario()
        with der:
            if clic:
                X, _ = m.preparar(pd.DataFrame([datos]), modelo)
                html(resultado_html(m.predecir(modelo, X)[0], datos))
            else:
                html(f"""
<div style="background:var(--superficie);border:2px dashed var(--borde-fuerte);border-radius:16px;padding:40px 32px;display:flex;flex-direction:column;gap:10px;align-items:flex-start">
  <span class="t-sobre" style="color:{GRIS}">Resultado</span>
  <strong style="font-family:'Plus Jakarta Sans',sans-serif;font-size:24px;color:{TEXTO}">Aquí verá si el cliente probablemente se va o se queda.</strong>
  <span style="font-size:15px;color:{TEXTO2}">Llene los datos y presione Predecir.</span>
</div>""")

    with varios:
        with st.container(border=True, key="tarjeta_csv"):
            c1, c2, c3 = st.columns([2.2, 1, 1], vertical_alignment="center")
            with c1:
                archivo = st.file_uploader("Archivo CSV con una fila por cliente", type="csv")
            with c2:
                st.download_button("Descargar plantilla", data=(m.CARPETA / "plantilla_clientes.csv").read_bytes(),
                                   file_name="plantilla_clientes.csv", mime="text/csv",
                                   icon=":material/download:", on_click="ignore", width="stretch")
            with c3:
                with st.popover("Formato del archivo", icon=":material/help:", width="stretch"):
                    permitidos = m.valores_permitidos(modelo)
                    filas = []
                    for col in m.COLUMNAS:
                        if col in m.NUMERICAS:
                            valores = "Número"
                        elif col == "SeniorCitizen":
                            valores = "0 = No, 1 = Sí"
                        else:
                            valores = ", ".join(permitidos[col])
                        filas.append((col, m.DESCRIPCION[col], valores))
                    html(tabla_html(pd.DataFrame(filas, columns=["Columna", "Qué es", "Valores"]), 420))
                    st.caption("Separado por coma o punto y coma; valores con o sin comillas. "
                               "Si trae la columna Churn, no se usa para predecir.")
        if archivo is not None:
            resultados_csv(archivo)


PAGINA_PERFILES = st.Page(pagina_perfiles, title="Perfiles de clientes", url_path="perfiles", default=True)
PAGINA_PREDICCION = st.Page(pagina_prediccion, title="Predicción de fuga", url_path="prediccion")
st.navigation([PAGINA_PERFILES, PAGINA_PREDICCION], position="hidden").run()
