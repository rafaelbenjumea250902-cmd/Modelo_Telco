"""
App de Streamlit: ¿el cliente se va? (predicción de churn)

Para abrirla en el computador:
    streamlit run app.py
"""

import pandas as pd
import streamlit as st

import modelo as m

st.set_page_config(
    page_title="¿El cliente se va? | Predicción de churn",
    page_icon=":material/person_remove:",
    layout="centered",
)


@st.cache_resource(show_spinner="Cargando el modelo…")
def obtener_modelo():
    return m.cargar_modelo()


modelo, se_reentreno = obtener_modelo()
metricas = m.cargar_metricas()


def coma(numero, decimales=2):
    """Número con coma decimal (formato Colombia)."""
    return f"{numero:.{decimales}f}".replace(".", ",")


def porcentaje(valor):
    return f"{valor * 100:.0f} %"


def de_cada_10(valor):
    return round(valor * 10)


# ------------------------------------------------------------------ Encabezado

st.title("¿El cliente se va?")
st.write(
    "Predice si un cliente abandona el servicio (**Churn = Yes**) o se queda "
    "(**Churn = No**). Puedes revisar un cliente con el formulario o varios a la vez "
    "con un archivo CSV."
)
if se_reentreno:
    st.info(
        "El archivo del modelo no se pudo abrir con esta versión de las librerías; "
        "se volvió a entrenar con los datos originales."
    )

if metricas:
    precision, cobertura = metricas["precision"], metricas["recall"]
    with st.container(border=True):
        st.markdown("##### ¿Qué tan confiable es el modelo?")
        c1, c2 = st.columns(2)
        c1.metric("Precisión", porcentaje(precision))
        c2.metric("Cobertura (recall)", porcentaje(cobertura))
        st.markdown(
            f"- **Cobertura {porcentaje(cobertura)}:** de cada 10 clientes que realmente se van, "
            f"el modelo detecta cerca de {de_cada_10(cobertura)}.\n"
            f"- **Precisión {porcentaje(precision)}:** de cada 10 clientes que el modelo marca "
            f"como «se va», cerca de {de_cada_10(precision)} se van de verdad; los demás son "
            "falsas alarmas.\n\n"
            "**En resumen:** al modelo se le escapan pocos clientes que se van, pero también "
            "marca a varios que se iban a quedar. Sirve para decidir a quién contactar para "
            f"retenerlo, sabiendo que cerca de {10 - de_cada_10(precision)} de cada 10 alertas "
            "no eran necesarias."
        )
        st.caption("Medidas de la validación cruzada (10 grupos) sobre los clientes que se van («Yes»).")

with st.sidebar:
    st.header("Sobre el modelo")
    st.write(
        "SVM (máquina de vectores de soporte) con balanceo SMOTENC y normalización, "
        "el modelo elegido en el notebook de validación cruzada. "
        "**«Yes» significa que el cliente se va.**"
    )
    if metricas:
        clientes = f"{metricas['clientes_entrenamiento']:,}".replace(",", ".")
        st.write(f"Se entrenó con {clientes} clientes.")


tab_uno, tab_varios = st.tabs(["Un cliente", "Varios clientes (CSV)"])

# ------------------------------------------------------------ Un cliente

with tab_uno:
    st.write("Llena los datos del cliente y presiona **Predecir**.")
    datos = {}

    col1, col2 = st.columns(2, gap="large")
    with col1:
        for col in ["SeniorCitizen", "Partner", "Dependents", "PaperlessBilling"]:
            datos[col] = st.radio(m.DESCRIPCION[col], list(m.SI_NO), horizontal=True, key=f"f_{col}")
    with col2:
        datos["tenure"] = st.number_input(
            m.DESCRIPCION["tenure"], min_value=0, max_value=120, value=12, step=1, key="f_tenure"
        )
        datos["MonthlyCharges"] = st.number_input(
            m.DESCRIPCION["MonthlyCharges"], min_value=0.0, max_value=500.0, value=70.0,
            step=1.0, format="%.2f", key="f_MonthlyCharges",
        )
        datos["Contract"] = st.selectbox(
            m.DESCRIPCION["Contract"], list(m.OPCIONES["Contract"]), key="f_Contract"
        )
        datos["PaymentMethod"] = st.selectbox(
            m.DESCRIPCION["PaymentMethod"], list(m.OPCIONES["PaymentMethod"]), key="f_PaymentMethod"
        )

    st.markdown("##### Servicios de internet")
    tiene_internet = st.toggle("Tiene servicio de internet", value=True, key="f_internet")
    columnas = st.columns(3)
    for k, col in enumerate(m.SERVICIOS_INTERNET):
        with columnas[k % 3]:
            if tiene_internet:
                datos[col] = st.radio(m.DESCRIPCION[col], list(m.SI_NO), horizontal=True, key=f"f_{col}")
            else:
                st.radio(m.DESCRIPCION[col], ["Sin servicio"], disabled=True, key=f"f_{col}_sin")
                datos[col] = "Sin servicio de internet"

    for col in m.NUMERICAS:
        minimo, maximo = m.RANGOS[col]
        d = 0 if col == "tenure" else 2
        if not minimo <= datos[col] <= maximo:
            st.warning(
                f"{m.DESCRIPCION[col]}: {coma(datos[col], d)} está fuera del rango de los datos "
                f"con que se entrenó el modelo ({coma(minimo, d)} a {coma(maximo, d)}). "
                "La predicción puede ser menos confiable."
            )

    if st.button("Predecir", type="primary", width="stretch", icon=":material/query_stats:"):
        X, _ = m.preparar(pd.DataFrame([datos]), modelo)
        prediccion = m.predecir(modelo, X)[0]
        if prediccion == m.CLASE_POSITIVA:
            st.error("**El cliente probablemente se va** (Churn = Yes)", icon=":material/logout:")
            if metricas:
                st.caption(
                    f"De cada 10 clientes que el modelo marca así, cerca de {de_cada_10(precision)} "
                    f"se van de verdad (precisión {porcentaje(precision)})."
                )
        else:
            st.success("**El cliente probablemente se queda** (Churn = No)", icon=":material/how_to_reg:")
            if metricas:
                st.caption(
                    f"Al modelo se le escapan cerca de {10 - de_cada_10(cobertura)} de cada 10 "
                    f"clientes que se van (cobertura {porcentaje(cobertura)})."
                )

# ------------------------------------------------------ Varios clientes (CSV)

with tab_varios:
    st.write(
        "Sube un archivo CSV con **una fila por cliente**. Si no sabes cómo armarlo, "
        "descarga la plantilla, llénala y súbela."
    )
    st.download_button(
        "Descargar plantilla CSV",
        data=(m.CARPETA / "plantilla_clientes.csv").read_bytes(),
        file_name="plantilla_clientes.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
    )

    with st.expander("Columnas y valores que debe tener el archivo"):
        permitidos = m.valores_permitidos(modelo)
        filas = []
        for col in m.COLUMNAS:
            if col in m.NUMERICAS:
                minimo, maximo = m.RANGOS[col]
                d = 0 if col == "tenure" else 2
                valores = f"Número (en los datos va de {coma(minimo, d)} a {coma(maximo, d)})"
            elif col == "SeniorCitizen":
                valores = "0 = No, 1 = Sí"
            else:
                valores = ", ".join(permitidos[col])
            filas.append((col, m.DESCRIPCION[col], valores))
        st.dataframe(
            pd.DataFrame(filas, columns=["Columna", "Qué es", "Valores"]),
            hide_index=True, width="stretch",
        )
        st.caption(
            "Se aceptan archivos separados por coma o por punto y coma, y valores con o sin "
            "comillas. Si el archivo trae la columna Churn, no se usa para predecir."
        )

    archivo = st.file_uploader("Archivo CSV", type="csv")

    if archivo is not None:
        try:
            tabla, separador = m.leer_csv(archivo.getvalue())
        except Exception:
            tabla = None
            st.error("No se pudo leer el archivo. Revisa que sea un CSV.")

        if tabla is not None and tabla.empty:
            st.error("El archivo no tiene clientes.")
        elif tabla is not None:
            try:
                X, errores = m.preparar(tabla, modelo)
            except ValueError as error:
                X, errores = None, None
                st.error(str(error))

            if errores is not None and len(errores):
                st.warning(
                    f"{errores['Fila'].nunique()} cliente(s) tienen datos que no se pudieron "
                    "leer y quedaron sin predicción:"
                )
                st.dataframe(errores, hide_index=True, width="stretch")

            if X is not None and len(X):
                prediccion = m.predecir(modelo, X)
                resultado = tabla.copy()
                resultado.insert(0, "Churn_predicho", pd.Series(prediccion, index=X.index))
                resultado["Churn_predicho"] = resultado["Churn_predicho"].fillna("Revisar datos")

                se_van = int((prediccion == m.CLASE_POSITIVA).sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("Clientes analizados", len(X))
                c2.metric("Se van (Yes)", f"{se_van} ({porcentaje(se_van / len(X))})")
                c3.metric("Se quedan (No)", len(X) - se_van)
                if metricas and se_van:
                    st.caption(
                        f"Por la precisión del modelo ({porcentaje(precision)}), de los {se_van} "
                        f"marcados como «se va» se esperaría que cerca de {round(se_van * precision)} "
                        "se vayan de verdad."
                    )

                st.dataframe(
                    resultado,
                    hide_index=True,
                    width="stretch",
                    column_config={"Churn_predicho": st.column_config.TextColumn("Churn predicho")},
                )

                # Se descarga con el mismo separador del archivo subido (Excel en español usa ;)
                st.download_button(
                    "Descargar resultados (CSV)",
                    data=resultado.to_csv(index=False, sep=separador).encode("utf-8-sig"),
                    file_name="resultados_churn.csv",
                    mime="text/csv",
                    type="primary",
                    icon=":material/download:",
                    on_click="ignore",
                )
