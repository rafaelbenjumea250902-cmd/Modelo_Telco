"""
Perfilamiento de clientes (9 perfiles) para la app de Streamlit.

Usa el modelo K-Means del notebook «13_Clustering_Clientes_Telco_RafaelB_MauricioR»
(Rafael Benjumea y Mauricio Ruiz Giraldo), con la misma preparación:
  - tenure y MonthlyCharges normalizadas con MinMaxScaler
  - dummies con drop_first para SeniorCitizen, Partner, Dependents, PaperlessBilling y Churn
  - dummies completas para OnlineSecurity, Contract y PaymentMethod
  - KMeans(n_clusters=9, max_iter=800)

El notebook no fijó la semilla (random_state). Con random_state=1862 se reproduce su
resultado: los 9 centroides coinciden con su tabla (2 de 153 valores difieren en 0,1) y
la inercia es 11.764,65 frente a 11.764,70 del notebook. Los clústeres se numeran igual
que en el notebook comparando con su tabla de centroides (CENTROIDES_NOTEBOOK).

El modelo usa la variable Churn. Para un cliente nuevo no se sabe si se fue, así que se usa
la predicción del modelo de fuga (coincide con el modelo real en el 97,5 % de la base).

Para volver a entrenar y guardar perfiles-kmeans.pkl:
    python perfiles.py
"""

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.preprocessing import MinMaxScaler

CARPETA = Path(__file__).resolve().parent
RUTA_DATOS = CARPETA / "telco_churn_limpia_final_depurada.csv"
RUTA_MODELO = CARPETA / "perfiles-kmeans.pkl"
SEMILLA = 1862

NUMERICAS = ["tenure", "MonthlyCharges"]
BINARIAS = ["SeniorCitizen", "Partner", "Dependents", "PaperlessBilling", "Churn"]
MULTIPLES = ["OnlineSecurity", "Contract", "PaymentMethod"]
VARIABLES = [
    "tenure", "MonthlyCharges", "SeniorCitizen_1", "Partner_Yes", "Dependents_Yes",
    "PaperlessBilling_Yes", "Churn_Yes", "OnlineSecurity_No", "OnlineSecurity_No internet service",
    "OnlineSecurity_Yes", "Contract_Month-to-month", "Contract_One year", "Contract_Two year",
    "PaymentMethod_Bank transfer (automatic)", "PaymentMethod_Credit card (automatic)",
    "PaymentMethod_Electronic check", "PaymentMethod_Mailed check",
]

# Centroides publicados en el notebook (celda 35, normalizados y redondeados a 1 decimal),
# en el orden de VARIABLES. Sirven para numerar los clústeres igual que el notebook.
CENTROIDES_NOTEBOOK = np.array([
    [.5, .6, .2, .5, .3, .7, .3, 1, 0, 0, .6, .2, .2, 1, 0, 0, 0],
    [.8, .6, .1, .7, .4, .5, .1, 0, 0, 1, 0, .5, .5, .5, 0, .3, .2],
    [.2, .5, .2, .3, .2, .7, .4, 1, 0, 0, .9, .1, 0, 0, .4, 0, .6],
    [.7, 0, 0, .7, .5, .3, 0, 0, 1, 0, 0, 0, 1, .3, .3, 0, .4],
    [.2, .6, .3, .2, 0, .8, .7, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0],
    [.8, .6, .1, .7, .4, .6, .1, .3, 0, .7, 0, .5, .5, 0, 1, 0, 0],
    [.2, 0, 0, .3, .3, .3, .1, 0, 1, 0, .6, .4, 0, .2, .1, .1, .6],
    [.4, .6, .2, .4, .3, .6, .3, 0, 0, 1, 1, 0, 0, .2, .2, .4, .2],
    [.5, .6, .2, .8, .5, .7, .2, 1, 0, 0, .6, .3, .1, 0, 0, 1, 0],
])

GRUPOS = {
    "ya": {"orden": 1, "titulo": "Atender ya", "rango": "Se va el 40 % o más",
           "fg": "#9A3A06", "bg": "#FCE9DC", "linea": "#C24E0C"},
    "vigilar": {"orden": 2, "titulo": "Vigilar", "rango": "Se va entre el 20 % y el 30 %",
                "fg": "#7A4E0F", "bg": "#FBF1DF", "linea": "#D99A2B"},
    "cuidar": {"orden": 3, "titulo": "Cuidar y crecer", "rango": "Se va el 10 % o menos",
               "fg": "#006A82", "bg": "#E2F4F8", "linea": "#00A3C4"},
}

# Ficha de cada perfil: tasa de fuga del documento, descripción simple y «la jugada»
FICHAS = {
    4: dict(grupo="ya", nombre="Nuevos con cheque electrónico", fuga=70,
            quienes="Clientes nuevos, sin contrato fijo, que pagan con cheque electrónico y no tienen seguridad en línea.",
            datos=[("Antigüedad", "14,5 meses"), ("Factura", "$76,3"), ("Contrato", "Mes a mes"), ("Pago", "Cheque electrónico")],
            jugada="Rescate antes del mes 12",
            mision="Todavía no se han encariñado con nosotros: hay que ganárselos antes de que se vayan.",
            cuando="Antes de cumplir 12 meses", oferta="6 meses de seguridad en línea gratis", cambio="Pasar a pago automático"),
    2: dict(grupo="ya", nombre="Recientes con pago manual", fuga=40,
            quienes="Clientes recientes, casi todos sin contrato fijo, que pagan a mano y no tienen seguridad en línea.",
            datos=[("Antigüedad", "17,6 meses"), ("Factura", "$66,1"), ("Contrato", "90 % mes a mes"), ("Pago", "Cheque físico")],
            jugada="Bienvenida que amarra",
            mision="Cada factura que pagan a mano es una oportunidad para irse. Quitémosles la fricción.",
            cuando="Entre los meses 12 y 18", oferta="3 meses con descuento", cambio="Débito automático y plan anual"),
    0: dict(grupo="vigilar", nombre="Pago automático sin seguridad", fuga=30,
            quienes="Clientes de antigüedad media que ya pagan por transferencia automática, pero no tienen seguridad en línea.",
            datos=[("Antigüedad", "37,6 meses"), ("Factura", "$79,9"), ("Contrato", "60 % mes a mes"), ("Pago", "Transferencia")],
            jugada="Seguridad de regalo",
            mision="Ya pagan sin esfuerzo; solo les falta una buena razón para firmar.",
            cuando="En su próxima factura", oferta="Meses gratis de seguridad en línea", cambio="Plan anual con descuento"),
    7: dict(grupo="vigilar", nombre="Mes a mes con seguridad", fuga=30,
            quienes="Clientes sin contrato fijo que sí tienen seguridad en línea, lo que les ayuda a quedarse.",
            datos=[("Antigüedad", "25,5 meses"), ("Factura", "$73,9"), ("Contrato", "Mes a mes"), ("Seguridad", "Sí la tienen")],
            jugada="Del mes a mes al contrato",
            mision="Valoran su seguridad: usémosla como el ancla para que se queden.",
            cuando="Desde ya", oferta="Descuento en el paquete completo", cambio="Contrato de 1 o 2 años"),
    8: dict(grupo="vigilar", nombre="Familias con cheque electrónico", fuga=20,
            quienes="Hogares con pareja e hijos, de factura alta, que pagan con cheque electrónico y no tienen seguridad en línea.",
            datos=[("Antigüedad", "35,7 meses"), ("Factura", "$81,8"), ("Hogar", "80 % con pareja"), ("Pago", "Cheque electrónico")],
            jugada="Familia protegida",
            mision="Protejamos lo que más les importa: su hogar y sus hijos en internet.",
            cuando="En la renovación", oferta="Plan familiar con control parental", cambio="Débito automático"),
    1: dict(grupo="cuidar", nombre="Leales con seguridad", fuga=10,
            quienes="Clientes antiguos, con contrato de 1 o 2 años y seguridad en línea.",
            datos=[("Antigüedad", "54,2 meses"), ("Factura", "$80,1"), ("Contrato", "1 y 2 años"), ("Seguridad", "Sí la tienen")],
            jugada="Club de leales",
            mision="Llevan años con nosotros. Que lo sientan antes de que se lo pregunten.",
            cuando="Antes del vencimiento", oferta="Mejora de velocidad gratis", cambio="Renovar el contrato"),
    5: dict(grupo="cuidar", nombre="Antiguos de alto valor", fuga=10,
            quienes="Los clientes más antiguos y de mayor factura, con pago automático por tarjeta.",
            datos=[("Antigüedad", "56,9 meses"), ("Factura", "$81,8"), ("Contrato", "1 y 2 años"), ("Pago", "Tarjeta")],
            jugada="Trato VIP",
            mision="Son los que más aportan. Merecen atención de primera, sin hacer fila.",
            cuando="Antes del vencimiento", oferta="Atención preferencial y beneficios", cambio="Renovación anticipada"),
    6: dict(grupo="cuidar", nombre="Nuevos solo telefonía", fuga=10,
            quienes="Clientes recientes que solo tienen telefonía, con la factura más baja de la base.",
            datos=[("Antigüedad", "17,0 meses"), ("Factura", "$20,6"), ("Contrato", "60 % mes a mes"), ("Internet", "No tienen")],
            jugada="Primer paso a internet",
            mision="Hoy solo nos usan para llamar. Mostrémosles todo lo demás.",
            cuando="En su primer año", oferta="Internet de entrada", cambio="Contrato anual"),
    3: dict(grupo="cuidar", nombre="Telefonía con contrato largo", fuga=0,
            quienes="Clientes antiguos de solo telefonía, todos con contrato a dos años.",
            datos=[("Antigüedad", "48,5 meses"), ("Factura", "$22,2"), ("Contrato", "Dos años"), ("Internet", "No tienen")],
            jugada="Fibra para los fieles",
            mision="No se van a ir. Es el momento perfecto para crecer con ellos.",
            cuando="En cualquier momento", oferta="Fibra a tarifa preferencial", cambio="Sumarla a su contrato"),
}


def _limpiar(df):
    """Quita las comillas de los valores y deja SeniorCitizen como texto 0/1."""
    d = df.copy()
    for c in d.columns:
        if c not in NUMERICAS:
            d[c] = d[c].astype(str).str.strip("'")
    d["SeniorCitizen"] = d["SeniorCitizen"].astype(float).astype(int).astype(str)
    for c in NUMERICAS:
        d[c] = d[c].astype(float)
    return d


def _matriz(d, escalador):
    """Misma transformación del notebook: normalizar y crear dummies."""
    d = d.copy()
    d[NUMERICAS] = escalador.transform(d[NUMERICAS])
    d = pd.get_dummies(d, columns=BINARIAS + MULTIPLES, dtype=float)
    for v in VARIABLES:
        if v not in d:
            d[v] = 0.0
    return d[VARIABLES].astype(float).values


def entrenar():
    """Entrena el K-Means como en el notebook y numera los clústeres igual que él."""
    base = _limpiar(pd.read_csv(RUTA_DATOS))
    escalador = MinMaxScaler().fit(base[NUMERICAS])
    X = _matriz(base, escalador)
    km = KMeans(n_clusters=9, max_iter=800, random_state=SEMILLA).fit(X)
    redondeados = np.round(km.cluster_centers_, 1)
    costo = np.abs(redondeados[:, None, :] - CENTROIDES_NOTEBOOK[None]).sum(-1)
    filas, columnas = linear_sum_assignment(costo)
    numeracion = np.empty(9, dtype=int)
    numeracion[filas] = columnas
    return {"escalador": escalador, "kmeans": km, "numeracion": numeracion,
            "inercia": float(km.inertia_), "diferencia_tabla": float(costo[filas, columnas].sum())}


def cargar():
    """Abre perfiles-kmeans.pkl; si falta o es de otra versión de scikit-learn, reentrena."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            with open(RUTA_MODELO, "rb") as f:
                return pickle.load(f)
    except Exception:
        return entrenar()


_MODELO = None


def _modelo():
    global _MODELO
    if _MODELO is None:
        _MODELO = cargar()
    return _MODELO


def asignar(X, churn):
    """Perfil (0 a 8, numeración del notebook) de cada cliente.

    X: clientes con las columnas del modelo de fuga.
    churn: 'Yes'/'No' de cada cliente (real si se conoce; si no, la predicción del modelo de fuga).
    """
    mk = _modelo()
    d = _limpiar(X.assign(Churn=list(churn)))
    etiquetas = mk["kmeans"].predict(_matriz(d, mk["escalador"]))
    return mk["numeracion"][etiquetas]


def ficha(perfil):
    """Ficha completa de un perfil, con los colores de su grupo."""
    f = dict(FICHAS[int(perfil)])
    f.update(perfil=int(perfil), cluster=f"Clúster {int(perfil)}", grupo_info=GRUPOS[f["grupo"]])
    return f


if __name__ == "__main__":
    mk = entrenar()
    with open(RUTA_MODELO, "wb") as f:
        pickle.dump(mk, f)
    print("Modelo de perfiles guardado en", RUTA_MODELO.name)
    print("Inercia:", round(mk["inercia"], 2), "(notebook: 11764.70)",
          "| diferencia con la tabla de centroides:", round(mk["diferencia_tabla"], 2))
