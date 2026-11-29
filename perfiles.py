"""
Perfilamiento de clientes (9 perfiles) para la app de Streamlit.

Los perfiles vienen del documento «Apéndice ColabNotebook Clustering - Perfilamiento
Base Clientes Telco» (K-Means, 9 clústeres, 800 iteraciones). Como no se tiene el
modelo entrenado del Colab, cada cliente se asigna al CENTROIDE MÁS CERCANO de los
publicados en ese documento, usando solo sus datos (no si se fue o no).

Validado con la base: la antigüedad y la factura promedio de cada perfil asignado
coinciden con las del documento (p. ej. Clúster 1: 54,2 meses y $80,1 en ambos).
"""

import numpy as np
import pandas as pd

# Variables de los centroides (las que describe el documento)
VARIABLES = [
    "tenure", "MonthlyCharges",
    "OnlineSecurity_No", "OnlineSecurity_Yes", "OnlineSecurity_No internet service",
    "PaymentMethod_Bank transfer (automatic)", "PaymentMethod_Electronic check",
    "PaymentMethod_Mailed check", "PaymentMethod_Credit card (automatic)",
    "Contract_Month-to-month", "Contract_One year", "Contract_Two year",
    "Partner_Yes", "Dependents_Yes", "SeniorCitizen_1", "PaperlessBilling_Yes",
]
# Escala para que meses y dólares pesen como las demás variables (0 a 1)
ESCALA = np.array([72, 100] + [1] * (len(VARIABLES) - 2), dtype=float)

N = None  # dato que el documento no reporta para ese perfil
CENTROIDES = {
    0: [37.6, 79.9, 1, 0, 0, 1, 0, 0, 0, .6, N, N, .5, .3, .2, .7],
    1: [54.2, 80.1, 0, 1, 0, .5, .3, .2, 0, 0, .5, .5, .7, .4, .1, N],
    2: [17.6, 66.1, 1, 0, 0, 0, 0, .6, .4, .9, N, N, .3, N, .2, .7],
    3: [48.5, 22.2, 0, 0, 1, N, N, N, N, 0, 0, 1, .7, .5, 0, .3],
    4: [14.5, 76.3, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, .2, 0, .3, .8],
    5: [56.9, 81.8, N, .7, N, 0, 0, 0, 1, 0, .5, .5, .7, .4, .1, N],
    6: [17.0, 20.6, 0, 0, 1, N, N, .6, N, .6, .4, 0, N, N, 0, .3],
    7: [25.5, 73.9, 0, 1, 0, N, .4, N, N, 1, 0, 0, .4, .3, .2, N],
    8: [35.7, 81.8, 1, 0, 0, 0, 1, 0, 0, .6, N, N, .8, .5, .2, N],
}
_C = np.array([[np.nan if v is None else v for v in CENTROIDES[k]] for k in range(9)], float)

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


def _variables(X):
    """Convierte clientes (formato del modelo de fuga) en las variables de los centroides."""
    limpio = X.copy()
    for c in limpio.columns:
        if limpio[c].dtype == object or str(limpio[c].dtype) == "category":
            limpio[c] = limpio[c].astype(str).str.strip("'")
    limpio["SeniorCitizen"] = limpio["SeniorCitizen"].astype(int).astype(str)
    dummies = pd.get_dummies(limpio, dtype=float)
    for v in VARIABLES:
        if v not in dummies:
            dummies[v] = 0.0
    return dummies[VARIABLES].astype(float).values


def asignar(X):
    """Devuelve el número de perfil (0 a 8) de cada cliente: el centroide más cercano."""
    V = _variables(X)
    dist = np.zeros((len(V), len(_C)))
    for j, c in enumerate(_C):
        conocidas = ~np.isnan(c)
        dist[:, j] = np.sqrt(np.mean(((V[:, conocidas] - c[conocidas]) / ESCALA[conocidas]) ** 2, axis=1))
    return dist.argmin(axis=1)


def ficha(perfil):
    """Ficha completa de un perfil, con los colores de su grupo."""
    f = dict(FICHAS[int(perfil)])
    f.update(perfil=int(perfil), cluster=f"Clúster {int(perfil)}", grupo_info=GRUPOS[f["grupo"]])
    return f
