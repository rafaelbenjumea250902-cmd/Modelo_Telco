"""
Modelo de fuga de clientes (Churn) para la app de Streamlit.

Usa el mismo pipeline elegido en el notebook «10_Validación_Cruzada_Class» (pipe_svm):
    SMOTENC (balanceo) -> normalización + dummies -> SVM
La clase positiva es "Yes": el cliente se va.

Para volver a entrenar el modelo y guardar modelo-cla.pkl y metricas.json:
    python modelo.py
"""

import io
import json
import pickle
import unicodedata
import warnings
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.svm import SVC

CARPETA = Path(__file__).resolve().parent
RUTA_DATOS = CARPETA / "telco_churn_limpia_final.csv"
RUTA_MODELO = CARPETA / "modelo-cla.pkl"
RUTA_METRICAS = CARPETA / "metricas.json"

OBJETIVO = "Churn"
CLASE_POSITIVA = "Yes"  # "Yes" = el cliente se va
SEMILLA = 42

NUMERICAS = ["tenure", "MonthlyCharges"]
CATEGORICAS = [
    "SeniorCitizen", "Partner", "Dependents", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
# Columnas que debe traer cada cliente (mismo orden del archivo original, sin Churn)
COLUMNAS = [
    "SeniorCitizen", "Partner", "Dependents", "tenure", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges",
]
SERVICIOS_INTERNET = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

# Rango de los datos de entrenamiento (fuera de él la predicción es menos confiable)
RANGOS = {"tenure": (0, 72), "MonthlyCharges": (18.25, 118.75)}

# Descripción en español de cada columna
DESCRIPCION = {
    "SeniorCitizen": "¿Es adulto mayor?",
    "Partner": "¿Tiene pareja?",
    "Dependents": "¿Tiene personas a cargo?",
    "tenure": "Meses como cliente",
    "OnlineSecurity": "Seguridad en línea",
    "OnlineBackup": "Copia de seguridad en línea",
    "DeviceProtection": "Protección de dispositivos",
    "TechSupport": "Soporte técnico",
    "StreamingTV": "TV por streaming",
    "StreamingMovies": "Películas por streaming",
    "Contract": "Tipo de contrato",
    "PaperlessBilling": "¿Factura electrónica?",
    "PaymentMethod": "Método de pago",
    "MonthlyCharges": "Cargo mensual",
}

# Opciones en español del formulario -> valor que entiende el modelo.
# En el CSV también se aceptan estas palabras en español.
SI_NO = {"No": "No", "Sí": "Yes"}
SERVICIO = {"No": "No", "Sí": "Yes", "Sin servicio de internet": "No internet service"}
OPCIONES = {
    "SeniorCitizen": {"No": 0, "Sí": 1},
    "Partner": SI_NO,
    "Dependents": SI_NO,
    "PaperlessBilling": SI_NO,
    **{col: SERVICIO for col in SERVICIOS_INTERNET},
    "Contract": {"Mes a mes": "Month-to-month", "Un año": "One year", "Dos años": "Two year"},
    "PaymentMethod": {
        "Cheque electrónico": "Electronic check",
        "Cheque por correo": "Mailed check",
        "Transferencia bancaria (automática)": "Bank transfer (automatic)",
        "Tarjeta de crédito (automática)": "Credit card (automatic)",
    },
}


# ---------------------------------------------------------------- Entrenamiento

def cargar_datos(ruta=RUTA_DATOS):
    """Lee el CSV de entrenamiento igual que en el notebook."""
    data = pd.read_csv(ruta)
    for col in data.columns:
        if col not in NUMERICAS:
            data[col] = data[col].astype("category")
    return data[COLUMNAS], data[OBJETIVO]


def crear_pipeline():
    """Mismo pipeline pipe_svm del notebook, con semilla fija en el balanceo para que sea repetible."""
    smote = SMOTENC(k_neighbors=2, categorical_features=CATEGORICAS,
                    sampling_strategy=0.5, random_state=SEMILLA)
    dummies = OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                            sparse_output=False).set_output(transform="pandas")
    svm = SVC(kernel="rbf", C=2, class_weight="balanced")
    return Pipeline([
        ("balanceo", smote),
        ("preprocesamiento", ColumnTransformer([
            ("numericas", MinMaxScaler(), NUMERICAS),
            ("categoricas", dummies, CATEGORICAS),
        ], verbose_feature_names_out=False)),
        ("modelo", svm),
    ])


def entrenar():
    X, Y = cargar_datos()
    return crear_pipeline().fit(X, Y)


def cargar_modelo():
    """Abre modelo-cla.pkl. Si falta o se creó con otra versión de scikit-learn,
    vuelve a entrenar con el CSV. Devuelve (modelo, se_reentreno)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            with open(RUTA_MODELO, "rb") as f:
                return pickle.load(f), False
    except Exception:
        return entrenar(), True


def cargar_metricas():
    if RUTA_METRICAS.exists():
        return json.loads(RUTA_METRICAS.read_text(encoding="utf-8"))
    return None


# ---------------------------------------------------- Preparación de los datos

def _clave(valor):
    """Texto para comparar: sin comillas, sin tildes, sin espacios extra y en minúscula."""
    texto = str(valor).strip().strip("'\"").strip().lower()
    texto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in texto if not unicodedata.combining(c))


def _limpio(valor):
    return str(valor).strip("'\"")


def _categorias(modelo):
    """Valores exactos con los que se entrenó cada columna categórica."""
    enc = modelo.named_steps["preprocesamiento"].named_transformers_["categoricas"]
    return dict(zip(enc.feature_names_in_, enc.categories_))


def valores_permitidos(modelo):
    """Valores aceptados por columna, para mostrarlos en la app."""
    return {col: [_limpio(v) for v in cats] for col, cats in _categorias(modelo).items()}


def _mapas(modelo):
    """Para cada columna: texto normalizado -> valor exacto que espera el modelo."""
    mapas = {}
    for col, cats in _categorias(modelo).items():
        mapa = {_clave(v): v for v in cats}
        for etiqueta, valor in OPCIONES[col].items():
            mapa.setdefault(_clave(etiqueta), mapa[_clave(valor)])
        mapas[col] = mapa
    senior = mapas["SeniorCitizen"]
    for texto, valor in {"yes": 1, "true": 1, "1.0": 1, "false": 0, "0.0": 0}.items():
        senior.setdefault(texto, senior[_clave(valor)])
    return mapas


def leer_csv(contenido):
    """Lee un CSV subido (bytes). Acepta separador coma, punto y coma o tabulación
    (Excel en español suele guardar con punto y coma). Devuelve (tabla, separador)."""
    for codificacion in ("utf-8-sig", "latin-1"):
        try:
            texto = contenido.decode(codificacion)
            break
        except UnicodeDecodeError:
            continue
    encabezado = texto.splitlines()[0] if texto.strip() else ""
    separador = max([",", ";", "\t"], key=encabezado.count)
    tabla = pd.read_csv(io.StringIO(texto), sep=separador, dtype=str, skipinitialspace=True)
    return tabla, separador


def preparar(df, modelo):
    """Revisa los datos y los convierte al formato con el que se entrenó el modelo.

    Devuelve (X, errores):
      X       -> filas válidas, listas para predecir (conserva el índice original)
      errores -> tabla con las filas que no se pudieron leer y por qué
    Lanza ValueError si faltan columnas.
    """
    # Acepta nombres de columna con otras mayúsculas o espacios
    por_clave = {_clave(c): c for c in df.columns}
    renombrar = {por_clave[_clave(c)]: c for c in COLUMNAS if _clave(c) in por_clave}
    df = df.rename(columns=renombrar)
    faltantes = [c for c in COLUMNAS if c not in df.columns]
    if faltantes:
        raise ValueError("Faltan estas columnas en el archivo: " + ", ".join(faltantes))

    X = pd.DataFrame(index=df.index)
    errores = []

    for col in NUMERICAS:
        texto = df[col].astype(str).str.strip().str.replace(",", ".", regex=False)
        numero = pd.to_numeric(texto, errors="coerce")
        for i in df.index[numero.isna() | (numero < 0)]:
            errores.append((i, col, df.at[i, col], "debe ser un número mayor o igual a 0"))
        X[col] = numero

    mapas = _mapas(modelo)
    permitidos = valores_permitidos(modelo)
    for col in CATEGORICAS:
        convertido = df[col].map(lambda v: mapas[col].get(_clave(v)) if pd.notna(v) else None)
        for i in df.index[convertido.isna()]:
            valor = df.at[i, col]
            motivo = "está vacío" if pd.isna(valor) or str(valor).strip() == "" else \
                "valor no reconocido; usa: " + ", ".join(map(str, permitidos[col]))
            errores.append((i, col, valor, motivo))
        X[col] = convertido

    errores = pd.DataFrame(errores, columns=["fila", "Columna", "Valor", "Problema"])
    malas = set(errores["fila"])
    X = X.loc[[i for i in X.index if i not in malas]]
    X["SeniorCitizen"] = X["SeniorCitizen"].astype("int64")
    orden = modelo.named_steps["preprocesamiento"].feature_names_in_
    errores.insert(0, "Fila", errores.pop("fila") + 1)  # 1 = primer cliente del archivo
    return X[list(orden)], errores.sort_values("Fila", kind="stable").reset_index(drop=True)


def predecir(modelo, X):
    """Devuelve la predicción de cada cliente: 'Yes' (se va) o 'No' (se queda)."""
    return modelo.predict(X)


# ------------------------------------------------------------------------ Main

if __name__ == "__main__":
    from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
    from sklearn.model_selection import StratifiedKFold, cross_validate

    X, Y = cargar_datos()

    # Validación cruzada igual que en el notebook; medidas sobre la clase "Yes"
    scoring = {
        "f1": make_scorer(f1_score, pos_label=CLASE_POSITIVA),
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=CLASE_POSITIVA),
        "recall": make_scorer(recall_score, pos_label=CLASE_POSITIVA),
    }
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEMILLA)
    scores = cross_validate(crear_pipeline(), X, Y, cv=cv, scoring=scoring)
    metricas = {m: round(float(scores[f"test_{m}"].mean()), 3) for m in scoring}
    metricas["clientes_entrenamiento"] = int(len(X))

    modelo = crear_pipeline().fit(X, Y)
    with open(RUTA_MODELO, "wb") as f:
        pickle.dump(modelo, f)
    RUTA_METRICAS.write_text(json.dumps(metricas, indent=2), encoding="utf-8")

    print("Modelo guardado en", RUTA_MODELO.name)
    print("Medidas en validación cruzada (clase Yes):", metricas)
