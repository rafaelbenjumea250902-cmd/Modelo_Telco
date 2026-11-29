# Telco · Centro de retención (Streamlit)

App web con dos ventanas que se complementan:

1. **Perfiles de clientes:** los 9 perfiles del clustering (K-Means) agrupados por prioridad
   (Atender ya, Vigilar, Cuidar y crecer), con quiénes son y «la jugada» de retención de cada uno.
2. **Predicción de fuga:** el modelo final del notebook *10_Validación_Cruzada_Class-2* (Random
   Forest de 10 árboles con balanceo SMOTENC, con 9 variables) predice si un cliente se va (**Churn = Yes**) o
   se queda (**Churn = No**), y le asigna su perfil y su jugada.

## Cómo se asigna el perfil

Los perfiles vienen del documento *Apéndice ColabNotebook Clustering - Perfilamiento Base
Clientes Telco* (K-Means, 9 clústeres). Cada cliente se asigna al **centroide más cercano**
publicado en ese documento, usando solo sus datos (no si se fue). Con la base completa, la
antigüedad y la factura promedio de cada perfil coinciden con las del documento.
Si se entrega el modelo K-Means del Colab, se puede reemplazar en `perfiles.py`.

## ¿Qué tan confiable es?

Medidas de la validación cruzada (10 grupos) sobre los clientes que se van («Yes»):

- **Cobertura (recall) 61 %:** de cada 10 clientes que realmente se van, el modelo detecta cerca de 6.
- **Precisión 61 %:** de cada 10 clientes que el modelo marca como «se va», cerca de 6 se van
  de verdad; los demás son falsas alarmas.

En resumen: es un modelo equilibrado: acierta en 6 de cada 10 alertas y encuentra a 6 de cada 10
clientes que se van. La app muestra estas medidas (las lee de `metricas.json`).

La predicción tiene dos formas de uso:

1. **Un cliente:** se llenan los datos en un formulario y se presiona *Predecir*.
2. **Varios clientes:** se sube un archivo CSV y se descarga el resultado con la predicción,
   el perfil, la prioridad y la jugada de cada cliente.

## Archivos

| Archivo | Para qué sirve |
|---|---|
| `app.py` | La interfaz: las dos ventanas, con la identidad de Telco. |
| `modelo.py` | Entrena el modelo de fuga, revisa los datos y hace las predicciones. |
| `perfiles.py` | Los 9 perfiles: centroides, fichas, jugadas y asignación de cada cliente. |
| `.streamlit/config.toml` | Colores de la app (tema Telco). |
| `modelo-cla.pkl` | El modelo ya entrenado. |
| `metricas.json` | Medidas de la validación cruzada (clase *Yes*); se muestran en la app. |
| `plantilla_clientes.csv` | Ejemplo de archivo para subir (6 clientes). |
| `telco_churn_limpia_final_depurada.csv` | Datos de entrenamiento (9 variables). |
| `requirements.txt` | Librerías y versiones que necesita la app. |

## Formato del CSV

Una fila por cliente con estas 9 columnas:

`SeniorCitizen, Partner, Dependents, tenure, OnlineSecurity, Contract, PaperlessBilling,
PaymentMethod, MonthlyCharges`

- Sirve el mismo formato de `telco_churn_limpia_final_depurada.csv` (con o sin comillas en los valores).
- Sirve separado por coma o por punto y coma (como lo guarda Excel en español), con coma decimal.
- Si trae la columna `Churn`, se ignora.
- Las filas con datos que no se pueden leer se muestran en una tabla y quedan como «Revisar datos».

## Probarla en el computador

```bash
pip install -r requirements.txt
streamlit run app.py
```

Se abre en el navegador en http://localhost:8501

## Publicarla en Streamlit Community Cloud (gratis)

1. Crear un repositorio en GitHub y subir **todos los archivos de esta carpeta**
   incluida la carpeta `.streamlit` (si aparece una carpeta `__pycache__`, no hace falta subirla).
2. Entrar a <https://share.streamlit.io> con la cuenta de GitHub.
3. Clic en **Create app** → elegir el repositorio, la rama `main` y como archivo
   principal `app.py`.
4. En **Advanced settings**, elegir **Python 3.13** (o 3.12).
5. Clic en **Deploy**. En unos minutos queda una dirección del tipo `algo.streamlit.app`.

## Volver a entrenar el modelo

Si cambian los datos, se reemplaza `telco_churn_limpia_final_depurada.csv` y se ejecuta:

```bash
python modelo.py
```

Esto vuelve a calcular la validación cruzada y guarda `modelo-cla.pkl` y `metricas.json`
(tarda cerca de un minuto).
Después se suben esos dos archivos al repositorio.

> Si el archivo del modelo no se puede abrir (por ejemplo, por otra versión de scikit-learn),
> la app lo vuelve a entrenar sola con el CSV al arrancar.
