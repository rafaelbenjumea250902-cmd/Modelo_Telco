# ¿El cliente se va? — Predicción de churn con Streamlit

App web que usa el modelo final del notebook *10_Validación_Cruzada_Class* (SVM con kernel
RBF, balanceo SMOTENC y normalización) para predecir si un cliente se va (**Churn = Yes**) o
se queda (**Churn = No**).

## ¿Qué tan confiable es?

Medidas de la validación cruzada (10 grupos) sobre los clientes que se van («Yes»):

- **Cobertura (recall) 77 %:** de cada 10 clientes que realmente se van, el modelo detecta cerca de 8.
- **Precisión 51 %:** de cada 10 clientes que el modelo marca como «se va», cerca de 5 se van
  de verdad; los demás son falsas alarmas.

En resumen: al modelo se le escapan pocos clientes que se van, pero también marca a varios que
se iban a quedar. Sirve para decidir a quién contactar para retenerlo, sabiendo que cerca de la
mitad de las alertas no eran necesarias. La app muestra estas medidas (las lee de `metricas.json`).

Tiene dos formas de uso:

1. **Un cliente:** se llenan los datos en un formulario y se presiona *Predecir*.
2. **Varios clientes:** se sube un archivo CSV y se descarga el resultado con la predicción
   de cada cliente.

## Archivos

| Archivo | Para qué sirve |
|---|---|
| `app.py` | La interfaz (lo que se ve en Streamlit). |
| `modelo.py` | Entrena el modelo, revisa los datos y hace las predicciones. |
| `modelo-cla.pkl` | El modelo ya entrenado. |
| `metricas.json` | Medidas de la validación cruzada (clase *Yes*); se muestran en la app. |
| `plantilla_clientes.csv` | Ejemplo de archivo para subir (6 clientes). |
| `telco_churn_limpia_final.csv` | Datos de entrenamiento. |
| `requirements.txt` | Librerías y versiones que necesita la app. |

## Formato del CSV

Una fila por cliente con estas 14 columnas:

`SeniorCitizen, Partner, Dependents, tenure, OnlineSecurity, OnlineBackup, DeviceProtection,
TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges`

- Sirve el mismo formato de `telco_churn_limpia_final.csv` (con o sin comillas en los valores).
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
   (si aparece una carpeta `__pycache__`, no hace falta subirla).
2. Entrar a <https://share.streamlit.io> con la cuenta de GitHub.
3. Clic en **Create app** → elegir el repositorio, la rama `main` y como archivo
   principal `app.py`.
4. En **Advanced settings**, elegir **Python 3.13** (o 3.12).
5. Clic en **Deploy**. En unos minutos queda una dirección del tipo `algo.streamlit.app`.

## Volver a entrenar el modelo

Si cambian los datos, se reemplaza `telco_churn_limpia_final.csv` y se ejecuta:

```bash
python modelo.py
```

Esto vuelve a calcular la validación cruzada y guarda `modelo-cla.pkl` y `metricas.json`
(tarda cerca de un minuto).
Después se suben esos dos archivos al repositorio.

> Si el archivo del modelo no se puede abrir (por ejemplo, por otra versión de scikit-learn),
> la app lo vuelve a entrenar sola con el CSV al arrancar.
