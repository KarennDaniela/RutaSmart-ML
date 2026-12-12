# RutaSmart Bogotá ML

Actividad de aprendizaje supervisado. Continuación de RutaSmart Bogotá (búsqueda A*) mediante un componente independiente de clasificación de retrasos. El sistema aprende a clasificar viajes como **Normal** (retraso menor a 10 minutos) o **Retraso** (10 minutos o más).

## Datos

600 observaciones sintéticas reproducibles, inspiradas en los perfiles de la red académica anterior. No son mediciones oficiales. Se identificaron fuentes públicas de rutas, estaciones y validaciones de TransMilenio; no se incorporaron registros oficiales al entrenamiento. Los datos están en `datos/viajes.csv`; su generación se documenta en `generar_datos.py` y `documentos/Descripcion_datos.pdf`.

## Instalación y ejecución (Windows / VS Code)

Requiere Python 3.11–3.13 recomendado y conexión a Internet para instalar dependencias. Desde la terminal, situada en esta carpeta:

```powershell
python -m pip install -r requirements.txt
python main.py
python -m unittest test_modelo -v
```

Si Windows reconoce `py` en vez de `python`, sustituirlo en los comandos. El CSV ya está incluido; para regenerarlo de forma reproducible:

```powershell
python generar_datos.py
```

Predicción de un nuevo viaje:

```powershell
python main.py predecir --hora 12 --tiempo 59 --transbordos 0 --ocupacion 30 --lluvia 0
python main.py predecir --hora 18 --tiempo 105 --transbordos 1 --ocupacion 95 --lluvia 1
```

`lluvia`: 0=no, 1=sí. `ocupacion`: porcentaje estimado. `tiempo`: minutos programados. La frecuencia de clase de una hoja no representa una probabilidad calibrada en condiciones reales.

## Modelo y evaluación

- Árbol de decisión (CART), criterio Gini, profundidad máxima 5, mínimo 12 ejemplos por hoja, semilla 42.
- División estratificada: 480 filas para entrenamiento y 120 para prueba; el tiempo observado y la etiqueta no se usan como predictores.
- Resultados de ejecución: 77,50 % de exactitud, frente al 69,17 % de la línea base mayoritaria. Detectó 16 de 37 retrasos; hay margen de error importante. Las seis pruebas unitarias fueron exitosas.
- Las gráficas, reglas completas, métricas y predicciones de prueba están en `resultados/`.

## Archivos

| Archivo o carpeta | Contenido |
|---|---|
| `generar_datos.py` | Generador sintético con semilla fija |
| `datos/viajes.csv` | Dataset etiquetado |
| `main.py` | Entrenamiento, evaluación y predicción |
| `test_modelo.py` | Seis pruebas unitarias |
| `requirements.txt` | Dependencias |
| `resultados/` | Evidencias de ejecución reproducible |
| `documentos/` | Descripción de datos, informe de pruebas y mapa conceptual |
| `Guion_video.txt` | Guion para dos integrantes (adaptar a los aportes reales) |

## Video explicativo

Pendiente de grabación y publicación por los integrantes. Agregar aquí el enlace con permisos de visualización.

## Alcance

Ejercicio académico, no herramienta de predicción operacional. Los resultados solo describen el comportamiento del modelo en la simulación y no prueban su validez sobre viajes reales.

## Referencias

- Palma Méndez, J. T. (2008). *Inteligencia artificial: métodos, técnicas y aplicaciones*. McGraw-Hill España. Cap. 17 (lectura indicada en la actividad).
- TransMilenio S.A. [Oferta de datos abiertos](https://www.transmilenio.gov.co/comunicaciones/noticias-de-transmilenio/boletines-informativos/consulta-toda-la-oferta-de-datos-abiertos-de-transmilenio).
- Datos Abiertos Bogotá. [Catálogo de TransMilenio](https://datosabiertos.bogota.gov.co/organization/transmilenio?groups=transporte).
- Scikit-learn. [Decision trees](https://scikit-learn.org/stable/modules/tree.html).

Corporación Universitaria Iberoamericana · Ingeniería en Ciencia de Datos · 2026.

Material inicial preparado con asistencia de IA; los integrantes deben revisar, ejecutar, adaptar y documentar sus aportes efectivos según las reglas del curso.


## Predicciones personalizadas

El sistema permite ingresar manualmente las condiciones
de un viaje para determinar si existe un posible retraso.

Para utilizar esta funcionalidad, ejecutar:

```bash
py -3.13 prediccion.py
```

El usuario debe ingresar la hora del viaje, el tiempo
programado, la cantidad de transbordos, el porcentaje
de ocupacion y la presencia de lluvia.

## Pruebas automatizadas adicionales

Se incorporaron cuatro pruebas para verificar la
validacion de los datos ingresados por el usuario.

Para ejecutar las diez pruebas del proyecto:

```bash
py -3.13 -m unittest test_modelo test_prediccion -v
```

Resultados obtenidos:

- 10 pruebas ejecutadas.
- 10 pruebas exitosas.
- 0 errores.
- 0 fallos.

