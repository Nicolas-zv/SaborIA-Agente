# 🍽️ SaborIA — Sistema Inteligente de Análisis de Sentimientos y Agente IA de Reseñas

![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-1.0.0-009688)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange)
![Gemini API](https://img.shields.io/badge/Gemini%20API-Agente%20IA-8E75B2)
![Status](https://img.shields.io/badge/Status-Proyecto%20Final-success)

> **Materia:** Tópicos y Programación Avanzada  
> **Versión Base (1er Parcial):** SaborIA v1.0 (Clasificador NLP de Reseñas Gastronómicas)  
> **Autor / Integrantes:**  
> - **Nicolás** (`@Nicolas-zv`): Administrador del Repositorio / Datos, EDA, Naive Bayes, Backend FastAPI y Módulo Agente IA (Proyecto Final).  
> - **Roberto** (`@Roberto`): Pipeline de NLP, Regresión Logística con GridSearchCV y Frontend Web Interactivo (1er Parcial).

---

## 📖 1. Descripción del Proyecto

**SaborIA** es una plataforma integral de Procesamiento de Lenguaje Natural (NLP), Machine Learning supervisado y **Agentes de Inteligencia Artificial** diseñada específicamente para el dominio gastronómico en español.

Sobre la base del servicio de predicción del primer parcial (`v1.0`), el **Proyecto Final** incorpora un **Agente Inteligente de Reseñas Gastronómicas** que automatiza el triage, diagnóstico y redacción de respuestas para clientes de restaurantes, combinando el razonamiento de **Google Gemini** con los clasificadores reales entrenados previamente y supervisión humana.

### 🌟 Características Principales:
- **Preprocesamiento Lingüístico Riguroso:** Normalización de modismos culinarios, tratamiento semántico de emojis gastronómicos y conservación de partículas de negación (*no, ni, nunca, sin, tampoco*).
- **Modelos Entrenados y Comparados (1er Parcial):**
  - **Naive Bayes Multinomial:** Modelo probabilístico de alta velocidad.
  - **Regresión Logística:** Optimizado con validación cruzada estratificada de 5 pliegues (`StratifiedKFold`) y `GridSearchCV` (69.86% de exactitud).
- **Agente IA Multi-Patrón (Proyecto Final):**
  - **Patrón 7 — Router y especialistas:** Clasifica dinámicamente cada solicitud en cuatro rutas (`analisis_resena`, `consulta_desempeno`, `falta_info` o `fuera_de_alcance`).
  - **Patrón 1 — Tool use:** Invoca herramientas reales conectadas a los modelos `.joblib`, el pipeline NLP, las métricas y el registro de errores del primer parcial.
  - **Patrón 9 — Human in the loop (HITL):** Pausa automáticamente la publicación en estado `pendiente_aprobacion` ante reseñas **negativas** para que un operador humano apruebe, edite o rechace el borrador.
- **API REST Robusta con FastAPI:** Endpoints de inferencia ML, preprocesamiento NLP, ejecución del agente, aprobación humana y auditoría en `logs/agent_runs.jsonl`.
- **Frontend Interactivo Glassmorphism:** Cinco pestañas con analizador en vivo, visualizador NLP, dashboard de métricas, casos de error y consola interactiva del **Agente IA** con 6 escenarios de prueba precargados.

---

## 🏗️ 2. Arquitectura del Sistema (6 Capas)

```text
┌─────────────────────────────────────────────────────────────┐
│                   CAPA 6: INTERFAZ WEB                      │
│   Frontend (HTML5 / CSS Glassmorphism / JS Vanilla)         │
│   • Analizador  • Pipeline NLP  • Métricas  • Agente IA     │
└──────────────────────────────┬──────────────────────────────┘
                               │ HTTP / JSON
┌──────────────────────────────▼──────────────────────────────┐
│                    CAPA 5: BACKEND REST                     │
│   FastAPI (backend/main.py) en puerto 8000                  │
│   • /predict  • /metrics  • /agent/run  • /agent/approve    │
└──────────────────────────────┬──────────────────────────────┘
                               │ Orquestación & Trazas JSONL
┌──────────────────────────────▼──────────────────────────────┐
│                 CAPA 4: AGENTE IA (PROYECTO FINAL)          │
│   src/agent/ (Gemini API + Pydantic + Logs Reproducibles)   │
│   • Router y especialistas  • Tool use  • Human in the loop │
└──────────────────────────────┬──────────────────────────────┘
                               │ Invocación de Herramientas
┌──────────────────────────────▼──────────────────────────────┐
│                    CAPA 3: MACHINE LEARNING                 │
│   • Naive Bayes (MultinomialNB)                             │
│   • Regresión Logística con GridSearchCV (Scikit-Learn)     │
└──────────────────────────────┬──────────────────────────────┘
                               │ Vectores TF-IDF
┌──────────────────────────────▼──────────────────────────────┐
│                CAPA 2: PIPELINE NLP ESPECIALIZADO           │
│   • Normalización • Tokenización • Stopwords (negaciones)   │
│   • Stemming / Lematización (spaCy & NLTK)                  │
└──────────────────────────────┬──────────────────────────────┘
                               │ Carga CSV
┌──────────────────────────────▼──────────────────────────────┐
│             CAPA 1: DATOS Y ANÁLISIS EXPLORATORIO           │
│   • data/resenas_restaurantes.csv (730 reseñas)             │
│   • notebooks/01_analisis_exploratorio.ipynb                │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 3. Guía de Instalación y Configuración

### Requisitos Previos:
- **Python 3.10** o superior instalado en el sistema.
- **Git** instalado.
- Una clave gratuita de **Google AI Studio** (`GEMINI_API_KEY`).

### Paso 1: Clonar el repositorio
```bash
git clone https://github.com/Nicolas-zv/SaborIA.git
cd SaborIA
```

### Paso 2: Crear y activar el entorno virtual

En **Windows (PowerShell)**:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

En **Linux / macOS**:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Paso 3: Instalar dependencias exactas
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

*(Opcional: Si spaCy requiere el modelo en español, se descarga automáticamente al primer uso o manualmente con: `python -m spacy download es_core_news_sm`)*

### Paso 4: Configurar variables de entorno (`.env`)
Copia el archivo de plantilla `.env.example` a `.env` en la raíz del proyecto y configura tu clave de Gemini:

```powershell
copy .env.example .env
```

Edita el archivo `.env` con los siguientes parámetros:
```env
GEMINI_API_KEY=tu_clave_de_google_ai_studio
GEMINI_MODEL=gemini-3.5-flash-lite
```

---

## 🧪 4. Ejecución de Pruebas Automatizadas

Para validar que todos los módulos (NLP, modelos del primer parcial, endpoints de la API y lógica del Agente IA) se encuentran operativos:

```bash
python -m pytest
```

Para ejecutar específicamente las pruebas unitarias del agente:
```bash
pytest tests/test_agent.py
```

---

## ⚙️ 5. Entrenamiento y Reproducibilidad de los Modelos

Ambos modelos del primer parcial pueden reentrenarse y serializarse con un solo comando:

### 1. Entrenar y Evaluar Naive Bayes:
```bash
python src/entrenar_naive_bayes.py
```
*Genera el artefacto en `models/naive_bayes.joblib`.*

### 2. Entrenar y Optimizar Regresión Logística (`GridSearchCV`):
```bash
python -m src.models.train
```
*Ejecuta la validación cruzada (5 folds), evalúa en el test set ciego (146 reseñas), compara contra el Dummy Baseline y genera `models/regresion_logistica.joblib` y `models/metricas_regresion_logistica.json`.*

---

## 🌐 6. Cómo Levantar y Utilizar el Sistema

### Paso 1: Iniciar el Backend API REST (FastAPI)
Con el entorno virtual activado, ejecuta desde la raíz del proyecto:

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

- La API quedará disponible en: `http://127.0.0.1:8000`
- **Documentación Swagger interactiva:** `http://127.0.0.1:8000/docs`
- **Documentación ReDoc:** `http://127.0.0.1:8000/redoc`

#### Endpoints Principales:
| Método | Endpoint | Módulo | Descripción |
| :---: | :--- | :---: | :--- |
| `GET` | `/health` | Base | Estado del servicio y modelos cargados |
| `POST` | `/predict` | ML | Inferencia individual con Naive Bayes |
| `POST` | `/predict/logistic` | ML | Inferencia individual con Regresión Logística |
| `POST` | `/predict/batch` | ML | Inferencia por lotes (múltiples reseñas) |
| `POST` | `/preprocess` | NLP | Desglose paso a paso de las 5 fases del pipeline NLP |
| `GET` | `/metrics` | ML | Métricas de rendimiento y matriz de confusión en JSON |
| `GET` | `/errors` | ML | Casos de estudio y análisis cualitativo de fallos |
| `POST` | `/agent/run` | **Agente IA** | Ejecuta el flujo agéntico (Router + Tool Use + HITL) y devuelve la traza |
| `POST` | `/agent/approve` | **Agente IA** | Resuelve una ejecución pausada por HITL (`aprobar`, `editar` o `rechazar`) |
| `GET` | `/agent/logs` | **Agente IA** | Devuelve las últimas ejecuciones auditadas en `logs/agent_runs.jsonl` |

---

### Paso 2: Abrir la Interfaz Web (Frontend)

1. Abre una segunda terminal en la raíz del proyecto y levanta un servidor local estático:
   ```bash
   python -m http.server 5500 -d frontend
   ```
2. Ingresa en tu navegador a `http://127.0.0.1:5500` (o usa la extensión *Live Server* de VS Code sobre `frontend/index.html`).
3. Haz clic en la pestaña **🤖 Agente IA** y prueba los **6 casos reproducibles de la rúbrica** con un clic:
   - **⭐ 1. Reseña positiva:** Clasifica con el modelo real y genera borrador automático.
   - **😡 1b. Reseña negativa (HITL):** Pausa la publicación en `pendiente_aprobacion` para aprobación, edición o rechazo humano.
   - **📊 2. Otra ruta (Métricas):** Activa al especialista en evaluación y consulta cifras reales del modelo.
   - **❓ 3. Incompleta:** Solicita el texto faltante de la reseña sin ejecutar herramientas innecesarias.
   - **🚫 4. Fuera de alcance:** Rechaza peticiones ajenas al dominio gastronómico.
   - **⚠️ 5. Fallo predicción:** Simula la indisponibilidad del modelo ML y verifica el manejo controlado de errores.

---

## 📊 7. Comparativa de Modelos y Métricas Obtenidas

Evaluación realizada sobre el conjunto de prueba aislado (146 muestras reales):

| Métrica | Baseline Dummy (Most Frequent) | Naive Bayes | Regresión Logística (SaborIA) | Mejora sobre Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **Exactitud (Accuracy)** | 53.42% | 67.12% | **69.86%** | **+16.44%** |
| **F1-Score Ponderado** | 37.21% | 66.85% | **69.80%** | **+32.59%** |
| **F1-Score Macro** | 23.21% | 61.40% | **63.88%** | **+40.67%** |
| **Tiempo de Inferencia** | <1 ms | <2 ms | <2 ms | Óptimo para producción |

*Documentación extendida en [docs/COMPARACION_MODELOS.md](docs/COMPARACION_MODELOS.md) e informe técnico del agente en [docs/Informe_Proyecto_Final_Agente_IA_SaborIA.docx](docs/Informe_Proyecto_Final_Agente_IA_SaborIA.docx).*

---

## 📁 8. Estructura del Repositorio

```text
SaborIA/
├── backend/
│   └── main.py                     # API REST FastAPI (endpoints ML + Agente IA)
├── data/
│   ├── resenas_restaurantes.csv    # Dataset consolidado (730 reseñas)
│   └── errores_naive_bayes.csv     # Registro de errores de Naive Bayes
├── docs/
│   ├── ANALISIS_ERRORES.md         # Análisis cualitativo de errores
│   ├── COMPARACION_MODELOS.md      # Comparativa técnica entre modelos
│   ├── COMPARACION_NLP.md          # Comparativa Stemming vs Lematización
│   ├── DATASET.md                  # Documentación del dataset gastronómico
│   └── Informe_Proyecto_Final_Agente_IA_SaborIA.docx # Informe técnico del Agente IA
├── frontend/
│   ├── index.html                  # Interfaz web principal (5 pestañas)
│   ├── styles.css                  # Estilos modernos y glassmorphism
│   └── app.js                      # Lógica interactiva, conexión API y consola Agente IA
├── logs/
│   └── agent_runs.jsonl            # Registro reproducible de ejecuciones del agente
├── models/
│   ├── naive_bayes.joblib          # Modelo Naive Bayes serializado
│   ├── regresion_logistica.joblib  # Modelo Regresión Logística serializado
│   ├── metricas_regresion_logistica.json
│   └── analisis_errores.json
├── notebooks/
│   └── 01_analisis_exploratorio.ipynb # EDA documentado
├── src/
│   ├── agent/                      # Módulo del Agente IA (Proyecto Final)
│   │   ├── __init__.py             # Exportaciones principales del paquete
│   │   ├── orchestrator.py         # Router, bucle Tool Use acotado y lógica HITL
│   │   ├── tools.py                # Herramientas conectadas a los modelos del 1er parcial
│   │   ├── schemas.py              # Contratos Pydantic de entrada, salida y trazabilidad
│   │   └── logger.py               # Persistencia de trazas en JSONL
│   ├── models/
│   │   ├── logistic_regression.py  # Clasificador y optimización GridSearchCV
│   │   └── train.py                # Script reproducible de entrenamiento
│   ├── nlp/
│   │   ├── normalizer.py           # Normalización de textos y emojis
│   │   ├── tokenizer.py            # Tokenización culinaria
│   │   ├── vectorizer.py           # Vectorización TF-IDF
│   │   ├── ngram_comparator.py     # Comparativa unigramas vs bigramas
│   │   └── pipeline.py             # Pipeline unificado paso a paso
│   ├── stopwords_es.py             # Stopwords con negaciones protegidas
│   └── entrenar_naive_bayes.py     # Script de entrenamiento Naive Bayes
├── tests/
│   ├── test_agent.py               # Pruebas unitarias del Agente IA (Proyecto Final)
│   ├── test_api.py                 # Pruebas de integración de la API
│   ├── test_normalizer.py          # Pruebas de normalización
│   ├── test_tokenizer.py           # Pruebas de tokenización
│   ├── test_vectorizer.py          # Pruebas de TF-IDF
│   ├── test_pipeline_nlp.py        # Pruebas del pipeline integral
│   └── test_logistic_regression.py # Pruebas del modelo de Regresión Logística
├── .env.example                    # Plantilla de variables de entorno (Gemini API)
├── CONTRIBUCIONES.md               # Registro detallado de aportes
├── README.md                       # Guía completa de uso, instalación y arquitectura
└── requirements.txt                # Dependencias exactas del proyecto
```

---

## 👥 9. Equipo de Desarrollo y Trazabilidad

- **Proyecto Base (1er Parcial):** Desarrollado por Nicolás (`@Nicolas-zv`) y Roberto (`@Roberto`). El detalle histórico se encuentra en **[CONTRIBUCIONES.md](CONTRIBUCIONES.md)**.
- **Módulo Agente IA (Proyecto Final — Entrega Individual):** Desarrollado e integrado por **Nicolás (`@Nicolas-zv`)**, incluyendo la arquitectura multi-patrón en `src/agent/`, los endpoints `/agent/*` en `backend/main.py`, la pestaña interactiva en `frontend/`, la suite `tests/test_agent.py`, el registro de auditoría en `logs/agent_runs.jsonl` y el informe técnico en `docs/`.