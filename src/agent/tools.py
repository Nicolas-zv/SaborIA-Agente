"""
Herramientas (Tool use) del agente SaborIA conectadas a los servicios reales del primer parcial.
"""

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import joblib

from src.models.logistic_regression import ClasificadorRegresionLogistica
from src.nlp.pipeline import PipelineNLP

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RUTA_MODELO_NB = BASE_DIR / "models" / "naive_bayes.joblib"
RUTA_MODELO_LOGISTICO = BASE_DIR / "models" / "regresion_logistica.joblib"
RUTA_METRICAS = BASE_DIR / "models" / "metricas_regresion_logistica.json"
RUTA_ERRORES = BASE_DIR / "models" / "analisis_errores.json"


class PredictionServiceError(RuntimeError):
    """Error controlado cuando el servicio de predicción del primer parcial falla o no está disponible."""


_cache_modelos: Dict[str, Any] = {}
_cache_pipeline: Optional[PipelineNLP] = None


def _obtener_modelo_logistico() -> ClasificadorRegresionLogistica:
    if "logistico" not in _cache_modelos:
        if not RUTA_MODELO_LOGISTICO.exists():
            raise PredictionServiceError(
                f"No se encontró el artefacto de Regresión Logística en {RUTA_MODELO_LOGISTICO}."
            )
        _cache_modelos["logistico"] = ClasificadorRegresionLogistica.cargar(
            str(RUTA_MODELO_LOGISTICO)
        )
    return _cache_modelos["logistico"]


def _obtener_modelo_naive_bayes() -> Any:
    if "naive_bayes" not in _cache_modelos:
        if not RUTA_MODELO_NB.exists():
            raise PredictionServiceError(
                f"No se encontró el artefacto de Naive Bayes en {RUTA_MODELO_NB}."
            )
        _cache_modelos["naive_bayes"] = joblib.load(RUTA_MODELO_NB)
    return _cache_modelos["naive_bayes"]


def _obtener_pipeline_nlp() -> PipelineNLP:
    global _cache_pipeline
    if _cache_pipeline is None:
        _cache_pipeline = PipelineNLP(
            metodo_reduccion="lematizacion",
            conservar_negaciones=True,
        )
    return _cache_pipeline


def clasificar_sentimiento_resena(
    texto: str,
    modelo: str = "logistico",
    simular_fallo: bool = False,
) -> Dict[str, Any]:
    """
    Ejecuta el clasificador real de SaborIA sobre una reseña de restaurante.
    """
    if simular_fallo:
        raise PredictionServiceError(
            "El servicio de predicción del primer parcial no está disponible (fallo simulado)."
        )

    texto_limpio = (texto or "").strip()
    if not texto_limpio:
        raise ValueError("El texto de la reseña no puede estar vacío.")

    try:
        if modelo == "naive_bayes":
            clf = _obtener_modelo_naive_bayes()
            sentimiento = str(clf.predict([texto_limpio])[0])
            probs_arr = clf.predict_proba([texto_limpio])[0]
            probabilidades = {
                str(clase): round(float(prob), 4)
                for clase, prob in zip(clf.classes_, probs_arr)
            }
            nombre_modelo = "naive_bayes"
        else:
            clf = _obtener_modelo_logistico()
            sentimiento = str(clf.predecir([texto_limpio])[0])
            probs_dict = clf.predecir_probabilidades([texto_limpio])[0]
            probabilidades = {
                str(clase): round(float(valor), 4)
                for clase, valor in probs_dict.items()
            }
            nombre_modelo = "regresion_logistica"
    except PredictionServiceError:
        raise
    except Exception as exc:
        raise PredictionServiceError(
            f"Error interno en el servicio de predicción ({modelo}): {exc}"
        ) from exc

    return {
        "modelo_usado": nombre_modelo,
        "sentimiento_predicho": sentimiento,
        "confianza": probabilidades.get(sentimiento, 0.0),
        "probabilidades": probabilidades,
    }


def inspeccionar_pipeline_nlp(texto: str) -> Dict[str, Any]:
    """Ejecuta el pipeline lingüístico paso a paso sobre el texto."""
    texto_limpio = (texto or "").strip()
    if not texto_limpio:
        raise ValueError("El texto para preprocesar no puede estar vacío.")

    pipeline = _obtener_pipeline_nlp()
    pasos = pipeline.procesar_paso_a_paso(texto_limpio)
    return {
        "texto_normalizado": pasos.get("texto_normalizado", ""),
        "tokens_sin_stopwords": pasos.get("tokens_sin_stopwords", []),
        "tokens_reducidos": pasos.get("tokens_reducidos", []),
        "negaciones_conservadas": [
            t
            for t in pasos.get("tokens_sin_stopwords", [])
            if t.lower() in {"no", "ni", "nunca", "sin", "tampoco", "nada", "jamás"}
        ],
    }


def obtener_metricas_modelo() -> Dict[str, Any]:
    """Consulta las métricas de evaluación reales del modelo principal de SaborIA."""
    if not RUTA_METRICAS.exists():
        raise FileNotFoundError("No se encontró el archivo de métricas del modelo.")
    with open(RUTA_METRICAS, "r", encoding="utf-8") as archivo:
        datos = json.load(archivo)
    metricas_test = datos.get("metricas_test", {})
    comparativa = datos.get("comparativa_baseline", {})
    return {
        "modelo": datos.get("modelo"),
        "score_cv_f1_weighted": datos.get("score_cv_f1_weighted"),
        "accuracy": metricas_test.get("accuracy"),
        "f1_weighted": metricas_test.get("f1_weighted"),
        "f1_macro": metricas_test.get("f1_macro"),
        "total_muestras_test": metricas_test.get("total_muestras_test"),
        "comparativa_baseline": comparativa,
    }


def obtener_errores_modelo() -> Dict[str, Any]:
    """Consulta los casos documentados de error cualitativo del modelo."""
    if not RUTA_ERRORES.exists():
        raise FileNotFoundError("No se encontró el archivo de análisis de errores.")
    with open(RUTA_ERRORES, "r", encoding="utf-8") as archivo:
        errores = json.load(archivo)
    return {
        "cantidad_casos": len(errores),
        "casos": errores[:5],
    }


DECLARACION_CLASIFICAR_SENTIMIENTO = {
    "type": "function",
    "name": "clasificar_sentimiento_resena",
    "description": (
        "Clasifica el sentimiento real de una reseña de restaurante en español "
        "(positivo, neutral o negativo) usando el modelo ML entrenado de SaborIA."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "texto": {
                "type": "string",
                "description": "Texto exacto de la reseña gastronómica a evaluar.",
            },
        },
        "required": ["texto"],
    },
}

DECLARACION_PIPELINE_NLP = {
    "type": "function",
    "name": "inspeccionar_pipeline_nlp",
    "description": (
        "Inspecciona los tokens limpios, lemas y negaciones conservadas por el pipeline NLP de SaborIA."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "texto": {
                "type": "string",
                "description": "Texto de la reseña para inspeccionar lingüísticamente.",
            },
        },
        "required": ["texto"],
    },
}

DECLARACION_METRICAS_MODELO = {
    "type": "function",
    "name": "obtener_metricas_modelo",
    "description": (
        "Obtiene las métricas reales de evaluación (accuracy, F1, baseline) del modelo de Regresión Logística de SaborIA."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
    },
}

DECLARACION_ERRORES_MODELO = {
    "type": "function",
    "name": "obtener_errores_modelo",
    "description": (
        "Obtiene ejemplos reales del conjunto de prueba donde el clasificador de SaborIA cometió errores."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
    },
}


def ejecutar_herramienta(
    nombre: str,
    argumentos: Dict[str, Any],
    modelo_clasificador: str = "logistico",
    simular_fallo_prediccion: bool = False,
) -> tuple[Dict[str, Any], int]:
    """
    Despacha de forma segura solo herramientas permitidas y mide su duración.
    """
    inicio = time.perf_counter()
    registro_funciones: Dict[str, Callable[..., Dict[str, Any]]] = {
        "clasificar_sentimiento_resena": lambda texto="": clasificar_sentimiento_resena(
            texto=texto,
            modelo=modelo_clasificador,
            simular_fallo=simular_fallo_prediccion,
        ),
        "inspeccionar_pipeline_nlp": lambda texto="": inspeccionar_pipeline_nlp(texto=texto),
        "obtener_metricas_modelo": lambda: obtener_metricas_modelo(),
        "obtener_errores_modelo": lambda: obtener_errores_modelo(),
    }

    if nombre not in registro_funciones:
        raise ValueError(f"Herramienta no permitida o desconocida: {nombre}")

    resultado = registro_funciones[nombre](**(argumentos or {}))
    duracion_ms = int((time.perf_counter() - inicio) * 1000)
    return resultado, duracion_ms
