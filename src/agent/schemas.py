"""
Esquemas Pydantic de entrada, salida, decisión del router y trazabilidad del agente SaborIA.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


EstadoEjecucion = Literal[
    "completado",
    "requiere_informacion",
    "pendiente_aprobacion",
    "fuera_de_alcance",
    "error_servicio",
    "aprobado",
    "editado",
    "rechazado",
]

RutaAgente = Literal[
    "analisis_resena",
    "consulta_desempeno",
    "falta_info",
    "fuera_de_alcance",
]


class AgentRunRequest(BaseModel):
    """Solicitud enviada al agente desde la web o la API."""

    solicitud: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Mensaje o reseña ingresada por el usuario.",
    )
    modelo_clasificador: Literal["logistico", "naive_bayes"] = Field(
        default="logistico",
        description="Modelo del primer parcial a usar como herramienta de clasificación.",
    )
    simular_fallo_prediccion: bool = Field(
        default=False,
        description="Permite probar de forma controlada el escenario de fallo del servicio de predicción.",
    )
    contexto_adicional: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Información adicional provista por el usuario tras una solicitud incompleta.",
    )

    @field_validator("solicitud")
    @classmethod
    def validar_solicitud_no_vacia(cls, valor: str) -> str:
        limpio = valor.strip()
        if not limpio:
            raise ValueError("La solicitud no puede estar vacía ni contener solo espacios.")
        return limpio


class AgentApprovalRequest(BaseModel):
    """Decisión humana (Human in the loop) sobre una respuesta pausada."""

    run_id: str = Field(..., min_length=4, max_length=64)
    decision: Literal["aprobar", "editar", "rechazar"]
    respuesta_editada: Optional[str] = Field(default=None, max_length=2000)
    comentario: Optional[str] = Field(default=None, max_length=500)


class ToolExecutionRecord(BaseModel):
    """Registro estructurado de cada llamada a herramienta."""

    herramienta: str
    argumentos: Dict[str, Any]
    estado: Literal["ok", "error"]
    resultado: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    duracion_ms: int = 0


class RouterDecision(BaseModel):
    """Salida estructurada del LLM para el patrón Router y especialistas."""

    ruta: RutaAgente = Field(
        description=(
            "analisis_resena: el usuario incluye una reseña gastronómica para analizar/responder. "
            "consulta_desempeno: pregunta sobre métricas, exactitud o errores de los modelos de SaborIA. "
            "falta_info: pide analizar/responder una reseña pero falta el texto de la reseña o es muy ambiguo. "
            "fuera_de_alcance: solicitud ajena a reseñas de restaurantes o a SaborIA."
        )
    )
    razonamiento: str = Field(
        description="Explicación breve en español de por qué se eligió esta ruta."
    )
    pregunta_aclaracion: Optional[str] = Field(
        default=None,
        description="Pregunta concreta al usuario si ruta es falta_info.",
    )
    texto_resena_detectado: Optional[str] = Field(
        default=None,
        description="Texto exacto de la reseña si ruta es analisis_resena.",
    )


class SpecialistReviewOutput(BaseModel):
    """Salida estructurada del especialista de análisis de reseñas."""

    diagnostico: str = Field(
        description="Resumen breve del análisis basado en la predicción real del modelo."
    )
    borrador_respuesta: str = Field(
        description="Respuesta empática y profesional sugerida para publicar al cliente."
    )
    accion_interna: str = Field(
        description="Recomendación operativa concreta para el equipo del restaurante."
    )


class AgentRunResponse(BaseModel):
    """Respuesta completa del agente, incluyendo traza reproducible."""

    run_id: str
    timestamp: str
    estado: EstadoEjecucion
    ruta_seleccionada: str
    razon_ruta: str
    respuesta_usuario: str
    borrador_respuesta: Optional[str] = None
    accion_interna: Optional[str] = None
    prediccion_modelo: Optional[Dict[str, Any]] = None
    herramientas_ejecutadas: List[ToolExecutionRecord] = Field(default_factory=list)
    errores: List[str] = Field(default_factory=list)
    pasos_llm: int = 0
    llamadas_herramientas: int = 0
    duracion_total_ms: int = 0
    patrones_activados: List[str] = Field(default_factory=list)
    comentario_humano: Optional[str] = None
