"""
Pruebas automatizadas del Agente SaborIA cubriendo los 5 escenarios de la rúbrica,
el patrón Human in the loop y los endpoints FastAPI.
"""

import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.main import app, agente_saboria
from src.agent import logger as agent_logger
from src.agent.orchestrator import AgenteSaborIA
from src.agent.schemas import AgentApprovalRequest, AgentRunRequest


class _FakeStep:
    def __init__(self, step_type: str, name=None, arguments=None, step_id="fc_1"):
        self.type = step_type
        self.name = name
        self.arguments = arguments or {}
        self.id = step_id

    def model_dump(self):
        return {
            "type": self.type,
            "name": self.name,
            "arguments": self.arguments,
            "id": self.id,
        }


class _FakeInteraction:
    def __init__(self, output_text="", steps=None, interaction_id="int_fake"):
        self.id = interaction_id
        self.output_text = output_text
        self.steps = steps or []


class _FakeInteractionsResource:
    def __init__(self, handler):
        self._handler = handler

    def create(self, **kwargs):
        return self._handler(**kwargs)


class _FakeGenAIClient:
    def __init__(self, handler):
        self.interactions = _FakeInteractionsResource(handler)


def _crear_handler_simulado():
    """Simula respuestas coherentes del LLM manteniendo reales las herramientas de SaborIA."""

    def handler(**kwargs):
        sys_inst = kwargs.get("system_instruction", "")
        raw_input = kwargs.get("input")

        if "módulo Router" in sys_inst:
            texto = str(raw_input).lower()
            if "madrid" in texto or "vuelo" in texto:
                return _FakeInteraction(
                    output_text=json.dumps(
                        {
                            "ruta": "fuera_de_alcance",
                            "razonamiento": "Solicitud ajena al dominio gastronómico.",
                            "pregunta_aclaracion": None,
                            "texto_resena_detectado": None,
                        }
                    )
                )
            if "respondé la reseña" in texto and len(texto) < 60:
                return _FakeInteraction(
                    output_text=json.dumps(
                        {
                            "ruta": "falta_info",
                            "razonamiento": "El usuario pidió responder una reseña sin incluir el texto.",
                            "pregunta_aclaracion": "Por favor pegá el texto completo de la reseña del cliente.",
                            "texto_resena_detectado": None,
                        }
                    )
                )
            if "exactitud" in texto or "métricas" in texto or "fallar" in texto:
                return _FakeInteraction(
                    output_text=json.dumps(
                        {
                            "ruta": "consulta_desempeno",
                            "razonamiento": "Consulta sobre métricas y errores del modelo.",
                            "pregunta_aclaracion": None,
                            "texto_resena_detectado": None,
                        }
                    )
                )
            return _FakeInteraction(
                output_text=json.dumps(
                    {
                        "ruta": "analisis_resena",
                        "razonamiento": "El usuario proporcionó una reseña para clasificar y responder.",
                        "pregunta_aclaracion": None,
                        "texto_resena_detectado": str(raw_input),
                    }
                )
            )

        if "Evaluación de Modelos" in sys_inst:
            history = raw_input
            if not any(item.get("type") == "function_result" for item in history):
                return _FakeInteraction(
                    steps=[
                        _FakeStep(
                            "function_call",
                            name="obtener_metricas_modelo",
                            arguments={},
                            step_id="fc_metrics",
                        )
                    ]
                )
            result_text = next(
                item["result"][0]["text"]
                for item in history
                if item.get("type") == "function_result"
            )
            datos = json.loads(result_text)
            return _FakeInteraction(
                output_text=f"La exactitud real del modelo es {datos['accuracy']} y su F1 ponderado es {datos['f1_weighted']}."
            )

        if "Especialista en Atención Gastronómica" in sys_inst:
            history = raw_input
            if not any(item.get("type") == "function_result" for item in history):
                texto_resena = history[0]["content"][0]["text"].split(": ", 1)[-1]
                return _FakeInteraction(
                    steps=[
                        _FakeStep(
                            "function_call",
                            name="clasificar_sentimiento_resena",
                            arguments={"texto": texto_resena},
                            step_id="fc_cls",
                        )
                    ]
                )
            return _FakeInteraction(output_text="Clasificación completada.")

        # Redactor estructurado final
        return _FakeInteraction(
            output_text=json.dumps(
                {
                    "diagnostico": "Análisis basado en la clasificación real del modelo SaborIA.",
                    "borrador_respuesta": "Muchas gracias por compartir tu experiencia con nosotros.",
                    "accion_interna": "Compartir devolución con el equipo de salón y cocina.",
                }
            )
        )

    return handler


def test_caso_1_resena_positiva_usa_modelo_real(tmp_path, monkeypatch):
    log_file = tmp_path / "runs.jsonl"
    monkeypatch.setattr(agent_logger, "RUTA_LOGS", log_file)
    monkeypatch.setattr(
        "src.agent.orchestrator.guardar_ejecucion",
        lambda r: agent_logger.guardar_ejecucion(r, log_file),
    )

    agente = AgenteSaborIA(client=_FakeGenAIClient(_crear_handler_simulado()))
    resp = agente.ejecutar(
        AgentRunRequest(
            solicitud="La comida estaba deliciosa, los vinos excelentes y el servicio increíble."
        )
    )

    assert resp.estado == "completado"
    assert resp.ruta_seleccionada == "analisis_resena"
    assert resp.prediccion_modelo is not None
    assert resp.prediccion_modelo["sentimiento_predicho"] == "positivo"
    assert resp.llamadas_herramientas == 1
    assert "Router y especialistas" in resp.patrones_activados
    assert "Tool use" in resp.patrones_activados


def test_caso_1b_resena_negativa_activa_human_in_the_loop(tmp_path, monkeypatch):
    log_file = tmp_path / "runs.jsonl"
    monkeypatch.setattr(
        "src.agent.orchestrator.guardar_ejecucion",
        lambda r: agent_logger.guardar_ejecucion(r, log_file),
    )
    monkeypatch.setattr(
        "src.agent.orchestrator.buscar_ejecucion_por_id",
        lambda run_id: agent_logger.buscar_ejecucion_por_id(run_id, log_file),
    )

    agente = AgenteSaborIA(client=_FakeGenAIClient(_crear_handler_simulado()))
    resp = agente.ejecutar(
        AgentRunRequest(
            solicitud="La comida estaba fría, esperamos una hora y la atención fue pésima."
        )
    )

    assert resp.estado == "pendiente_aprobacion"
    assert resp.prediccion_modelo["sentimiento_predicho"] == "negativo"
    assert "Human in the loop" in resp.patrones_activados

    aprobada = agente.resolver_aprobacion(
        AgentApprovalRequest(
            run_id=resp.run_id,
            decision="editar",
            respuesta_editada="Lamentamos mucho la demora y la temperatura del plato. Te ofrecemos un reintegro.",
        )
    )
    assert aprobada.estado == "editado"
    assert "reintegro" in aprobada.borrador_respuesta


def test_caso_2_ruta_alternativa_metricas(tmp_path, monkeypatch):
    log_file = tmp_path / "runs.jsonl"
    monkeypatch.setattr(
        "src.agent.orchestrator.guardar_ejecucion",
        lambda r: agent_logger.guardar_ejecucion(r, log_file),
    )

    agente = AgenteSaborIA(client=_FakeGenAIClient(_crear_handler_simulado()))
    resp = agente.ejecutar(
        AgentRunRequest(solicitud="¿Qué exactitud tiene el modelo y dónde suele fallar?")
    )

    assert resp.estado == "completado"
    assert resp.ruta_seleccionada == "consulta_desempeno"
    assert resp.prediccion_modelo is None
    assert resp.herramientas_ejecutadas[0].herramienta == "obtener_metricas_modelo"
    assert "0.6986" in resp.respuesta_usuario


def test_caso_3_solicitud_incompleta_pide_informacion(tmp_path, monkeypatch):
    log_file = tmp_path / "runs.jsonl"
    monkeypatch.setattr(
        "src.agent.orchestrator.guardar_ejecucion",
        lambda r: agent_logger.guardar_ejecucion(r, log_file),
    )

    agente = AgenteSaborIA(client=_FakeGenAIClient(_crear_handler_simulado()))
    resp = agente.ejecutar(AgentRunRequest(solicitud="Por favor respondé la reseña."))

    assert resp.estado == "requiere_informacion"
    assert resp.ruta_seleccionada == "falta_info"
    assert resp.llamadas_herramientas == 0


def test_caso_4_fuera_de_alcance(tmp_path, monkeypatch):
    log_file = tmp_path / "runs.jsonl"
    monkeypatch.setattr(
        "src.agent.orchestrator.guardar_ejecucion",
        lambda r: agent_logger.guardar_ejecucion(r, log_file),
    )

    agente = AgenteSaborIA(client=_FakeGenAIClient(_crear_handler_simulado()))
    resp = agente.ejecutar(AgentRunRequest(solicitud="Reservame un vuelo barato a Madrid."))

    assert resp.estado == "fuera_de_alcance"
    assert resp.ruta_seleccionada == "fuera_de_alcance"
    assert resp.llamadas_herramientas == 0


def test_caso_5_fallo_servicio_prediccion(tmp_path, monkeypatch):
    log_file = tmp_path / "runs.jsonl"
    monkeypatch.setattr(
        "src.agent.orchestrator.guardar_ejecucion",
        lambda r: agent_logger.guardar_ejecucion(r, log_file),
    )

    agente = AgenteSaborIA(client=_FakeGenAIClient(_crear_handler_simulado()))
    resp = agente.ejecutar(
        AgentRunRequest(
            solicitud="La pasta estaba muy buena y rápida.",
            simular_fallo_prediccion=True,
        )
    )

    assert resp.estado == "error_servicio"
    assert len(resp.errores) >= 1
    assert resp.herramientas_ejecutadas[0].estado == "error"
    assert "servicio de predicción" in resp.respuesta_usuario.lower()


def test_endpoint_api_agent_validacion_y_ejecucion(tmp_path, monkeypatch):
    log_file = tmp_path / "runs.jsonl"
    monkeypatch.setattr(
        "src.agent.orchestrator.guardar_ejecucion",
        lambda r: agent_logger.guardar_ejecucion(r, log_file),
    )
    monkeypatch.setattr(
        agente_saboria, "_client", _FakeGenAIClient(_crear_handler_simulado())
    )

    client = TestClient(app)

    # Entrada inválida (solo espacios) -> 422 Pydantic
    invalida = client.post("/agent/run", json={"solicitud": "   "})
    assert invalida.status_code == 422

    # Ejecución válida vía FastAPI
    valida = client.post(
        "/agent/run",
        json={"solicitud": "La atención fue excelente y los platos deliciosos."},
    )
    assert valida.status_code == 200
    datos = valida.json()
    assert datos["estado"] == "completado"
    assert datos["prediccion_modelo"]["sentimiento_predicho"] == "positivo"
