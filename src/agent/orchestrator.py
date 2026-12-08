"""
Orquestador del Agente de IA para SaborIA.

Patrones implementados en un mismo caso de uso:
1. Router y especialistas: clasifica la intención del usuario en una ruta especializada.
2. Tool use: invoca herramientas reales de SaborIA (clasificador ML, pipeline NLP, métricas y errores).
3. Human in the loop: pausa la publicación de respuestas ante reseñas negativas para aprobación humana.
"""

import json
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google import genai

from .logger import buscar_ejecucion_por_id, guardar_ejecucion
from .schemas import (
    AgentApprovalRequest,
    AgentRunRequest,
    AgentRunResponse,
    RouterDecision,
    SpecialistReviewOutput,
    ToolExecutionRecord,
)
from .tools import (
    DECLARACION_CLASIFICAR_SENTIMIENTO,
    DECLARACION_ERRORES_MODELO,
    DECLARACION_METRICAS_MODELO,
    DECLARACION_PIPELINE_NLP,
    PredictionServiceError,
    ejecutar_herramienta,
)

load_dotenv()

MAX_TOOL_CALLS = 3
MAX_LLM_TURNS = 4
MODELO_GEMINI_POR_DEFECTO = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")


class AgentConfigurationError(RuntimeError):
    """Error cuando falta configurar GEMINI_API_KEY."""


PROMPT_ROUTER = """
Sos el módulo Router de SaborIA, un asistente inteligente para la gestión de reseñas de restaurantes.
Tu tarea es clasificar la solicitud del usuario en UNA de estas cuatro rutas exactas:

1. "analisis_resena": el usuario proporciona el texto de una reseña o comentario de un cliente de restaurante para analizarlo, clasificar su sentimiento o redactar una respuesta.
2. "consulta_desempeno": el usuario pregunta sobre el rendimiento, métricas, comparación con baseline o errores típicos de los modelos de Machine Learning de SaborIA.
3. "falta_info": el usuario quiere analizar, clasificar o responder una reseña, pero NO incluyó el texto de la reseña o su pedido es demasiado incompleto para procesarlo. En este caso debés redactar una `pregunta_aclaracion` clara pidiendo el texto faltante.
4. "fuera_de_alcance": la solicitud no tiene relación con reseñas gastronómicas ni con el sistema SaborIA (por ejemplo, reservas de vuelos, programación general, chistes, recetas no vinculadas a una reseña, etc.).

Respondé estrictamente en el formato JSON solicitado.
""".strip()


PROMPT_ESPECIALISTA_RESENA = """
Sos el Especialista en Atención Gastronómica de SaborIA.
Tu obligación es analizar la reseña del restaurante siguiendo estas reglas:
1. SIEMPRE llamá primero a la herramienta `clasificar_sentimiento_resena` pasando el texto exacto de la reseña. Nunca adivines el sentimiento sin ejecutar la herramienta.
2. Si la reseña tiene negaciones complejas o lenguaje llamativo, podés llamar opcionalmente a `inspeccionar_pipeline_nlp`.
3. No inventes datos ni probabilidades que no hayan venido de la herramienta.
""".strip()


PROMPT_ESPECIALISTA_METRICAS = """
Sos el Especialista en Evaluación de Modelos de SaborIA.
Tu obligación es responder consultas sobre el desempeño o los errores de los modelos del primer parcial.
1. Usá `obtener_metricas_modelo` y/o `obtener_errores_modelo` según lo que pregunte el usuario.
2. Respondé de manera clara, concisa y en español citando exclusivamente los valores reales devueltos por las herramientas.
""".strip()


class AgenteSaborIA:
    """Agente orquestador con Router, Tool Use y Human in the loop."""

    def __init__(
        self,
        client: Optional[Any] = None,
        modelo_llm: Optional[str] = None,
        max_tool_calls: int = MAX_TOOL_CALLS,
    ):
        self._client = client
        self.modelo_llm = modelo_llm or MODELO_GEMINI_POR_DEFECTO
        self.max_tool_calls = max_tool_calls

    def _obtener_cliente(self) -> Any:
        if self._client is not None:
            return self._client
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise AgentConfigurationError(
                "Falta configurar la variable GEMINI_API_KEY en el archivo .env del proyecto."
            )
        self._client = genai.Client(api_key=api_key)
        return self._client

    def _enrutar(self, client: Any, texto_entrada: str) -> RouterDecision:
        interaction = client.interactions.create(
            model=self.modelo_llm,
            store=False,
            system_instruction=PROMPT_ROUTER,
            input=texto_entrada,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": RouterDecision.model_json_schema(),
            },
        )
        return RouterDecision.model_validate_json(interaction.output_text)

    def _ejecutar_bucle_herramientas(
        self,
        client: Any,
        system_instruction: str,
        mensaje_inicial: str,
        tools: List[Dict[str, Any]],
        modelo_clasificador: str,
        simular_fallo_prediccion: bool,
    ) -> tuple[str, List[ToolExecutionRecord], List[str], Optional[Dict[str, Any]], int]:
        """
        Ejecuta un bucle stateless de Function Calling acotado por max_tool_calls y MAX_LLM_TURNS.
        """
        history: List[Dict[str, Any]] = [
            {
                "type": "user_input",
                "content": [{"type": "text", "text": mensaje_inicial}],
            }
        ]
        registros_tools: List[ToolExecutionRecord] = []
        errores: List[str] = []
        prediccion_modelo: Optional[Dict[str, Any]] = None
        pasos_llm = 0

        for _ in range(MAX_LLM_TURNS):
            pasos_llm += 1
            interaction = client.interactions.create(
                model=self.modelo_llm,
                store=False,
                system_instruction=system_instruction,
                input=history,
                tools=tools,
            )

            for step in interaction.steps:
                history.append(step.model_dump())

            llamadas = [s for s in interaction.steps if s.type == "function_call"]
            if not llamadas:
                return (
                    interaction.output_text or "",
                    registros_tools,
                    errores,
                    prediccion_modelo,
                    pasos_llm,
                )

            for fc_step in llamadas:
                if len(registros_tools) >= self.max_tool_calls:
                    mensaje_limite = (
                        f"Se alcanzó el límite máximo de {self.max_tool_calls} llamadas a herramientas."
                    )
                    errores.append(mensaje_limite)
                    return (
                        mensaje_limite,
                        registros_tools,
                        errores,
                        prediccion_modelo,
                        pasos_llm,
                    )

                argumentos = dict(fc_step.arguments or {})
                try:
                    resultado, duracion_ms = ejecutar_herramienta(
                        nombre=fc_step.name,
                        argumentos=argumentos,
                        modelo_clasificador=modelo_clasificador,
                        simular_fallo_prediccion=simular_fallo_prediccion,
                    )
                    registros_tools.append(
                        ToolExecutionRecord(
                            herramienta=fc_step.name,
                            argumentos=argumentos,
                            estado="ok",
                            resultado=resultado,
                            duracion_ms=duracion_ms,
                        )
                    )
                    if fc_step.name == "clasificar_sentimiento_resena":
                        prediccion_modelo = resultado

                    history.append(
                        {
                            "type": "function_result",
                            "name": fc_step.name,
                            "call_id": fc_step.id,
                            "result": [{"type": "text", "text": json.dumps(resultado, ensure_ascii=False)}],
                        }
                    )
                except PredictionServiceError as exc:
                    error_msg = str(exc)
                    errores.append(error_msg)
                    registros_tools.append(
                        ToolExecutionRecord(
                            herramienta=fc_step.name,
                            argumentos=argumentos,
                            estado="error",
                            error=error_msg,
                            duracion_ms=0,
                        )
                    )
                    return (
                        "",
                        registros_tools,
                        errores,
                        prediccion_modelo,
                        pasos_llm,
                    )
                except Exception as exc:
                    error_msg = f"Error al ejecutar {fc_step.name}: {exc}"
                    errores.append(error_msg)
                    registros_tools.append(
                        ToolExecutionRecord(
                            herramienta=fc_step.name,
                            argumentos=argumentos,
                            estado="error",
                            error=error_msg,
                            duracion_ms=0,
                        )
                    )
                    history.append(
                        {
                            "type": "function_result",
                            "name": fc_step.name,
                            "call_id": fc_step.id,
                            "result": [{"type": "text", "text": json.dumps({"error": error_msg})}],
                        }
                    )

        return (
            "Se alcanzó el límite máximo de iteraciones del agente.",
            registros_tools,
            errores,
            prediccion_modelo,
            pasos_llm,
        )

    def _generar_salida_resena_estructurada(
        self,
        client: Any,
        resena: str,
        prediccion: Dict[str, Any],
    ) -> SpecialistReviewOutput:
        prompt_estructurado = (
            f"Reseña del cliente: \"{resena}\"\n"
            f"Resultado real del clasificador SaborIA: {json.dumps(prediccion, ensure_ascii=False)}\n\n"
            "Generá un diagnóstico breve coherente con la predicción real, un borrador de respuesta "
            "para el cliente y una acción interna recomendada para el restaurante."
        )
        interaction = client.interactions.create(
            model=self.modelo_llm,
            store=False,
            system_instruction=(
                "Sos el redactor especialista de SaborIA. Respondé únicamente en el JSON estructurado pedido."
            ),
            input=prompt_estructurado,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": SpecialistReviewOutput.model_json_schema(),
            },
        )
        return SpecialistReviewOutput.model_validate_json(interaction.output_text)

    def ejecutar(self, request: AgentRunRequest) -> AgentRunResponse:
        """Ejecuta el flujo agéntico completo y registra la traza en JSONL."""
        inicio = time.perf_counter()
        run_id = uuid.uuid4().hex[:10]
        timestamp = datetime.now(timezone.utc).isoformat()

        texto_combinado = request.solicitud
        if request.contexto_adicional and request.contexto_adicional.strip():
            texto_combinado = (
                f"{request.solicitud}\nInformación adicional del usuario: {request.contexto_adicional.strip()}"
            )

        try:
            client = self._obtener_cliente()
        except AgentConfigurationError as exc:
            respuesta = AgentRunResponse(
                run_id=run_id,
                timestamp=timestamp,
                estado="error_servicio",
                ruta_seleccionada="configuracion",
                razon_ruta="Falta configurar la clave de API del modelo de lenguaje.",
                respuesta_usuario=str(exc),
                errores=[str(exc)],
                duracion_total_ms=int((time.perf_counter() - inicio) * 1000),
                patrones_activados=[],
            )
            guardar_ejecucion(respuesta)
            return respuesta

        # 1. PATRÓN: Router y especialistas
        try:
            decision = self._enrutar(client, texto_combinado)
        except Exception as exc:
            error_msg = f"No se pudo consultar al modelo de lenguaje (Gemini): {exc}"
            respuesta = AgentRunResponse(
                run_id=run_id,
                timestamp=timestamp,
                estado="error_servicio",
                ruta_seleccionada="error_llm",
                razon_ruta="Error al invocar el router LLM.",
                respuesta_usuario=(
                    "Ocurrió un problema al conectar con el modelo de lenguaje. "
                    "Verificá tu GEMINI_API_KEY y conexión a internet."
                ),
                errores=[error_msg],
                pasos_llm=1,
                duracion_total_ms=int((time.perf_counter() - inicio) * 1000),
                patrones_activados=["Router y especialistas"],
            )
            guardar_ejecucion(respuesta)
            return respuesta

        pasos_llm = 1

        if decision.ruta == "fuera_de_alcance":
            respuesta = AgentRunResponse(
                run_id=run_id,
                timestamp=timestamp,
                estado="fuera_de_alcance",
                ruta_seleccionada=decision.ruta,
                razon_ruta=decision.razonamiento,
                respuesta_usuario=(
                    "Lo siento, esa solicitud está fuera de mi alcance. "
                    "Soy el agente de SaborIA y solo puedo ayudarte a analizar o responder "
                    "reseñas de restaurantes y consultar métricas o errores de los modelos."
                ),
                pasos_llm=pasos_llm,
                duracion_total_ms=int((time.perf_counter() - inicio) * 1000),
                patrones_activados=["Router y especialistas"],
            )
            guardar_ejecucion(respuesta)
            return respuesta

        if decision.ruta == "falta_info":
            pregunta = decision.pregunta_aclaracion or (
                "Para continuar, por favor pegá el texto completo de la reseña del restaurante que querés analizar."
            )
            respuesta = AgentRunResponse(
                run_id=run_id,
                timestamp=timestamp,
                estado="requiere_informacion",
                ruta_seleccionada=decision.ruta,
                razon_ruta=decision.razonamiento,
                respuesta_usuario=pregunta,
                pasos_llm=pasos_llm,
                duracion_total_ms=int((time.perf_counter() - inicio) * 1000),
                patrones_activados=["Router y especialistas"],
            )
            guardar_ejecucion(respuesta)
            return respuesta

        # 2. PATRÓN: Especialista con Tool use
        if decision.ruta == "consulta_desempeno":
            texto_final, tools_log, errores, _, turnos = self._ejecutar_bucle_herramientas(
                client=client,
                system_instruction=PROMPT_ESPECIALISTA_METRICAS,
                mensaje_inicial=texto_combinado,
                tools=[DECLARACION_METRICAS_MODELO, DECLARACION_ERRORES_MODELO],
                modelo_clasificador=request.modelo_clasificador,
                simular_fallo_prediccion=False,
            )
            pasos_llm += turnos
            estado_final = "error_servicio" if errores and not texto_final else "completado"
            respuesta = AgentRunResponse(
                run_id=run_id,
                timestamp=timestamp,
                estado=estado_final,
                ruta_seleccionada=decision.ruta,
                razon_ruta=decision.razonamiento,
                respuesta_usuario=texto_final or "No pude obtener las métricas solicitadas.",
                herramientas_ejecutadas=tools_log,
                errores=errores,
                pasos_llm=pasos_llm,
                llamadas_herramientas=len(tools_log),
                duracion_total_ms=int((time.perf_counter() - inicio) * 1000),
                patrones_activados=["Router y especialistas", "Tool use"],
            )
            guardar_ejecucion(respuesta)
            return respuesta

        # Ruta principal: analisis_resena
        resena_objetivo = (decision.texto_resena_detectado or texto_combinado).strip()
        _, tools_log, errores, prediccion_modelo, turnos = self._ejecutar_bucle_herramientas(
            client=client,
            system_instruction=PROMPT_ESPECIALISTA_RESENA,
            mensaje_inicial=f"Analizá esta reseña de restaurante usando las herramientas disponibles: {resena_objetivo}",
            tools=[DECLARACION_CLASIFICAR_SENTIMIENTO, DECLARACION_PIPELINE_NLP],
            modelo_clasificador=request.modelo_clasificador,
            simular_fallo_prediccion=request.simular_fallo_prediccion,
        )
        pasos_llm += turnos

        if errores and prediccion_modelo is None:
            respuesta = AgentRunResponse(
                run_id=run_id,
                timestamp=timestamp,
                estado="error_servicio",
                ruta_seleccionada=decision.ruta,
                razon_ruta=decision.razonamiento,
                respuesta_usuario=(
                    "No pude completar el análisis porque el servicio de predicción de SaborIA "
                    "devolvió un error. Por favor verificá que los modelos estén cargados e intentá nuevamente."
                ),
                herramientas_ejecutadas=tools_log,
                errores=errores,
                pasos_llm=pasos_llm,
                llamadas_herramientas=len(tools_log),
                duracion_total_ms=int((time.perf_counter() - inicio) * 1000),
                patrones_activados=["Router y especialistas", "Tool use"],
            )
            guardar_ejecucion(respuesta)
            return respuesta

        # Garantizar que se usó la herramienta real del primer parcial si el LLM la omitió
        if prediccion_modelo is None and len(tools_log) < self.max_tool_calls:
            try:
                resultado, dur_ms = ejecutar_herramienta(
                    nombre="clasificar_sentimiento_resena",
                    argumentos={"texto": resena_objetivo},
                    modelo_clasificador=request.modelo_clasificador,
                    simular_fallo_prediccion=request.simular_fallo_prediccion,
                )
                prediccion_modelo = resultado
                tools_log.append(
                    ToolExecutionRecord(
                        herramienta="clasificar_sentimiento_resena",
                        argumentos={"texto": resena_objetivo},
                        estado="ok",
                        resultado=resultado,
                        duracion_ms=dur_ms,
                    )
                )
            except PredictionServiceError as exc:
                errores.append(str(exc))
                tools_log.append(
                    ToolExecutionRecord(
                        herramienta="clasificar_sentimiento_resena",
                        argumentos={"texto": resena_objetivo},
                        estado="error",
                        error=str(exc),
                        duracion_ms=0,
                    )
                )
                respuesta = AgentRunResponse(
                    run_id=run_id,
                    timestamp=timestamp,
                    estado="error_servicio",
                    ruta_seleccionada=decision.ruta,
                    razon_ruta=decision.razonamiento,
                    respuesta_usuario=(
                        "No pude completar el análisis porque el servicio de predicción de SaborIA "
                        "no se encuentra disponible en este momento."
                    ),
                    herramientas_ejecutadas=tools_log,
                    errores=errores,
                    pasos_llm=pasos_llm,
                    llamadas_herramientas=len(tools_log),
                    duracion_total_ms=int((time.perf_counter() - inicio) * 1000),
                    patrones_activados=["Router y especialistas", "Tool use"],
                )
                guardar_ejecucion(respuesta)
                return respuesta

        # Generar diagnóstico, borrador y acción interna con salida estructurada
        pasos_llm += 1
        salida_esp = self._generar_salida_resena_estructurada(
            client=client,
            resena=resena_objetivo,
            prediccion=prediccion_modelo or {},
        )

        sentimiento = (prediccion_modelo or {}).get("sentimiento_predicho", "")
        patrones = ["Router y especialistas", "Tool use"]

        # 3. PATRÓN: Human in the loop para reseñas negativas
        if sentimiento == "negativo":
            patrones.append("Human in the loop")
            estado_final = "pendiente_aprobacion"
            mensaje_usuario = (
                f"{salida_esp.diagnostico}\n\n"
                "⏸️ Esta reseña fue clasificada como NEGATIVA. Pausé el envío del borrador "
                "para que una persona apruebe, edite o rechace la respuesta."
            )
        else:
            estado_final = "completado"
            mensaje_usuario = salida_esp.diagnostico

        respuesta = AgentRunResponse(
            run_id=run_id,
            timestamp=timestamp,
            estado=estado_final,
            ruta_seleccionada=decision.ruta,
            razon_ruta=decision.razonamiento,
            respuesta_usuario=mensaje_usuario,
            borrador_respuesta=salida_esp.borrador_respuesta,
            accion_interna=salida_esp.accion_interna,
            prediccion_modelo=prediccion_modelo,
            herramientas_ejecutadas=tools_log,
            errores=errores,
            pasos_llm=pasos_llm,
            llamadas_herramientas=len(tools_log),
            duracion_total_ms=int((time.perf_counter() - inicio) * 1000),
            patrones_activados=patrones,
        )
        guardar_ejecucion(respuesta)
        return respuesta

    def resolver_aprobacion(self, req: AgentApprovalRequest) -> AgentRunResponse:
        """Resuelve una ejecución pausada por el patrón Human in the loop."""
        previo = buscar_ejecucion_por_id(req.run_id)
        if previo is None:
            raise KeyError(f"No se encontró ninguna ejecución con run_id='{req.run_id}'.")
        if previo.estado != "pendiente_aprobacion":
            raise ValueError(
                f"La ejecución '{req.run_id}' no está pendiente de aprobación (estado actual: {previo.estado})."
            )

        if req.decision == "aprobar":
            nuevo_estado = "aprobado"
            borrador_final = previo.borrador_respuesta
            mensaje = "✅ Respuesta aprobada por el operador y lista para publicar al cliente."
        elif req.decision == "editar":
            texto_editado = (req.respuesta_editada or "").strip()
            if not texto_editado:
                raise ValueError("Debés ingresar el texto corregido al elegir 'editar'.")
            nuevo_estado = "editado"
            borrador_final = texto_editado
            mensaje = "✏️ Respuesta corregida y aprobada manualmente por el operador."
        else:
            nuevo_estado = "rechazado"
            borrador_final = previo.borrador_respuesta
            mensaje = "🛑 Borrador rechazado por el operador. Se requiere atención manual directa."

        actualizado = previo.model_copy(
            update={
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "estado": nuevo_estado,
                "borrador_respuesta": borrador_final,
                "respuesta_usuario": mensaje,
                "comentario_humano": req.comentario,
            }
        )
        guardar_ejecucion(actualizado)
        return actualizado
