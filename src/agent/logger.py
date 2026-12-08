"""
Registro persistente de ejecuciones del agente en formato JSONL para reproducibilidad.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .schemas import AgentRunResponse

RUTA_LOGS = Path(__file__).resolve().parent.parent.parent / "logs" / "agent_runs.jsonl"


def guardar_ejecucion(registro: AgentRunResponse, ruta_archivo: Path = RUTA_LOGS) -> None:
    """Agrega una ejecución del agente al archivo JSONL de trazabilidad."""
    ruta_archivo.parent.mkdir(parents=True, exist_ok=True)
    linea = registro.model_dump_json()
    with open(ruta_archivo, "a", encoding="utf-8") as archivo:
        archivo.write(linea + "\n")


def leer_ultimas_ejecuciones(
    limite: int = 20, ruta_archivo: Path = RUTA_LOGS
) -> List[Dict[str, Any]]:
    """Devuelve las últimas ejecuciones registradas, ordenadas de la más reciente a la más antigua."""
    if not ruta_archivo.exists():
        return []

    registros: List[Dict[str, Any]] = []
    with open(ruta_archivo, "r", encoding="utf-8") as archivo:
        for linea in archivo:
            linea_limpia = linea.strip()
            if not linea_limpia:
                continue
            try:
                registros.append(json.loads(linea_limpia))
            except json.JSONDecodeError:
                continue

    return list(reversed(registros[-limite:]))


def buscar_ejecucion_por_id(
    run_id: str, ruta_archivo: Path = RUTA_LOGS
) -> Optional[AgentRunResponse]:
    """Busca la versión más reciente de una ejecución por su run_id."""
    if not ruta_archivo.exists():
        return None

    encontrado: Optional[Dict[str, Any]] = None
    with open(ruta_archivo, "r", encoding="utf-8") as archivo:
        for linea in archivo:
            linea_limpia = linea.strip()
            if not linea_limpia:
                continue
            try:
                datos = json.loads(linea_limpia)
            except json.JSONDecodeError:
                continue
            if datos.get("run_id") == run_id:
                encontrado = datos

    if encontrado is None:
        return None
    return AgentRunResponse.model_validate(encontrado)
