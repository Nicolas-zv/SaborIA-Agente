"""
Módulo del Agente de Inteligencia Artificial para SaborIA.

Implementa los patrones agénticos:
- Router y especialistas
- Tool use (conectado al servicio real de predicción de SaborIA)
- Human in the loop (aprobación humana para respuestas a reseñas negativas)
"""

from .orchestrator import AgenteSaborIA
from .schemas import AgentApprovalRequest, AgentRunRequest, AgentRunResponse

__all__ = [
    "AgenteSaborIA",
    "AgentRunRequest",
    "AgentRunResponse",
    "AgentApprovalRequest",
]
