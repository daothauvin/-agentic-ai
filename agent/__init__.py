"""Agent Linux autonome basé sur LangChain et LangGraph.

Les imports sont paresseux : le client (``agent.client``) n'a pas besoin de
charger LangChain/LangGraph pour démarrer.
"""

from typing import Any

__all__ = ["AgentConfig", "AgentGraph"]


def __getattr__(name: str) -> Any:
    """Importe ``AgentConfig`` / ``AgentGraph`` à la première utilisation.

    Args:
        name: Attribut demandé sur le paquet.

    Returns:
        La classe demandée.

    Raises:
        AttributeError: Si l'attribut n'existe pas.
    """

    if name == "AgentConfig":
        from .config import AgentConfig
        return AgentConfig
    if name == "AgentGraph":
        from .graph import AgentGraph
        return AgentGraph
    raise AttributeError(f"module 'agent' has no attribute {name!r}")
