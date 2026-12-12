"""Protocole entre le serveur de l'agent et le client utilisateur.

Connexion TCP locale, un message JSON par ligne (UTF-8, terminé par ``\\n``).

Client → serveur :
    * ``{"type": "request", "text": "...", "checkpoint": null, "interactive": true}`` :
      nouvelle demande (ou reprise d'un checkpoint si ``checkpoint`` est
      renseigné) ; ``interactive`` active les revues modifiables ;
    * ``{"type": "review_done", "review_id": "r3"}`` : revue passée sans modification ;
    * ``{"type": "edit", "review_id": "r3", "text": "..."}`` : texte modifié d'une revue ;
    * ``{"type": "edit_cancel", "review_id": "r3"}`` : modification abandonnée ;
    * ``{"type": "ping"}``.

Serveur → client :
    * ``hello`` : informations sur l'agent (id, modèles, workspace, fichier de log) ;
    * ``accepted`` / ``busy`` : la demande démarre / attend la fin d'une autre ;
    * ``log`` : ligne de log INFO+ du serveur (affichée par le client en mode verbeux) ;
    * ``node`` : résumé d'une étape du graphe (voir ``agent/events.py``), avec sa
      ``branch`` et, si l'étape est modifiable, une ``review`` (voir
      ``agent/interaction.py``) ;
    * ``edit_applied`` : modification appliquée, l'agent repart de l'étape
      modifiée dans une nouvelle ``branch`` (les événements des branches
      précédentes sont obsolètes) ;
    * ``edit_rejected`` : texte modifié invalide (``message``), la revue reste ouverte ;
    * ``result`` : résultat final de la demande ;
    * ``error`` : exception côté serveur ;
    * ``pong``.
"""

import json
import os
import socket
from typing import Any, Iterator

DEFAULT_HOST = os.getenv("AI_SERVER_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.getenv("AI_SERVER_PORT", "8765"))


def encode(message: dict[str, Any]) -> bytes:
    """Sérialise un message en une ligne JSON.

    Args:
        message: Message JSON-sérialisable (les objets inconnus passent par ``str``).

    Returns:
        Octets UTF-8 terminés par ``\\n``.
    """

    return (json.dumps(message, ensure_ascii=False, default=str) + "\n").encode("utf-8")


def read_messages(sock: socket.socket) -> Iterator[dict[str, Any]]:
    """Lit les messages JSON reçus sur une socket jusqu'à sa fermeture.

    Args:
        sock: Socket connectée.

    Yields:
        Chaque message décodé (les lignes invalides sont ignorées).
    """

    with sock.makefile("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
