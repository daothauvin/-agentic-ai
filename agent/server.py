"""Serveur de l'agent : garde le modèle chargé et exécute les demandes des clients.

Le terminal du serveur affiche tout le debug (niveau ``DEBUG`` par défaut) ;
les clients (``client.py``) reçoivent seulement le déroulement lisible des
étapes, les résultats et, s'ils le demandent, les logs INFO.

Lancement :
    python server.py --id 1 --workspace /tmp/ev_test
"""

import argparse
import logging
import os
import signal
import socket
import socketserver
import threading
import traceback
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .cli import add_agent_arguments, build_config, create_agent, start_logging
from .graph import AgentGraph
from .interaction import EditError, RunControl
from .logger import FORMAT, DATEFMT, LOGGER_NAME, get_logger
from .protocol import DEFAULT_HOST, DEFAULT_PORT, encode, read_messages
from .sandbox import SandboxError

logger = get_logger("server")


class ClientSession:
    """Connexion d'un client : envoi thread-safe des messages JSON.

    Attributes:
        address: Adresse du client (pour les logs).
        alive: Faux dès qu'un envoi échoue (client déconnecté).
        control: Revues de toutes les demandes interactives du client : une
            étape déjà passée reste modifiable, même après la fin de la demande.
    """

    def __init__(self, sock: socket.socket, address: Any) -> None:
        """Initialise la session.

        Args:
            sock: Socket connectée au client.
            address: Adresse du client.
        """

        self.sock = sock
        self.address = address
        self.alive = True
        self._lock = threading.Lock()
        self.control = RunControl()

    def send(self, message: dict[str, Any]) -> None:
        """Envoie un message au client ; ignore silencieusement un client parti.

        Args:
            message: Message JSON-sérialisable.
        """

        if not self.alive:
            return
        try:
            with self._lock:
                self.sock.sendall(encode(message))
        except OSError as exc:
            self.alive = False
            logger.warning("Client %s déconnecté (%s) : la demande continue sans affichage.",
                           self.address, exc)


class ClientLogHandler(logging.Handler):
    """Relaye les logs INFO+ de l'agent vers le client dont la demande tourne."""

    def __init__(self) -> None:
        """Crée le handler, sans client actif."""

        super().__init__(logging.INFO)
        self.session: ClientSession | None = None
        self.setFormatter(logging.Formatter(FORMAT, DATEFMT))

    def emit(self, record: logging.LogRecord) -> None:
        """Envoie l'enregistrement au client actif, s'il y en a un.

        Args:
            record: Enregistrement de log.
        """

        session = self.session
        if session is None or record.name == logger.name:
            return
        try:
            session.send({
                "type": "log",
                "level": record.levelname,
                "name": record.name,
                "message": record.getMessage(),
            })
        except Exception:  # Ne jamais casser le logging de l'agent.
            self.handleError(record)


class AgentServer(socketserver.ThreadingTCPServer):
    """Serveur TCP : une demande exécutée à la fois sur l'agent partagé.

    Attributes:
        agent: Graphe de l'agent, chargé une seule fois au démarrage.
        info: Message ``hello`` envoyé à chaque nouveau client.
        run_lock: Sérialise les demandes (un seul graphe, un seul thread LangGraph).
        log_handler: Relais des logs vers le client actif.
        active: Session dont la demande s'exécute, et sa boîte aux lettres
            de modifications (``None`` hors demande interactive).
    """

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        agent: AgentGraph,
        info: dict[str, Any],
    ) -> None:
        """Ouvre la socket d'écoute.

        Args:
            address: ``(hôte, port)`` d'écoute.
            agent: Agent prêt à l'emploi.
            info: Informations envoyées aux clients à la connexion.
        """

        super().__init__(address, RequestHandler)
        self.agent = agent
        self.info = info
        self.run_lock = threading.Lock()
        self.log_handler = ClientLogHandler()
        logging.getLogger(LOGGER_NAME).addHandler(self.log_handler)
        self.active: tuple[ClientSession, RunControl] | None = None
        self._active_lock = threading.Lock()

    def start(self, session: ClientSession, message: dict[str, Any]) -> threading.Thread:
        """Lance la demande dans un thread : la connexion reste lue pendant ce temps.

        Le thread de connexion doit continuer à lire les messages du client
        (modifications des étapes) pendant que le graphe s'exécute.

        Args:
            session: Session du client demandeur.
            message: Message ``request``.

        Returns:
            Thread de la demande.
        """

        thread = threading.Thread(target=self.execute, args=(session, message),
                                  name=f"demande-{session.address}", daemon=True)
        thread.start()
        return thread

    def route_review(self, session: ClientSession, message: dict[str, Any]) -> None:
        """Transmet une réponse du client sur une revue.

        Pendant une demande du client, la réponse va à la demande en cours
        (la modification est appliquée entre deux nœuds). Sans demande en
        cours, une modification relance l'agent depuis l'étape modifiée.

        Args:
            session: Session émettrice.
            message: ``review_done``, ``edit`` ou ``edit_cancel``.
        """

        with self._active_lock:
            active = self.active
        review_id = str(message.get("review_id") or "")
        kind = message.get("type")
        control = session.control
        if active is not None and active[0] is session:
            if kind == "edit":
                if not control.submit(review_id, str(message.get("text") or "")):
                    session.send({"type": "edit_rejected", "review_id": review_id,
                                  "message": "étape inconnue."})
            else:  # review_done / edit_cancel
                control.done(review_id)
            return
        if kind != "edit":
            control.done(review_id)
            return
        if control.get(review_id) is None:
            session.send({"type": "edit_rejected", "review_id": review_id, "message": "étape inconnue."})
            return
        logger.info("Modification de %s après la fin de la demande (revue %s) : relance",
                    session.address, review_id)
        threading.Thread(target=self.execute_edit,
                         args=(session, review_id, str(message.get("text") or "")),
                         name=f"modification-{session.address}", daemon=True).start()

    def client_left(self, session: ClientSession) -> None:
        """Libère la demande en cours si son client s'est déconnecté.

        Args:
            session: Session fermée.
        """

        with self._active_lock:
            active = self.active
        session.control.shutdown()
        if active is not None and active[0] is session:
            logger.info("Client de la demande parti : revues fermées, l'agent continue seul.")

    def execute(self, session: ClientSession, message: dict[str, Any]) -> None:
        """Exécute une demande du client et lui transmet le déroulement.

        Args:
            session: Session du client demandeur.
            message: Message ``request`` (``text`` et ``checkpoint`` optionnel).
        """

        text = str(message.get("text") or "").strip()
        checkpoint = message.get("checkpoint") or None
        if not text and not checkpoint:
            session.send({"type": "error", "message": "Demande vide."})
            return

        if self.run_lock.locked():
            session.send({"type": "busy", "message": "Une autre demande est en cours, attente…"})
        with self.run_lock:
            logger.info("Demande de %s : %r (checkpoint=%s)", session.address, text, checkpoint)
            session.send({"type": "accepted", "text": text, "checkpoint": checkpoint})
            control = session.control if message.get("interactive") else None
            self._run(session, control, text=text, checkpoint=checkpoint)

    def execute_edit(self, session: ClientSession, review_id: str, text: str) -> None:
        """Relance l'agent depuis une étape modifiée après la fin de sa demande.

        Args:
            session: Session du client.
            review_id: Revue modifiée.
            text: Texte modifié.
        """

        if self.run_lock.locked():
            session.send({"type": "busy", "message": "Une autre demande est en cours, attente…"})
        with self.run_lock:
            try:
                edit = self.agent.prepare_edit(session.control, review_id, text)
            except EditError as exc:
                logger.warning("Modification %s refusée : %s", review_id, exc)
                session.send({"type": "edit_rejected", "review_id": review_id, "message": str(exc)})
                return
            self._run(session, session.control, edit=edit)

    def _run(
        self,
        session: ClientSession,
        control: RunControl | None,
        text: str = "",
        checkpoint: str | None = None,
        edit: Any = None,
    ) -> None:
        """Exécute le graphe pour le client (verrou ``run_lock`` déjà pris).

        Une modification arrivée juste après la fin du graphe (trop tard pour
        la demande) est appliquée aussitôt, dans une nouvelle exécution.

        Args:
            session: Session du client.
            control: Boîte aux lettres des modifications (``None`` : non interactif).
            text: Demande.
            checkpoint: Checkpoint à reprendre.
            edit: Modification d'une étape à appliquer avant de repartir.
        """

        self.log_handler.session = session
        with self._active_lock:
            self.active = (session, control) if control is not None else None
        try:
            while True:
                code = self.agent.run(text, checkpoint_id=checkpoint, on_event=session.send,
                                      control=control, edit=edit)
                if code == 2:  # Checkpoint introuvable : aucun événement result émis.
                    session.send({"type": "error", "message": f"Checkpoint introuvable : {checkpoint}"})
                late = control.poll() if control is not None else None
                if late is None:
                    break
                review, late_text = late
                logger.info("Modification %s arrivée après la fin : relance", review.id)
                try:
                    edit = self.agent.prepare_edit(control, review.id, late_text)
                except EditError as exc:
                    session.send({"type": "edit_rejected", "review_id": review.id, "message": str(exc)})
                    break
                text, checkpoint = "", None
        except SandboxError as exc:
            logger.error("ERREUR Docker : %s", exc)
            session.send({"type": "error", "message": f"Docker : {exc}"})
        except Exception as exc:
            logger.exception("ERREUR pendant la demande : %s", exc)
            session.send({
                "type": "error",
                "message": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=5),
            })
        finally:
            self.log_handler.session = None
            with self._active_lock:
                self.active = None
        logger.info("Demande de %s terminée.", session.address)


class RequestHandler(socketserver.BaseRequestHandler):
    """Gère une connexion client : lit ses messages jusqu'à la déconnexion."""

    server: AgentServer

    def handle(self) -> None:
        """Boucle de lecture des messages du client."""

        session = ClientSession(self.request, self.client_address)
        logger.info("Client connecté : %s", self.client_address)
        session.send(self.server.info)
        try:
            for message in read_messages(self.request):
                logger.debug("Message reçu de %s : %s", self.client_address, message)
                kind = message.get("type")
                if kind == "request":
                    self.server.start(session, message)
                elif kind in ("review_done", "edit", "edit_cancel"):
                    self.server.route_review(session, message)
                elif kind == "ping":
                    session.send({"type": "pong"})
                else:
                    session.send({"type": "error", "message": f"Message inconnu : {kind}"})
        except OSError as exc:
            logger.debug("Lecture interrompue (%s) : %s", self.client_address, exc)
        session.alive = False
        self.server.client_left(session)
        logger.info("Client déconnecté : %s", self.client_address)


def build_parser() -> argparse.ArgumentParser:
    """Construit le parser du serveur (options de l'agent + réseau).

    Returns:
        Parser argparse.
    """

    parser = argparse.ArgumentParser(
        description="Serveur de l'agent : charge le modèle et affiche tout le debug."
    )
    parser.add_argument("--id", type=int, default=1, help="Identifiant de l'IA (défaut : 1).")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Adresse d'écoute (défaut : 127.0.0.1).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port d'écoute (défaut : 8765).")
    add_agent_arguments(parser, default_log_level=os.getenv("AI_SERVER_LOG_LEVEL", "DEBUG"))
    return parser


def main() -> int:
    """Démarre le serveur et sert les clients jusqu'à Ctrl+C.

    Returns:
        Code de retour du processus.
    """

    load_dotenv()
    args = build_parser().parse_args()
    if args.id < 1:
        print("Le numéro d'IA doit être >= 1.")
        return 2

    config = build_config(args, args.id)
    log_file = start_logging(config, args.log_level)

    try:
        agent = create_agent(config, args.reset)
    except SandboxError as exc:
        logger.error("ERREUR Docker : %s", exc)
        return 5
    except Exception as exc:
        logger.exception("ERREUR au démarrage : %s — Vérifie Ollama et les dépendances.", exc)
        return 4

    info = {
        "type": "hello",
        "ai_id": config.ai_id,
        "model": config.model,
        "code_model": config.code_model or config.model,
        "workspace": str(config.project_dir),
        "docker": config.docker,
        "log_file": str(log_file),
    }
    try:
        server = AgentServer((args.host, args.port), agent, info)
    except OSError as exc:
        logger.error("Impossible d'écouter sur %s:%s : %s", args.host, args.port, exc)
        return 3

    def stop(signum: int, frame: Any) -> None:
        """Convertit SIGTERM en arrêt propre (comme Ctrl+C).

        Args:
            signum: Numéro du signal.
            frame: Pile courante (inutilisée).
        """

        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    logger.info("Serveur prêt sur %s:%s — lance le client : python client.py --port %s",
                args.host, args.port, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.warning("Arrêt du serveur (Ctrl+C).")
    finally:
        server.server_close()
    logger.info("Logs complets : %s", Path(log_file))
    return 0
