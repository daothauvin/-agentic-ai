"""Interface en ligne de commande de l'agent."""

import argparse
import os
from pathlib import Path

from .config import AgentConfig
from .graph import AgentGraph
from dotenv import load_dotenv
from .logger import get_logger, setup_logging
from .sandbox import DEFAULT_IMAGE, SandboxError

logger = get_logger("cli")

def build_parser() -> argparse.ArgumentParser:
    """Construit le parser CLI et documente toutes les options."""

    parser = argparse.ArgumentParser(
        description="Agent Linux autonome basé sur LangChain + LangGraph."
    )
    parser.add_argument("request", nargs="?", help="Demande à exécuter.")
    parser.add_argument("--id", type=int, default=None, help="Identifiant de l'IA.")
    parser.add_argument( "--savegraph", nargs="?", const="graph.png", default=None, help="Sauvegarde le graphe dans un fichier. Nom du fichier optionnel." )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Reprend l'exécution depuis ce checkpoint_id (thread = --id). La demande est alors ignorée.",
    )
    add_agent_arguments(parser, default_log_level=os.getenv("AI_LOG_LEVEL", "INFO"))
    return parser


def add_agent_arguments(
    parser: argparse.ArgumentParser, default_log_level: str = "INFO"
) -> None:
    """Ajoute les options communes au CLI et au serveur (modèle, workspace, Docker…).

    Args:
        parser: Parser à compléter.
        default_log_level: Niveau de log console par défaut.
    """

    parser.add_argument( "--reset", action="store_true", help="Réinitialisation de l'IA avant utilisation." )
    parser.add_argument(
        "--model",
        default=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
        help="Modèle Ollama utilisé par LangChain.",
    )
    parser.add_argument(
        "--code-model",
        default=os.getenv("OLLAMA_CODE_MODEL", ""),
        help="Modèle Ollama de l'agent de code (génération, test et correction des outils). Défaut : --model.",
    )
    parser.add_argument(
        "--workspace",
        default=os.getenv("AI_WORKSPACE", "AI_Workspace"),
        help="Racine des workspaces des agents.",
    )
    parser.add_argument(
        "--ollama-url",
        default=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"),
        help="URL du serveur Ollama.",
    )
    parser.add_argument(
        "--prompts-dir",
        default=os.getenv("AI_PROMPTS_DIR", "agent/prompts"),
        help="Répertoire contenant les prompts texte.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Timeout maximal d'une commande shell.",
    )

    parser.add_argument(
        "--docker",
        action="store_true",
        default=os.getenv("AI_DOCKER", "").lower() in ("1", "true", "yes"),
        help="Exécute les commandes shell dans un conteneur Docker dédié au projet "
             "(venv persistant <workspace>/.venv, créé au premier lancement).",
    )
    parser.add_argument(
        "--docker-image",
        default=os.getenv("AI_DOCKER_IMAGE", DEFAULT_IMAGE),
        help="Image du conteneur (l'image par défaut est construite depuis docker/).",
    )

    parser.add_argument(
        "--log-level",
        default=default_log_level,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Niveau de log console (le fichier de log est toujours en DEBUG).",
    )


def build_config(args: argparse.Namespace, ai_id: int) -> AgentConfig:
    """Construit la configuration de l'agent à partir des options parsées.

    Args:
        args: Options issues de ``add_agent_arguments``.
        ai_id: Identifiant de l'IA (workspace ``projet_<id>``).

    Returns:
        Configuration immuable de l'agent.
    """

    return AgentConfig(
        ollama_url=args.ollama_url,
        model=args.model,
        code_model=args.code_model,
        ai_id=ai_id,
        workspace_root=Path(args.workspace).expanduser().resolve(),
        command_timeout=args.timeout,
        prompts_dir=Path(args.prompts_dir).expanduser().resolve(),
        docker=args.docker,
        docker_image=args.docker_image,
    )


def start_logging(config: AgentConfig, level: str) -> Path:
    """Configure les logs du projet et affiche les chemins des fichiers.

    Args:
        config: Configuration de l'agent.
        level: Niveau de log console.

    Returns:
        Chemin du fichier de log complet (DEBUG).
    """

    log_file = setup_logging(config.project_dir / ".agent" / "logs", level)
    logger.info("Logs complets (DEBUG) : %s", log_file)
    logger.info("Logs RAG (DEBUG) : %s", log_file.with_name(log_file.name.replace("run_", "rag_", 1)))
    return log_file


def create_agent(config: AgentConfig, reset: bool = False) -> AgentGraph:
    """Prépare le bac à sable éventuel puis instancie le graphe de l'agent.

    Args:
        config: Configuration de l'agent.
        reset: Supprime outils, paquets (et conteneur Docker) avant de démarrer.

    Returns:
        Agent prêt à exécuter des demandes.

    Raises:
        SandboxError: Si le conteneur Docker ne peut pas être préparé.
    """

    sandbox = config.sandbox
    if sandbox is not None:
        if reset:
            sandbox.reset()
        sandbox.ensure()

    model = AgentGraph(config)
    if reset:
        model.tools.reset()
        model.packages.reset()
    return model


def main() -> int:
    """Parse les arguments et démarre l'agent."""

    parser = build_parser()
    args = parser.parse_args()
    load_dotenv()

    ai_id = args.id

    if ai_id is None:
        ai_id = int(input("Numéro de l'IA [1] > ").strip() or "1")

    if ai_id < 1:
        print("Le numéro d'IA doit être >= 1.")
        return 2

    request = args.request or ("" if args.checkpoint else input("Demande utilisateur > ").strip())

    if not request and not args.checkpoint:
        print("Demande vide.")
        return 2

    config = build_config(args, ai_id)
    start_logging(config, args.log_level)

    try:
        model = create_agent(config, args.reset)

        if args.savegraph:
            img = model.graph.get_graph().draw_mermaid_png()
            with open("graph.png", "wb") as png:
                png.write(img)
            logger.info("Graphe sauvegardé")
        from typing import Any, TypedDict
        class AgentState(TypedDict, total=False):
            """État transmis entre les nœuds du graphe LangGraph."""

            request: str
            environment: dict[str, Any]
            queue: list[dict[str, Any]]
            completed: dict[str, Any]
            current_task: dict[str, Any] | None
            current_plan: dict[str, Any]
            execution: list[dict[str, Any]]
            evaluation: dict[str, Any]
            resolution_plan: dict[str, Any]
            generated_tools: list[dict[str, Any]]
            final_success: bool
            fatal_error: str | None
        #state = AgentState()
        #state["current_task"] = {'id': 'user_request_image_download_1', 'title': 'Rechercher une image sur internet', 'input': "Recherche d'une image", 'output': "URL d'une image", 'depends_on': [], 'resolution_depth': 0}
        # {'id': 'user_request_image_download_1', 'title': 'Rechercher une image de chien sur internet', 'input': "Recherche d'une image de chien", 'output': "URL d'une image de chien", 'depends_on': [], 'resolution_depth': 0}
        #model.search_and_install_package(state)
        #raise

        
        return model.run(request, checkpoint_id=args.checkpoint)
    except SandboxError as exc:
        logger.error("ERREUR Docker : %s", exc)
        return 5
    except KeyboardInterrupt:
        logger.warning("Exécution interrompue par l'utilisateur.")
        return 130
    except Exception as exc:
        logger.exception(
            "ERREUR: %s — Vérifie Ollama, le modèle et les dépendances Python.",
            exc,
        )
        return 4
