"""Modifications, par l'utilisateur, des étapes de l'agent pendant son exécution.

Certaines étapes du graphe produisent un texte que l'utilisateur peut modifier
depuis le client (``client.py``) :

* ``plan`` : la planification (nœuds ``plan`` et ``resolve_failure``) ;
* ``commands`` : les commandes shell préparées pour une tâche (``prepare_task``) ;
* ``code`` : l'outil Python généré ou corrigé (``construct_code_for_package``,
  ``verify_code_package``) ou la commande CLI testée d'un paquet
  (``execute_code_for_package``, ``verify_code_package``) ;
* ``search`` : les requêtes de recherche de paquets (``search_tools``).

Après le nœud, le serveur envoie au client une *revue* (``Review``) : texte
modifiable et checkpoint LangGraph de l'étape. L'agent **continue** pendant
que l'utilisateur lit ou modifie. Si une modification arrive, l'agent s'arrête
entre deux nœuds, crée un embranchement du checkpoint de l'étape modifiée
(``graph.update_state(..., as_node=...)``) et repart de ce point : tout ce qui
a été fait après l'étape est abandonné.

Ce module contient la mise en texte de chaque étape, la lecture du texte
modifié (``parse_edit``) et ``RunControl``, la boîte aux lettres partagée
entre le thread réseau du serveur et le thread qui exécute le graphe.
"""

import ast
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .logger import get_logger

logger = get_logger("interaction")

PLAN_HEADER = """\
# PLANIFICATION — une tâche par bloc commençant par « [id] titre ».
#  - modifier une ligne modifie la tâche ;
#  - supprimer un bloc supprime la tâche ;
#  - ajouter un bloc « [] titre » ajoute une tâche (id attribué automatiquement).
# Champs d'un bloc : « entrée: », « sortie: », « après: » (ids séparés par des virgules).
# Les lignes qui commencent par « # » sont ignorées.
"""

COMMANDS_HEADER = """\
# COMMANDES de la tâche « {title} »
# Une commande par bloc, blocs séparés par une ligne « --- ».
# « attendu: » décrit le résultat attendu (IMPOSSIBLE = chercher un paquet).
# Les lignes « # » placées avant « attendu: » sont ignorées.
"""

SEARCH_HEADER = """\
# RECHERCHE DE PAQUETS pour l'outil « {name} » : {description}
# Une requête par ligne : modifier, ajouter ou supprimer des lignes.
# Les lignes qui commencent par « # » sont ignorées.
"""

# Clés acceptées pour chaque champ d'une tâche (avec ou sans accent).
_TASK_FIELDS = {
    "entrée": "input", "entree": "input", "input": "input",
    "sortie": "output", "output": "output",
    "après": "depends_on", "apres": "depends_on", "depends_on": "depends_on",
    "dépend de": "depends_on",
}
_TASK_START = re.compile(r"^\[([^\]]*)\]\s*(.*)$")
_TASK_FIELD = re.compile(r"^(" + "|".join(re.escape(k) for k in _TASK_FIELDS) + r")\s*:\s*(.*)$",
                         re.IGNORECASE)
_SEPARATOR = re.compile(r"^-{3,}\s*$")


class EditError(ValueError):
    """Le texte modifié par l'utilisateur est invalide."""


@dataclass
class Review:
    """Étape modifiable proposée à l'utilisateur.

    Attributes:
        id: Identifiant unique de la revue (envoyé au client).
        kind: ``plan``, ``commands``, ``code`` ou ``search``.
        node: Nœud du graphe qui a produit l'étape.
        title: Titre affiché par le client.
        text: Texte modifiable.
        config: Checkpoint LangGraph à partir duquel repartir.
        as_node: Nœud au nom duquel la modification est appliquée (il
            détermine, via les arêtes du graphe, le nœud suivant).
        branch: Branche d'exécution dans laquelle l'étape a été produite.
        language: Langage du texte (extension du fichier ouvert par le client).
        preview: Texte affiché par le client avant le compte à rebours
            (vide si les lignes de l'étape le montrent déjà).
        context: Données nécessaires pour relire le texte modifié.
    """

    id: str
    kind: str
    node: str
    title: str
    text: str
    config: dict[str, Any]
    as_node: str
    branch: int = 0
    language: str = "txt"
    preview: str = ""
    context: dict[str, Any] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        """Partie de la revue envoyée au client (sans le checkpoint).

        Returns:
            Dictionnaire JSON-sérialisable.
        """

        return {
            "id": self.id,
            "kind": self.kind,
            "node": self.node,
            "title": self.title,
            "text": self.text,
            "language": self.language,
            "preview": self.preview,
        }


# ----------------------------------------------------------------------
# Mise en texte des étapes
# ----------------------------------------------------------------------


def format_plan(tasks: list[dict[str, Any]]) -> str:
    """Met une liste de tâches sous forme de texte modifiable.

    Args:
        tasks: Tâches (``id``, ``title``, ``input``, ``output``, ``depends_on``).

    Returns:
        Texte : un bloc par tâche, précédé de l'aide.
    """

    blocks = [PLAN_HEADER]
    for task in tasks:
        blocks.append(
            f"[{task.get('id', '')}] {task.get('title', '')}\n"
            f"entrée: {task.get('input', '')}\n"
            f"sortie: {task.get('output', '')}\n"
            f"après: {', '.join(task.get('depends_on') or [])}\n"
        )
    return "\n".join(blocks)


def format_commands(title: str, plan: dict[str, Any]) -> str:
    """Met les commandes préparées pour une tâche sous forme de texte.

    Args:
        title: Titre de la tâche.
        plan: ``current_plan`` (``expected``, ``commands``).

    Returns:
        Texte : ``attendu:`` puis les commandes séparées par ``---``.
    """

    parts = [COMMANDS_HEADER.format(title=title) + f"attendu: {plan.get('expected', '')}"]
    parts.extend(command.strip("\n") for command in plan.get("commands") or [])
    return "\n---\n".join(parts) + "\n"


def format_queries(tool: dict[str, Any], queries: list[str]) -> str:
    """Met les requêtes de recherche de paquets sous forme de texte.

    Args:
        tool: Spécification de l'outil recherché.
        queries: Requêtes utilisées.

    Returns:
        Texte : une requête par ligne, précédée de l'aide.
    """

    header = SEARCH_HEADER.format(name=tool.get("name", "?"), description=tool.get("description", ""))
    return header + "\n".join(queries) + "\n"


# ----------------------------------------------------------------------
# Lecture du texte modifié
# ----------------------------------------------------------------------


def parse_plan(text: str, original: list[dict[str, Any]], completed: list[str] | None = None) -> list[dict[str, Any]]:
    """Relit le plan modifié par l'utilisateur.

    Args:
        text: Texte modifié (format de ``format_plan``).
        original: Tâches d'origine (pour conserver ``resolution_depth``).
        completed: Ids des tâches déjà terminées (dépendances autorisées).

    Returns:
        Liste des tâches, au format de ``models.Task``.

    Raises:
        EditError: Plan vide, tâche sans titre, id en double, dépendance
            inconnue ou circulaire.
    """

    depth = {task.get("id"): int(task.get("resolution_depth") or 0) for task in original}
    tasks: list[dict[str, Any]] = []
    last_field: str | None = None
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        start = _TASK_START.match(line)
        if start:
            tasks.append({"id": start.group(1).strip(), "title": start.group(2).strip(),
                          "input": "", "output": "", "depends_on": [], "_line": number})
            last_field = "title"
            continue
        if not tasks:
            raise EditError(f"ligne {number} : une tâche doit commencer par « [id] titre ».")
        match = _TASK_FIELD.match(line)
        if match:
            last_field = _TASK_FIELDS[match.group(1).lower()]
            value = match.group(2).strip()
            if last_field == "depends_on":
                tasks[-1]["depends_on"] = [d.strip() for d in value.split(",") if d.strip()]
            else:
                tasks[-1][last_field] = value
        elif last_field in ("title", "input", "output"):
            # Ligne de continuation d'un champ.
            tasks[-1][last_field] = (tasks[-1][last_field] + " " + line).strip()
        else:
            raise EditError(f"ligne {number} : champ inconnu « {line[:40]} ».")

    if not tasks:
        raise EditError("le plan ne contient plus aucune tâche.")

    used = {task["id"] for task in tasks if task["id"]}
    counter = 1
    for task in tasks:
        if not task["title"]:
            raise EditError(f"ligne {task['_line']} : tâche sans titre.")
        if not task["id"]:
            while f"u{counter}" in used:
                counter += 1
            task["id"] = f"u{counter}"
            used.add(task["id"])
    ids = [task["id"] for task in tasks]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise EditError(f"id(s) en double : {', '.join(duplicates)}.")

    known = set(ids) | set(completed or [])
    for task in tasks:
        unknown = [d for d in task["depends_on"] if d not in known]
        if unknown:
            raise EditError(f"tâche [{task['id']}] : dépendance(s) inconnue(s) {', '.join(unknown)}.")
    _check_cycles(tasks)

    for task in tasks:
        del task["_line"]
        task["resolution_depth"] = depth.get(task["id"], 0)
    return tasks


def _check_cycles(tasks: list[dict[str, Any]]) -> None:
    """Vérifie que les dépendances entre tâches ne forment pas de cycle.

    Args:
        tasks: Tâches avec ``id`` et ``depends_on``.

    Raises:
        EditError: Si une dépendance circulaire existe.
    """

    graph = {task["id"]: [d for d in task["depends_on"]] for task in tasks}
    state: dict[str, int] = {}  # 1 = en cours, 2 = terminé

    def visit(node: str, path: list[str]) -> None:
        """Parcours en profondeur ; lève EditError sur un cycle."""

        if state.get(node) == 2 or node not in graph:
            return
        if state.get(node) == 1:
            raise EditError(f"dépendances circulaires : {' → '.join(path + [node])}.")
        state[node] = 1
        for dependency in graph[node]:
            visit(dependency, path + [node])
        state[node] = 2

    for node in graph:
        visit(node, [])


def parse_commands(text: str) -> dict[str, Any]:
    """Relit les commandes modifiées d'une tâche.

    Args:
        text: Texte modifié (format de ``format_commands``).

    Returns:
        ``current_plan`` : ``{"expected": ..., "commands": [...]}``.

    Raises:
        EditError: ``attendu:`` absent, ou aucune commande alors que la
            tâche n'est pas ``IMPOSSIBLE``.
    """

    blocks: list[list[str]] = [[]]
    for line in text.splitlines():
        if _SEPARATOR.match(line):
            blocks.append([])
        else:
            blocks[-1].append(line)

    header = [line for line in blocks[0] if line.strip() and not line.strip().startswith("#")]
    expected_line = next((line for line in header if line.strip().lower().startswith("attendu")), None)
    if expected_line is None:
        raise EditError("ligne « attendu: » introuvable avant le premier « --- ».")
    expected = expected_line.split(":", 1)[1].strip() if ":" in expected_line else ""
    commands = ["\n".join(block).strip("\n") for block in blocks[1:]]
    commands = [command for command in commands if command.strip()]
    if not commands and expected.upper() != "IMPOSSIBLE":
        raise EditError("aucune commande (écrire « attendu: IMPOSSIBLE » pour chercher un paquet).")
    return {"expected": expected or "IMPOSSIBLE", "commands": commands}


def parse_queries(text: str) -> list[str]:
    """Relit les requêtes de recherche de paquets.

    Args:
        text: Texte modifié (format de ``format_queries``).

    Returns:
        Requêtes, sans doublon, dans l'ordre.

    Raises:
        EditError: Si aucune requête ne reste.
    """

    queries: list[str] = []
    for line in text.splitlines():
        query = " ".join(line.split())
        if query and not query.startswith("#") and query.lower() not in (q.lower() for q in queries):
            queries.append(query)
    if not queries:
        raise EditError("aucune requête de recherche.")
    return queries


def parse_code(text: str, language: str) -> str:
    """Relit le code (ou la commande) modifié.

    Args:
        text: Code modifié.
        language: ``py`` (outil Python) ou ``sh`` (commande CLI).

    Returns:
        Code sans espaces de bord.

    Raises:
        EditError: Code vide, ou Python invalide (ligne de l'erreur indiquée).
    """

    code = text.strip("\n")
    if not code.strip():
        raise EditError("le code est vide.")
    if language == "py":
        try:
            ast.parse(code)
        except SyntaxError as exc:
            raise EditError(f"Python invalide, ligne {exc.lineno} : {exc.msg}.") from exc
        return code + "\n"
    return code.strip()


# ----------------------------------------------------------------------
# Construction des revues et application des modifications
# ----------------------------------------------------------------------


def build_review(
    review_id: str,
    node: str,
    update: dict[str, Any] | None,
    values: dict[str, Any],
    after: dict[str, Any],
    before: dict[str, Any] | None,
    branch: int,
) -> Review | None:
    """Construit la revue d'une étape, si elle est modifiable.

    Args:
        review_id: Identifiant à donner à la revue.
        node: Nœud qui vient de s'exécuter.
        update: Mise à jour renvoyée par le nœud.
        values: État complet après le nœud.
        after: Config du checkpoint créé après le nœud.
        before: Config du checkpoint d'avant le nœud.
        branch: Branche d'exécution courante.

    Returns:
        La revue, ou ``None`` si l'étape n'est pas modifiable.
    """

    update = update or {}
    if update.get("fatal_error"):
        return None
    common = {"id": review_id, "node": node, "branch": branch}

    if node in ("plan", "resolve_failure") and update.get("queue"):
        queue = update["queue"]
        title = "Planification" if node == "plan" else "Planification après réparation"
        return Review(kind="plan", title=title, text=format_plan(queue), config=after,
                      as_node=node, context={"original": queue,
                                             "completed": list((values.get("completed") or {}).keys())},
                      **common)

    if node == "prepare_task" and update.get("current_plan"):
        task_title = (values.get("current_task") or {}).get("title", "")
        return Review(kind="commands", title=f"Commandes : {task_title}",
                      text=format_commands(task_title, update["current_plan"]),
                      config=after, as_node=node, language="sh", **common)

    if node == "search_tools" and update.get("search_queries") and before:
        tool = update.get("current_tool") or {}
        # Repartir d'avant la recherche : prepare_task (IMPOSSIBLE) y renvoie.
        return Review(kind="search", title=f"Recherche de paquets : {tool.get('name', '?')}",
                      text=format_queries(tool, update["search_queries"]),
                      config=before, as_node="prepare_task", context={"tool": tool}, **common)

    mode = values.get("tool_mode") or "python"
    if node == "construct_code_for_package" and update.get("tool_code"):
        return _code_review(common, update["tool_code"], "py", after, node, values)
    if node == "verify_code_package" and update.get("tool_retry"):
        if mode == "python" and update.get("tool_code"):
            return _code_review(common, update["tool_code"], "py", after, node, values)
        if mode == "cli" and update.get("tool_command"):
            return _code_review(common, update["tool_command"], "sh", after, node, values)
    if node == "execute_code_for_package" and mode == "cli" and update.get("tool_command"):
        # Commande CLI générée puis exécutée : on la rejoue via verify_code_package.
        return _code_review(common, update["tool_command"], "sh", after, "verify_code_package", values)
    return None


def _code_review(
    common: dict[str, Any],
    code: str,
    language: str,
    after: dict[str, Any],
    as_node: str,
    values: dict[str, Any],
) -> Review:
    """Construit la revue d'un code d'outil (Python) ou d'une commande CLI.

    Args:
        common: Champs ``id``, ``node`` et ``branch``.
        code: Code ou commande générés.
        language: ``py`` ou ``sh``.
        after: Checkpoint après le nœud.
        as_node: Nœud au nom duquel appliquer la modification.
        values: État après le nœud.

    Returns:
        Revue de type ``code``.
    """

    name = (values.get("current_tool") or {}).get("name", "outil")
    title = f"Code de l'outil {name}" if language == "py" else f"Commande de test de {name}"
    return Review(kind="code", title=title, text=code, config=after, as_node=as_node,
                  language=language, preview=code, **common)


def parse_edit(review: Review, text: str) -> dict[str, Any]:
    """Transforme le texte modifié en mise à jour de l'état du graphe.

    Args:
        review: Revue modifiée.
        text: Texte renvoyé par l'utilisateur.

    Returns:
        Valeurs à appliquer avec ``graph.update_state`` (au nom de
        ``review.as_node``).

    Raises:
        EditError: Si le texte est invalide.
    """

    if review.kind == "plan":
        tasks = parse_plan(text, review.context.get("original") or [], review.context.get("completed"))
        return {"queue": tasks, "current_task": None, "fatal_error": None}
    if review.kind == "commands":
        return {"current_plan": parse_commands(text), "fatal_error": None}
    if review.kind == "search":
        return {"search_override": {"queries": parse_queries(text), "tool_spec": review.context.get("tool")},
                "fatal_error": None}
    if review.kind == "code":
        code = parse_code(text, review.language)
        if review.language == "py":
            return {"tool_code": code, "tool_command": None, "fatal_error": None}
        return {"tool_command": code, "tool_retry": True, "tool_success": False, "fatal_error": None}
    raise EditError(f"type de revue inconnu : {review.kind}")


# ----------------------------------------------------------------------
# Boîte aux lettres serveur ↔ exécution du graphe
# ----------------------------------------------------------------------


class RunControl:
    """Échanges entre un client et l'exécution du graphe.

    Une boîte aux lettres par client (session) : les revues de toutes ses
    demandes restent connues, si bien qu'une étape déjà passée peut être
    modifiée à tout moment, y compris après la fin de la demande.

    Le thread réseau du serveur y dépose les réponses du client (revue
    terminée, modification, annulation) ; le thread du graphe y enregistre
    les revues et y lit les modifications entre deux nœuds, sans jamais
    attendre (sauf à la fin, tant qu'une revue est ouverte).

    Attributes:
        wait_timeout: Durée maximale (s) d'attente d'une revue ouverte à la
            fin du graphe.
    """

    def __init__(self, wait_timeout: float = 1800.0) -> None:
        """Crée une boîte aux lettres vide.

        Args:
            wait_timeout: Attente maximale, en secondes, à la fin du graphe.
        """

        self.wait_timeout = wait_timeout
        self._cond = threading.Condition()
        self._reviews: dict[str, Review] = {}
        self._open: set[str] = set()
        self._edits: list[tuple[str, str]] = []
        self._counter = 0
        self._closed = False

    def new_id(self) -> str:
        """Retourne un nouvel identifiant de revue.

        Returns:
            Identifiant ``r<n>``.
        """

        with self._cond:
            self._counter += 1
            return f"r{self._counter}"

    def register(self, review: Review) -> None:
        """Enregistre une revue ouverte (le client va l'afficher).

        Args:
            review: Revue envoyée au client.
        """

        with self._cond:
            if self._closed:
                return
            self._reviews[review.id] = review
            self._open.add(review.id)
        logger.debug("Revue ouverte %s (%s, nœud %s, branche %d)",
                     review.id, review.kind, review.node, review.branch)

    def get(self, review_id: str) -> Review | None:
        """Retourne une revue connue de la session (ouverte ou non).

        Args:
            review_id: Identifiant de la revue.

        Returns:
            La revue, ou ``None`` si elle est inconnue.
        """

        with self._cond:
            return self._reviews.get(review_id)

    def done(self, review_id: str) -> None:
        """Le client a laissé passer la revue sans modification.

        Args:
            review_id: Revue concernée.
        """

        with self._cond:
            self._open.discard(review_id)
            self._cond.notify_all()
        logger.debug("Revue %s fermée sans modification", review_id)

    def submit(self, review_id: str, text: str) -> bool:
        """Dépose une modification du client.

        Args:
            review_id: Revue modifiée.
            text: Texte modifié.

        Returns:
            Faux si la revue est inconnue.
        """

        with self._cond:
            if review_id not in self._reviews:
                return False
            self._edits.append((review_id, text))
            self._cond.notify_all()
        logger.info("Modification reçue pour la revue %s", review_id)
        return True

    def close_all(self) -> None:
        """Ferme toutes les revues ouvertes (client parti, ou embranchement)."""

        with self._cond:
            if self._open:
                logger.debug("Revues fermées : %s", sorted(self._open))
            self._open.clear()
            self._cond.notify_all()

    def shutdown(self) -> None:
        """Le client s'est déconnecté : plus aucune revue ni attente."""

        with self._cond:
            self._closed = True
            self._open.clear()
            self._edits.clear()
            self._cond.notify_all()

    def reopen(self, review_id: str) -> None:
        """Garde une revue ouverte après une modification refusée.

        Args:
            review_id: Revue concernée (le client peut corriger son texte).
        """

        with self._cond:
            if review_id in self._reviews and not self._closed:
                self._open.add(review_id)

    def poll(self) -> tuple[Review, str] | None:
        """Retire la plus ancienne modification en attente, sans bloquer.

        Returns:
            ``(revue, texte)`` ou ``None``.
        """

        with self._cond:
            return self._pop()

    def wait(self) -> tuple[Review, str] | None:
        """Attend une modification tant qu'une revue est ouverte.

        Appelé à la fin du graphe : la demande ne se termine pas tant que
        l'utilisateur lit ou modifie une étape.

        Returns:
            ``(revue, texte)``, ou ``None`` quand plus aucune revue n'est
            ouverte (ou après ``wait_timeout``).
        """

        deadline = time.monotonic() + self.wait_timeout
        with self._cond:
            if self._open:
                logger.info("Fin du graphe : attente du client (revue(s) %s)", sorted(self._open))
            while True:
                item = self._pop()
                if item is not None or not self._open:
                    return item
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning("Attente du client trop longue : revues %s abandonnées",
                                   sorted(self._open))
                    self._open.clear()
                    return None
                self._cond.wait(min(remaining, 1.0))

    def _pop(self) -> tuple[Review, str] | None:
        """Retire la première modification (verrou déjà pris).

        Returns:
            ``(revue, texte)`` ou ``None``.
        """

        if not self._edits:
            return None
        review_id, text = self._edits.pop(0)
        self._open.discard(review_id)
        return self._reviews[review_id], text
