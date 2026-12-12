"""Résumés lisibles des étapes du graphe, envoyés au client utilisateur.

Chaque mise à jour d'un nœud LangGraph (``stream_mode="updates"``) est
transformée en un petit dictionnaire JSON-sérialisable : le client affiche
ainsi le déroulement (plan, commandes, résultats, évaluations) sans recevoir
tout le détail de debug, qui reste sur le serveur.
"""

import re
from typing import Any

from .execution import compact

# Dernière ligne d'exception Python : « ModuleNotFoundError: No module named 'x' ».
_EXCEPTION_LINE = re.compile(r"^(?:[\w.]+\.)?(\w+(?:Error|Exception|Exit|Interrupt))\s*:?\s*(.*)$")

# Message d'erreur affiché par un outil qui intercepte l'exception : « Error: ... ».
_ERROR_LINE = re.compile(r"^\[?(?:error|erreur|exception|failed|échec)\]?\s*[:!-]\s*(.+)$", re.IGNORECASE)

# Cause reconnue d'après le texte du message (quand le type d'exception manque).
_MESSAGE_HINTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"unexpected keyword argument|positional argument|required positional|"
                r"missing \d+ required|takes \d+ .*given", re.I),
     "le code appelle une fonction du paquet avec de mauvais arguments"),
    (re.compile(r"no module named|cannot import name", re.I),
     "un module Python requis n'est pas installé ou n'existe pas"),
    (re.compile(r"has no attribute|is not callable", re.I),
     "le code utilise une fonction ou un attribut qui n'existe pas dans le paquet"),
    (re.compile(r"no such file|not found: '|does not exist", re.I),
     "un fichier attendu est introuvable"),
    (re.compile(r"permission denied", re.I), "accès refusé à un fichier ou dossier"),
    (re.compile(r"\b(?:403|404|429|500|502|503)\b|http error|client error|server error", re.I),
     "le site distant a renvoyé une erreur HTTP"),
    (re.compile(r"connection|timed? ?out|name resolution|max retries", re.I),
     "erreur réseau ou site injoignable"),
    (re.compile(r"api[_ ]?key|unauthori[sz]ed|forbidden|token", re.I),
     "le service demande une clé d'API ou une authentification"),
]

# Explication courte, pour l'utilisateur, des exceptions les plus fréquentes.
_EXCEPTION_HINTS: dict[str, str] = {
    "ModuleNotFoundError": "un module Python requis n'est pas installé",
    "ImportError": "un import du paquet échoue",
    "SyntaxError": "le code généré n'est pas du Python valide",
    "IndentationError": "le code généré est mal indenté",
    "NameError": "le code utilise un nom non défini",
    "AttributeError": "le code appelle une fonction ou un attribut qui n'existe pas dans le paquet",
    "TypeError": "une fonction est appelée avec de mauvais arguments",
    "ValueError": "une valeur passée à l'outil est invalide",
    "KeyError": "une clé attendue est absente des données",
    "IndexError": "l'outil a lu un élément qui n'existe pas (liste trop courte)",
    "FileNotFoundError": "un fichier attendu est introuvable",
    "PermissionError": "accès refusé à un fichier ou dossier",
    "ConnectionError": "erreur réseau",
    "HTTPError": "le site distant a renvoyé une erreur HTTP",
    "Timeout": "le site distant ne répond pas",
    "TimeoutError": "délai dépassé",
    "JSONDecodeError": "la réponse reçue n'est pas du JSON valide",
    "UnicodeDecodeError": "problème d'encodage du texte",
}

# Libellés affichés pour chaque nœud du graphe.
NODE_LABELS: dict[str, str] = {
    "inspect_environment": "Inspection de l'environnement",
    "plan": "Planification",
    "select_task": "Sélection de la tâche",
    "find_installed_packages": "Paquets déjà installés",
    "prepare_task": "Préparation de la tâche",
    "search_tools": "Recherche d'outils",
    "analysis_package": "Analyse du paquet",
    "record_eligible_package": "Éligibilité du paquet",
    "install_package": "Installation du paquet",
    "construct_code_for_package": "Génération de l'outil",
    "execute_code_for_package": "Test de l'outil",
    "verify_code_package": "Vérification de l'outil",
    "register_tools": "Enregistrement de l'outil",
    "execute_commands": "Exécution des commandes",
    "evaluate": "Évaluation",
    "record_success": "Tâche réussie",
    "resolve_failure": "Résolution de l'échec",
    "finish": "Fin",
}


def _package_url(package: Any) -> str:
    """Retourne l'URL d'un paquet candidat (objet Pydantic ou dict).

    Args:
        package: Paquet candidat.

    Returns:
        URL du paquet, ou sa représentation texte.
    """

    if isinstance(package, dict):
        return str(package.get("url", package))
    return str(getattr(package, "url", package))


def _executions(update: dict[str, Any], limit: int = 800) -> list[dict[str, Any]]:
    """Extrait les résultats de commandes d'une mise à jour, tronqués.

    Args:
        update: Mise à jour du nœud.
        limit: Nombre maximal de caractères pour stdout/stderr.

    Returns:
        Liste de ``{command, ok, returncode, stdout, stderr}``.
    """

    def clip(text: str) -> str:
        """Tronque une sortie à ``limit`` caractères et 15 lignes."""

        lines = compact(text or "", limit).splitlines()
        if len(lines) > 15:
            lines = lines[:15] + [f"… ({len(lines) - 15} ligne(s) de plus dans le log serveur)"]
        return "\n".join(lines)

    results = []
    for item in update.get("execution") or []:
        results.append({
            "command": item.get("command", ""),
            "ok": bool(item.get("ok")),
            "returncode": item.get("returncode"),
            "stdout": clip(item.get("stdout")),
            "stderr": clip(item.get("stderr")),
        })
    return results


def summarize_test(execution: dict[str, Any]) -> str:
    """Résume, pour l'utilisateur, le résultat d'un test d'outil.

    Le détail (stdout/stderr complets) reste dans le log DEBUG du serveur ;
    l'utilisateur voit seulement la cause probable de l'échec.

    Args:
        execution: Résultat de ``run_command`` (``ok``, ``returncode``,
            ``stdout``, ``stderr``, ``produced_files`` éventuel).

    Returns:
        Une phrase courte : succès, ou cause de l'échec.
    """

    code = execution.get("returncode")
    stdout = (execution.get("stdout") or "").strip()
    stderr = (execution.get("stderr") or "").strip()

    if execution.get("ok"):
        produced = execution.get("produced_files") or []
        if produced:
            shown = ", ".join(produced[:3])
            more = f" et {len(produced) - 3} autre(s)" if len(produced) > 3 else ""
            return f"Test réussi : {len(produced)} fichier(s) produit(s) — {shown}{more}."
        if not stdout:
            return "Le test s'exécute mais l'outil n'affiche aucun résultat."
        first = stdout.splitlines()[0]
        return f"Test réussi : {first[:150]}{'…' if len(first) > 150 else ''}"

    if code in (-2, 124, 137) or "Timeout après" in stderr:
        return "Échec : l'outil a dépassé le délai autorisé."
    if code == 127 or "command not found" in stderr:
        return "Échec : la commande testée n'existe pas (programme non installé ?)."

    name, message = _find_error(stderr) or _find_error(stdout) or ("", "")
    if name or message:
        hint = _EXCEPTION_HINTS.get(name)
        if hint is None and name:
            hint = next((h for k, h in _EXCEPTION_HINTS.items() if k in name), None)
        if hint is None:
            hint = next((h for pattern, h in _MESSAGE_HINTS if pattern.search(message)), None)
        detail = message.strip()
        detail = f" ({detail[:120]}{'…' if len(detail) > 120 else ''})" if detail else ""
        if hint:
            return f"Échec : {hint}{detail}."
        if name:
            return f"Échec : l'outil a levé une erreur {name}{detail}."
        return f"Échec : l'outil signale une erreur{detail}."

    if code == 2 and ("usage:" in stderr or "error:" in stderr):
        return "Échec : les arguments de test ne correspondent pas à ceux attendus par l'outil."
    return f"Échec : l'outil s'est arrêté avec le code {code}."


def _find_error(text: str) -> tuple[str, str] | None:
    """Cherche la dernière ligne d'erreur d'une sortie de commande.

    Args:
        text: stdout ou stderr.

    Returns:
        ``(type d'exception, message)`` — type vide pour une ligne
        ``Error: ...`` — ou ``None`` si aucune erreur n'est reconnue.
    """

    for line in reversed(text.splitlines()):
        line = line.strip()
        match = _EXCEPTION_LINE.match(line)
        if match:
            return match.group(1), match.group(2)
        match = _ERROR_LINE.match(line)
        if match:
            inner = _EXCEPTION_LINE.match(match.group(1).strip())
            return (inner.group(1), inner.group(2)) if inner else ("", match.group(1))
    return None


def describe_update(node: str, update: dict[str, Any] | None) -> dict[str, Any]:
    """Construit l'événement ``node`` envoyé au client pour une étape du graphe.

    Args:
        node: Nom du nœud LangGraph.
        update: Mise à jour d'état renvoyée par le nœud (peut être ``None``).

    Returns:
        Dictionnaire ``{type, node, label, lines, executions}`` où ``lines``
        sont des phrases courtes à afficher et ``executions`` les commandes
        exécutées avec leurs sorties.
    """

    update = update or {}
    lines: list[str] = []
    executions: list[dict[str, Any]] = []

    if node == "plan":
        for task in update.get("queue") or []:
            deps = task.get("depends_on") or []
            suffix = f" (après {', '.join(deps)})" if deps else ""
            lines.append(f"• {task.get('title')}{suffix}")
    elif node == "select_task":
        task = update.get("current_task")
        lines.append(f"Tâche : {task.get('title')}" if task else "Plus aucune tâche à traiter.")
    elif node == "find_installed_packages":
        names = [hint.get("name") for hint in update.get("package_hints") or []]
        lines.append(f"Utilisables : {', '.join(names)}" if names else "Aucun paquet installé adapté.")
    elif node == "prepare_task":
        plan = update.get("current_plan") or {}
        lines.append(f"Attendu : {plan.get('expected')}")
        lines.extend(f"$ {command}" for command in plan.get("commands") or [])
    elif node == "search_tools":
        tool = update.get("current_tool") or {}
        lines.append(f"Outil recherché : {tool.get('name', '?')} — {tool.get('description', '')}")
        lines.extend(f"Requête : {query}" for query in update.get("search_queries") or [])
        lines.extend(f"Candidat : {_package_url(p)}" for p in update.get("current_packages") or [])
    elif node == "analysis_package":
        packages = update.get("current_packages") or []
        if packages:
            lines.append(f"Paquet analysé : {_package_url(packages[0])}")
    elif node == "record_eligible_package":
        lines.append("Paquet éligible." if update.get("eligible_package") else "Paquet rejeté.")
    elif node == "install_package":
        if update.get("installed_package"):
            lines.append(f"Paquet installé (mode {update.get('tool_mode')}).")
        else:
            lines.append("Échec de l'installation.")
    elif node == "construct_code_for_package":
        code = update.get("tool_code") or ""
        lines.append(f"Outil Python généré ({len(code.splitlines())} lignes).")
    elif node == "execute_code_for_package":
        # Test d'outil : la commande et un résumé, pas l'erreur brute.
        tests = update.get("execution") or []
        if tests:
            lines.append(f"$ {tests[-1].get('command', '')}")
            lines.append(summarize_test(tests[-1]))
    elif node == "execute_commands":
        executions = _executions(update)
    elif node == "verify_code_package":
        success = update.get("tool_success")
        if success:
            lines.append("Outil validé.")
        elif update.get("tool_retry"):
            lines.append("Outil à corriger, nouvelle tentative.")
        else:
            lines.append("Outil refusé.")
    elif node == "evaluate":
        evaluation = update.get("evaluation") or {}
        verdict = "succès" if evaluation.get("success") else "échec"
        lines.append(f"Verdict : {verdict} — {evaluation.get('reason', '')}")
    elif node == "resolve_failure":
        resolution = update.get("resolution_plan") or {}
        lines.append(f"Résolvable : {resolution.get('resolvable')} — {resolution.get('reason', '')}")
        lines.extend(f"• Réparation : {t.get('title')}" for t in resolution.get("tasks") or [])
    elif node == "finish":
        lines.append("Succès." if update.get("final_success") else "Échec.")

    if update.get("fatal_error"):
        lines.append(f"Erreur : {update['fatal_error']}")

    return {
        "type": "node",
        "node": node,
        "label": NODE_LABELS.get(node, node),
        "lines": lines,
        "executions": executions,
    }


def describe_result(code: int, state: dict[str, Any]) -> dict[str, Any]:
    """Construit l'événement final ``result`` avec les résultats des tâches.

    Args:
        code: Code de retour de l'exécution (0 = succès).
        state: État final du graphe.

    Returns:
        Dictionnaire ``{type, code, success, error, tasks}`` où ``tasks``
        contient, pour chaque tâche réussie, son titre, l'évaluation et la
        dernière commande exécutée avec sa sortie.
    """

    tasks = []
    for task_id, done in (state.get("completed") or {}).items():
        execution = _executions({"execution": done.get("execution") or []}, limit=2000)
        tasks.append({
            "id": task_id,
            "title": (done.get("task") or {}).get("title", task_id),
            "reason": (done.get("evaluation") or {}).get("reason", ""),
            "executions": execution,
        })
    return {
        "type": "result",
        "code": code,
        "success": code == 0,
        "error": state.get("fatal_error"),
        "tasks": tasks,
    }
