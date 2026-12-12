"""Client utilisateur : dialogue avec l'agent lancé par ``server.py``.

Le client envoie les demandes et affiche le déroulement de l'agent : plan,
tâches, commandes exécutées avec leurs sorties, évaluations et résultat
final. Le debug complet reste dans le terminal du serveur.

Les étapes affichées sont numérotées (``[3] ▸ Préparation de la tâche ✎``) ;
celles marquées ``✎`` restent modifiables à tout moment : touche ``m`` pendant
l'exécution, ``/m N`` à l'invite une fois la demande terminée (l'agent repart
alors de l'étape ``N``).

Interaction : après une étape modifiable (planification, commandes d'une
tâche, code généré, requêtes de recherche de paquets), l'utilisateur dispose
de quelques secondes (``--delay``, 5 par défaut) pour appuyer sur ``m`` et
modifier le texte de l'étape dans son éditeur (``$VISUAL``, ``$EDITOR`` ou
``nano``). Le compte à rebours et l'affichage des étapes suivantes sont alors
mis en pause, mais **l'agent continue** côté serveur. Si la modification est
acceptée, l'agent repart de l'étape modifiée et les étapes affichées en
attente (devenues obsolètes) sont ignorées.

Lancement :
    python client.py                 # mode conversation
    python client.py "ma demande"    # une seule demande puis sortie
"""

import argparse
import logging
import os
import queue
import select
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from .protocol import DEFAULT_HOST, DEFAULT_PORT, encode, read_messages

try:  # Absents sous Windows : l'interaction est alors désactivée.
    import termios
    import tty
except ImportError:  # pragma: no cover
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

logger = logging.getLogger("agent_client")

HELP = """Commandes :
  /aide                 cette aide
  /verbose              affiche/masque les logs INFO du serveur
  /etapes               liste les étapes numérotées (✎ = modifiable)
  /m <N>                modifie l'étape N et relance l'agent depuis elle
  /reprendre <id>       reprend l'exécution depuis un checkpoint
  /quitter              quitte le client (aussi Ctrl+D)
Toute autre saisie est envoyée à l'agent comme demande.
Pendant une demande : [m] modifier une étape déjà passée (son numéro est
demandé ; Entrée = l'étape qui vient de s'afficher)."""

#: Message interne : la connexion au serveur est fermée.
CLOSED: dict[str, Any] = {"type": "__closed__"}

#: Nombre maximal de lignes de code affichées avant le compte à rebours.
PREVIEW_LINES = 40


class Style:
    """Codes ANSI, désactivés si la sortie n'est pas un terminal."""

    enabled = sys.stdout.isatty()

    @classmethod
    def wrap(cls, text: str, code: str) -> str:
        """Colore un texte.

        Args:
            text: Texte à colorer.
            code: Code ANSI (ex. ``"1;36"``).

        Returns:
            Texte coloré, ou inchangé hors terminal.
        """

        return f"\033[{code}m{text}\033[0m" if cls.enabled else text


def setup_client_logging(log_dir: Path) -> Path:
    """Écrit tous les messages échangés dans un fichier de log DEBUG.

    Args:
        log_dir: Répertoire des logs du client.

    Returns:
        Chemin du fichier de log.
    """

    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"client_{datetime.now():%Y%m%d_%H%M%S}.log"
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    return log_file


def indent(text: str, prefix: str = "      ") -> str:
    """Indente chaque ligne d'un texte.

    Args:
        text: Texte multi-ligne.
        prefix: Préfixe ajouté à chaque ligne.

    Returns:
        Texte indenté.
    """

    return "\n".join(prefix + line for line in text.rstrip().splitlines())


def show_executions(executions: list[dict[str, Any]]) -> None:
    """Affiche les commandes exécutées et leurs sorties.

    Args:
        executions: Résultats ``{command, ok, returncode, stdout, stderr}``.
    """

    for item in executions:
        mark = Style.wrap("✔", "32") if item.get("ok") else Style.wrap(f"✖ ({item.get('returncode')})", "31")
        print(f"    {mark} {Style.wrap('$ ' + item.get('command', ''), '1')}")
        if item.get("stdout"):
            print(indent(item["stdout"]))
        if item.get("stderr") and not item.get("ok"):
            print(Style.wrap(indent(item["stderr"]), "31"))


class Steps:
    """Étapes affichées pendant la session, numérotées à partir de 1.

    Le numéro permet de désigner une étape déjà passée pour la modifier
    (``/m N``), y compris après la fin de la demande.
    """

    def __init__(self) -> None:
        """Crée une liste vide."""

        self.items: list[dict[str, Any]] = []

    def add(self, event: dict[str, Any]) -> int:
        """Enregistre une étape affichée.

        Args:
            event: Événement ``node``.

        Returns:
            Numéro de l'étape.
        """

        self.items.append(event)
        return len(self.items)

    def review(self, number: int) -> dict[str, Any] | None:
        """Retourne la revue (texte modifiable) de l'étape ``number``.

        Args:
            number: Numéro affiché.

        Returns:
            La revue, ou ``None`` si l'étape n'existe pas ou n'est pas modifiable.
        """

        if 1 <= number <= len(self.items):
            return self.items[number - 1].get("review")
        return None

    def number_of(self, review_id: str) -> int | None:
        """Numéro de l'étape qui porte une revue.

        Args:
            review_id: Identifiant de la revue.

        Returns:
            Numéro affiché, ou ``None``.
        """

        for number, event in enumerate(self.items, 1):
            if (event.get("review") or {}).get("id") == review_id:
                return number
        return None

    def editable(self) -> list[int]:
        """Numéros des étapes modifiables.

        Returns:
            Numéros, dans l'ordre.
        """

        return [i for i, event in enumerate(self.items, 1) if event.get("review")]

    def show(self, only_editable: bool = False, last: int | None = None) -> None:
        """Affiche la liste des étapes.

        Args:
            only_editable: N'affiche que les étapes modifiables.
            last: N'affiche que les ``last`` dernières étapes retenues.
        """

        if not self.items:
            print("Aucune étape pour l'instant.")
            return
        shown = [(n, e) for n, e in enumerate(self.items, 1) if e.get("review") or not only_editable]
        if last is not None and len(shown) > last:
            print(Style.wrap(f"  … {len(shown) - last} étape(s) plus ancienne(s) : voir /etapes", "2"))
            shown = shown[-last:]
        for number, event in shown:
            review = event.get("review")
            title = review["title"] if review else event.get("label")
            mark = Style.wrap(" ✎", "35") if review else ""
            print(f"  {Style.wrap(f'[{number}]', '1')} {title}{mark}")


def show_event(event: dict[str, Any], verbose: bool, steps: Steps | None = None) -> None:
    """Affiche un événement reçu du serveur.

    Args:
        event: Message du serveur.
        verbose: Affiche aussi les logs INFO du serveur.
        steps: Registre des étapes (numérotation), ou ``None``.
    """

    kind = event.get("type")
    if kind == "log":
        # Les logs (warnings SearXNG, etc.) relèvent du debug : terminal du
        # serveur ; le client ne les montre qu'en mode verbeux.
        if verbose:
            color = "33" if event.get("level") == "WARNING" else ("31" if event.get("level") != "INFO" else "2")
            print(Style.wrap(f"    [{event.get('level')}] {event.get('message')}", color))
    elif kind == "node":
        number = f"[{steps.add(event)}] " if steps is not None else ""
        mark = Style.wrap(" ✎", "35") if event.get("review") else ""
        print(Style.wrap(f"{number}▸ {event.get('label')}", "1;36") + mark)
        for line in event.get("lines") or []:
            print(f"    {line}")
        show_executions(event.get("executions") or [])
    elif kind == "accepted":
        print(Style.wrap("Demande acceptée, l'agent travaille…", "2"))
    elif kind == "busy":
        print(Style.wrap(event.get("message", "Serveur occupé…"), "33"))
    elif kind == "result":
        show_result(event)
    elif kind == "error":
        print(Style.wrap(f"ERREUR : {event.get('message')}", "1;31"))


def show_result(event: dict[str, Any]) -> None:
    """Affiche le résultat final d'une demande.

    Args:
        event: Message ``result``.
    """

    print()
    if event.get("success"):
        print(Style.wrap("═══ SUCCÈS ═══", "1;32"))
    else:
        print(Style.wrap("═══ ÉCHEC ═══", "1;31"))
        if event.get("error"):
            print(f"  {event['error']}")
    for task in event.get("tasks") or []:
        print(Style.wrap(f"  ✔ {task.get('title')}", "32"))
        if task.get("reason"):
            print(Style.wrap(f"    {task['reason']}", "2"))
        show_executions((task.get("executions") or [])[-1:])
    print()




class Connection:
    """Connexion au serveur : un thread lit les messages et les met en file.

    Le thread principal peut ainsi attendre une touche (compte à rebours)
    ou laisser l'utilisateur dans son éditeur pendant que les messages du
    serveur continuent d'arriver.
    """

    def __init__(self, sock: socket.socket) -> None:
        """Démarre la lecture des messages.

        Args:
            sock: Socket connectée au serveur.
        """

        self.sock = sock
        self.messages: queue.Queue[dict[str, Any]] = queue.Queue()
        self._reader = threading.Thread(target=self._read, name="lecture-serveur", daemon=True)
        self._reader.start()

    def _read(self) -> None:
        """Lit les messages jusqu'à la fermeture de la socket."""

        try:
            for message in read_messages(self.sock):
                logger.debug("← %s", message)
                self.messages.put(message)
        except (OSError, ValueError) as exc:
            logger.debug("Lecture interrompue : %s", exc)
        self.messages.put(CLOSED)

    def get(self, timeout: float | None = None) -> dict[str, Any] | None:
        """Retourne le prochain message.

        Args:
            timeout: Attente maximale (``None`` = bloquant, ``0`` = immédiat).

        Returns:
            Le message, ``CLOSED`` si la connexion est fermée, ou ``None`` si
            rien n'est arrivé avant ``timeout``.
        """

        try:
            if timeout == 0:
                return self.messages.get_nowait()
            return self.messages.get(timeout=timeout)
        except queue.Empty:
            return None

    def send(self, message: dict[str, Any]) -> None:
        """Envoie un message au serveur et le journalise.

        Args:
            message: Message à envoyer.
        """

        logger.debug("→ %s", message)
        self.sock.sendall(encode(message))


def find_editor(preferred: str | None) -> list[str] | None:
    """Choisit l'éditeur de texte utilisé pour modifier une étape.

    Args:
        preferred: Éditeur demandé (``--editor``), prioritaire.

    Returns:
        Commande de l'éditeur (liste d'arguments), ou ``None`` si aucun.
    """

    for candidate in (preferred, os.getenv("VISUAL"), os.getenv("EDITOR"), "nano", "vim", "vi"):
        if candidate:
            command = shlex.split(candidate)
            if command and shutil.which(command[0]):
                return command
    return None


class Reviewer:
    """Propose à l'utilisateur de modifier les étapes modifiables.

    Attributes:
        conn: Connexion au serveur.
        delay: Secondes laissées pour appuyer sur ``m``.
        editor: Commande de l'éditeur (``None`` : saisie dans le terminal).
    """

    def __init__(self, conn: Connection, delay: float, editor: list[str] | None, steps: Steps) -> None:
        """Prépare l'interaction.

        Args:
            conn: Connexion au serveur.
            delay: Délai d'interaction par étape, en secondes.
            editor: Commande de l'éditeur.
            steps: Registre des étapes numérotées.
        """

        self.conn = conn
        self.delay = delay
        self.editor = editor
        self.steps = steps

    def handle(self, review: dict[str, Any], backlog: deque, branch: int, verbose: bool) -> int:
        """Propose la modification d'une étape, puis l'envoie au serveur.

        Args:
            review: Revue reçue (``id``, ``kind``, ``title``, ``text``…).
            backlog: Messages reçus mais pas encore affichés (complétée ici).
            branch: Branche d'exécution affichée.
            verbose: Affiche aussi les logs du serveur.

        Returns:
            Branche d'exécution à afficher ensuite (nouvelle si la
            modification a été appliquée).
        """

        if review.get("preview"):
            show_preview(review["preview"])
        action = self.countdown(review, backlog, branch, verbose)
        logger.debug("Revue %s : %s", review["id"], action)
        if action != "edit":
            self.conn.send({"type": "review_done", "review_id": review["id"]})
            return branch
        target = self.ask_step(self.steps.number_of(review["id"]))
        if target is None or target["id"] != review["id"]:
            # L'étape proposée n'est pas modifiée : le serveur ne l'attend plus.
            self.conn.send({"type": "review_done", "review_id": review["id"]})
        if target is None:
            return branch
        return self.edit(target, backlog, branch, running=True)

    def ask_step(self, default: int | None = None) -> dict[str, Any] | None:
        """Demande le numéro de l'étape à modifier.

        Args:
            default: Numéro proposé (Entrée vide) ; défaut : dernière étape modifiable.

        Returns:
            La revue de l'étape choisie, ou ``None`` (annulation, numéro invalide).
        """

        editable = self.steps.editable()
        if not editable:
            print(Style.wrap("Aucune étape modifiable pour l'instant.", "33"))
            return None
        default = default if default in editable else editable[-1]
        self.steps.show(only_editable=True, last=15)
        try:
            answer = input(Style.wrap(f"Étape à modifier [{default}] (Entrée = {default}, "
                                      f"« a » = annuler) : ", "1;35")).strip()
        except EOFError:
            return None
        if answer.lower() in ("a", "annuler", "q"):
            return None
        if answer and not answer.isdigit():
            print(Style.wrap("Numéro invalide.", "31"))
            return None
        return self.step_review(int(answer) if answer else default)

    def step_review(self, number: int) -> dict[str, Any] | None:
        """Revue de l'étape ``number``, avec un message si elle n'est pas modifiable.

        Args:
            number: Numéro de l'étape.

        Returns:
            La revue, ou ``None``.
        """

        review = self.steps.review(number)
        if review is None:
            print(Style.wrap(f"L'étape {number} n'est pas modifiable (modifiables : "
                             f"{', '.join(map(str, self.steps.editable())) or 'aucune'}).", "31"))
        return review

    def choose(self, backlog: deque, branch: int, running: bool, number: int | None = None) -> int:
        """Fait choisir une étape déjà passée, puis la fait modifier.

        Args:
            backlog: Messages en attente d'affichage.
            branch: Branche affichée.
            running: Vrai si une demande est en cours.
            number: Numéro de l'étape (demandé à l'utilisateur si ``None``).

        Returns:
            Branche à afficher ensuite (nouvelle si la modification est appliquée).
        """

        review = self.ask_step() if number is None else self.step_review(number)
        if review is None:
            return branch
        return self.edit(review, backlog, branch, running)

    def edit(self, review: dict[str, Any], backlog: deque, branch: int, running: bool) -> int:
        """Ouvre une étape dans l'éditeur et envoie la modification au serveur.

        Args:
            review: Revue de l'étape.
            backlog: Messages en attente d'affichage (complétée ici).
            branch: Branche affichée.
            running: Vrai si une demande est en cours (sinon l'agent est relancé
                depuis l'étape modifiée).

        Returns:
            Branche à afficher ensuite (nouvelle si la modification est appliquée).
        """

        if running:
            print(Style.wrap(f"⏸  Affichage en pause : modification de « {review['title']} » "
                             f"(l'agent continue en arrière-plan).", "1;33"))
        else:
            print(Style.wrap(f"Modification de « {review['title']} » : l'agent repartira de cette étape.",
                             "1;33"))
        text = review["text"]
        while True:
            edited = self.edit_text(text, review.get("language") or "txt")
            if edited is None or edited.strip() == text.strip():
                self.conn.send({"type": "edit_cancel", "review_id": review["id"]})
                print(Style.wrap("Aucune modification : l'affichage reprend.", "2"))
                return branch
            self.conn.send({"type": "edit", "review_id": review["id"], "text": edited})
            print(Style.wrap("Modification envoyée, en attente du serveur (fin de l'étape en cours)…", "2"))
            answer = self.wait_answer(review["id"], backlog)
            if answer is None:
                print(Style.wrap("La demande s'est terminée avant la prise en compte de la modification.", "33"))
                return branch
            if answer["type"] == "edit_applied":
                new_branch = int(answer.get("branch") or branch + 1)
                dropped = [e for e in backlog if e.get("branch", new_branch) < new_branch]
                for event in dropped:
                    backlog.remove(event)
                logger.debug("%d événement(s) obsolète(s) ignoré(s)", len(dropped))
                print(Style.wrap(f"↺  Modification appliquée : l'agent repart de « {answer.get('label')} »"
                                 f" ({len(dropped)} étape(s) obsolète(s) ignorée(s)).", "1;32"))
                return new_branch
            print(Style.wrap(f"Modification refusée : {answer.get('message')}", "1;31"))
            if not ask_yes_no("Corriger le texte ?"):
                self.conn.send({"type": "edit_cancel", "review_id": review["id"]})
                return branch
            text = edited

    def countdown(self, review: dict[str, Any], backlog: deque, branch: int, verbose: bool) -> str:
        """Compte à rebours pendant lequel l'utilisateur peut choisir de modifier.

        Les étapes ordinaires qui arrivent pendant le compte à rebours sont
        affichées au-dessus ; une autre étape modifiable (ou la fin) est mise
        de côté dans ``backlog`` et arrête l'affichage jusqu'à la fin du
        compte à rebours.

        Args:
            review: Revue concernée.
            backlog: Messages en attente d'affichage.
            branch: Branche affichée (les messages plus anciens sont ignorés).
            verbose: Affiche aussi les logs du serveur.

        Returns:
            ``"edit"`` (touche ``m``/``e``), ``"skip"`` (Entrée) ou ``"timeout"``.
        """

        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)
        hold = bool(backlog)
        drawn = False
        result = "timeout"
        try:
            tty.setcbreak(fd)
            termios.tcflush(fd, termios.TCIFLUSH)  # Touches tapées avant l'étape : ignorées.
            end = time.monotonic() + self.delay
            while True:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    break
                if not drawn:
                    drawn = True
                    self._prompt(review)
                ready, _, _ = select.select([fd], [], [], 0.1)
                if ready:
                    key = os.read(fd, 1)
                    if key in (b"m", b"M", b"e", b"E"):
                        result = "edit"
                        break
                    if key in (b"\n", b"\r", b" "):
                        result = "skip"
                        break
                while not hold:
                    event = self.conn.get(timeout=0)
                    if event is None:
                        break
                    if event.get("branch", branch) < branch:
                        continue
                    if (event is CLOSED or event.get("review")
                            or event.get("type") in ("result", "error", "edit_applied", "edit_rejected")):
                        backlog.append(event)
                        hold = True
                        break
                    sys.stdout.write("\r\033[K")
                    show_event(event, verbose, self.steps)
                    drawn = False  # Redessine la ligne d'invite sous l'étape affichée.
        finally:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        return result

    @staticmethod
    def _prompt(review: dict[str, Any]) -> None:
        """Affiche (sur place) la ligne d'invite, sans le temps restant.

        Args:
            review: Revue concernée.
        """

        label = {"plan": "le plan", "commands": "les commandes", "code": "le code",
                 "search": "les requêtes"}.get(review.get("kind"), "l'étape")
        sys.stdout.write("\r\033[K" + Style.wrap(
            f"  ✎ [m] modifier {label} (ou une autre étape) · [Entrée] continuer", "1;35"))
        sys.stdout.flush()

    def edit_text(self, text: str, language: str) -> str | None:
        """Ouvre le texte dans l'éditeur et renvoie le texte modifié.

        Args:
            text: Texte à modifier.
            language: ``py``, ``sh`` ou ``txt`` (extension du fichier temporaire).

        Returns:
            Texte modifié, ou ``None`` si l'édition a échoué.
        """

        if self.editor is None:
            return edit_in_terminal(text)
        suffix = {"py": ".py", "sh": ".sh"}.get(language, ".txt")
        with tempfile.NamedTemporaryFile("w", suffix=suffix, prefix="agent_edit_",
                                         delete=False, encoding="utf-8") as handle:
            handle.write(text)
            path = Path(handle.name)
        try:
            logger.debug("Éditeur : %s %s", self.editor, path)
            completed = subprocess.run([*self.editor, str(path)], check=False)
            if completed.returncode != 0:
                logger.warning("L'éditeur a renvoyé le code %s", completed.returncode)
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            print(Style.wrap(f"Éditeur inutilisable ({exc}) : saisie dans le terminal.", "33"))
            return edit_in_terminal(text)
        finally:
            path.unlink(missing_ok=True)

    def wait_answer(self, review_id: str, backlog: deque) -> dict[str, Any] | None:
        """Attend la réponse du serveur à une modification.

        Les autres messages reçus pendant l'attente sont mis de côté.

        Args:
            review_id: Revue modifiée.
            backlog: Messages en attente d'affichage.

        Returns:
            ``edit_applied`` / ``edit_rejected``, ou ``None`` si la demande
            s'est terminée (ou la connexion fermée) entre-temps.
        """

        while True:
            event = self.conn.get()
            if event is CLOSED or event.get("type") in ("result", "error"):
                backlog.append(event)
                return None
            if event.get("type") in ("edit_applied", "edit_rejected") and event.get("review_id") == review_id:
                return event
            backlog.append(event)


def show_preview(code: str) -> None:
    """Affiche le début d'un code généré, lignes numérotées.

    Args:
        code: Code ou commande.
    """

    lines = code.rstrip().splitlines()
    for number, line in enumerate(lines[:PREVIEW_LINES], 1):
        print(Style.wrap(f"    {number:3d} │ ", "2") + line)
    if len(lines) > PREVIEW_LINES:
        print(Style.wrap(f"        … {len(lines) - PREVIEW_LINES} ligne(s) de plus (visibles en modification)", "2"))


def edit_in_terminal(text: str) -> str | None:
    """Saisie d'un texte dans le terminal, quand aucun éditeur n'est disponible.

    Args:
        text: Texte actuel (affiché).

    Returns:
        Nouveau texte (terminé par une ligne « . »), ou ``None`` si vide.
    """

    print(text)
    print(Style.wrap("Saisir le nouveau texte complet, terminer par une ligne « . » :", "1"))
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line == ".":
            break
        lines.append(line)
    return "\n".join(lines) + "\n" if lines else None


def ask_yes_no(question: str) -> bool:
    """Pose une question oui/non (oui par défaut).

    Args:
        question: Question affichée.

    Returns:
        Vrai sauf réponse « n »/« non ».
    """

    try:
        answer = input(Style.wrap(f"{question} [O/n] ", "1")).strip().lower()
    except EOFError:
        return False
    return answer not in ("n", "non", "no")


class KeyWatcher:
    """Lecture des touches sans Entrée (mode ``cbreak``) pendant une demande.

    Attributes:
        enabled: Faux si l'interaction est désactivée (aucune lecture).
    """

    def __init__(self, enabled: bool) -> None:
        """Prépare la lecture.

        Args:
            enabled: Active la lecture des touches.
        """

        self.enabled = enabled
        self._fd = sys.stdin.fileno() if enabled else -1
        self._saved: Any = None

    def __enter__(self) -> "KeyWatcher":
        """Passe le terminal en mode ``cbreak``."""

        if self.enabled:
            self._saved = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc: Any) -> None:
        """Rétablit le terminal."""

        if self.enabled and self._saved is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)

    def key(self) -> bytes | None:
        """Retourne la touche appuyée, sans attendre.

        Returns:
            La touche, ou ``None``.
        """

        if not self.enabled:
            return None
        ready, _, _ = select.select([self._fd], [], [], 0)
        return os.read(self._fd, 1) if ready else None

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Mode terminal normal le temps d'une saisie (numéro, éditeur…)."""

        if not self.enabled:
            yield
            return
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
        try:
            yield
        finally:
            tty.setcbreak(self._fd)
            termios.tcflush(self._fd, termios.TCIFLUSH)


def follow(
    conn: Connection,
    verbose: bool,
    reviewer: Reviewer | None,
    steps: Steps,
    branch: int = 0,
    backlog: deque | None = None,
) -> dict[str, Any] | None:
    """Affiche le déroulement d'une demande jusqu'au résultat.

    Pendant l'exécution, la touche ``m`` permet de modifier n'importe quelle
    étape déjà passée (numéro demandé).

    Args:
        conn: Connexion au serveur.
        verbose: Affiche aussi les logs INFO du serveur.
        reviewer: Interaction sur les étapes modifiables (``None`` : aucune).
        steps: Registre des étapes numérotées.
        branch: Branche d'exécution de départ.
        backlog: Messages déjà reçus, à afficher d'abord.

    Returns:
        Le message ``result``/``error`` final, ou ``None`` si la connexion
        a été fermée.
    """

    backlog = backlog if backlog is not None else deque()
    with KeyWatcher(reviewer is not None) as keys:
        while True:
            if keys.key() in (b"m", b"M") and reviewer is not None:
                with keys.paused():
                    branch = reviewer.choose(backlog, branch, running=True)
                continue
            if backlog:
                event = backlog.popleft()
            else:
                event = conn.get(timeout=0.1 if keys.enabled else None)
                if event is None:
                    continue
            if event is CLOSED:
                return None
            if event.get("branch", branch) < branch:
                logger.debug("Événement obsolète (branche %s < %s) ignoré", event.get("branch"), branch)
                continue
            if event.get("type") in ("edit_applied", "edit_rejected"):
                continue  # Réponse tardive à une modification déjà traitée.
            show_event(event, verbose, steps)
            if event.get("type") in ("result", "error"):
                return event
            review = event.get("review")
            if review and reviewer is not None:
                with keys.paused():
                    branch = reviewer.handle(review, backlog, branch, verbose)


def run_request(
    conn: Connection,
    message: dict[str, Any],
    verbose: bool,
    reviewer: Reviewer | None,
    steps: Steps,
) -> dict[str, Any] | None:
    """Envoie une demande et affiche son déroulement jusqu'au résultat.

    Args:
        conn: Connexion au serveur.
        message: Message ``request``.
        verbose: Affiche aussi les logs INFO du serveur.
        reviewer: Interaction sur les étapes modifiables (``None`` : aucune).
        steps: Registre des étapes numérotées.

    Returns:
        Le message ``result``/``error`` final, ou ``None`` si la connexion
        a été fermée.
    """

    conn.send(dict(message, interactive=reviewer is not None))
    return follow(conn, verbose, reviewer, steps)


def edit_finished_step(
    conn: Connection,
    number: int | None,
    verbose: bool,
    reviewer: Reviewer,
    steps: Steps,
) -> dict[str, Any] | None:
    """Modifie une étape d'une demande terminée et suit la relance de l'agent.

    Args:
        conn: Connexion au serveur.
        number: Numéro de l'étape (demandé si ``None``).
        verbose: Affiche aussi les logs INFO du serveur.
        reviewer: Interaction sur les étapes.
        steps: Registre des étapes numérotées.

    Returns:
        Le résultat de la relance, ``{}`` si rien n'a été relancé, ou
        ``None`` si la connexion a été fermée.
    """

    backlog: deque = deque()
    branch = reviewer.choose(backlog, 0, running=False, number=number)
    if branch == 0:
        # Pas de relance : une éventuelle fin de connexion reste à signaler.
        return None if CLOSED in backlog else {}
    return follow(conn, verbose, reviewer, steps, branch, backlog)


def build_parser() -> argparse.ArgumentParser:
    """Construit le parser du client.

    Returns:
        Parser argparse.
    """

    parser = argparse.ArgumentParser(description="Client utilisateur de l'agent (voir server.py).")
    parser.add_argument("request", nargs="?", help="Demande unique (sinon mode conversation).")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Adresse du serveur (défaut : 127.0.0.1).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port du serveur (défaut : 8765).")
    parser.add_argument("--verbose", "-v", action="store_true", help="Affiche les logs INFO du serveur.")
    parser.add_argument("--log-dir", default="logs", help="Répertoire du log du client (défaut : logs).")
    parser.add_argument(
        "--delay", type=float, default=float(os.getenv("AI_CLIENT_DELAY", "5")),
        help="Secondes laissées pour modifier une étape (défaut : 5 ; 0 = pas d'interaction).",
    )
    parser.add_argument("--no-interact", action="store_true",
                        help="N'arrête jamais sur les étapes modifiables.")
    parser.add_argument("--editor", default=None,
                        help="Éditeur pour modifier une étape (défaut : $VISUAL, $EDITOR, nano).")
    return parser


def main() -> int:
    """Connecte le client au serveur et lance la conversation.

    Returns:
        0 si tout s'est bien passé (ou la demande unique a réussi), 1 sinon,
        3 si le serveur est injoignable.
    """

    args = build_parser().parse_args()
    log_file = setup_client_logging(Path(args.log_dir))
    verbose = args.verbose

    try:
        sock = socket.create_connection((args.host, args.port))
    except OSError as exc:
        print(f"Serveur injoignable sur {args.host}:{args.port} ({exc}). "
              f"Lance-le d'abord : python server.py --id 1")
        return 3

    conn = Connection(sock)
    hello = conn.get(timeout=30)
    if not hello or hello.get("type") != "hello":
        print("Réponse inattendue du serveur.")
        sock.close()
        return 3
    print(Style.wrap(f"Connecté à l'agent {hello['ai_id']} ({hello['model']}, code : {hello['code_model']})", "1"))
    print(Style.wrap(f"Workspace : {hello['workspace']}" + (" [docker]" if hello.get("docker") else ""), "2"))
    print(Style.wrap(f"Debug serveur : {hello['log_file']}", "2"))

    interactive = (not args.no_interact and args.delay > 0 and termios is not None
                   and sys.stdin.isatty() and sys.stdout.isatty())
    steps = Steps()
    reviewer = Reviewer(conn, args.delay, find_editor(args.editor), steps) if interactive else None
    if reviewer is not None:
        editor = " ".join(reviewer.editor) if reviewer.editor else "saisie dans le terminal"
        print(Style.wrap(f"Étapes modifiables : appuyer sur [m] pour modifier (éditeur : {editor})", "2"))
    logger.debug("Interaction : %s", "active" if reviewer else "désactivée")

    code = 0
    try:
        if args.request:
            last = run_request(conn, {"type": "request", "text": args.request}, verbose, reviewer, steps)
            code = 0 if last and last.get("success") else 1
        else:
            print(HELP + "\n")
            while True:
                try:
                    text = input(Style.wrap("vous > ", "1;35")).strip()
                except EOFError:
                    print()
                    break
                if not text:
                    continue
                if text in ("/quitter", "/quit", "/exit"):
                    break
                if text in ("/aide", "/help"):
                    print(HELP)
                    continue
                if text in ("/etapes", "/étapes"):
                    steps.show()
                    continue
                if text == "/m" or text.startswith(("/m ", "/modifier")):
                    if reviewer is None:
                        print("Modification impossible : client non interactif (terminal requis).")
                        continue
                    arg = text.partition(" ")[2].strip()
                    if arg and not arg.isdigit():
                        print("Usage : /m <numéro de l'étape>  (voir /etapes)")
                        continue
                    if edit_finished_step(conn, int(arg) if arg else None, verbose, reviewer, steps) is None:
                        print(Style.wrap("Connexion fermée par le serveur.", "31"))
                        code = 1
                        break
                    continue
                if text == "/verbose":
                    verbose = not verbose
                    print(f"Logs INFO du serveur : {'affichés' if verbose else 'masqués'}")
                    continue
                if text.startswith("/reprendre"):
                    checkpoint = text.partition(" ")[2].strip()
                    if not checkpoint:
                        print("Usage : /reprendre <checkpoint_id>")
                        continue
                    message = {"type": "request", "text": "", "checkpoint": checkpoint}
                else:
                    message = {"type": "request", "text": text}
                if run_request(conn, message, verbose, reviewer, steps) is None:
                    print(Style.wrap("Connexion fermée par le serveur.", "31"))
                    code = 1
                    break
    except KeyboardInterrupt:
        print("\nInterrompu. Une demande en cours continue sur le serveur.")
        code = 130
    except OSError as exc:
        print(Style.wrap(f"Connexion perdue : {exc}", "31"))
        code = 1
    finally:
        sock.close()
        print(Style.wrap(f"Log du client : {log_file.resolve()}", "2"))
    return code
