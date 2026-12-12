# EV Agent Linux

Agent Linux autonome expérimental basé sur **LangChain**, **LangGraph** et **Ollama**.

> ⚠️ **Projet expérimental.** L'agent peut générer du code et exécuter des commandes Linux. Il ne faut pas l'utiliser sur une machine de production ou contenant des données importantes sans sandbox/VM et contrôles supplémentaires. Pour les tests, utiliser un workspace jetable (`--workspace /chemin/temporaire`).

## Sommaire

- [Objectif du projet](#-objectif-du-projet)
- [Choix Techniques](#choix-techniques)
  - [Harness : un graphe LangGraph explicite plutôt qu'une boucle ReAct](#harness--un-graphe-langgraph-explicite-plutôt-quune-boucle-react)
  - [Modèle local : Ollama + `qwen2.5:3b`, `temperature=0`](#modèle-local--ollama--qwen253b-temperature0)
  - [Sorties structurées Pydantic partout](#sorties-structurées-pydantic-partout)
  - [Prompts dans des fichiers `.txt`](#prompts-dans-des-fichiers-txt)
  - [Exécution : commandes Linux dans un workspace par agent](#exécution--commandes-linux-dans-un-workspace-par-agent)
  - [Persistance : checkpointer SQLite et registre JSON](#persistance--checkpointer-sqlite-et-registre-json)
  - [Recherche d'outils : PyPI via SearXNG, puis pipeline en 5 étapes](#recherche-doutils--pypi-via-searxng-puis-pipeline-en-5-étapes)
  - [RAG de documentation : chunks Markdown + bge-m3 + FAISS](#rag-de-documentation--chunks-markdown--bge-m3--faiss)
  - [Observabilité : logs fichier vidés à chaque ligne + chronométrage](#observabilité--logs-fichier-vidés-à-chaque-ligne--chronométrage)
  - [Évaluation : Phoenix et benchs par brique](#évaluation--phoenix-et-benchs-par-brique)
  - [Configuration : `AgentConfig` dataclass gelée](#configuration--agentconfig-dataclass-gelée)
- [Architecture](#architecture)
  - [Flux détaillé](#flux-détaillé)
  - [Structure du code](#structure-du-code)
- [Installation](#installation)
  - [1. Environnement Python](#1-environnement-python)
  - [2. Ollama](#2-ollama)
  - [3. SearXNG (obligatoire)](#3-searxng-obligatoire)
- [Utilisation](#utilisation)
  - [Mode serveur / client](#mode-serveur--client)
  - [Modifier les étapes depuis le client](#modifier-les-étapes-depuis-le-client)
- [Evaluation](#evaluation)
  - [Lire les métriques](#lire-les-métriques)
  - [Bench de la recherche de packages (Phoenix)](#bench-de-la-recherche-de-packages-phoenix)
  - [Bench du RAG de documentation (Phoenix)](#bench-du-rag-de-documentation-phoenix)
  - [Bench étape par étape](#bench-étape-par-étape)
  - [Bench de la sauvegarde des paquets (Phoenix)](#bench-de-la-sauvegarde-des-paquets-phoenix)
  - [Bench de l'agent de code](#bench-de-lagent-de-code)
- [Logs et suivi des performances](#logs-et-suivi-des-performances)
- [Roadmap](#roadmap)
- [Références](#références)

## 🎯 Objectif du projet

L'objectif architectural est de construire une IA capable de **déterminer elle-même les outils dont elle a besoin, générer ces outils, installer les packages nécessaires, les utiliser, vérifier le résultat et apprendre de ses échecs via une boucle de résolution**.

Cette capacité d'auto-outillage est **la direction cible du projet**.

Un autre objectif est une IA completement locale, il y a donc une contrainte computationnel.

## Choix Techniques

Chaque choix est accompagné de sa justification.

### Harness : un graphe LangGraph explicite plutôt qu'une boucle ReAct

**LangGraph** décrit le workflow sous forme de machine à états : planification, exécution, vérification et résolution d'erreurs.

Un agent ReAct classique (« le LLM choisit un outil, voit le résultat, recommence ») suppose un modèle capable de garder le fil sur de nombreux tours et d'appeler des outils de manière fiable. Avec un modèle local de 3B (`qwen2.5:3b`), ce n'est pas le cas : il se perd, boucle ou s'arrête trop tôt. Le harness retire donc au LLM le **contrôle du flux** et ne lui laisse que des **décisions locales et petites** :

- chaque nœud (`plan`, `prepare_task`, `evaluate`, `resolve_failure`, `analysis_package`…) fait **un seul appel LLM** avec **un prompt dédié** et **un schéma de sortie dédié** ;
- l'enchaînement est décidé par du **code Python déterministe** (`route_after_*`, méthodes statiques testables sans LLM) ;
- le graphe est lisible (Mermaid / `--savegraph`), chaque transition est loguée et chronométrée, ce qui permet de savoir exactement **quel rôle** a échoué ;
- LangGraph apporte l'état typé, les arêtes conditionnelles, les cycles (boucle de résolution) et la persistance (checkpointer).

C'est une architecture **plan-and-execute** avec un **vérificateur séparé** et une **boucle de réparation** :

| Rôle | Pourquoi séparé |
|---|---|
| `plan` (planificateur) | Découper une demande floue en tâches avec entrées/sorties explicites rend chaque étape vérifiable. |
| `prepare_task` (traducteur tâche → commandes) | Le prompt ne voit qu'une tâche à la fois : contexte court, adapté à un petit modèle. |
| `execute_commands` (code, pas de LLM) | L'exécution doit être fidèle : stdout, stderr, code retour et durée sont des faits, pas des opinions. |
| `evaluate` (vérificateur) | Le modèle qui a produit les commandes a tendance à se juger réussi ; un appel séparé, avec un prompt « ne propose rien, juge seulement », limite ce biais. |
| `resolve_failure` (résolveur) | Transforme un échec en nouvelles tâches qui passent par le **même** pipeline (pas de chemin spécial), avec une profondeur maximale (`max_resolution_depth`) pour garantir la terminaison. |
| Branche `search_tools` → `register_tools` | L'auto-outillage est isolé dans un sous-flux : la boucle principale ne change pas quand on ajoute un outil, elle relance simplement `prepare_task`. |

### Modèle local : Ollama + `qwen2.5:3b`, `temperature=0`

**LangChain** fournit l'intégration avec Ollama, les messages et les sorties structurées. Ollama est gratuit, hors ligne, sans clé d'API, et un 3B tourne sur une machine modeste. Qwen 2.5 est l'un des petits modèles les plus fiables en sortie JSON et en code. `temperature=0` vise la reproductibilité (mêmes entrées → mêmes sorties autant que possible), indispensable pour les benchs.

### Sorties structurées Pydantic partout

Chaque appel LLM renvoie un objet Pydantic (`PlanOutput`, `EvaluationOutput`, `PackageInstall`…). `langchain-ollama` utilise par défaut la méthode `json_schema`, c'est-à-dire le **décodage contraint** d'Ollama : le modèle ne peut produire que du JSON conforme au schéma. C'est ce qui rend un 3B utilisable dans un harness (aucune erreur de parsing observée). Les routes lisent des booléens (`success`, `resolvable`, `utility`…) au lieu d'analyser du texte.

**Exception : la génération de code.** Avec le décodage JSON contraint (`CodeOutput`), `qwen2.5:3b` écrit du code invalide (préfixe `->` en ligne 1, lignes et imports oubliés) alors que le même prompt en texte libre donne un script complet. Le générateur (`tool_generator`), le testeur (`tool_tester`) et le correcteur (`tool_fixer`) répondent donc en texte (`LocalLLM.text`), et le code est extrait du premier bloc ```` ``` ```` (`strip_code_fences`). La doc du paquet leur est passée en texte brut, et non en chaîne JSON aux `\n` échappés.

### Prompts dans des fichiers `.txt`

Séparer les prompts du code permet de les modifier sans toucher à Python, de les comparer dans les benchs et de changer de répertoire (`--prompts-dir`). Le cache de `PromptLoader` évite de relire le disque.

### Exécution : commandes Linux dans un workspace par agent

Le terminal Linux est l'outil universel : `curl`, `pip`, `apt`, `python3`… donnent accès à un grand nombre de programmes et de packages libres sans écrire un outil LangChain par capacité. Chaque commande a un timeout (`--timeout`), sa sortie est tronquée (`compact`, 16 000 caractères) pour ne pas saturer le contexte du LLM, et elle s'exécute dans `projet_<id>/` pour que les fichiers produits restent au même endroit. `parse_install_command` détecte les installations pour les inscrire au registre. Elle reconnaît `sudo`/`env` en préfixe, `pip3`, `/usr/bin/pip3.12`, `python3 -m pip`, `apt-get -y install`, ainsi que les commandes enchaînées (`&&`, `;`, `|`, sauts de ligne), où seuls les mots du segment d'installation sont retenus. Les valeurs d'options comme `-r requirements.txt` ou `-i URL` ne sont pas prises pour des paquets.

**Mode Docker (`--docker`, recommandé)** : les commandes s'exécutent dans un conteneur dédié au projet (`agent/sandbox.py`) au lieu de l'hôte. Au démarrage, l'agent construit l'image `agent-langchain-sandbox` depuis `docker/Dockerfile` si elle n'existe pas (Python 3.12, `curl`, `wget`, `git`, `sudo`). Il réutilise ensuite le conteneur `agent_projet_<id>_<hash>` (le redémarre ou le crée au besoin) et crée le venv `projet_<id>/.venv` s'il est absent. Le workspace est monté au même chemin dans le conteneur, donc les chemins vus par le LLM sont valables des deux côtés. Le venv est en tête du `PATH`, si bien que `pip install` fonctionne sans l'erreur `externally-managed-environment` du Python système. En plus, chaque appel à pip est réécrit par injection dans la commande (`inject_venv_pip`) : `pip`, `pip3`, `sudo pip3`, `/usr/bin/pip3.12` et `python3 -m pip` deviennent `projet_<id>/.venv/bin/python -m pip`, et les options `--user` et `--break-system-packages` sont retirées. La commande réellement exécutée est conservée dans `executed_command`. `pipx` et `pip-compile` ne sont pas touchés. Le conteneur tourne avec l'UID de l'hôte (les fichiers produits restent à l'utilisateur), et `apt`/`apt-get` passent automatiquement par `sudo`. Le réseau est celui de l'hôte (`--network host`). Le timeout est appliqué dans le conteneur (`timeout`, code `124`). Avec `--docker`, l'option `--reset` supprime aussi le conteneur et le venv.

### Persistance : checkpointer SQLite et registre JSON

Les états sont sauvegardés après chaque nœud par un checkpointer SQLite (`projet_<id>/checkpoints<id>.sqlite`) : on peut reprendre un run long sans tout refaire (`--checkpoint`) et inspecter l'historique. SQLite ne demande aucun service. Le registre `.agent/tools.json` est volontairement un simple fichier lisible : l'agent le reçoit dans `environment` et sait ce qu'il a déjà installé ou généré.

**Sauvegarde des paquets** (`agent/package_registry.py`, `.agent/packages.json`) : un paquet n'y entre **que s'il a été installé puis validé** par la boucle `execute_code_for_package` → `verify_code_package`. La fiche garde tout ce qui est connu : métadonnées PyPI (version, résumé, mots-clés, page d'accueil), commande d'installation qui a marché, analyse d'usage (Python / CLI, clé d'API, payant), extraits de doc du RAG, outil Python généré (copié dans `.agent/tools/`) ou commande CLI validée, sortie du test, et une **description + des capacités rédigées par le LLM** (prompt `package_describer`). Les fiches sont indexées avec bge-m3 (cache `.agent/packages_embeddings.json`, recalculé seulement quand une fiche change). `--reset` vide aussi ce registre.

### Recherche d'outils : PyPI via SearXNG, puis pipeline en 5 étapes

- **PyPI** : Python est déjà présent, `pip` est le gestionnaire le plus simple à automatiser, et l'API JSON de PyPI fournit le README, les versions et la compatibilité Python sans scraping.
- **SearXNG** (moteur de recherche local, via Docker) : sans clé d'API, interrogeable en HTTP ; `site:pypi.org` restreint les résultats aux projets.
- **Plusieurs moteurs combinés** (Startpage, Presearch, Yandex, Seznam, Marginalia) : ils respectent `site:` et se relaient quand l'un est suspendu (voir la section SearXNG).

Chaque étape du pipeline a été **gardée parce qu'elle a été mesurée** (voir les tableaux du bench) :

| Étape | Justification |
|---|---|
| 1. 3 requêtes courtes | Des mots-clés courts ramènent plus de bons résultats. |
| 2. Noms proposés par le LLM | Le modèle *connaît* souvent la bonne bibliothèque (`requests`, `pypdf`, `qrcode`) ; vérifier le nom sur PyPI élimine les hallucinations. Seule, c'est l'étape la plus efficace. |
| 5. Normalisation | Les URLs de version (`/project/x/0.3.4/`) créent des doublons. |
| 4. Filtre métadonnées (sans LLM) | Élimine à coût nul les packages morts, incompatibles ou confidentiels — et protège du *slopsquatting* causé par l'étape 2. |
| 3. Classement LLM | Un seul appel sur nom + résumé, **avant** l'analyse coûteuse (indexation), réordonne une liste où SearXNG classe mal (MRR 0,43 seul). |
| Limite à 3 candidats | Chaque analyse coûte ~20 s ; au-delà de 3 le gain est nul sur le bench. |

### RAG de documentation : chunks Markdown + bge-m3 + FAISS

Le **RAG FAISS + bge-m3** (`agent/rag.py`) indexe la documentation des packages pour retrouver les passages utiles. Le README entier d'un package dépasse le contexte utile d'un 3B ; il ne faut lui montrer que les passages « installation » et « usage ».

- **Découpage par sections Markdown** (titres conservés, blocs de code jamais coupés) : un README est déjà structuré, la section « Installation » est une unité de sens.
- **Multi-niveau** (`rag_multi_level=True`, défaut) : chaque phrase de prose et chaque ligne de code est indexée **en plus** de sa section, et renvoie sa section entière (le score d'une section est le max de ses entrées). Une ligne `pip install x` noyée dans une longue section (yt-dlp, qrcode, icrawler) ressort alors en tête. Mesuré avec `bench/rag_bench.py` (17 packages) : commande d'install présente dans le contexte **81 % → 100 %**, exemple d'usage **94 % → 100 %**, MRR install 0,82 → 0,97 ; contexte ~20 % plus long, indexation ~3× plus lente.
- Testés puis abandonnés (trop lents pour le gain, run complet non terminé) : questions générées par chunk et réponse hypothétique à la requête (HyDE), qui demandent un appel LLM par chunk / par requête.
- **bge-m3** : modèle d'embedding multilingue, servi par le même Ollama (aucune dépendance supplémentaire).
- **FAISS `IndexFlatIP`** sur vecteurs normalisés (= cosinus) : recherche exacte, aucun entraînement, instantanée pour quelques centaines de chunks.
- **Cache par `nom-version`** (`projet_<id>/.rag/<nom>-<version>-v<INDEX_FORMAT>[-ml]/`, `INDEX_FORMAT` à incrémenter quand le document indexé change) : la doc d'une version ne change pas.
- **top-1 pour l'installation** (`rag_install_k`), **top-3 par requête d'usage** (`rag_usage_k`) : mesuré, plus le contexte est long, moins le 3B renvoie la commande (voir le bench RAG).

### Observabilité : logs fichier vidés à chaque ligne + chronométrage

Un run peut être tué (timeout, `kill`, crash) : un log vidé immédiatement garde tout jusqu'à la dernière étape. Console en `INFO` pour suivre, fichier en `DEBUG` (prompts, sorties complètes) pour diagnostiquer. `timed_node` mesure la durée de chaque nœud sans toucher à son code.

### Évaluation : Phoenix et benchs par brique

- **Phoenix (Arize)** : serveur local, gratuit, sans clé d'API ni compte (cohérent avec l'objectif 100 % local). Chaque run devient une *expérience* sur un *dataset* : scores par cas, traces de chaque appel LLM LangChain (prompt, sortie, durée) et comparaison côte à côte des variantes, sans écrire d'interface. Les données restent dans `.phoenix/`.
- **Ce qui est testé** : les briques de l'auto-outillage, isolément, et pas encore l'exécution complète d'une demande :
  - la **recherche de packages** de bout en bout (`phoenix_bench.py`), puis **étape par étape** sur entrées figées (`stage_bench.py`) : avec plusieurs appels LLM en chaîne, un mauvais résultat final ne dit pas quelle étape est fautive ; figer l'entrée (`fixtures/stages.json`) mesure une étape sans le bruit des précédentes ni la disponibilité de SearXNG ;
  - le **RAG de documentation** (`rag_bench.py`) : le passage install/usage est-il dans le contexte envoyé au LLM, et le LLM en extrait-il la commande ?
- **Métriques** : choisies pour refléter ce que l'étape suivante consomme réellement.
  - recherche : `hit_top3` (un package attendu parmi les 3 candidats réellement analysés), `hit_any` (rappel sur tous les candidats), MRR (rang du premier bon package), temps par cas ;
  - RAG : passage attendu présent dans le contexte (regex, indépendante du découpage), MRR, taille du contexte (en caractères, car c'est elle qui fait chuter un 3B), commande d'installation correctement extraite par le LLM.
- **Peu de données** (8 demandes pour la recherche, 17 packages pour le RAG) : volontaire. L'objectif actuel est que l'agent fonctionne sur des **cas simples et courants** (image de chien, texte d'un PDF, QR code…) ; il n'existe pas encore de vrai bench représentatif. Ces jeux servent à détecter les régressions et à décider des ablations, pas à donner un score absolu : une différence de ±1 cas est dans le bruit.

### Configuration : `AgentConfig` dataclass gelée

Une seule source de vérité, immuable pendant le run (aucun nœud ne peut la modifier par erreur), surchargeable par CLI / variables d'environnement, et par `--set option=valeur` dans les benchs : chaque étape de la recherche est un booléen, ce qui permet les ablations.

## Architecture

Graphe réellement construit dans `agent/graph.py` (`AgentGraph._build_graph`) :

```mermaid
graph TD
    START([START]) --> INSPECT[inspect_environment]
    INSPECT --> PLAN[plan]
    PLAN --> SELECT[select_task]
    SELECT -->|tâche prête| FIND[find_installed_packages]
    SELECT -->|plus de tâche / erreur| FINISH[finish]
    FIND --> PREPARE[prepare_task]

    PREPARE -->|commandes possibles| EXECUTE[execute_commands]
    PREPARE -->|expected = IMPOSSIBLE| SEARCH[search_tools]
    PREPARE -->|IMPOSSIBLE après 2 recherches| FINISH

    SEARCH -->|packages trouvés| ANALYSIS[analysis_package]
    SEARCH -->|aucun package| FINISH
    ANALYSIS --> ELIGIBLE[record_eligible_package]
    ELIGIBLE -->|éligible| INSTALL[install_package]
    ELIGIBLE -->|non éligible| ANALYSIS
    ELIGIBLE -->|plus de candidat| FINISH
    INSTALL -->|échec| ANALYSIS
    INSTALL -->|plus de candidat| FINISH
    INSTALL -->|usage Python| CONSTRUCT[construct_code_for_package]
    INSTALL -->|usage CLI, sans code| EXEC_CODE[execute_code_for_package]
    CONSTRUCT --> EXEC_CODE
    EXEC_CODE --> VERIFY[verify_code_package]
    VERIFY -->|réussi| REGISTER[register_tools]
    VERIFY -->|raté, correction| EXEC_CODE
    VERIFY -->|raté 2 fois| ANALYSIS
    VERIFY -->|plus de candidat| FINISH
    REGISTER -->|paquet sauvegardé| FIND

    EXECUTE --> EVALUATE[evaluate]
    EVALUATE -->|success| RECORD[record_success]
    RECORD --> SELECT
    EVALUATE -->|failure| RESOLVE[resolve_failure]
    RESOLVE -->|resolvable| SELECT
    RESOLVE -->|non résolvable / profondeur max| FINISH
    FINISH --> END([END])
```

> `graph.png` et la constante `MERMAID_ARCHITECTURE` (dans `agent/graph.py`, copiée à chaque lancement dans `projet_<id>/.agent/agent_architecture.mmd`) peuvent être en retard sur le code. `python main.py --savegraph` régénère `graph.png` depuis le graphe compilé.

### Flux détaillé

1. **`inspect_environment`** — collecte le répertoire de travail, l'OS (`uname -a`), la version de Python et le registre local des outils (`.agent/tools.json`).
2. **`plan`** — transforme la demande en tâches atomiques (`id`, `title`, `input`, `output`, `depends_on`).
3. **`select_task`** — choisit la première tâche dont toutes les dépendances sont terminées ; détecte les dépendances circulaires.
4. **`find_installed_packages`** — cherche dans le registre des paquets vérifiés (`.agent/packages.json`) ceux qui peuvent servir à la tâche : RAG bge-m3 (top `registry_search_k = 3`, similarité ≥ `registry_min_score = 0.45`), puis le LLM (prompt `package_matcher`, un appel par candidat, en parallèle) décide si chaque paquet convient et écrit une courte description et **un exemple de commande pour la tâche**.
5. **`prepare_task`** — demande au LLM les commandes shell de la tâche ; les paquets retenus à l'étape précédente sont décrits dans le prompt (section `PAQUETS INSTALLÉS UTILISABLES` de `task_planner.txt`). Si le LLM répond `expected = IMPOSSIBLE`, l'agent part chercher un outil (au plus `max_tool_searches_per_task = 2` fois par tâche, ensuite le graphe s'arrête au lieu de boucler).
5. **Recherche d'outil** (`agent/toolsearch.py`)
   - `search_tools` : le LLM spécifie l'outil nécessaire, puis `search_packages` construit la liste des candidats (**seuls les 3 premiers sont analysés**, `max_packages_analyzed` dans `agent/config.py`) :
     1. 3 requêtes courtes générées par le LLM, envoyées à SearXNG avec `site:pypi.org`, résultats fusionnés en alternance ;
     2. jusqu'à 5 noms de packages proposés par le LLM, gardés seulement s'ils existent sur PyPI ;
     3. URLs normalisées (`pypi.org/project/<nom>/`) et dédoublonnées ;
     4. filtre sur les métadonnées PyPI : release de moins de 3 ans, compatible avec la version de Python, au moins 5000 téléchargements/mois (pypistats) ;
     5. classement LLM sur le nom et le résumé, qui écarte les candidats hors sujet. **Les paquets déjà installés et vérifiés** proches de l'outil (RAG sur le registre, `registry_rank_k = 3`, désactivable avec `registry_in_rank`) sont ajoutés en tête de la liste, marqués `[INSTALLED]`, et le prompt demande de les classer premiers s'ils conviennent.

     Chaque étape s'active dans `AgentConfig` (`search_multi_query`, `search_name_guess`, `search_normalize`, `search_metadata_filter`, `search_prerank`, `search_use_request`) ;
   - `analysis_package` : JSON PyPI → chunks Markdown → index FAISS (bge-m3, mis en cache dans `projet_<id>/.rag/<nom>-<version>/`) → retrieval des passages installation/usage → analyse LLM (`PackageInstall`, `PackageUse`) ;
   - `record_eligible_package` : rejette les packages payants, à clé d'API, non installables ou inutilisables ;
   - `install_package` : exécute les commandes d'installation proposées et choisit le mode de vérification : `cli` si le paquet s'utilise en ligne de commande, sinon `python` ;
   - mode `python` : `construct_code_for_package` génère un outil Python (prompt `tool_generator`, sortie texte). `execute_code_for_package` le lance : les arguments positionnels argparse sont extraits du code avec `ast` (`positional_arguments`), le LLM (prompt `tool_tester`) donne **seulement une valeur par argument**, en recevant aussi la demande de l'utilisateur, la tâche en cours et le stdout des étapes dont elle dépend (`_test_context`, 1 500 caractères max. par étape) pour y reprendre de vraies valeurs (URL, texte…), et la commande `python3 <chemin> <valeurs>` est construite par le code (un 3B recopiait mal le chemin et le nombre d'arguments). Sans argument, le LLM n'est pas appelé. Le test tourne dans un **dossier dédié**, `projet_<id>/.agent/tool_test/` (`AgentConfig.tool_test_dir`), et non dans le dossier de travail. Ce dossier est **vidé avant chaque test** : ses fichiers sont temporaires, il ne contient donc après le test que ce que ce test a produit (liste transmise au vérificateur), et un fichier d'un test précédent ne peut faire « réussir » ni ce test ni la vraie tâche ;
   - mode `cli` (**sans code**) : `execute_code_for_package` utilise directement la commande du paquet (prompt `package_cli_tester`, à partir de la doc) ;
   - `verify_code_package` : le LLM vérifie le résultat (prompts `tool_verifier` / `cli_verifier`), en recevant aussi la liste des fichiers produits par le test (nom et taille) ; une commande en échec (code retour ≠ 0) n'est jamais validée. En mode `python`, le vérificateur ne fait que juger : en cas d'échec, le script corrigé est écrit par un appel séparé en texte libre (`_fix_tool_code`, prompt `tool_fixer`) ; en mode `cli`, la commande corrigée vient du vérificateur. La correction est rejouée (`max_tool_fix_attempts = 2`), puis le paquet est abandonné pour le candidat suivant ;
   - `register_tools` : sauvegarde le paquet vérifié dans `.agent/packages.json` (fiche complète + description LLM), l'outil Python dans `.agent/tools/` et `.agent/tools.json`, puis retourne à `find_installed_packages`, qui retrouve le paquet pour la tâche.
7. **`execute_commands`** — exécute les commandes dans le workspace et conserve stdout, stderr, code retour et durée.
8. **`evaluate`** — le LLM vérifie que la tâche a réellement produit le résultat attendu.
9. **`resolve_failure`** — génère des tâches de réparation puis retente la tâche ; profondeur limitée (`max_resolution_depth = 5`).

### Structure du code

```text
main.py                  Point d'entrée (une demande, tout dans le même terminal)
server.py                Point d'entrée du serveur (modèle chargé, debug complet)
client.py                Point d'entrée du client utilisateur (conversation)
agent/
  cli.py                 Arguments CLI, configuration du logging, lancement
  server.py              Serveur TCP : exécute les demandes, relaie le déroulement aux clients
  client.py              Client : envoie les demandes, affiche étapes, commandes et résultats
  protocol.py            Protocole serveur/client (JSON, un message par ligne)
  events.py              Résumés lisibles des nœuds du graphe envoyés au client
  interaction.py         Étapes modifiables par le client (texte, relecture, retour en arrière)
  config.py              AgentConfig (modèle, workspace, limites)
  graph.py               Nœuds et construction du StateGraph LangGraph
  toolsearch.py          Recherche, analyse et installation de packages
  llm.py                 Wrapper ChatOllama + sorties structurées Pydantic
  models.py              Modèles Pydantic et AgentState
  execution.py           Exécution des commandes shell (hôte ou conteneur)
  sandbox.py             Conteneur Docker par projet + venv persistant (--docker)
  tools.py               Registre des outils générés (.agent/tools.json)
  package_registry.py    Registre des paquets vérifiés (.agent/packages.json) + recherche bge-m3
  package_advisor.py     Description LLM des paquets, paquets utilisables pour une tâche
  rag.py                 RAG documentation PyPI : chunking multi-niveau, embeddings bge-m3, index FAISS
  create_pdf.py          Conversion du JSON PyPI en PDF (ancien pipeline PageIndex, plus utilisé)
  logger.py              Logging console + fichier, chronométrage des étapes
  prompts/*.txt          Prompts de chaque rôle (planner, evaluator, package_queries, ...)
bench/
  phoenix_bench.py       Bench de la recherche de packages dans Arize Phoenix (top 3, rappel, MRR, temps)
  codegen_bench.py       Bench de l'agent de code (génération → test → vérification → correction)
  codegen_prompts/       Versions des prompts de code comparées par codegen_bench.py
  stage_bench.py         Bench étape par étape (entrées figées), suivi dans Phoenix
  rag_bench.py           Bench du RAG (sections vs multi-niveau), suivi dans Phoenix
  registry_bench.py      Bench de la sauvegarde des paquets (RAG du registre + usage), Phoenix
  registry_cases.json    Tâches du bench registre (2 par paquet + 5 sans paquet adapté)
  fixtures/registry_packages.json  20 fiches de paquets (format register_tools)
  common.py              Configuration et outils Phoenix communs aux benchs
  fixtures/stages.json   Entrées/sorties figées de chaque étape (run de référence)
  search_cases.json      Demandes du bench et packages attendus
  rag_cases.json         Packages du bench RAG et passages install/usage attendus (regex)
  fixtures/rag/*.json    Docs PyPI figées du bench RAG
  results/               Résultats JSON des runs
```

## Installation

### 1. Environnement Python

Utiliser le venv `.venv` (l'ancien `.env_agentic` est cassé) :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Ollama

```bash
ollama serve
ollama pull qwen2.5:3b
ollama pull bge-m3
```

Un autre modèle peut être choisi avec `--model` ou `export OLLAMA_MODEL=...`. L'**agent de code** (génération, valeurs de test et correction des outils Python : `tool_generator`, `tool_tester`, `tool_fixer`) peut utiliser un modèle à part avec `--code-model` ou `export OLLAMA_CODE_MODEL=...` ; le vérificateur reste sur `--model`.
Le modèle d'embedding `bge-m3` est en dur (`EMBED_MODEL` dans `agent/rag.py`) et doit être installé, sinon l'analyse des packages échoue.

### 3. SearXNG (obligatoire)

La recherche de packages interroge `http://localhost:8080/search` et **échoue sinon** (`ConnectionRefusedError`). Le conteneur s'arrête au redémarrage de la machine/WSL, il faut le relancer avant chaque session :

```bash
docker start searxng
```

Plusieurs moteurs sont disponibles dans l'instance SearXNG. Le choix se fait avec `searxng_engines` dans `AgentConfig` (noms séparés par des virgules, `""` = moteurs par défaut de l'instance). **Défaut : `startpage,presearch,yandex,seznam,marginalia`** : ces moteurs respectent `site:pypi.org`, et comme chacun finit par être suspendu (`too many requests`), les combiner garantit qu'au moins deux répondent (11 à 16 résultats PyPI par requête sur 4 requêtes consécutives). Yahoo, ancien défaut, renvoie une `parsing error` depuis SearXNG 2026.9 ; Bing ignore `site:` ; le moteur `pypi` renvoie 0 résultat (challenge JavaScript).

⚠️ **Les moteurs de SearXNG se font bloquer** après quelques requêtes rapprochées (CAPTCHA DuckDuckGo, `too many requests` pour Brave, Startpage, Presearch, `HTTP error 403` pour Google, `access denied` pour Qwant). SearXNG renvoie alors 0 résultat **sans erreur HTTP** ; l'agent lit le tableau « Messages from the search engines » de la page et logue un `WARNING SearXNG: moteur(s) en erreur pour '<requête>': {moteur: erreur}`. Pour vérifier à la main :

```bash
curl -s 'http://localhost:8080/search?q=qrcode+site:pypi.org' | python3 -c "import sys; h=sys.stdin.read(); print(h.count('<article class=\"result'), 'résultats |', [e for e in ('CAPTCHA','too many requests','access denied','timeout') if e in h] or 'ok')"
```

## Utilisation

```bash
python main.py --id 1 --workspace /tmp/ev_test "telecharge une image de chien"
```

Dans un conteneur Docker (les paquets s'installent dans `projet_<id>/.venv`) :

```bash
python main.py --id 1 --docker --workspace /tmp/ev_test "telecharge une image de chien"
```

Ou en mode interactif :

```bash
python main.py --id 1
```

Paramètres :

```text
--id          Identifiant de l'IA / workspace (projet_<id>)
--model       Modèle Ollama (défaut : qwen2.5:3b)
--code-model  Modèle de l'agent de code : génération, test et correction des outils (défaut : --model)
--workspace   Racine des workspaces (défaut : AI_Workspace)
--ollama-url  URL de l'API Ollama
--timeout     Timeout d'une commande shell (s)
--log-level   Niveau de log console : DEBUG, INFO, WARNING, ERROR (défaut : INFO)
--reset       Supprime les outils générés (et, avec --docker, le conteneur et le venv) avant de lancer
--docker      Exécute les commandes dans un conteneur Docker du projet (ou AI_DOCKER=1)
--docker-image  Image du conteneur (défaut : agent-langchain-sandbox:latest, construite depuis docker/)
--savegraph   Sauvegarde le graphe en PNG
```

Codes de retour : `0` succès, `1` échec de la demande, `2` argument invalide, `4` exception, `5` erreur Docker, `130` interruption (Ctrl+C).

### Mode serveur / client

Le modèle tourne dans un **serveur** ; l'utilisateur lui parle depuis un **client** dans un autre terminal.

Terminal 1 — serveur (charge l'agent une fois, affiche tout le debug) :

```bash
source .venv/bin/activate && python server.py --id 1 --workspace /tmp/ev_test
```

Terminal 2 — client (conversation) :

```bash
source .venv/bin/activate && python client.py
```

- **Serveur** : console en `DEBUG` par défaut (`--log-level` pour changer, ou `AI_SERVER_LOG_LEVEL`), mêmes options que `main.py` (`--model`, `--code-model`, `--docker`, `--reset`, …) plus `--host` / `--port` (défaut `127.0.0.1:8765`, ou `AI_SERVER_HOST` / `AI_SERVER_PORT`). Une seule demande s'exécute à la fois ; un second client attend (`busy`). Arrêt : Ctrl+C ou `kill` (SIGTERM).
- **Client** : chaque saisie est une demande. Il affiche les étapes du graphe au fil de l'eau (plan, tâche choisie, commandes prévues, commandes exécutées avec stdout/stderr, recherche et test d'outils, évaluation, résolution) puis le résultat final avec la sortie de chaque tâche réussie. Les sorties de commandes sont limitées à 15 lignes (le détail est dans le log serveur).
  - **Test d'un outil** : le client affiche la commande de test et un résumé de la cause probable de l'échec (`Échec : le code appelle une fonction du paquet avec de mauvais arguments (…)`, module manquant, erreur HTTP, délai dépassé, arguments de test incorrects…), ou le nombre de fichiers produits en cas de succès. L'erreur brute (stdout/stderr complets) reste dans le terminal et le log du serveur (`RÉSULTAT DU TEST`).
  - Les logs du serveur (dont les warnings SearXNG et les erreurs d'installation) restent côté serveur ; `/verbose` (ou `--verbose`) les affiche aussi dans le client ;
  - `/etapes` : liste les étapes numérotées de la session (`✎` = modifiable) ;
  - `/m <N>` (ou `/modifier <N>`, sans numéro : choix dans la liste) : modifie l'étape `N`, même après la fin de la demande ;
  - `/reprendre <checkpoint_id>` : reprend une exécution depuis un checkpoint ;
  - `/aide`, `/quitter` (ou Ctrl+D).
  - Demande unique : `python client.py "affiche la date du jour"` (code retour `0` succès, `1` échec, `3` serveur injoignable).
- Si le client se déconnecte en cours de route, la demande continue sur le serveur (visible dans son terminal et son log).
- Les demandes successives partagent le thread LangGraph `--id` (comme des lancements successifs de `main.py`).

### Modifier les étapes depuis le client

Depuis le client, l'utilisateur peut corriger l'agent pendant qu'il travaille. Les étapes suivantes sont modifiables :

| Étape | Nœud | Ce qu'on modifie | Reprise depuis |
|---|---|---|---|
| Planification | `plan`, `resolve_failure` | modifier, ajouter ou supprimer des tâches (bloc `[id] titre` + `entrée:` / `sortie:` / `après:`, `[] titre` pour une nouvelle tâche) | la sélection de la première tâche |
| Commandes d'une tâche | `prepare_task` | commandes shell (séparées par `---`) et `attendu:` (`IMPOSSIBLE` déclenche une recherche de paquet) | l'exécution des commandes |
| Code généré | `construct_code_for_package`, `verify_code_package` (correction) | script Python de l'outil | le test de l'outil |
| Commande de test d'un paquet CLI | `execute_code_for_package`, `verify_code_package` | commande shell | le test de l'outil |
| Recherche de paquets | `search_tools` | requêtes (une par ligne : modifier, ajouter, supprimer) | la recherche, avec ces requêtes au lieu de celles du LLM |

**Côté utilisateur** : les étapes affichées sont **numérotées** pour toute la session (`[12] ▸ Préparation de la tâche ✎`) ; `✎` marque une étape modifiable. **N'importe quelle étape modifiable déjà passée peut être modifiée, à tout moment** :
- **pendant une demande** : touche `m`. Le client liste les étapes modifiables (les 15 dernières) et demande le numéro ; Entrée vide choisit l'étape qui vient de s'afficher, `a` annule ;
- **après la fin de la demande** : `/m <N>` à l'invite `vous >`. Le serveur relance l'agent depuis l'étape `N` (embranchement de son checkpoint) et le client affiche la suite comme une demande ;
- une étape d'une demande précédente, ou d'une branche abandonnée, reste modifiable : l'agent repart de son checkpoint.

Juste après une étape modifiable, le client affiche `✎ [m] modifier … (ou une autre étape) · [Entrée] continuer` (le temps restant n'est pas affiché). Le code généré est affiché avant (40 premières lignes).
- Sans action, l'étape est acceptée au bout de 5 s (`--delay`, ou `AI_CLIENT_DELAY` ; `0` ou `--no-interact` désactivent l'interaction). Pendant le compte à rebours, les étapes ordinaires continuent de s'afficher au-dessus.
- `m` (ou `e`) **met en pause le compte à rebours et l'affichage des étapes suivantes**, demande le numéro de l'étape (Entrée = celle-ci), et ouvre le texte dans l'éditeur (`--editor`, sinon `$VISUAL`, `$EDITOR`, `nano`, `vim`, `vi` ; sans éditeur, saisie dans le terminal terminée par une ligne `.`). Enregistrer et quitter envoie la modification. Si le texte n'a pas changé, l'affichage reprend là où il était.
- Un texte invalide (dépendance inconnue ou circulaire, Python invalide, plus aucune commande…) est refusé avec la raison, et le client propose de le corriger.
- L'interaction n'est active que si l'entrée et la sortie du client sont un terminal (Linux/macOS).

**Côté agent** : l'interaction **ne met jamais l'agent en pause**. Il continue pendant que l'utilisateur lit ou modifie une étape.
- Chaque étape est rattachée à son checkpoint LangGraph (mode de stream `checkpoints`). Une modification est lue entre deux nœuds, donc à la fin du nœud en cours. L'agent crée alors un embranchement du checkpoint de l'étape modifiée avec `graph.update_state(config, valeurs, as_node=…)` et **repart de ce point**. Tout ce qui a été fait après l'étape est abandonné : c'est une nouvelle *branche*. Le client ignore les étapes de l'ancienne branche qu'il n'avait pas encore affichées.
- Pour que le retour en arrière soit exact, le code de l'outil (`tool_code`) et les requêtes (`search_queries`, `search_override`) sont dans l'état du graphe, donc dans les checkpoints. Le fichier de l'outil est réécrit depuis l'état avant chaque test. Les effets hors du workspace (paquets installés, fichiers produits) ne sont pas annulés.
- Si le graphe se termine alors qu'une étape est encore ouverte côté client (compte à rebours ou édition en cours), le résultat n'est envoyé qu'une fois l'étape fermée (attente maximale 30 min). Une modification arrivée à ce moment-là relance l'agent depuis l'étape modifiée.
- Le serveur garde les revues de toutes les demandes du client (un `RunControl` par connexion) : une modification reçue hors demande (`/m N`) lance une nouvelle exécution, `AgentGraph.run(edit=…)`, qui part directement du checkpoint modifié (événement `edit_applied`, branche 1, puis les étapes et le `result`). Les revues sont perdues à la déconnexion du client ou au redémarrage du serveur.
- Protocole (voir `agent/protocol.py`) : la demande porte `"interactive": true`. Chaque événement `node` porte sa `branch` et, s'il est modifiable, une `review`. Le client répond `review_done`, `edit` (texte modifié) ou `edit_cancel`. Le serveur répond `edit_applied` (nouvelle branche) ou `edit_rejected`.
- Les checkpoints autorisent explicitement les modèles Pydantic de l'état (`Package`…) à la désérialisation (`allowed_msgpack_modules`), relue lors d'un retour en arrière.

## Evaluation

Tous les benchs sont suivis dans [Arize Phoenix](https://github.com/Arize-ai/phoenix) (interface web locale, sans clé API). Lancer le serveur dans un autre terminal avant les benchs :

```bash
PHOENIX_WORKING_DIR=.phoenix phoenix serve   # UI sur http://localhost:6006
```

### Lire les métriques

Chaque bench lance une tâche par **cas** (une demande, un package, une tâche…) puis calcule des **métriques par cas** ; les tableaux donnent la **moyenne sur tous les cas** (ou `réussis/total`). Dans Phoenix, chaque métrique est une colonne de l'expérience, et chaque ligne garde la sortie et la trace complète du cas.

- **Booléen** (`True`/`False`) : moyenne = proportion de cas réussis. `0,95` sur 40 cas = 38 cas réussis.
- **Rang** : position (1 = premier) du premier élément attendu dans une liste classée (candidats, chunks, paquets).
- **top N** (`hit_top3`, `rag_top1`…) : l'élément attendu est dans les N premiers. C'est ce qui compte quand l'agent n'exploite que les N premiers (3 packages analysés, 3 paquets installés proposés).
- **trouvé** (`hit_any`, `rag_topk`) : l'élément attendu est quelque part dans la liste, quel que soit son rang.
- **MRR** (*Mean Reciprocal Rank*) : moyenne de `1/rang` (0 si absent). 1,00 = toujours premier ; 0,50 = en moyenne deuxième ; il distingue « premier » de « troisième » là où le top N ne le fait pas.
- **Non évaluable** : un cas où la métrique n'a pas de sens (ex. rang du bon paquet pour une tâche qui n'en a pas) est affiché `n/a` dans Phoenix et exclu de la moyenne.
- **Bruit** : Ollama n'est pas strictement déterministe ; un écart d'un cas entre deux runs identiques n'est pas significatif.

### Bench de la recherche de packages (Phoenix)

`bench/phoenix_bench.py` teste uniquement la recherche (sans installation) sur les 8 demandes de `bench/search_cases.json`. Chaque run est une *expérience* du dataset `agent-search-packages` : scores par cas (`hit_top3`, `hit_any`, `reciprocal_rank`, `time_s`), traces de chaque appel LLM, comparaison des expériences entre elles.

```bash
python bench/phoenix_bench.py --label defaut --pause 5
python bench/phoenix_bench.py --label sans_prerank --set search_prerank=false
```

- `--set option=valeur` : surcharge une option d'`AgentConfig` (ex. `search_prerank=false`), pour les ablations ;
- `--pause <s>` : pause entre deux cas, pour limiter le blocage des moteurs ;
- les liens vers le dataset et l'expérience sont affichés en fin de run.

Chaque cas de `search_cases.json` liste **plusieurs packages acceptables** (`expected`, ex. `pypdf`, `pdfplumber`, `pymupdf`… pour extraire le texte d'un PDF) : le cas est réussi dès que l'un d'eux sort.

| métrique (colonne) | définition |
|---|---|
| `hit_top3` (top 3) | un package attendu est parmi les 3 premiers candidats, c'est-à-dire parmi ceux que l'agent analysera vraiment (`max_packages_analyzed`) |
| `hit_any` (trouvé) | un package attendu est dans la liste finale des candidats, à n'importe quel rang |
| `reciprocal_rank` (MRR) | `1/rang` du premier package attendu dans la liste finale, 0 s'il est absent |
| `time_s` (temps/cas) | durée de `identify_required_tool` + `search_packages` pour le cas (appels LLM, SearXNG, PyPI) |

Résultats (8 cas, `qwen2.5:3b`, moteur Yahoo) :

| expérience | top 3 | trouvé | MRR | temps/cas |
|---|---|---|---|---|
| configuration par défaut | 8/8 | 8/8 | 0,92 | 9,0 s |
| pipeline d'origine (options 1 à 5 désactivées) | 6/8 | 6/8 | 0,69 | 2,5 s |
| sans 1 (requêtes multiples) | 7/8 | 7/8 | 0,79 | 5,1 s |
| sans 2 (noms proposés par le LLM) | 7/8 | 7/8 | 0,81 | 6,0 s |
| sans 3 (classement LLM) | 8/8 | 8/8 | 0,83 | 6,3 s |
| sans 4 (filtre PyPI) | 6/8 | 6/8 | 0,67 | 6,3 s |
| sans 5 (normalisation) | 7/8 | 8/8 | 0,84 | 7,0 s |
| avec 7 (demande transmise) | 7/8 | 7/8 | 0,88 | 6,9 s |

Les lignes « sans N » désactivent une seule étape du pipeline (numéros de la section [Flux détaillé](#flux-détaillé)) : une baisse par rapport à la configuration par défaut mesure ce que cette étape apporte.

### Bench du RAG de documentation (Phoenix)

`bench/rag_bench.py` rejoue les retrievals **de production** (`extract_installation_context`, `extract_usage_context`) sur 17 docs PyPI figées (`bench/fixtures/rag/`) et vérifie que le contexte contient le passage attendu (regex de `bench/rag_cases.json`, indépendante du découpage). Chaque variante est une expérience Phoenix du dataset `agent-rag-docs` ; la sortie de chaque cas contient les contextes envoyés au LLM et le détail des retrievals (requête, rang, score, section, `via_sentence` = phrase qui a fait remonter la section). Rapport JSON dans `bench/results/rag_<label>.json`, log dans `bench/.rag_cache/logs/`.

```bash
python bench/rag_bench.py --variants base ml --llm-install --label base_vs_ml
python bench/rag_bench.py --no-phoenix        # sans Phoenix
```

Pour chaque package, `rag_cases.json` donne deux regex : la commande d'installation attendue (`install`, ex. `pip install yt-dlp`) et un exemple d'usage attendu (`usage`). Une regex ne dépend pas de la façon dont la doc est découpée, ce qui permet de comparer des découpages différents. Il y a 17 packages ; l'un n'a pas de regex d'installation, d'où les totaux sur 16.

| métrique (colonne) | définition |
|---|---|
| `install_hit` (install dans le contexte) | la commande d'installation attendue apparaît dans le texte réellement envoyé au LLM pour l'installation |
| `install_mrr` (MRR install) | `1/rang` du premier chunk contenant cette commande, parmi les 10 premiers chunks de la requête d'installation (0 au-delà) |
| `usage_hit` (usage dans le contexte) | l'exemple d'usage attendu apparaît dans le contexte « usage » envoyé au LLM |
| `usage_mrr` (MRR usage) | meilleur `1/rang` de l'exemple d'usage sur les 3 requêtes d'usage (top 10) |
| `ctx_install` / `ctx_usage` (contexte install / usage) | taille en caractères des deux contextes : plus c'est court, plus le petit LLM s'y retrouve |
| `install_cmd` (commande extraite par le LLM, `--llm-install`) | après `analyze_installation`, la liste `install_commands` renvoyée par le LLM contient la commande attendue ; c'est le résultat de bout en bout (retrieval + LLM) |

« dans le contexte » mesure le retrieval seul, « commande extraite » mesure ce que le LLM en fait : l'écart entre les deux est la part d'échec due au LLM.

| variante | install dans le contexte | MRR install | usage dans le contexte | MRR usage | contexte install / usage | commande extraite par le LLM |
|---|---|---|---|---|---|---|
| `base` (sections) | 13/16 | 0,82 | 16/17 | 0,92 | 838 / 3 576 car. | 10/16 |
| `ml` (multi-niveau) | **16/16** | **0,97** | **17/17** | **0,97** | 1 037 / 4 215 car. | 10/16 |

Le retrieval n'est plus le goulot : avec `ml`, la commande est toujours dans le contexte mais `qwen2.5:3b` renvoie une liste vide pour 6 packages (httpx, pdfplumber, segno, gtts, icrawler, yt-dlp) ; c'est l'extraction `analyze_installation` qu'il faut améliorer.

#### Nombre de chunks donnés au LLM (`--k`)

`python bench/rag_bench.py --variants base ml --k 1 2 3 4 5 --llm-install --label topk_pypi`. k = nombre de chunks gardés pour l'installation, et par requête d'usage (3 requêtes). Mêmes métriques que ci-dessus : augmenter k fait entrer plus souvent le bon passage dans le contexte, mais allonge ce contexte.

| variante | install dans le contexte | usage dans le contexte | contexte install / usage | commande extraite par le LLM |
|---|---|---|---|---|
| `base` k=1 | 16/16 | 15/17 | 136 / 1 749 car. | 16/16 |
| `base` k=2 | 16/16 | 16/17 | 421 / 2 849 car. | 15/16 |
| `base` k=3 | 16/16 | 16/17 | 980 / 3 593 car. | 11/16 |
| `base` k=4 | 16/16 | 16/17 | 1 626 / 4 432 car. | 7/16 |
| `base` k=5 | 16/16 | 17/17 | 2 566 / 5 144 car. | 6/16 |
| **`ml` k=1** | **16/16** | 16/17 | **139** / 1 665 car. | **16/16** |
| `ml` k=2 | 16/16 | 17/17 | 480 / 3 197 car. | 15/16 |
| `ml` k=3 | 16/16 | 17/17 | 1 180 / 4 163 car. | 12/16 |
| `ml` k=4 | 16/16 | 17/17 | 1 979 / 4 825 car. | 8/16 |
| `ml` k=5 | 16/16 | 17/17 | 2 661 / 5 211 car. | 7/16 |

Avant la section PyPI, `ml` k=1 était à 15/16 dans le contexte et 15/16 extraites (échec : yt-dlp, top-1 = « INSTALLATION > UPDATE » → `yt-dlp -U`), et `base` k=1 à 12/16 et 14/16.

- La taille du contexte est le vrai facteur : à commande toujours présente, l'extraction chute de 16/16 (k=1) à 7/16 (k=5). **Top-1 multi-niveau** est retenu pour l'installation (`rag_install_k=1`).
- Pour l'installation, `base` égale maintenant `ml` (la section PyPI ressort toujours en premier) ; `ml` garde l'avantage sur l'usage (MRR 0,97 contre 0,92).
- Bruit : Ollama n'est pas strictement déterministe, ±1 cas entre deux runs identiques.
- `usage` : seul le retrieval est mesuré (pas encore d'évaluation LLM de l'usage), `rag_usage_k` reste à 3.

### Bench étape par étape

`bench/stage_bench.py` teste chaque étape de `ToolSearchService.search_packages` **séparément**, sur des entrées figées : un run de référence (`--snapshot`, configuration par défaut) enregistre l'entrée et la sortie de chaque étape dans `bench/fixtures/stages.json`. Une étape rejouée ne dépend ainsi ni du bruit des étapes précédentes, ni de SearXNG (sauf `search`). Chaque étape a son dataset Phoenix `etape-<nom>`.

| étape | entrée figée | métriques |
|---|---|---|
| `identify` | demande + tâche | spécification complète |
| `queries` (1) | spécification | nombre de requêtes, courtes (≤ 8 mots), distinctes |
| `search` | requêtes | package attendu trouvé, MRR, nombre de résultats |
| `guess` (2) | spécification | top 3, trouvé, noms valides sur PyPI |
| `normalize` (5) | résultats bruts | packages attendus conservés, nombre retiré |
| `filter` (4) | candidats normalisés | packages attendus conservés, top 3, nombre retiré |
| `rank` (3) | candidats filtrés | top 3, MRR, plafond (attendu présent en entrée) |

| métrique | définition |
|---|---|
| `spec_complete` (spécification complète) | la spécification d'outil a ses 4 champs non vides : `name`, `description`, `input`, `output` |
| `n_requetes` | nombre de requêtes de recherche générées (3 visées) |
| `requetes_courtes` | toutes les requêtes font 8 mots ou moins (une phrase entière ramène peu de résultats sur SearXNG) |
| `requetes_distinctes` | aucune requête n'est en double (en ignorant la casse) |
| `hit_any`, `hit_top3`, `reciprocal_rank` | comme dans le bench de recherche, sur la liste en sortie de l'étape |
| `n_resultats` / `n_valides` / `n_sortie` | nombre de packages en sortie de l'étape ; pour `guess`, noms proposés qui existent vraiment sur PyPI |
| `attendu_conserve` | 1 si l'étape n'a retiré **aucun** package attendu qui était présent en entrée (une étape de filtrage ne doit pas perdre la bonne réponse) |
| `n_retires` | nombre de candidats retirés par l'étape (entrée − sortie) |
| `plafond` | un package attendu est présent **en entrée** de l'étape : sans lui, l'étape ne peut pas réussir, un échec est alors dû aux étapes précédentes |
| `time_s` | durée de l'étape seule |

```bash
python bench/stage_bench.py --snapshot --label defaut     # recrée les entrées figées puis teste tout
python bench/stage_bench.py --label essai                 # réutilise les entrées figées
python bench/stage_bench.py --stage filter --label seuil1000 --set search_min_monthly_downloads=1000
```

`identify` 8/8 complètes (1,3 s) · `queries` 3 requêtes courtes et distinctes (0,8 s) · `search` attendu trouvé 7/8, MRR 0,43, 21 résultats (1,9 s) · `guess` top 3 8/8, 2,6 noms valides (1,0 s) · `normalize` aucune perte, −4 doublons/URL invalides · `filter` −10 candidats, top 3 8/8, mais perte d'un attendu dans 3 cas (`youtube-dl`, `pytube`, `pyqrcode`, `tts` : tous abandonnés depuis plus de 3 ans, à retirer des attendus) · `rank` top 3 8/8, MRR 1,00 (0,7 s).

La recherche SearXNG seule classe mal (MRR 0,43) : ce sont les noms proposés par le LLM (2) et le classement (3) qui font remonter le bon package.

### Bench de la sauvegarde des paquets (Phoenix)

`bench/registry_bench.py` remplit le registre d'un workspace temporaire avec **20 paquets** (`bench/fixtures/registry_packages.json`, fiches au format de `register_tools` : requests, yt-dlp, pillow, pandas, qrcode, pypdf, beautifulsoup4, markdown, openpyxl, gtts, httpie, matplotlib, python-docx, csvkit, black, speedtest-cli, cryptography, pyyaml, deep-translator, psutil). **Rien n'est installé** : on teste ce que le modèle fait des fiches. `bench/registry_cases.json` : 2 tâches par paquet + 5 tâches sans paquet adapté (mail SMTP, zip, OCR, SQLite, découpe vidéo).

Chaque cas a un paquet attendu (`expected`) et un **marqueur** (`marker`) : la chaîne qui prouve que le paquet est utilisé dans une commande (nom de la commande CLI, ex. `yt-dlp`, `gtts-cli`, ou nom du fichier d'outil Python, ex. `resize_image.py`). On appelle **positive** une tâche qui a un paquet attendu (40 cas), et **négative** une tâche pour laquelle aucun des 20 paquets ne convient (5 cas, `expected = null`).

**Test `retrieval`** (dataset `agent-registry-retrieval`, 45 cas) : le RAG retrouve-t-il le bon paquet à donner au modèle ? Il appelle le vrai nœud `find_installed_packages` : RAG bge-m3 sur le registre (3 paquets les plus proches, similarité ≥ `registry_min_score`), puis vérification LLM de chaque paquet (`package_matcher`). Le paquet est **« retrouvé »** par le RAG et **« retenu »** s'il est aussi accepté par le LLM.

| métrique | cas évalués | définition |
|---|---|---|
| `rag_top1` | positifs | le bon paquet est le **premier** retrouvé par le RAG (avant le LLM) |
| `rag_topk` (colonne `rag_top3`) | positifs | le bon paquet est parmi les 3 retrouvés par le RAG, donc il sera bien présenté au LLM |
| `rag_rr` | positifs | `1/rang` du bon paquet dans la liste du RAG (MRR) |
| `selected_ok` | tous | **la métrique principale** : positif → le bon paquet fait partie des paquets retenus ; négatif → aucun paquet n'est retenu |
| `selected_precision` | tous | part des paquets retenus qui sont le bon paquet (1 retenu sur 2 corrects → 0,5) ; négatif : 1 si rien n'est retenu, sinon 0 |
| `false_positive` | tous | au moins un paquet **autre** que le bon a été retenu (plus c'est bas, mieux c'est) |
| `time_s` | tous | durée du nœud (embedding de la tâche + appels LLM en parallèle) |

**Test `usage`** (dataset `agent-registry-usage`, 40 cas positifs) : le modèle utilise-t-il correctement le paquet ? Par défaut (`--hints oracle`), on donne au modèle le **bon** paquet, pour mesurer l'usage indépendamment du RAG : `PackageAdvisor.match` rédige la description et l'exemple pour la tâche, puis le vrai nœud `prepare_task` produit les commandes. Avec `--hints rag`, les indices viennent du pipeline complet (`find_installed_packages`).

| métrique | définition |
|---|---|
| `matcher_accepts` | le LLM vérificateur (`package_matcher`) a jugé le bon paquet utilisable. S'il le refuse, l'exemple vérifié de la fiche est donné quand même, pour que la suite du test reste mesurable |
| `not_impossible` | le plan est exécutable : `expected` n'est pas `IMPOSSIBLE` et la liste de commandes n'est pas vide. Un échec ici relance une recherche de paquet sur internet alors que le paquet est installé |
| `uses_package` | une des commandes contient le marqueur du paquet (sa commande CLI ou le fichier de son outil) : le modèle a bien pris le paquet proposé |
| `no_reinstall` | aucune commande `pip install` / `apt install` : le modèle a compris que le paquet est déjà installé |
| `bash_syntax` | chaque commande passe `bash -n` (syntaxe shell valide : guillemets fermés, pas de texte libre). Une liste vide compte comme un échec |
| `io_files` | tous les noms de fichiers de l'entrée et de la sortie de la tâche (`photo.png`, `budget.csv`…) apparaissent dans les commandes. Les cas sans fichier (ex. « moyenne affichée ») sont exclus |
| `judge` (`--judge-model`) | un second modèle plus gros (`qwen3.5:9b`) lit la tâche, l'indice et les commandes et dit si elles réalisent la tâche. C'est la seule métrique sémantique : elle repère un argument manquant ou un chemin mal recopié, que les contrôles ci-dessus ne voient pas |
| `time_s` | durée de la vérification LLM + `prepare_task` |

```bash
python bench/registry_bench.py --test all --label defaut
python bench/registry_bench.py --test retrieval --label seuil050 --set registry_min_score=0.5
python bench/registry_bench.py --test usage --label juge --judge-model qwen3.5:9b
```

Résultats (`qwen2.5:3b`) ; « – » = test non relancé pour ce run (les prompts du RAG n'avaient pas changé) :

| run | rag_top1 | rag_top3 | selected_ok | false_positive | matcher_accepts | not_impossible | uses_package | bash_syntax | io_files |
|---|---|---|---|---|---|---|---|---|---|
| prompts initiaux | 0,95 | 1,00 | 0,89 | 0,04 | 0,85 | 0,83 | 0,85 | 0,85 | 0,81 |
| `package_matcher` v2 (description avant décision) + sortie `task_planner` explicite | 0,95 | 1,00 | **0,98** | 0,11 | 0,98 | 0,78 | 0,98 | 0,98 | 0,97 |
| + règle « commande écrite ⇒ pas IMPOSSIBLE » (**défaut**) | – | – | – | – | 0,95 | **0,93** | **0,98** | 0,98 | 0,97 |
| même config, 2e run + juge `qwen3.5:9b` | – | – | – | – | 0,95 | 0,95 | 0,98 | 0,98 | 0,97 |

- Le RAG seul met le bon paquet en tête 38 fois sur 40 et toujours dans le top 3 ; les scores des tâches négatives (0,42 à 0,62) recouvrent ceux des positives (≥ 0,47), donc **le seuil ne suffit pas, la vérification LLM est nécessaire** : elle n'a retenu aucun paquet pour les 5 tâches négatives.
- Les `false_positive` restants sont des alternatives valables retenues en plus du paquet attendu (pandas pour couper des colonnes CSV, requests pour lister des liens, csvkit `in2csv` pour un xlsx).
- Prompts initiaux : le planificateur 3B recevait le bon exemple mais rendait `commands=[]` (6 cas) ; après l'ajout de la section SORTIE, il écrivait la bonne commande **et** `IMPOSSIBLE` (8 cas), corrigé par la règle explicite.
- Juge `qwen3.5:9b` : **35/40 (0,875)** plans jugés corrects. Erreurs réelles du 3B : chemin de l'outil mal recopié (`extract_links.py`), argument de sortie oublié (`xlsx_to_csv.py`), argument en trop (`translate.py ... en anglais`, `resize_image.py` avec une taille non demandée) ; un rejet est une erreur du juge (yt-dlp `-o audio.mp3`).

### Bench de l'agent de code

`bench/codegen_bench.py` rejoue les vrais nœuds `construct_code_for_package` → `execute_code_for_package` → `verify_code_package` (corrections comprises) sur **8 paquets** : py3-wget (même spec et même doc que le run « telecharge une image de chat »), requests, httpx, qrcode, segno, markdown, mistune, markdown2. La doc vient du RAG de production sur les docs PyPI figées (`bench/fixtures/rag/`). Les paquets sont installés dans le venv du conteneur (`--docker` obligatoire). Chaque version de prompts est un dossier de `bench/codegen_prompts/`, qui ne contient que les prompts de code qu'elle change ; les autres viennent de `agent/prompts`. Résultats JSONL dans `bench/results/codegen_*.jsonl` (avec le premier script généré).

```bash
python bench/codegen_bench.py --workspace ~/.cache/ev_codegen_bench --models qwen2.5:3b --prompts P0_original P7d_noexample
```

Les métriques ne dépendent pas du vérificateur LLM :

| métrique | définition |
|---|---|
| 1er script OK | le premier script, lancé avec des arguments **fixés** (sans le testeur), finit avec le code 0 et produit un fichier non vide (ou un stdout non vide si la tâche n'écrit pas de fichier) : mesure le générateur seul |
| boucle OK | en fin de boucle (testeur, vérificateur et correcteur réels), le vérificateur a validé **et** le dernier test réussit vraiment |
| faux positifs | le vérificateur a validé un test raté |
| tests joués | nombre moyen de tests avant validation ou abandon (1 = validé du premier coup, 3 = maximum) |

Résultats (`qwen2.5:3b` pour tout l'agent, sortie texte et doc brute pour toutes les versions) :

| prompts | exemples dans le prompt | 1er script OK | boucle OK | faux positifs | tests joués |
|---|---|---|---|---|---|
| `P0_original` (prompts d'origine) | non | 8/8 | 1/8 | 0 | 2,9 |
| `P1_rules` (générateur : règles) | non | 3/8 | 5/8 | 0 | 2,5 |
| `P4_fewshot` (exemple de script + URL d'exemple) | **oui** | 7/8 | 8/8 | 0 | 1,1 |
| `P7_noexample` (règles, aucun exemple) | non | 8/8 | 2/8 | 0 | 2,5 |
| `P7b` (+ règles par type de valeur de test) | non | 8/8 | 4/8 | 0 | 2,2 |
| `P7c` (+ testeur : « FICHIER » retiré du prompt) | non | 8/8 | 5/8 | 0 | 1,9 |
| `P7d` (+ vérificateur : fichier ou résultat affiché) (**défaut**) | non | 8/8 | 6/8 | 0 | 1,5 |

- Avec la sortie texte, le générateur n'est plus le point faible : même les prompts d'origine donnent 8/8 scripts corrects (0/2 sur le run réel avec la sortie JSON). `P1_rules` oublie `import sys` (5 cas).
- Les échecs de boucle viennent du **testeur** : sans exemple, le 3B invente des valeurs (URL sans `https://`, URL inventée, nom de fichier à la place d'un texte Markdown, mot `FICHIER` recopié du prompt) ; et du **vérificateur**, qui lisait « aucun fichier produit » comme un échec pour une tâche qui affiche son résultat (corrigé dans `P7d`).
- `P7d` échoue encore sur requests et httpx : le testeur ne connaît pas d'URL d'image fiable. `P4_fewshot` fait 8/8 grâce à son URL d'exemple, mais elle est écrite pour ces cas : les prompts par défaut n'ont aucun exemple.
- Aucun faux positif : le vérificateur ne valide jamais un test raté (la règle « code retour ≠ 0 ⇒ refusé » s'applique aussi dans le code).

**Contexte du testeur.** Chaque cas a une demande utilisateur et parfois une étape précédente simulée (`CONTEXTS` dans le bench : URL dans la demande, URL dans un JSON de recherche, texte à encoder…, plus un cas témoin sans valeur). `--no-context` retire ce contexte. `valeur reprise` : la première commande de test contient la valeur fournie (7 cas, le témoin est exclu).

| prompts | contexte | boucle OK | faux positifs | tests joués | valeur reprise |
|---|---|---|---|---|---|
| `P7d_noexample` | non | 5/8 | 0 | 1,8 | – |
| `P7d_noexample` (**défaut**) | **oui** | **8/8** | 0 | **1,0** | 6/7 |
| `P8_context` (testeur : « cherche d'abord dans la demande ») | oui | 8/8 | 0 | 1,0 | 6/7 |

- Avec le contexte, tous les outils sont validés du premier test : le testeur reprend l'URL de la demande ou de l'étape précédente au lieu d'en inventer une.
- `P8_context` n'apporte rien et recopie trop : `Crée un QR code pour le texte Wifi maison 1234` au lieu de `Wifi maison 1234`. Le prompt par défaut reste `P7d` ; seul le contexte est ajouté (dans le code).
- Le cas markdown reprend `Rapport mensuel` sans le `#` du titre (compté non repris, mais le test réussit).
- Sans contexte, le même run donne 5/8 (6/8 au run précédent) : un écart d'un cas est du bruit.

**Dossier de test dédié, vidé avant chaque test** (`P7d` + contexte, run de vérification) : boucle 7/8, 0 faux positif, 1,2 test en moyenne ; chaque test ne voit que ses propres fichiers. Le cas raté (mistune) ne vient pas du dossier : le testeur reprend la demande (`convertis du markdown en html`) comme texte de test et le vérificateur 3B refuse le HTML correct obtenu (même résultat avec la détection par ctime essayée entre-temps, abandonnée car le dossier de test est temporaire).

## Logs et suivi des performances

- **Console** : niveau `INFO` (modifiable avec `--log-level`) ; `DEBUG` par défaut pour `server.py`.
- **Client** (`client.py`) : tous les messages échangés avec le serveur dans `logs/client_<date>.log` (`--log-dir` pour changer), chemin affiché à la sortie. On y trouve aussi les revues (passée, modifiée, annulée) et les événements obsolètes ignorés.
- **Modifications** (serveur, logger `agent.interaction` / `agent.graph`) : revue ouverte et fermée, modification reçue, refusée (avec le texte en `DEBUG`) ou appliquée (branche et checkpoint de reprise).
- **Fichier** : niveau `DEBUG` complet (prompts, README extraits, code généré, stdout/stderr complets) dans `projet_<id>/.agent/logs/run_<date>.log`, avec un lien `latest.log` vers le dernier run.
- Chaque ligne est écrite sur disque immédiatement : **même si l'exécution est tuée (timeout, `kill -9`, crash), le log contient tout jusqu'à la dernière étape commencée.**
- **Erreurs** : chaque erreur logue le fichier et la ligne de code en cause (traceback) et, s'il existe, le message d'erreur du terminal (stderr de la commande).
- Chaque nœud du graphe, chaque appel LLM et chaque sous-étape d'analyse de package logue son début (`▶`), sa fin avec sa durée (`✔`) ou son échec (`✖`).
- Signaux à chercher en cas d'échec (`grep -E "WARNING|ERROR" latest.log`) :
  - `SearXNG: moteur(s) en erreur` : moteurs bloqués ou cassés (la requête renvoie alors peu ou pas de résultats) ;
  - `Package filtré (...)` : raison du rejet par le filtre métadonnées (âge de la release, téléchargements/mois) ;
  - `Classement LLM vide` : le LLM n'a retenu aucun candidat, l'ordre d'origine est conservé (packages populaires mais souvent hors sujet) ; la liste soumise est en `DEBUG` ;
  - `Test de l'outil sans sortie` : l'outil généré s'exécute sans rien afficher ;
  - `Vérification de l'outil ... plus aucun package candidat` : fin propre de la boucle génération/vérification ;
  - `Paquet abandonné après N tentative(s)` / `Vérificateur positif mais commande en échec` : paquet non sauvegardé ;
  - `Paquets installés proches de la tâche` / `Paquet X (score s) utilisable=...` (INFO) : RAG du registre et décision du LLM, `Registre — scores` en DEBUG ;
  - `Tâche ... toujours IMPOSSIBLE après N recherche(s)` : arrêt au lieu de boucler search → register → prepare.
- **Génération de code** (`DEBUG`, fichier `run_<date>.log`) : chaque appel LLM qui produit du code ou une commande est encadré par `===== CODEGEN <étape> — ENTRÉE =====` (prompt système et prompt utilisateur complets) puis `— SORTIE =====` (réponse brute du LLM, code/commande après nettoyage des blocs ```` ``` ````, fichier écrit) et `===== FIN CODEGEN <étape> =====`. Étapes concernées : `construct_code_for_package` (outil Python), `execute_code_for_package (python|cli)` (valeurs de test et commande), `verify_code_package (python|cli)` (verdict, et commande corrigée en mode `cli`) et `fix_tool_code` (script corrigé). Le résultat de la commande de test suit (`RÉSULTAT DU TEST`, stdout/stderr complets), puis les fichiers produits par le test (`Fichiers produits par le test`, après `Dossier de test de l'outil (vidé)`). Le modèle utilisé est indiqué à chaque appel (`LLM tool_generator (qwen2.5:3b)`). Pour les extraire : `grep -n CODEGEN latest.log`.
- **Fichier RAG** : `projet_<id>/.agent/logs/rag_<date>.log` (lien `latest_rag.log`) ne contient que les logs `agent.rag`, en `DEBUG` :
  - taille du document (métadonnées / README), avec un avertissement si le README fait moins de 200 caractères ;
  - chunking : nombre de chunks, tailles min/moy/médiane/max, puis chaque chunk (`#id [section] taille : aperçu`), signalé `⚠ très court` (< 50 car.) ou `⚠ > max_chars` ;
  - embeddings : batches, dimension, norme brute, avertissement si un vecteur est nul ou non fini ;
  - index : nombre de vecteurs par type (`chunk`, `sentence`), similarité cosinus moyenne/min/max entre chunks (proche de 1 = chunks peu discriminants) ;
  - retrieval : bloc `===== RETRIEVAL INSTALLATION|USAGE =====`, puis pour chaque requête son texte complet (`REQUÊTE i/n : '...'`) et le top-k avec score, id, section et aperçu, plus en DEBUG la phrase qui a fait remonter la section (`via sentence`) (avertissement si le meilleur score est < 0,4) ; ensuite `SECTIONS RETENUES` (`✔` chunk, score, section), les chunks non retenus (`✘`, DEBUG) et le contexte exact envoyé au LLM (`CONTEXTE ENVOYÉ AU LLM` … `FIN CONTEXTE`).
  Pour un index déjà en cache, les statistiques et le détail des chunks sont quand même logués.

Vérifier le RAG d'un run :

```bash
cat AI_Workspace/projet_1/.agent/logs/latest_rag.log
```

Suivre un run en direct :

```bash
tail -f AI_Workspace/projet_1/.agent/logs/latest.log
```

Trouver les étapes les plus lentes :

```bash
grep "terminé en" AI_Workspace/projet_1/.agent/logs/latest.log | sed -E 's/.*terminé en ([0-9.]+)s$/\1s &/' | sort -rn | head
```

## Roadmap

### Phase 1 — architecture IA

- [x] LangChain
- [x] LangGraph
- [x] Ollama
- [x] planification
- [x] exécution Linux
- [x] résolution récursive transformée en boucle LangGraph
- [x] installation expérimentale de packages
- [x] registre d'outils
- [x] architecture Mermaid enregistrée dans le code
- [x] logs fichier + chronométrage des étapes

### Phase 2 — outils et packages

- [x] découverte de packages et documentation (SearXNG + PyPI)
- [x] stocker la documentation des packages (RAG FAISS + bge-m3, remplace PageIndex)
- [ ] générer des outils codés en Python *(code écrit, non validé de bout en bout)*
- [ ] tests automatiques des outils générés *(code écrit, contient des bugs)*
- [ ] remplacement automatique d'un outil défectueux *(code écrit, contient des bugs)*
- [x] enregistrement des paquets vérifiés et de leurs outils (`register_tools`, `.agent/packages.json`)
- [x] réutilisation des paquets installés (`find_installed_packages`, classement `[INSTALLED]`)
- [ ] installation des packages dans un venv dédié au workspace

### Phase 3 - sécurité

- [ ] ajouter des vérifications utilisateurs pour l'IA
- [ ] vérifier la conformité des demandes utilisateurs au bon fonctionnement de l'ordinateur et de l'IA
- [ ] empêcher des attaques sur l'IA
- [x] isoler dans un environnement les packages installés par une IA (venv `projet_<id>/.venv` en mode `--docker`)
- [x] proposer un docker (`--docker`)

### Phase 4 - évaluation

- [~] créer un bench de questions *(recherche de packages seulement : `bench/phoenix_bench.py` ; par étape : `bench/stage_bench.py` ; RAG : `bench/rag_bench.py`)*
- [ ] étendre le bench à l'exécution complète (ex. « télécharge une image de chien »)
- [~] évaluer la réussite de ces fonctions par une IA

### Phase 5 — gateways

- [ ] proposer des modèles adaptés aux différentes tâches
- [ ] prévoir des modèles de secours

### Phase 6 — Interface

- [x] Séparer serveur et utilisateur
- [x] Permettre à l'utilisateur de modifier plan, commandes, code et recherches pendant l'exécution (client)
- [ ] Permettre des conversations longues durées
- [ ] permettre à l'IA d'interroger l'utilisateur sur la demande

### Phase 7 — README

- [x] Ajouter une architecture du code dans le README
- [ ] Ajouter des tests automatiques de vérification de bon fonctionnement

## Références

- Documentation LangGraph : https://langchain-ai.github.io/langgraph/
- Documentation LangChain : https://python.langchain.com/
- Intégration Ollama LangChain : https://python.langchain.com/docs/integrations/chat/ollama/
- SearXNG : https://docs.searxng.org/
