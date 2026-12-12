# BankChat AI

> Assistant conversationnel de support bancaire spécialisé par fine-tuning QLoRA d'un LLM et déployé avec vLLM.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)
![QLoRA](https://img.shields.io/badge/Fine--tuning-QLoRA-7C3AED)
![vLLM](https://img.shields.io/badge/Serving-vLLM-2563EB)
![uv](https://img.shields.io/badge/Dependencies-uv-6E56CF)

## Sommaire

- [Présentation](#présentation)
- [Objectifs](#objectifs)
- [Architecture](#architecture)
- [Stack technique](#stack-technique)
- [Dataset](#dataset)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Configuration](#configuration)
- [Pipeline de réalisation](#pipeline-de-réalisation)
- [Évaluation et résultats](#évaluation-et-résultats)
- [Inférence locale](#inférence-locale)
- [Fusion et export](#fusion-et-export)
- [Déploiement sur Vast.ai](#déploiement-sur-vastai)
- [Tests avec Postman](#tests-avec-postman)
- [Reproductibilité et suivi](#reproductibilité-et-suivi)
- [Limites](#limites)
- [Documentation](#documentation)

## Présentation

**BankChat AI** est un assistant intelligent conçu pour répondre aux questions courantes des clients de la banque de détail. Il adapte un modèle de langage pré-entraîné au domaine bancaire grâce à la méthode **QLoRA (Quantized Low-Rank Adaptation)**.

Le modèle doit produire des réponses claires, professionnelles et polies, et refuser les demandes qui ne concernent pas la banque de détail.

Exemples de sujets pris en charge :

- Activation et blocage d'une carte bancaire ;
- Consultation du solde ;
- Virements bancaires ;
- Contestation d'un paiement ;
- Assistance générale sur les services bancaires de détail.

> [!IMPORTANT]
> Ce projet est strictement pédagogique. Il ne se connecte pas à un système bancaire réel, ne réalise aucune transaction et ne doit pas être utilisé comme assistant bancaire de production.

### Exemple de conversation

**Utilisateur :** How can I block my bank card?

**Assistant :** You can usually block your card through your banking application or by contacting your bank's customer service.

**Utilisateur :** Who won the football match?

**Assistant :** I'm sorry, but I can only assist you with retail banking questions.

Ces réponses sont des exemples illustratifs du comportement attendu, et non des sorties mesurées du modèle.

## Objectifs

- Adapter un LLM open weights à un domaine spécialisé sans réentraîner tous ses paramètres.
- Préparer un dataset d'instructions au format conversationnel.
- Réduire les besoins en mémoire GPU avec la quantification NF4 et LoRA.
- Comparer le modèle de base (baseline) et le modèle fine-tuné sur un jeu de test figé.
- Sauvegarder l'adaptateur, fusionner les poids et exporter un modèle autonome.
- Exposer le modèle via une API compatible OpenAI avec vLLM.
- Tester l'API à distance avec Postman à travers un tunnel SSH.
- Garantir une organisation modulaire et une installation reproductible avec `uv`.

## Architecture

```mermaid
flowchart TD
    A[Dataset Hugging Face] --> B[Nettoyage et exploration]
    B --> C[Format conversationnel JSONL]
    C --> D[Train / Validation / Test]
    M[Qwen2.5-3B-Instruct] --> E[Chargement 4 bits NF4]
    E --> F[Baseline]
    E --> G[LoRA + SFTTrainer]
    D -->|Train / Validation| G
    G --> H[Adaptateur LoRA]
    F --> I[Évaluation comparative]
    H --> I
    D -->|Test figé| I
    H --> J[Fusion avec le modèle de base BF16]
    M --> J
    J --> K[Modèle fusionné]
    K --> L[vLLM - Vast.ai]
    L --> N[Tunnel SSH]
    N --> O[Postman]
```

### Modèle de base

Le modèle retenu par défaut est [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), un LLM de type **Decoder-only**, déjà adapté au suivi d'instructions.

| Critère | Choix |
|---|---|
| Modèle | Qwen2.5-3B-Instruct |
| Taille | Environ 3 milliards de paramètres |
| Licence du modèle | Apache 2.0 |
| Accès | Libre |
| Alternative | Llama-3.2-3B-Instruct (accès soumis à autorisation) |

Qwen est choisi pour son accès libre, sa taille adaptée au projet et son architecture Instruct. Le même modèle de base et le même tokenizer doivent être utilisés à toutes les étapes.

### Principe de QLoRA

QLoRA combine deux techniques :

- **Quantification NF4 (4 bits)** : réduit la mémoire nécessaire au stockage des poids du modèle de base.
- **LoRA** : ajoute de petites matrices entraînables aux couches ciblées, tout en gardant les poids de base gelés.

```mermaid
flowchart LR
    X[Entrée] --> W[Poids de base gelés - 4 bits]
    X --> A[LoRA A entraînable]
    A --> B[LoRA B entraînable]
    W --> S((+))
    B --> S
    S --> Y[Sortie]
```

L'entraînement produit un adaptateur LoRA léger. Pour le déploiement prévu, cet adaptateur est ensuite fusionné avec le modèle de base rechargé en BF16.

## Stack technique

| Technologie | Utilisation |
|---|---|
| Python 3.12 | Langage principal |
| uv | Gestion de l'environnement et des dépendances |
| PyTorch | Calcul tensoriel et entraînement GPU |
| Transformers | Chargement du modèle, tokenizer et génération |
| Hugging Face Datasets | Chargement et préparation du dataset |
| PEFT | Configuration, entraînement et chargement des adaptateurs LoRA |
| bitsandbytes | Quantification 4 bits NF4 |
| TRL | Fine-tuning supervisé avec SFTTrainer |
| Accelerate | Gestion des ressources de calcul |
| PyYAML | Chargement des configurations |
| vLLM | Serveur d'inférence compatible OpenAI |
| Vast.ai | Instance GPU distante |
| SSH | Accès distant et tunnel sécurisé |
| Postman | Tests de l'API |
| Git / Jira | Versionnement et suivi du projet |

## Dataset

Source : [Bitext Retail Banking LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset).

Le dataset contient environ **25 000 paires question/réponse en anglais** avant nettoyage.

| Colonne | Description |
|---|---|
| `instruction` | Question ou demande du client |
| `response` | Réponse de référence |
| `category` | Catégorie bancaire |
| `intent` | Intention du client |

### Préparation

1. Charger le dataset et analyser sa structure.
2. Vérifier les valeurs manquantes, les textes vides et les doublons.
3. Filtrer les réponses trop courtes avec `min_output_length` et documenter les suppressions.
4. Étudier la distribution des catégories et des intentions.
5. Analyser les longueurs en tokens et justifier `max_seq_length` (par exemple à partir du percentile 95 des données de développement, en tenant compte du chat template).
6. Convertir les exemples au format conversationnel et sauvegarder les splits en JSONL.

### Découpage

| Split | Proportion | Rôle |
|---|---:|---|
| Train | 85 % | Apprentissage des adaptateurs |
| Validation | 10 % | Suivi de la loss et choix des hyperparamètres |
| Test | 5 % | Évaluation finale uniquement |

La seed est fixée à `42`. Le jeu de test est conservé à part et ne sert jamais à choisir les hyperparamètres. Les catégories et intentions sont conservées pour l'analyse des résultats ou des exemples de test par catégorie sont préparés séparément.

### Format conversationnel

Exemple d'une ligne JSONL (sur une seule ligne dans le fichier) :

```json
{"messages":[{"role":"system","content":"You are a polite retail banking assistant. Only answer retail banking questions. Politely refuse unrelated requests."},{"role":"user","content":"How can I block my bank card?"},{"role":"assistant","content":"Contact your bank or use your banking application to block your card."}]}
```

Le même `system_prompt`, défini dans la configuration, doit être appliqué pendant l'entraînement, l'évaluation, l'inférence et les requêtes API.

## Structure du projet

Arborescence cible conforme au cahier des charges (les fichiers sont à implémenter ou générer au cours du projet) :

```text
BankChat-AI/
├── configs/
│   ├── dataset_config.yaml
│   └── qlora_config.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   │   ├── train.jsonl
│   │   └── val.jsonl
│   └── eval/
│       └── test.jsonl
├── notebooks/
│   └── qlora_vast.ipynb
├── src/
│   ├── utils.py
│   ├── data/
│   │   └── prepare_dataset.py
│   ├── model/
│   │   ├── loader.py
│   │   └── lora_setup.py
│   ├── training/
│   │   └── train.py
│   ├── evaluation/
│   │   └── evaluate.py
│   └── inference/
│       ├── predict.py
│       └── merge_and_export.py
├── outputs/
│   ├── checkpoints/
│   ├── adapters/
│   ├── logs/
│   └── merged_model/
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation

### Prérequis

- Python 3.12 et `uv` installés ;
- GPU NVIDIA avec au moins **24 Go de VRAM** (ex. RTX 4090), en local ou sur Vast.ai ;
- Plus de **40 Go d'espace disque disponible** ;
- Pilotes NVIDIA, CUDA et version PyTorch compatibles ;
- Git, client SSH et Postman.

### 1. Récupérer le projet

```bash
git clone <URL_DU_DEPOT>
cd <DOSSIER_DU_DEPOT>
```

Remplacer les valeurs entre chevrons par les informations du dépôt réel.

### 2. Installer les dépendances

Lorsque `pyproject.toml` et `uv.lock` sont présents :

```bash
uv python install 3.12
uv sync --locked
```

Pour initialiser le projet si ces fichiers ne sont pas encore créés :

```bash
uv init --python 3.12
uv add torch transformers datasets peft trl bitsandbytes accelerate pyyaml
```

Choisir les versions compatibles avec le GPU et CUDA, puis versionner le fichier `uv.lock`. Ne pas réinitialiser un projet déjà configuré.

### 3. Vérifier le GPU

```bash
nvidia-smi
df -h .
uv run python -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU indisponible')"
```

### 4. Accès Hugging Face (si nécessaire)

Aucune authentification n'est normalement requise pour le modèle Qwen retenu. Pour utiliser Llama, accepter au préalable sa licence sur Hugging Face, puis s'authentifier avec un token de lecture :

```bash
uv run hf auth login
```

Ne jamais enregistrer de token dans Git ni dans les fichiers YAML versionnés.

## Configuration

Tous les paramètres doivent être centralisés dans les deux fichiers YAML. Les extraits suivants sont des **propositions de configuration initiale** à adapter à l'implémentation et à valider expérimentalement ; ils ne représentent pas des hyperparamètres optimisés.

### `configs/dataset_config.yaml`

```yaml
dataset_name: bitext/Bitext-retail-banking-llm-chatbot-training-dataset
seed: 42
max_samples: null
min_output_length: 10  # Exemple : préciser l'unité dans le code (caractères ou mots).
split:
  train: 0.85
  validation: 0.10
  test: 0.05
system_prompt: >-
  You are a polite retail banking assistant.
  Only answer retail banking questions.
  Politely refuse unrelated requests.
paths:
  raw: data/raw
  train: data/processed/train.jsonl
  validation: data/processed/val.jsonl
  test: data/eval/test.jsonl
```

### `configs/qlora_config.yaml`

```yaml
base_model_name: Qwen/Qwen2.5-3B-Instruct
seed: 42
max_seq_length: 512  # Valeur provisoire à justifier après l'EDA.

quantization:
  load_in_4bit: true
  bnb_4bit_quant_type: nf4
  bnb_4bit_use_double_quant: true
  bnb_4bit_compute_dtype: bfloat16

lora:
  r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  bias: none
  task_type: CAUSAL_LM
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj

training:
  learning_rate: 0.0002
  per_device_train_batch_size: 2
  per_device_eval_batch_size: 2
  gradient_accumulation_steps: 8
  num_train_epochs: 3
  lr_scheduler_type: cosine
  optim: paged_adamw_8bit
  bf16: true
  gradient_checkpointing: true
  packing: false
  logging_steps: 10
  eval_steps: 100
  save_steps: 100
  output_dir: outputs/checkpoints

generation:
  do_sample: false
  max_new_tokens: 200

paths:
  adapters: outputs/adapters
  logs: outputs/logs
  merged_model: outputs/merged_model
```

Vérifier notamment le support BF16 sur le GPU et ajuster les paramètres selon la VRAM. Le script doit convertir les types YAML vers les types attendus par les bibliothèques et configurer explicitement les stratégies d'évaluation et de sauvegarde.

## Pipeline de réalisation

Les commandes Python ci-dessous décrivent les points d'entrée **prévus**. Les arguments CLI sont proposés : ils doivent être implémentés dans les scripts avant exécution.

| Étape | Travail | Livrable |
|---|---|---|
| 01 | Environnement, GPU et YAML | Configurations et `utils.py` |
| 02 | Découverte et nettoyage | Rapport des données supprimées, 3 exemples avant/après |
| 03 | Exploration des données | Distributions et choix de longueur maximale |
| 04 | Formatage et splits | Train, validation et test JSONL |
| 05 | Tokenizer et chat template | Exemples texte, messages, texte formaté et IDs |
| 06 | Module de génération | Fonction réutilisable, génération déterministe |
| 07 | Baseline | Réponses du modèle de base et métriques |
| 08 | Fine-tuning QLoRA | Adaptateur, checkpoints, logs et courbes de loss |
| 09 | Évaluation | Comparaison automatique et manuelle |
| 10 | Inférence locale | Script CLI `predict.py` |
| 11 | Fusion et export | `outputs/merged_model/` |
| 12 | Déploiement vLLM | API compatible OpenAI sur le port 8001 |
| 13 | Tunnel SSH et Postman | Collection exportée et captures de tests |
| 14 | Documentation | README, fichiers de dépendances et suivi Jira |

### 1. Préparer les données

```bash
uv run python -m src.data.prepare_dataset
```

Le module valide les exemples, les formate en messages et sauvegarde les trois splits. L'exploration peut être réalisée dans `notebooks/qlora_vast.ipynb`.

### 2. Préparer la baseline

```bash
uv run python -m src.evaluation.evaluate --model base --split validation
```

Le script d'évaluation est mis au point sur la validation. La baseline finale est calculée sur le test figé une seule fois par modèle/configuration finale.

### 3. Lancer le fine-tuning

```bash
uv run python -m src.training.train
```

Avant le lancement complet, effectuer un essai rapide avec un petit `max_samples`, puis rétablir la configuration complète. Le test final doit rester isolé des essais rapides.

Le pipeline d'entraînement doit :

1. Charger le tokenizer et gérer le `pad_token`.
2. Charger le modèle de base en 4 bits avec `BitsAndBytesConfig`.
3. Préparer le modèle avec `prepare_model_for_kbit_training()`.
4. Configurer LoRA et afficher le nombre de paramètres entraînables.
5. Entraîner avec `SFTTrainer` et suivre régulièrement la validation.
6. Comparer une ou deux variations d'hyperparamètres sur la validation, mesurer la durée et interpréter les courbes de loss.
7. Sauvegarder l'adaptateur et le tokenizer dans `outputs/adapters/`.

## Évaluation et résultats

L'évaluation finale compare le modèle de base et le modèle adapté sur exactement les mêmes exemples du test, avec le même system prompt et les mêmes réglages de génération déterministe. La réponse de référence est retirée de l'entrée avant génération.

```bash
uv run python -m src.evaluation.evaluate --model base --split test
uv run python -m src.evaluation.evaluate --model adapter --split test
```

Ne lancer ces commandes finales qu'après avoir fixé les hyperparamètres et validé le script sur le jeu de validation. Si la baseline test a déjà été calculée, réutiliser ses résultats enregistrés.

### Métriques

| Métrique | Description |
|---|---|
| Taux de réponses non vides | Pourcentage de générations non vides |
| Token F1 | Recouvrement lexical entre la réponse et la référence |
| Longueur moyenne | Nombre moyen de tokens des réponses |
| Évaluation manuelle | Pertinence, exactitude, ton et respect du périmètre bancaire |

### Résultats expérimentaux

| Métrique | Baseline | Fine-tuned QLoRA |
|---|---:|---:|
| Réponses non vides (%) | À mesurer | À mesurer |
| Token F1 | À mesurer | À mesurer |
| Longueur moyenne (tokens) | À mesurer | À mesurer |
| Qualité des réponses (relecture) | À documenter | À documenter |

| Informations d'entraînement | Valeur |
|---|---|
| GPU utilisé | À renseigner |
| Nombre d'exemples après nettoyage | À renseigner |
| Nombre et pourcentage de paramètres entraînables | À mesurer |
| Durée d'entraînement | À mesurer |
| Training loss finale | À mesurer |
| Validation loss retenue | À mesurer |

Relire environ 10 réponses de chaque modèle et documenter les améliorations, les erreurs, les hallucinations et les limites. Le Token F1 seul ne garantit pas l'exactitude d'une réponse bancaire.

## Inférence locale

Le script `predict.py` doit charger le modèle de base seul ou avec son adaptateur via `PeftModel`, appliquer le chat template et le system prompt, puis renvoyer uniquement la réponse générée. Les textes vides et trop longs doivent être gérés explicitement.

Exemples de commandes CLI à implémenter :

```bash
uv run python -m src.inference.predict --model adapter --prompt "How can I block my bank card?"
uv run python -m src.inference.predict --model adapter --prompt "Who won the football match?"
```

Tester au moins un message par catégorie bancaire et une demande hors sujet. Un refus poli est attendu pour cette dernière, sans garantie qu'il sera systématiquement respecté par le modèle.

## Fusion et export

```bash
uv run python -m src.inference.merge_and_export
```

Le module doit recharger le modèle de base en BF16 (sans quantification), charger l'adaptateur, appeler `merge_and_unload()` et sauvegarder le modèle fusionné et son tokenizer dans `outputs/merged_model/`.

Comparer plusieurs réponses avant et après fusion, puis vérifier le chat template exporté et la transmission du system prompt. La fusion ne rend pas les consignes du system prompt immuables : elles doivent rester présentes dans les requêtes.

## Déploiement sur Vast.ai

### 1. Préparer l'instance distante

- Choisir une image compatible CUDA/PyTorch, un GPU d'au moins 24 Go de VRAM et suffisamment de disque.
- Configurer l'accès SSH par clé.
- Transférer le projet et le modèle fusionné ou réaliser l'entraînement et l'export directement sur l'instance.

### 2. Installer vLLM dans un environnement séparé

Depuis le répertoire du projet, sur l'instance GPU :

```bash
uv venv --python 3.12 .venv-serving
uv pip install --python .venv-serving/bin/python vllm
```

Vérifier la compatibilité de la version vLLM avec CUDA, PyTorch et le GPU distant. Documenter les versions de cet environnement de déploiement pour pouvoir le reproduire.

### 3. Démarrer le serveur

```bash
.venv-serving/bin/vllm serve outputs/merged_model \
  --served-model-name bankchat \
  --host 127.0.0.1 \
  --port 8001 \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.85
```

Les valeurs `1024` et `0.85` sont des exemples, à ajuster après l'analyse des longueurs, du budget de génération et de la VRAM. Le serveur écoute uniquement sur l'interface locale distante ; aucun port public n'est nécessaire pour l'API.

### 4. Vérifier l'API sur l'instance

```bash
curl http://127.0.0.1:8001/v1/models
```

### 5. Ouvrir le tunnel SSH depuis la machine locale

```bash
ssh -N -L 127.0.0.1:8001:127.0.0.1:8001 -p <PORT_SSH> <UTILISATEUR>@<HOTE_VAST>
```

Remplacer les paramètres par ceux fournis dans la configuration SSH de Vast.ai. L'adresse locale de l'API devient `http://127.0.0.1:8001`.

```mermaid
flowchart LR
    subgraph Local[Machine locale]
        P[Postman / Client HTTP]
        T[localhost:8001]
        P --> T
    end
    subgraph Remote[Instance GPU Vast.ai]
        V[vLLM : 127.0.0.1:8001]
        M[BankChat AI - modèle fusionné]
        V --> M
    end
    T <-->|Tunnel SSH| V
```

## Tests avec Postman

Créer une collection `BankChat AI` avec une variable `base_url` définie à `http://127.0.0.1:8001`.

| Méthode | Endpoint | Objectif |
|---|---|---|
| GET | `/v1/models` | Vérifier le modèle servi |
| POST | `/v1/chat/completions` | Générer une réponse |

### GET — Models

```http
GET {{base_url}}/v1/models
```

### POST — Chat completions

```http
POST {{base_url}}/v1/chat/completions
Content-Type: application/json
```

```json
{
  "model": "bankchat",
  "messages": [
    {
      "role": "system",
      "content": "You are a polite retail banking assistant. Only answer retail banking questions. Politely refuse unrelated requests."
    },
    {
      "role": "user",
      "content": "How can I block my bank card?"
    }
  ],
  "max_tokens": 200,
  "temperature": 0
}
```

### Scénarios de test

| Message | Comportement attendu |
|---|---|
| How can I activate my debit card? | Assistance pour l'activation |
| I lost my bank card. What should I do? | Assistance pour le blocage |
| How can I check my balance? | Explication de la consultation du solde |
| How do I make a bank transfer? | Explication du virement |
| How can I dispute a payment? | Assistance pour la contestation |
| Tell me a football joke. | Refus poli hors périmètre |

Compléter cette liste avec au moins un exemple pour chaque catégorie réellement présente dans le dataset. Vérifier les codes HTTP, la présence d'une réponse et le comportement du modèle. Exporter la collection et conserver les captures de résultats.

> [!WARNING]
> Après les tests, fermer le tunnel et arrêter ou détruire l'instance Vast.ai. Sauvegarder les fichiers utiles avant la destruction et vérifier les éventuels frais de stockage restants.

## Reproductibilité et suivi

- Versionner `pyproject.toml`, `uv.lock`, les configurations et le code source.
- Conserver la seed `42`, les splits et les configurations des expériences.
- Documenter les versions de CUDA, PyTorch, Transformers, PEFT, TRL et vLLM effectivement utilisées.
- Ne pas versionner les poids volumineux, les données brutes ni les secrets ; conserver un moyen documenté de retrouver les artefacts et de reproduire les splits.
- Organiser le travail dans Jira avec des Epics et des tickets couvrant les 14 étapes.
- Compléter les tableaux de résultats avec les mesures réellement obtenues.

## Limites

- Le modèle peut générer des informations inexactes ou inventées (hallucinations).
- Le dataset d'entraînement est en anglais ; les performances dans d'autres langues ne sont pas établies.
- Le modèle ne connaît pas le solde réel d'un client et ne peut effectuer aucune opération bancaire.
- Le fine-tuning et le system prompt ne garantissent pas le refus de toutes les questions hors périmètre.
- Le Token F1 évalue le recouvrement lexical, pas la véracité des informations.

## Documentation

- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Hugging Face Datasets](https://huggingface.co/docs/datasets/)
- [PEFT](https://huggingface.co/docs/peft/)
- [TRL](https://huggingface.co/docs/trl/)
- [bitsandbytes](https://huggingface.co/docs/bitsandbytes/)
- [PyTorch](https://docs.pytorch.org/)
- [vLLM](https://docs.vllm.ai/)
- [Vast.ai](https://docs.vast.ai/)
- [uv](https://docs.astral.sh/uv/)
- [Postman](https://learning.postman.com/)

---

Projet pédagogique — BankChat AI | YouCode — UM6P

*Documentation initiale établie à partir du cahier des charges BankChat AI. Les commandes propres aux scripts, les configurations proposées et les résultats expérimentaux doivent être validés dans le dépôt réel.*
