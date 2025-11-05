# Architecture du RAG Agent

## Vue d'ensemble

Le RAG Agent est construit selon une architecture modulaire et extensible basée sur LangGraph, permettant de changer facilement de composants (LLM, base vectorielle, embeddings).

## Structure du Projet

```
rag-agent-langgraph/
│
├── rag_agent/                      # Package principal
│   ├── __init__.py                 # Point d'entrée
│   ├── agent.py                    # Agent RAG principal avec LangGraph
│   ├── config.py                   # Gestion de la configuration
│   │
│   ├── abstractions/               # Interfaces abstraites
│   │   ├── llm_provider.py         # Interface LLM
│   │   ├── vector_store.py         # Interface base vectorielle
│   │   └── embeddings.py           # Interface embeddings
│   │
│   ├── providers/                  # Implémentations concrètes
│   │   ├── llm/                    # Providers LLM
│   │   │   ├── openai.py           # OpenAI GPT-4, etc.
│   │   │   ├── anthropic.py        # Claude 3
│   │   │   └── local.py            # Ollama, LM Studio
│   │   │
│   │   ├── vector_db/              # Bases vectorielles
│   │   │   ├── qdrant.py           # Qdrant
│   │   │   ├── pinecone.py         # Pinecone
│   │   │   └── weaviate.py         # Weaviate
│   │   │
│   │   └── embeddings/             # Providers d'embeddings
│   │       ├── openai.py           # OpenAI embeddings
│   │       └── sentence_transformers.py  # Modèles locaux
│   │
│   ├── document_processing/        # Traitement de documents
│   │   ├── loader.py               # Chargement PDF, TXT, DOCX
│   │   ├── chunker.py              # Chunking intelligent
│   │   └── preprocessor.py         # Prétraitement texte
│   │
│   ├── memory/                     # Système de mémoire
│   │   ├── store.py                # Stockage SQLite
│   │   └── manager.py              # Gestion de la mémoire
│   │
│   └── utils/                      # Utilitaires
│       ├── logger.py               # Logging
│       └── exceptions.py           # Exceptions personnalisées
│
├── examples/                       # Exemples d'utilisation
│   ├── basic_usage.py              # Exemple basique
│   └── advanced_usage.py           # Exemples avancés
│
├── tests/                          # Tests unitaires
│   ├── test_agent.py               # Tests de l'agent
│   └── test_document_processing.py # Tests du traitement
│
├── data/                           # Données (créé automatiquement)
│   └── memory.db                   # Base de données de mémoire
│
├── logs/                           # Logs (créé automatiquement)
│   └── rag_agent.log               # Fichier de log
│
├── config.yaml                     # Configuration YAML
├── .env.example                    # Exemple de variables d'environnement
├── requirements.txt                # Dépendances Python
├── pyproject.toml                  # Configuration Poetry
├── README.md                       # Documentation principale
├── QUICKSTART.md                   # Guide de démarrage rapide
├── ARCHITECTURE.md                 # Ce fichier
└── test_installation.py            # Script de test d'installation
```

## Flux de Données - Pipeline RAG

```
┌─────────────────────────────────────────────────────────────────┐
│                         INGESTION                                │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  Document Loader │
                    │  (PDF/TXT/DOCX)  │
                    └──────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  Preprocessor    │
                    │  (Nettoyage)     │
                    └──────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  Chunker         │
                    │  (Découpage)     │
                    └──────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  Embedding       │
                    │  (Vectorisation) │
                    └──────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  Vector Store    │
                    │  (Stockage)      │
                    └──────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                         REQUÊTE (LangGraph)                      │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  User Query      │
                    └──────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  Embed Query     │◄─── Node 1 (LangGraph)
                    │  (Embedding)     │
                    └──────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  Retrieve Docs   │◄─── Node 2 (LangGraph)
                    │  (Similarity)    │
                    └──────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  Build Context   │
                    │  (+ History)     │
                    └──────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  LLM Generate    │◄─── Node 3 (LangGraph)
                    │  (Answer)        │
                    └──────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  Save to Memory  │
                    │  (Conversation)  │
                    └──────────────────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │  Return Response │
                    └──────────────────┘
```

## Composants Principaux

### 1. RAGAgent (agent.py)

**Responsabilité** : Orchestration du pipeline RAG complet

**Fonctionnalités** :
- Initialisation de tous les composants
- Construction du graphe LangGraph
- Ingestion de documents
- Traitement des requêtes
- Gestion de la mémoire

**État du Graphe** :
```python
class RAGState:
    query: str                              # Requête utilisateur
    session_id: Optional[str]               # ID de session
    conversation_history: List[LLMMessage]  # Historique
    query_embedding: Optional[List[float]]  # Embedding requête
    retrieved_documents: List[SearchResult] # Documents trouvés
    context: str                            # Contexte construit
    response: str                           # Réponse générée
    metadata: Dict[str, Any]                # Métadonnées
```

### 2. Abstractions

**BaseLLMProvider** : Interface pour tous les LLMs
- `generate()` : Génération synchrone
- `agenerate()` : Génération asynchrone
- `stream()` : Streaming de réponse
- `count_tokens()` : Comptage de tokens

**BaseVectorStore** : Interface pour bases vectorielles
- `add_documents()` : Ajout de documents
- `search()` : Recherche par similarité
- `delete_documents()` : Suppression
- `get_document()` : Récupération

**BaseEmbedding** : Interface pour embeddings
- `embed_text()` : Embedding unique
- `embed_batch()` : Embedding par lot
- Versions async disponibles

### 3. Document Processing

**DocumentLoader** :
- Support multi-format (PDF, TXT, DOCX)
- Chargement de fichiers individuels ou dossiers
- Extraction de métadonnées

**DocumentChunker** :
- 3 stratégies : Fixed, Semantic, Recursive
- Chunking avec overlap configurable
- Préservation du contexte

**TextPreprocessor** :
- Normalisation des espaces
- Suppression des URLs
- Nettoyage du texte

### 4. Memory System

**ConversationStore** :
- Stockage SQLite persistant
- Sessions de conversation
- Historique complet

**MemoryManager** :
- Gestion de fenêtre contextuelle
- Limitation de tokens
- Récupération d'historique

## Design Patterns Utilisés

### 1. Strategy Pattern
Les abstractions permettent de changer d'implémentation sans modifier le code client :
```python
# Changer de LLM
config.llm.provider = "openai"  # ou "anthropic" ou "local"
agent = RAGAgent(config=config)
```

### 2. Factory Pattern
La création des providers est centralisée dans `RAGAgent` :
```python
def _create_llm_provider(self) -> BaseLLMProvider:
    if provider == "openai":
        return OpenAIProvider(...)
    elif provider == "anthropic":
        return AnthropicProvider(...)
```

### 3. Template Method
Les abstractions définissent le squelette des opérations :
```python
class BaseLLMProvider(ABC):
    @abstractmethod
    def generate(self, messages) -> LLMResponse:
        pass
```

### 4. State Pattern (via LangGraph)
Le graphe maintient et transforme l'état à chaque nœud :
```python
workflow.add_node("embed_query", self._embed_query_node)
workflow.add_node("retrieve", self._retrieve_node)
workflow.add_node("generate", self._generate_node)
```

## Configuration en Cascade

1. **Valeurs par défaut** (dans les classes Pydantic)
2. **Fichier YAML** (`config.yaml`)
3. **Variables d'environnement** (`.env`)
4. **Paramètres directs** (code Python)

Priorité : Paramètres directs > ENV > YAML > Défaut

## Extensibilité

### Ajouter un nouveau LLM Provider

1. Créer une classe héritant de `BaseLLMProvider`
2. Implémenter les méthodes abstraites
3. Ajouter au factory dans `RAGAgent._create_llm_provider()`

```python
class MyCustomLLM(BaseLLMProvider):
    def generate(self, messages, **kwargs):
        # Implémentation
        pass
```

### Ajouter une nouvelle base vectorielle

1. Hériter de `BaseVectorStore`
2. Implémenter les méthodes
3. Ajouter au factory dans `RAGAgent._create_vector_store()`

### Ajouter une stratégie de chunking

1. Ajouter à l'enum `ChunkingStrategy`
2. Implémenter dans `DocumentChunker`

## Performance et Scalabilité

- **Batch processing** : Embeddings par lots
- **Connexion pooling** : Réutilisation des connexions
- **Lazy loading** : Chargement à la demande
- **Async support** : Opérations asynchrones disponibles
- **Streaming** : Pour les réponses longues

## Sécurité

- Clés API jamais hardcodées
- Variables d'environnement pour secrets
- Validation des inputs
- Gestion des erreurs robuste
- Logging des opérations sensibles

## Monitoring et Logging

- Logging structuré (JSON)
- Niveaux : DEBUG, INFO, WARNING, ERROR
- Sortie console + fichier
- Métriques dans les métadonnées de réponse

## Points d'Extension Futurs

1. **Reranking** : Ajouter un module de reranking
2. **Cache** : Cache des embeddings et réponses
3. **Multi-modal** : Support images, audio
4. **Agents** : Intégration d'outils externes
5. **Evaluation** : Métriques de qualité RAG
