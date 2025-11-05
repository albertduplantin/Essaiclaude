# RAG Agent with LangGraph

Un agent IA RAG (Retrieval-Augmented Generation) modulaire et extensible construit avec LangGraph.

## Caractéristiques

- **Architecture modulaire** : Changez facilement de LLM ou de base vectorielle
- **Pipeline RAG complet** : Ingestion → Chunking → Embedding → Stockage → Retrieval → Generation
- **Mémoire long terme** : Persistance des conversations et rappel contextuel
- **Multi-format** : Support PDF, TXT, DOCX
- **Logging avancé** : Suivi détaillé de toutes les opérations
- **Configuration flexible** : Via fichiers YAML et variables d'environnement

## Architecture

```
┌─────────────────┐
│   Documents     │
│  (PDF/TXT/DOCX) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Ingestion     │
│   & Chunking    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Embeddings    │
│   (Configurable)│
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Vector Store   │
│ (Qdrant/Pinecone│
│   /Weaviate)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  LangGraph RAG  │
│      Agent      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   LLM Response  │
│  (OpenAI/Claude)│
└─────────────────┘
```

## Installation

1. Cloner le repository
```bash
git clone <repo-url>
cd rag-agent-langgraph
```

2. Créer un environnement virtuel
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows
```

3. Installer les dépendances
```bash
pip install -r requirements.txt
```

4. Configurer les variables d'environnement
```bash
cp .env.example .env
# Éditer .env avec vos clés API
```

5. Lancer Qdrant (Docker)
```bash
docker run -p 6333:6333 qdrant/qdrant
```

## Configuration

### LLM Providers

Configurer dans `.env` ou `config.yaml` :

- **OpenAI** : `LLM_PROVIDER=openai`
- **Anthropic** : `LLM_PROVIDER=anthropic`
- **Local** : `LLM_PROVIDER=local`

### Vector Databases

- **Qdrant** : `VECTOR_DB_PROVIDER=qdrant`
- **Pinecone** : `VECTOR_DB_PROVIDER=pinecone`
- **Weaviate** : `VECTOR_DB_PROVIDER=weaviate`

## Utilisation

### 1. Ingérer des documents

```python
from rag_agent import RAGAgent

agent = RAGAgent()

# Ingérer un document
agent.ingest_document("path/to/document.pdf")

# Ingérer un dossier
agent.ingest_directory("path/to/documents/")
```

### 2. Poser des questions

```python
# Question simple
response = agent.query("Quelle est la conclusion du document?")
print(response.answer)
print(response.sources)

# Avec mémoire de conversation
response = agent.query(
    "Et qu'en est-il de la méthodologie?",
    session_id="user_123"
)
```

### 3. API complète

```python
from rag_agent import RAGAgent, RAGConfig

# Configuration personnalisée
config = RAGConfig(
    llm_provider="openai",
    vector_db_provider="qdrant",
    chunk_size=500,
    top_k=3
)

agent = RAGAgent(config)

# Pipeline complet
agent.ingest_document("doc.pdf")
response = agent.query("Question?", session_id="session_1")

# Accéder à l'historique
history = agent.get_conversation_history("session_1")

# Nettoyer la mémoire
agent.clear_memory("session_1")
```

## Structure du projet

```
rag-agent-langgraph/
├── rag_agent/
│   ├── __init__.py
│   ├── agent.py              # Agent principal LangGraph
│   ├── config.py             # Configuration et settings
│   ├── abstractions/
│   │   ├── __init__.py
│   │   ├── llm_provider.py   # Interface LLM abstraite
│   │   ├── vector_store.py   # Interface BDD vectorielle
│   │   └── embeddings.py     # Interface embeddings
│   ├── providers/
│   │   ├── llm/
│   │   │   ├── openai.py
│   │   │   ├── anthropic.py
│   │   │   └── local.py
│   │   └── vector_db/
│   │       ├── qdrant.py
│   │       ├── pinecone.py
│   │       └── weaviate.py
│   ├── document_processing/
│   │   ├── __init__.py
│   │   ├── loader.py         # Chargement documents
│   │   ├── chunker.py        # Découpage intelligent
│   │   └── preprocessor.py   # Prétraitement
│   ├── memory/
│   │   ├── __init__.py
│   │   ├── manager.py        # Gestionnaire mémoire
│   │   └── store.py          # Stockage conversations
│   └── utils/
│       ├── __init__.py
│       ├── logger.py         # Système de logging
│       └── exceptions.py     # Exceptions personnalisées
├── tests/
│   ├── test_agent.py
│   ├── test_document_processing.py
│   └── test_memory.py
├── examples/
│   ├── basic_usage.py
│   └── advanced_usage.py
├── data/                     # Données locales
├── logs/                     # Fichiers de log
├── requirements.txt
├── config.yaml
├── .env.example
└── README.md
```

## Tests

```bash
pytest tests/
```

## Logging

Les logs sont disponibles dans `./logs/rag_agent.log` et en console.

## Licence

MIT
