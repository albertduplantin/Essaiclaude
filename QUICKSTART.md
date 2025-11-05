# Guide de Démarrage Rapide

Ce guide vous permettra de démarrer rapidement avec le RAG Agent.

## Installation Rapide

### 1. Cloner et installer

```bash
# Créer un environnement virtuel
python -m venv venv

# Activer l'environnement
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt
```

### 2. Configuration

Copier le fichier d'exemple de configuration :

```bash
copy .env.example .env  # Windows
cp .env.example .env    # Linux/Mac
```

Éditer `.env` et ajouter vos clés API :

```env
OPENAI_API_KEY=votre_clé_openai
ANTHROPIC_API_KEY=votre_clé_anthropic  # Optionnel
```

### 3. Lancer Qdrant (Base vectorielle)

Option 1 - Docker (recommandé) :
```bash
docker run -p 6333:6333 qdrant/qdrant
```

Option 2 - Utiliser Qdrant Cloud :
```env
QDRANT_URL=https://votre-instance.qdrant.io
QDRANT_API_KEY=votre_clé_qdrant
```

## Utilisation Basique

### Exemple Minimal

```python
from rag_agent import RAGAgent

# Initialiser l'agent
agent = RAGAgent()

# Ingérer un document
agent.ingest_document("mon_document.pdf")

# Poser une question
response = agent.query("Quel est le sujet principal du document ?")
print(response.answer)
```

### Avec Mémoire de Conversation

```python
from rag_agent import RAGAgent

agent = RAGAgent()

# Conversation avec historique
session_id = "user_123"

r1 = agent.query("Qu'est-ce que le machine learning ?", session_id=session_id)
print(r1.answer)

r2 = agent.query("Donne-moi plus de détails", session_id=session_id)
print(r2.answer)

# Voir l'historique
history = agent.get_conversation_history(session_id)
for msg in history:
    print(f"{msg['role']}: {msg['content']}")
```

### Ingérer Plusieurs Documents

```python
from rag_agent import RAGAgent

agent = RAGAgent()

# Ingérer un dossier complet
num_chunks = agent.ingest_directory("mes_documents/")
print(f"Ingéré {num_chunks} chunks")

# Ou ingérer des fichiers individuels
agent.ingest_document("doc1.pdf", metadata={"category": "technique"})
agent.ingest_document("doc2.txt", metadata={"category": "tutorial"})
```

## Configuration Personnalisée

### Via Fichier YAML

Modifier `config.yaml` :

```yaml
llm:
  provider: openai
  models:
    openai:
      model_name: gpt-4-turbo-preview
      temperature: 0.7

embedding:
  provider: openai
  models:
    openai:
      model_name: text-embedding-3-small

vector_db:
  provider: qdrant
  qdrant:
    url: http://localhost:6333
    collection_name: mes_documents
```

Charger la configuration :

```python
from rag_agent import RAGAgent

agent = RAGAgent(config_path="config.yaml")
```

### Via Code Python

```python
from rag_agent import RAGAgent, RAGConfig
from rag_agent.config import LLMConfig, ChunkingConfig

config = RAGConfig()

# Configuration du LLM
config.llm = LLMConfig(
    provider="openai",
    model_name="gpt-4-turbo-preview",
    temperature=0.5
)

# Configuration du chunking
config.chunking = ChunkingConfig(
    strategy="semantic",
    chunk_size=800,
    chunk_overlap=150
)

agent = RAGAgent(config=config)
```

## Changer de Provider

### Utiliser Anthropic (Claude)

```python
from rag_agent import RAGAgent, RAGConfig

config = RAGConfig()
config.llm.provider = "anthropic"
config.llm.model_name = "claude-3-sonnet-20240229"

agent = RAGAgent(config=config)
```

### Utiliser un Modèle Local (Ollama)

```python
from rag_agent import RAGAgent, RAGConfig

config = RAGConfig()
config.llm.provider = "local"
config.llm.model_name = "llama2"  # ou autre modèle

# Utiliser des embeddings locaux aussi
config.embedding.provider = "sentence-transformers"
config.embedding.model_name = "all-MiniLM-L6-v2"

agent = RAGAgent(config=config)
```

### Utiliser Pinecone ou Weaviate

```python
from rag_agent import RAGAgent, RAGConfig

# Pinecone
config = RAGConfig()
config.vector_db.provider = "pinecone"
config.pinecone_api_key = "votre_clé_pinecone"

# Weaviate
config = RAGConfig()
config.vector_db.provider = "weaviate"
config.vector_db.url = "http://localhost:8080"

agent = RAGAgent(config=config)
```

## Exemples Complets

Voir les exemples dans le dossier `examples/` :

```bash
# Exemple basique
python examples/basic_usage.py

# Exemples avancés
python examples/advanced_usage.py
```

## Tests

Lancer les tests :

```bash
pytest tests/ -v
```

## Dépannage

### Erreur : "No module named 'rag_agent'"

Assurez-vous d'être dans le bon répertoire et que l'environnement virtuel est activé.

### Erreur de connexion à Qdrant

Vérifiez que Qdrant est lancé :
```bash
docker ps  # Doit montrer qdrant/qdrant
```

### Erreur de clé API

Vérifiez que vos clés API sont correctement configurées dans `.env` :
```bash
# Windows
type .env

# Linux/Mac
cat .env
```

## Ressources

- [Documentation complète](README.md)
- [Exemples](examples/)
- [Tests](tests/)

## Support

Pour toute question ou problème, veuillez ouvrir une issue sur GitHub.
