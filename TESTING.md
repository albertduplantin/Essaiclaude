# 🧪 Guide de Test - RAG Agent

Ce guide vous accompagne pas à pas pour tester votre RAG Agent.

---

## 📋 Table des Matières

1. [Prérequis](#prérequis)
2. [Installation et Configuration](#installation-et-configuration)
3. [Test 1 : Vérification de l'Installation](#test-1--vérification-de-linstallation)
4. [Test 2 : Test Simple avec un Document](#test-2--test-simple-avec-un-document)
5. [Test 3 : Test de Conversation avec Mémoire](#test-3--test-de-conversation-avec-mémoire)
6. [Test 4 : Test avec vos Propres Documents](#test-4--test-avec-vos-propres-documents)
7. [Test 5 : Changer de Provider](#test-5--changer-de-provider)
8. [Dépannage](#dépannage)

---

## Prérequis

### ✅ Ce dont vous avez besoin

- [ ] **Python 3.10+** installé
  ```bash
  python --version
  # Doit afficher : Python 3.10.x ou plus
  ```

- [ ] **Git** installé
  ```bash
  git --version
  ```

- [ ] **Clé API OpenAI** (pour commencer)
  - Créer un compte sur https://platform.openai.com
  - Aller dans API Keys : https://platform.openai.com/api-keys
  - Créer une nouvelle clé secrète
  - **Important** : Vous aurez besoin de crédits (~$5 minimum)

- [ ] **Docker** (optionnel mais recommandé pour Qdrant)
  ```bash
  docker --version
  ```

### ⏱️ Temps estimé
- Installation : **10-15 minutes**
- Tests : **15-30 minutes**

---

## Installation et Configuration

### Étape 1 : Cloner le Projet

```bash
# Si vous ne l'avez pas encore cloné
git clone https://github.com/albertduplantin/Essaiclaude.git
cd Essaiclaude
```

### Étape 2 : Créer l'Environnement Virtuel

**Sur Windows :**
```bash
# Créer le venv
python -m venv venv

# Activer le venv
venv\Scripts\activate

# Vous devriez voir (venv) devant votre invite de commande
```

**Sur Linux/Mac :**
```bash
# Créer le venv
python3 -m venv venv

# Activer le venv
source venv/bin/activate

# Vous devriez voir (venv) devant votre invite de commande
```

**✅ Point de contrôle :** Vérifiez que `(venv)` apparaît devant votre invite de commande.

### Étape 3 : Installer les Dépendances

```bash
pip install -r requirements.txt
```

⏱️ **Cela prend 5-10 minutes**. Vous verrez beaucoup de packages s'installer.

**✅ Point de contrôle :** La commande doit se terminer sans erreur.

### Étape 4 : Configurer les Clés API

**Sur Windows :**
```bash
copy .env.example .env
notepad .env
```

**Sur Linux/Mac :**
```bash
cp .env.example .env
nano .env  # ou vim, code, etc.
```

**Dans le fichier `.env`, modifiez :**
```env
OPENAI_API_KEY=sk-votre_clé_openai_ici

# Optionnel (pour les tests avancés)
ANTHROPIC_API_KEY=sk-ant-votre_clé_anthropic
```

**⚠️ Important :**
- Ne partagez JAMAIS votre clé API
- Ne la commitez JAMAIS sur Git (.env est dans .gitignore)
- Remplacez `sk-votre_clé_openai_ici` par votre vraie clé

**✅ Point de contrôle :** Vérifiez que votre clé commence bien par `sk-`

### Étape 5 : Lancer Qdrant (Base Vectorielle)

Vous avez **2 options** :

#### Option A : Avec Docker (Recommandé)

**Dans un nouveau terminal :**
```bash
docker run -p 6333:6333 qdrant/qdrant
```

Laissez ce terminal ouvert. Vous devriez voir :
```
[INFO] Qdrant is running on http://localhost:6333
```

**✅ Point de contrôle :** Ouvrez http://localhost:6333/dashboard dans votre navigateur. Vous devriez voir le dashboard Qdrant.

#### Option B : Sans Docker (Mode Mémoire)

Modifiez `config.yaml` :

```yaml
vector_db:
  provider: qdrant
  qdrant:
    url: ":memory:"  # Utilise la mémoire RAM (données perdues après arrêt)
```

**⚠️ Note :** Avec cette option, vos données seront perdues après chaque arrêt.

---

## Test 1 : Vérification de l'Installation

Ce test vérifie que tout est correctement installé.

### Commande

```bash
python test_installation.py
```

### Résultat Attendu

Vous devriez voir :

```
============================================================
Test d'installation RAG Agent
============================================================
Test des imports...
✓ RAG Agent core imports
✓ Configuration modules
✓ Abstractions
✓ LLM Providers
✓ Vector Store Providers
✓ Embedding Providers
✓ Document Processing
✓ Memory Management

✓ Tous les imports réussis !

Test du chargement de configuration...
✓ Configuration par défaut créée
✓ Valeurs de configuration valides
✓ Configuration YAML chargée

✓ Configuration OK !

Test des dépendances externes...
✓ LangGraph
✓ LangChain
✓ Qdrant Client
✓ OpenAI
✓ Anthropic
✓ Sentence Transformers
✓ PyPDF
✓ python-docx
✓ Pydantic
✓ PyYAML

✓ Toutes les dépendances installées !

Test des fonctionnalités de base...
✓ Chunking fonctionne
✓ Preprocessing fonctionne
✓ Memory store fonctionne

✓ Fonctionnalités de base OK !

============================================================
Résumé des tests
============================================================
Imports: ✓ PASS
Configuration: ✓ PASS
Dépendances: ✓ PASS
Fonctionnalités: ✓ PASS

============================================================
✓ Installation complète et fonctionnelle !
```

### ❌ Si le test échoue

Voir la section [Dépannage](#dépannage) en bas de ce document.

---

## Test 2 : Test Simple avec un Document

Ce test crée un document texte et pose des questions dessus.

### Commande

```bash
python test_simple.py
```

### Ce qui se passe

1. 🚀 Initialisation du RAG Agent (connexion à OpenAI, Qdrant, etc.)
2. 📝 Création d'un document de test sur le Machine Learning
3. 📤 Ingestion du document (découpage en chunks, création d'embeddings, stockage)
4. ❓ 3 questions sont posées au système
5. 💬 Le système répond en utilisant le contexte du document

### Résultat Attendu

```
🚀 Initialisation du RAG Agent...
✅ Agent initialisé !
   LLM: OpenAIProvider(model=gpt-4-turbo-preview)
   Embeddings: OpenAIEmbedding(model=text-embedding-3-small, dim=1536)
   Vector Store: QdrantVectorStore(collection=rag_documents)

📝 Création d'un document de test...
📤 Ingestion du document...
✅ Document ingéré : 3 chunks créés

❓ Test de questions-réponses :

Q1: Qu'est-ce que le Machine Learning ?
R1: Le Machine Learning est une branche de l'intelligence artificielle qui permet aux ordinateurs d'apprendre à partir de données sans être explicitement programmés.

   📚 Sources utilisées : 1
   📊 Score de pertinence : 0.892

Q2: Quels sont les types de Machine Learning ?
R2: Les principaux types de Machine Learning sont :
- Apprentissage supervisé : avec des données étiquetées
- Apprentissage non supervisé : sans étiquettes
- Apprentissage par renforcement : par essai-erreur

   📚 Sources utilisées : 1
   📊 Score de pertinence : 0.901

Q3: Quelles sont les applications du ML ?
R3: Les applications du Machine Learning incluent la reconnaissance d'images, le traitement du langage naturel, et les systèmes de recommandation.

   📚 Sources utilisées : 1
   📊 Score de pertinence : 0.875

✅ Tests terminés avec succès !
```

### 🔍 Comprendre les résultats

- **Score de pertinence** : Entre 0 et 1 (plus proche de 1 = plus pertinent)
- **Sources utilisées** : Nombre de chunks du document utilisés pour répondre
- Si le score est > 0.7, c'est généralement une bonne réponse

### ⏱️ Temps d'exécution
- Première fois : ~30 secondes (chargement des modèles)
- Ensuite : ~10 secondes

### 💰 Coût estimé
- Ce test coûte environ **$0.01** (1 centime) en crédits OpenAI

---

## Test 3 : Test de Conversation avec Mémoire

Ce test démontre la capacité à maintenir une conversation cohérente.

### Commande

```bash
python test_conversation.py
```

### Ce qui se passe

1. 📝 Création d'un document sur Python
2. 💬 3 questions successives avec contexte :
   - "Parle-moi de Python" → Réponse complète
   - "Qui l'a créé ?" → Le système sait qu'on parle encore de Python
   - "Quelles sont ses utilisations ?" → Le contexte est maintenu

### Résultat Attendu

```
🚀 Test de conversation avec mémoire

📤 Ingestion du document...
✅ Document ingéré

💬 Début de la conversation :

👤 Utilisateur : Parle-moi de Python
🤖 Agent : Python est un langage de programmation polyvalent et populaire créé par Guido van Rossum en 1991. Il est connu pour sa syntaxe claire et lisible, sa vaste bibliothèque standard, et sa communauté active...

👤 Utilisateur : Qui l'a créé ?
🤖 Agent : Python a été créé par Guido van Rossum en 1991.

👤 Utilisateur : Quelles sont ses principales utilisations ?
🤖 Agent : Python est utilisé dans plusieurs domaines :
- Le développement web avec Django et Flask
- La data science avec Pandas, NumPy et Scikit-learn
- L'intelligence artificielle avec TensorFlow et PyTorch
- L'automatisation et les scripts

📜 Historique de la conversation :
👤 user: Parle-moi de Python...
🤖 assistant: Python est un langage de programmation polyvalent...
👤 user: Qui l'a créé ?...
🤖 assistant: Python a été créé par Guido van Rossum en 1991...
👤 user: Quelles sont ses principales utilisations ?...
🤖 assistant: Python est utilisé dans plusieurs domaines...

✅ Total de messages : 6

✅ Test terminé !
```

### 🧠 Comprendre la mémoire

- Chaque session a un **session_id** unique
- L'historique complet est stocké dans `data/memory.db`
- Le système "se souvient" des questions précédentes
- Vous pouvez reprendre une conversation plus tard avec le même session_id

---

## Test 4 : Test avec vos Propres Documents

Maintenant, testez avec VOS documents !

### Étape 1 : Préparer vos documents

Créez un dossier `mes_documents/` et ajoutez-y :
- Des fichiers PDF
- Des fichiers TXT
- Des fichiers DOCX

```bash
mkdir mes_documents
# Copiez vos fichiers dans ce dossier
```

### Étape 2 : Créer un script de test

Créez `test_mes_docs.py` :

```python
from rag_agent import RAGAgent

# Initialiser l'agent
agent = RAGAgent()

# Ingérer vos documents
print("📤 Ingestion de vos documents...")
num_chunks = agent.ingest_directory("mes_documents/")
print(f"✅ {num_chunks} chunks créés depuis vos documents\n")

# Poser vos questions
while True:
    question = input("\n❓ Votre question (ou 'quit' pour quitter) : ")

    if question.lower() in ['quit', 'exit', 'q']:
        break

    response = agent.query(question)
    print(f"\n🤖 Réponse : {response.answer}\n")

    # Afficher les sources
    print("📚 Sources utilisées :")
    for i, source in enumerate(response.sources, 1):
        print(f"   {i}. Score: {source['score']:.3f}")
        print(f"      {source['content'][:100]}...")
```

### Étape 3 : Lancer le test

```bash
python test_mes_docs.py
```

### Exemple d'utilisation

```
📤 Ingestion de vos documents...
✅ 45 chunks créés depuis vos documents

❓ Votre question : Résume-moi le contenu des documents

🤖 Réponse : D'après les documents fournis, il s'agit de...
[Réponse complète]

📚 Sources utilisées :
   1. Score: 0.891
      Voici le contenu principal du premier document...
   2. Score: 0.856
      Le second document traite de...

❓ Votre question : quit
```

---

## Test 5 : Changer de Provider

Testez la modularité en changeant de LLM ou de base vectorielle.

### Test 5A : Utiliser Claude (Anthropic)

**1. Obtenir une clé API Anthropic**
- https://console.anthropic.com/

**2. Ajouter dans `.env` :**
```env
ANTHROPIC_API_KEY=sk-ant-votre_clé_anthropic
```

**3. Créer `test_claude.py` :**
```python
from rag_agent import RAGAgent, RAGConfig

# Configuration pour Claude
config = RAGConfig()
config.llm.provider = "anthropic"
config.llm.model_name = "claude-3-sonnet-20240229"

# Créer l'agent
agent = RAGAgent(config=config)

print(f"✅ Utilisation de Claude : {agent.llm.model_name}")

# Test
response = agent.query("Bonjour ! Comment ça va ?")
print(response.answer)
```

**4. Lancer :**
```bash
python test_claude.py
```

### Test 5B : Utiliser un Modèle Local (Ollama)

**1. Installer Ollama**
- https://ollama.ai/

**2. Télécharger un modèle :**
```bash
ollama pull llama2
```

**3. Créer `test_local.py` :**
```python
from rag_agent import RAGAgent, RAGConfig

config = RAGConfig()
config.llm.provider = "local"
config.llm.model_name = "llama2"

# Embeddings locaux aussi
config.embedding.provider = "sentence-transformers"
config.embedding.model_name = "all-MiniLM-L6-v2"

agent = RAGAgent(config=config)

print("✅ Utilisation de modèles locaux (gratuit !)")

# Test
response = agent.query("Qu'est-ce que Python ?")
print(response.answer)
```

**4. Lancer :**
```bash
python test_local.py
```

---

## Dépannage

### ❌ Erreur : "No module named 'rag_agent'"

**Cause :** L'environnement virtuel n'est pas activé

**Solution :**
```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

# Vérifier
python -c "import rag_agent; print('OK')"
```

---

### ❌ Erreur : "Invalid API key"

**Cause :** La clé API OpenAI est incorrecte ou expirée

**Solution :**
1. Vérifiez votre fichier `.env`
   ```bash
   type .env  # Windows
   cat .env   # Linux/Mac
   ```

2. Vérifiez que la clé commence par `sk-`

3. Testez votre clé sur https://platform.openai.com/playground

4. Vérifiez que vous avez des crédits disponibles

---

### ❌ Erreur : "Connection refused" (Qdrant)

**Cause :** Qdrant n'est pas lancé

**Solution 1 - Avec Docker :**
```bash
# Vérifier si Docker tourne
docker ps

# Si Qdrant n'apparaît pas, le lancer
docker run -p 6333:6333 qdrant/qdrant

# Tester
curl http://localhost:6333
```

**Solution 2 - Mode mémoire :**
Modifiez `config.yaml` :
```yaml
vector_db:
  qdrant:
    url: ":memory:"
```

---

### ❌ Erreur : "Rate limit exceeded"

**Cause :** Vous faites trop d'appels API OpenAI

**Solution :**
- Attendez quelques secondes entre les requêtes
- Ou utilisez un modèle local (Ollama)
- Ou passez à un plan payant OpenAI

---

### ❌ Les réponses sont mauvaises

**Causes possibles :**
1. Document trop court → Ajoutez plus de contenu
2. Chunk size trop petit → Augmentez dans `config.yaml`
3. Threshold trop bas → Augmentez `similarity_threshold`

**Solution :**
```yaml
# Dans config.yaml
document_processing:
  chunking:
    chunk_size: 1500  # Au lieu de 1000
    chunk_overlap: 300  # Au lieu de 200

rag:
  retrieval:
    similarity_threshold: 0.75  # Au lieu de 0.7
```

---

### ❌ "Out of memory"

**Cause :** Trop de documents ou chunks trop gros

**Solution :**
```yaml
document_processing:
  chunking:
    max_chunks: 50  # Limiter le nombre de chunks
```

---

## 📊 Checklist Complète

Avant de dire "Ça marche !", vérifiez :

- [ ] ✅ `test_installation.py` → Tous les tests PASS
- [ ] ✅ `test_simple.py` → Questions-réponses fonctionnent
- [ ] ✅ `test_conversation.py` → Mémoire fonctionne
- [ ] ✅ Vos propres documents → Le système répond correctement
- [ ] ✅ Les scores de pertinence sont > 0.7
- [ ] ✅ Les réponses correspondent au contenu des documents

---

## 🎓 Prochaines Étapes

Une fois tous les tests passés :

1. **Lire la documentation complète** : `README.md`
2. **Explorer les exemples** : `examples/basic_usage.py` et `examples/advanced_usage.py`
3. **Comprendre l'architecture** : `ARCHITECTURE.md`
4. **Personnaliser la configuration** : `config.yaml`

---

## 💡 Conseils

- **Démarrez petit** : Testez d'abord avec 1-2 documents courts
- **Vérifiez les scores** : Si < 0.6, le système n'est pas sûr de sa réponse
- **Utilisez la mémoire** : Pour des conversations naturelles
- **Logs sont vos amis** : Regardez `logs/rag_agent.log` en cas de problème

---

## 🆘 Besoin d'Aide ?

1. Relisez la section [Dépannage](#dépannage)
2. Vérifiez `logs/rag_agent.log`
3. Ouvrez une issue sur GitHub avec :
   - Le message d'erreur complet
   - Votre configuration (sans les clés API !)
   - Les étapes pour reproduire le problème

---

**Bon test ! 🚀**
