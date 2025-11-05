"""
Test simple du RAG Agent
"""

from rag_agent import RAGAgent

def main():
    print("🚀 Initialisation du RAG Agent...")

    # Créer l'agent
    agent = RAGAgent()

    print(f"✅ Agent initialisé !")
    print(f"   LLM: {agent.llm}")
    print(f"   Embeddings: {agent.embedding}")
    print(f"   Vector Store: {agent.vector_store}")
    print()

    # Créer un document de test simple
    print("📝 Création d'un document de test...")
    test_content = """
    Le Machine Learning est une branche de l'intelligence artificielle.
    Il permet aux ordinateurs d'apprendre à partir de données sans être explicitement programmés.

    Les principaux types de Machine Learning sont :
    - Apprentissage supervisé : avec des données étiquetées
    - Apprentissage non supervisé : sans étiquettes
    - Apprentissage par renforcement : par essai-erreur

    Les applications du ML incluent la reconnaissance d'images,
    le traitement du langage naturel, et les systèmes de recommandation.
    """

    # Sauvegarder dans un fichier temporaire
    with open("test_doc.txt", "w", encoding="utf-8") as f:
        f.write(test_content)

    print("📤 Ingestion du document...")
    num_chunks = agent.ingest_document("test_doc.txt")
    print(f"✅ Document ingéré : {num_chunks} chunks créés\n")

    # Tester quelques questions
    questions = [
        "Qu'est-ce que le Machine Learning ?",
        "Quels sont les types de Machine Learning ?",
        "Quelles sont les applications du ML ?"
    ]

    print("❓ Test de questions-réponses :\n")
    for i, question in enumerate(questions, 1):
        print(f"Q{i}: {question}")

        response = agent.query(question)

        print(f"R{i}: {response.answer}\n")
        print(f"   📚 Sources utilisées : {len(response.sources)}")
        if response.sources:
            print(f"   📊 Score de pertinence : {response.sources[0]['score']:.3f}")
        print()

    print("✅ Tests terminés avec succès !")

    # Nettoyer
    import os
    os.remove("test_doc.txt")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ Erreur : {e}")
        import traceback
        traceback.print_exc()
