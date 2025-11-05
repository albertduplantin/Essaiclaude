"""
Test de conversation avec mémoire
"""

from rag_agent import RAGAgent

def main():
    print("🚀 Test de conversation avec mémoire\n")

    agent = RAGAgent()
    session_id = "test_session_001"

    # Créer un document de test
    test_content = """
    Python est un langage de programmation polyvalent et populaire.
    Il a été créé par Guido van Rossum en 1991.

    Python est connu pour :
    - Sa syntaxe claire et lisible
    - Sa vaste bibliothèque standard
    - Sa communauté active et ses nombreux packages (PyPI)

    Python est utilisé dans :
    - Le développement web (Django, Flask)
    - La data science (Pandas, NumPy, Scikit-learn)
    - L'intelligence artificielle (TensorFlow, PyTorch)
    - L'automatisation et les scripts
    """

    with open("test_python.txt", "w", encoding="utf-8") as f:
        f.write(test_content)

    print("📤 Ingestion du document...")
    agent.ingest_document("test_python.txt")
    print("✅ Document ingéré\n")

    # Conversation
    print("💬 Début de la conversation :\n")

    # Question 1
    print("👤 Utilisateur : Parle-moi de Python")
    r1 = agent.query("Parle-moi de Python", session_id=session_id)
    print(f"🤖 Agent : {r1.answer}\n")

    # Question 2 (avec contexte)
    print("👤 Utilisateur : Qui l'a créé ?")
    r2 = agent.query("Qui l'a créé ?", session_id=session_id)
    print(f"🤖 Agent : {r2.answer}\n")

    # Question 3 (avec contexte)
    print("👤 Utilisateur : Quelles sont ses principales utilisations ?")
    r3 = agent.query("Quelles sont ses principales utilisations ?", session_id=session_id)
    print(f"🤖 Agent : {r3.answer}\n")

    # Afficher l'historique
    print("📜 Historique de la conversation :")
    history = agent.get_conversation_history(session_id)
    for msg in history:
        role_emoji = "👤" if msg['role'] == "user" else "🤖"
        print(f"{role_emoji} {msg['role']}: {msg['content'][:80]}...")

    print(f"\n✅ Total de messages : {len(history)}")

    # Nettoyer
    agent.clear_memory(session_id)
    import os
    os.remove("test_python.txt")

    print("\n✅ Test terminé !")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ Erreur : {e}")
        import traceback
        traceback.print_exc()
