"""
Memory manager for conversation history
"""

from typing import List, Dict, Any, Optional

from rag_agent.memory.store import ConversationStore
from rag_agent.abstractions.llm_provider import LLMMessage
from rag_agent.utils.logger import get_logger

logger = get_logger(__name__)


class MemoryManager:
    """
    High-level memory management

    Handles conversation history with:
    - Message windowing
    - Context length management
    - Automatic summarization (optional)
    """

    def __init__(
        self,
        store: ConversationStore,
        max_messages: int = 50,
        include_system: bool = True
    ):
        """
        Initialize memory manager

        Args:
            store: Conversation store
            max_messages: Maximum messages to keep in memory
            include_system: Whether to include system messages
        """
        self.store = store
        self.max_messages = max_messages
        self.include_system = include_system

    def add_user_message(
        self,
        session_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Add user message to session

        Args:
            session_id: Session identifier
            content: Message content
            metadata: Optional metadata
        """
        self.store.add_message(
            session_id=session_id,
            role="user",
            content=content,
            metadata=metadata
        )
        logger.debug(f"Added user message to session {session_id}")

    def add_assistant_message(
        self,
        session_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Add assistant message to session

        Args:
            session_id: Session identifier
            content: Message content
            metadata: Optional metadata
        """
        self.store.add_message(
            session_id=session_id,
            role="assistant",
            content=content,
            metadata=metadata
        )
        logger.debug(f"Added assistant message to session {session_id}")

    def add_system_message(
        self,
        session_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Add system message to session

        Args:
            session_id: Session identifier
            content: Message content
            metadata: Optional metadata
        """
        self.store.add_message(
            session_id=session_id,
            role="system",
            content=content,
            metadata=metadata
        )
        logger.debug(f"Added system message to session {session_id}")

    def get_conversation_history(
        self,
        session_id: str,
        limit: Optional[int] = None
    ) -> List[LLMMessage]:
        """
        Retrieve conversation history as LLMMessage list

        Args:
            session_id: Session identifier
            limit: Maximum number of messages (None for max_messages)

        Returns:
            List of LLMMessage objects
        """
        message_limit = limit or self.max_messages

        messages = self.store.get_recent_messages(
            session_id=session_id,
            limit=message_limit
        )

        llm_messages = []
        for msg in messages:
            # Filter system messages if not included
            if not self.include_system and msg['role'] == 'system':
                continue

            llm_messages.append(
                LLMMessage(
                    role=msg['role'],
                    content=msg['content']
                )
            )

        logger.debug(f"Retrieved {len(llm_messages)} messages for session {session_id}")
        return llm_messages

    def get_context_window(
        self,
        session_id: str,
        max_tokens: Optional[int] = None
    ) -> List[LLMMessage]:
        """
        Get conversation history within token limit

        Args:
            session_id: Session identifier
            max_tokens: Maximum context tokens (simple char-based estimate)

        Returns:
            List of LLMMessage objects that fit in context
        """
        all_messages = self.get_conversation_history(session_id)

        if not max_tokens:
            return all_messages

        # Simple token estimation: ~4 chars per token
        token_estimate = 0
        context_messages = []

        # Add messages from most recent, working backwards
        for msg in reversed(all_messages):
            msg_tokens = len(msg.content) // 4
            if token_estimate + msg_tokens > max_tokens:
                break

            context_messages.insert(0, msg)
            token_estimate += msg_tokens

        logger.debug(
            f"Context window: {len(context_messages)} messages, "
            f"~{token_estimate} tokens"
        )

        return context_messages

    def clear_session(self, session_id: str) -> None:
        """
        Clear all messages for a session

        Args:
            session_id: Session identifier
        """
        self.store.delete_session(session_id)
        logger.info(f"Cleared session: {session_id}")

    def session_exists(self, session_id: str) -> bool:
        """
        Check if session has any messages

        Args:
            session_id: Session identifier

        Returns:
            True if session exists
        """
        return self.store.session_exists(session_id)

    def get_message_count(self, session_id: str) -> int:
        """
        Get total message count for session

        Args:
            session_id: Session identifier

        Returns:
            Number of messages
        """
        return self.store.count_messages(session_id)
