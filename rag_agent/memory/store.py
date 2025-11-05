"""
Conversation storage using SQLite
"""

import sqlite3
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from contextlib import contextmanager

from rag_agent.utils.exceptions import MemoryError
from rag_agent.utils.logger import get_logger

logger = get_logger(__name__)


class ConversationStore:
    """
    SQLite-based conversation storage

    Stores conversation history with metadata
    """

    def __init__(self, db_path: str = "./data/memory.db"):
        """
        Initialize conversation store

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_database()
        logger.info(f"Initialized conversation store: {db_path}")

    @contextmanager
    def _get_connection(self):
        """Context manager for database connection"""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()

    def _init_database(self) -> None:
        """Initialize database tables"""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                # Sessions table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        metadata TEXT
                    )
                """)

                # Messages table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        metadata TEXT,
                        FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                    )
                """)

                # Indexes
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_messages_session
                    ON messages(session_id)
                """)

                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_messages_timestamp
                    ON messages(timestamp)
                """)

            logger.info("Database initialized successfully")

        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            raise MemoryError(f"Database init error: {e}")

    def create_session(
        self,
        session_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Create a new conversation session

        Args:
            session_id: Unique session identifier
            metadata: Optional session metadata
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                metadata_json = json.dumps(metadata or {})

                cursor.execute("""
                    INSERT INTO sessions (session_id, metadata)
                    VALUES (?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        updated_at = CURRENT_TIMESTAMP,
                        metadata = excluded.metadata
                """, (session_id, metadata_json))

            logger.info(f"Created session: {session_id}")

        except Exception as e:
            logger.error(f"Failed to create session: {e}")
            raise MemoryError(f"Session creation failed: {e}")

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> int:
        """
        Add a message to a session

        Args:
            session_id: Session identifier
            role: Message role (user, assistant, system)
            content: Message content
            metadata: Optional message metadata

        Returns:
            Message ID
        """
        try:
            # Ensure session exists
            self.create_session(session_id)

            with self._get_connection() as conn:
                cursor = conn.cursor()

                metadata_json = json.dumps(metadata or {})

                cursor.execute("""
                    INSERT INTO messages (session_id, role, content, metadata)
                    VALUES (?, ?, ?, ?)
                """, (session_id, role, content, metadata_json))

                message_id = cursor.lastrowid

                # Update session timestamp
                cursor.execute("""
                    UPDATE sessions
                    SET updated_at = CURRENT_TIMESTAMP
                    WHERE session_id = ?
                """, (session_id,))

            logger.debug(f"Added message to session {session_id}: {role}")
            return message_id

        except Exception as e:
            logger.error(f"Failed to add message: {e}")
            raise MemoryError(f"Message addition failed: {e}")

    def get_messages(
        self,
        session_id: str,
        limit: Optional[int] = None,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """
        Retrieve messages for a session

        Args:
            session_id: Session identifier
            limit: Maximum number of messages to retrieve
            offset: Number of messages to skip

        Returns:
            List of messages
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                query = """
                    SELECT id, role, content, timestamp, metadata
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY timestamp ASC
                """

                params = [session_id]

                if limit:
                    query += " LIMIT ? OFFSET ?"
                    params.extend([limit, offset])

                cursor.execute(query, params)
                rows = cursor.fetchall()

                messages = []
                for row in rows:
                    messages.append({
                        'id': row['id'],
                        'role': row['role'],
                        'content': row['content'],
                        'timestamp': row['timestamp'],
                        'metadata': json.loads(row['metadata']) if row['metadata'] else {}
                    })

                return messages

        except Exception as e:
            logger.error(f"Failed to retrieve messages: {e}")
            raise MemoryError(f"Message retrieval failed: {e}")

    def get_recent_messages(
        self,
        session_id: str,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Get most recent messages

        Args:
            session_id: Session identifier
            limit: Number of recent messages

        Returns:
            List of recent messages
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                cursor.execute("""
                    SELECT id, role, content, timestamp, metadata
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                """, (session_id, limit))

                rows = cursor.fetchall()

                # Reverse to get chronological order
                messages = []
                for row in reversed(rows):
                    messages.append({
                        'id': row['id'],
                        'role': row['role'],
                        'content': row['content'],
                        'timestamp': row['timestamp'],
                        'metadata': json.loads(row['metadata']) if row['metadata'] else {}
                    })

                return messages

        except Exception as e:
            logger.error(f"Failed to retrieve recent messages: {e}")
            raise MemoryError(f"Recent message retrieval failed: {e}")

    def delete_session(self, session_id: str) -> None:
        """
        Delete a session and all its messages

        Args:
            session_id: Session identifier
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                # Delete messages
                cursor.execute("""
                    DELETE FROM messages WHERE session_id = ?
                """, (session_id,))

                # Delete session
                cursor.execute("""
                    DELETE FROM sessions WHERE session_id = ?
                """, (session_id,))

            logger.info(f"Deleted session: {session_id}")

        except Exception as e:
            logger.error(f"Failed to delete session: {e}")
            raise MemoryError(f"Session deletion failed: {e}")

    def session_exists(self, session_id: str) -> bool:
        """
        Check if session exists

        Args:
            session_id: Session identifier

        Returns:
            True if session exists
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                cursor.execute("""
                    SELECT 1 FROM sessions WHERE session_id = ?
                """, (session_id,))

                return cursor.fetchone() is not None

        except Exception as e:
            logger.error(f"Failed to check session existence: {e}")
            return False

    def count_messages(self, session_id: str) -> int:
        """
        Count messages in a session

        Args:
            session_id: Session identifier

        Returns:
            Number of messages
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                cursor.execute("""
                    SELECT COUNT(*) as count
                    FROM messages
                    WHERE session_id = ?
                """, (session_id,))

                row = cursor.fetchone()
                return row['count'] if row else 0

        except Exception as e:
            logger.error(f"Failed to count messages: {e}")
            return 0
