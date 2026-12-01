from chromadb import PersistentClient
from chromadb.config import Settings as ChromaSettings
from app.config import settings
from app.core.llm import extract_text
from typing import List, Dict, Optional, Any
import uuid
from datetime import datetime, timezone
import os


class MemoryStore:
    """Long-term (ChromaDB) and short-term session memory store."""

    def __init__(self, persist_dir: Optional[str] = None, max_items: Optional[int] = None):
        self.persist_dir = persist_dir or getattr(settings, "chroma_persist_dir", "./chroma_data")
        self.max_items = max_items if max_items is not None else getattr(settings, "max_memory_items", 50)
        os.makedirs(self.persist_dir, exist_ok=True)
        self.client = PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name="agentforge_memory",
            metadata={"hnsw:space": "cosine"},
        )
        self.short_term: Dict[str, List[Dict[str, Any]]] = {}

    def add_memory(
        self,
        session_id: str,
        content: Any,
        role: str = "assistant",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Normalize content to plain str and persist to ChromaDB + short-term cache."""
        clean_content = extract_text(content)
        timestamp = datetime.now(timezone.utc).isoformat()
        doc_id = str(uuid.uuid4())

        meta: Dict[str, Any] = dict(metadata) if metadata else {}
        meta.update({
            "session_id": session_id,
            "role": role,
            "timestamp": timestamp,
        })

        self.collection.add(
            documents=[clean_content],
            metadatas=[meta],
            ids=[doc_id],
        )

        if session_id not in self.short_term:
            self.short_term[session_id] = []
        self.short_term[session_id].append({
            "id": doc_id,
            "role": role,
            "content": clean_content,
            "timestamp": timestamp,
        })

        if len(self.short_term[session_id]) > self.max_items:
            self.short_term[session_id] = self.short_term[session_id][-self.max_items:]

        return doc_id

    def get_short_term(self, session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        items = self.short_term.get(session_id, [])
        if limit <= 0:
            return []
        return items[-limit:]


memory_store = MemoryStore()
