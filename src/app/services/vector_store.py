"""Local embedding encoder & FAISS vector store (normal disk + RAM-only Incognito).

Uses ``BAAI/bge-small-en-v1.5`` (384-dim, 512-token context window, zero API cost)
with L2-normalized cosine similarity via ``faiss.IndexFlatIP``.

Persistence layout:
- Normal mode: ``meet-hub/data/faiss/<name>.faiss`` + ``<name>_meta.json``
- Incognito mode: strictly in-memory FAISS index + metadata map keyed by
  ``X-Incognito-Session`` (never written to disk, cleared on session reset/exit).
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable, Optional

import faiss
import numpy as np

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FAISS_DIR = PROJECT_ROOT / "data" / "faiss"

_MAX_INCOGNITO_VECTOR_SESSIONS = 20

# Shared lazy-loaded encoder
_model_lock = threading.Lock()
_embedding_model = None

# Incognito session registries: {session_id: {collection_name: FaissCollection}}
_incognito_lock = threading.Lock()
_incognito_collections: dict[str, dict[str, FaissCollection]] = {}

# Normal-mode singleton collections keyed by (persist_dir_str, name)
_normal_lock = threading.Lock()
_normal_collections: dict[tuple[str, str], FaissCollection] = {}


def get_embedding_model():
    """Lazily load and cache the shared SentenceTransformer encoder."""
    global _embedding_model
    if _embedding_model is None:
        with _model_lock:
            if _embedding_model is None:
                from sentence_transformers import SentenceTransformer

                _embedding_model = SentenceTransformer(DEFAULT_EMBEDDING_MODEL)
    return _embedding_model


def encode_texts(texts: list[str], is_query: bool = False) -> np.ndarray:
    """Encode texts into L2-normalized float32 embeddings for cosine similarity."""
    if not texts:
        return np.zeros((0, EMBEDDING_DIM), dtype="float32")

    prepared = (
        [_BGE_QUERY_PREFIX + t for t in texts] if is_query else list(texts)
    )
    model = get_embedding_model()
    vectors = model.encode(
        prepared,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    arr = np.asarray(vectors, dtype="float32")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return np.ascontiguousarray(arr)


class FaissCollection:
    """Thread-safe FAISS IndexFlatIP collection with aligned JSON metadata."""

    def __init__(
        self,
        name: str,
        persist_dir: Optional[Path] = None,
        dim: int = EMBEDDING_DIM,
        encoder: Optional[Callable[[list[str], bool], np.ndarray]] = None,
    ) -> None:
        self.name = name
        self.persist_dir = Path(persist_dir) if persist_dir is not None else None
        self.dim = dim
        self._encoder = encoder or encode_texts
        self._lock = threading.Lock()
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata: list[dict] = []

        if self.persist_dir is not None:
            self.load()

    @property
    def _index_path(self) -> Optional[Path]:
        return self.persist_dir / f"{self.name}.faiss" if self.persist_dir else None

    @property
    def _meta_path(self) -> Optional[Path]:
        return self.persist_dir / f"{self.name}_meta.json" if self.persist_dir else None

    def __len__(self) -> int:
        with self._lock:
            return len(self.metadata)

    def add(self, items: list[dict], texts: list[str]) -> int:
        """Embed and append items to the collection; persists if disk-backed."""
        if not items:
            return 0
        if len(items) != len(texts):
            raise ValueError("items and texts must have the same length")

        vectors = self._encoder(texts, False)
        vectors = np.ascontiguousarray(np.asarray(vectors, dtype="float32"))
        if vectors.ndim != 2 or vectors.shape[0] != len(items):
            raise ValueError("Encoder returned unexpected vector shape")

        with self._lock:
            if self.index.ntotal == 0 and vectors.shape[1] != self.dim:
                self.dim = int(vectors.shape[1])
                self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(vectors)
            self.metadata.extend(dict(item) for item in items)
            if self.persist_dir is not None:
                self._save_locked()
        return len(items)

    def delete_where(self, predicate: Callable[[dict], bool]) -> int:
        """Remove all items matching ``predicate`` and rebuild the compact index."""
        with self._lock:
            if not self.metadata:
                return 0
            keep_indices = [i for i, meta in enumerate(self.metadata) if not predicate(meta)]
            removed = len(self.metadata) - len(keep_indices)
            if removed == 0:
                return 0

            if keep_indices:
                reconstructed = np.vstack(
                    [self.index.reconstruct(i) for i in keep_indices]
                ).astype("float32")
                new_index = faiss.IndexFlatIP(self.dim)
                new_index.add(np.ascontiguousarray(reconstructed))
                self.index = new_index
                self.metadata = [self.metadata[i] for i in keep_indices]
            else:
                self.index = faiss.IndexFlatIP(self.dim)
                self.metadata = []

            if self.persist_dir is not None:
                self._save_locked()
            return removed

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_fn: Optional[Callable[[dict], bool]] = None,
    ) -> list[dict]:
        """Return top-k items sorted by cosine similarity descending."""
        if not query or not query.strip() or top_k <= 0:
            return []

        q_vec = self._encoder([query], True)
        q_vec = np.ascontiguousarray(np.asarray(q_vec, dtype="float32"))

        with self._lock:
            total = self.index.ntotal
            if total == 0:
                return []
            # Over-fetch slightly when filtering so callers still receive top_k hits
            fetch_k = total if filter_fn is not None else min(top_k, total)
            scores, indices = self.index.search(q_vec, fetch_k)

            results: list[dict] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.metadata):
                    continue
                meta = self.metadata[idx]
                if filter_fn is not None and not filter_fn(meta):
                    continue
                results.append({**meta, "score": float(score)})
                if len(results) >= top_k:
                    break
            return results

    def clear(self) -> None:
        """Remove all vectors and metadata from memory (and disk if persisted)."""
        with self._lock:
            self.index = faiss.IndexFlatIP(self.dim)
            self.metadata = []
            if self._index_path and self._index_path.exists():
                self._index_path.unlink()
            if self._meta_path and self._meta_path.exists():
                self._meta_path.unlink()

    def _save_locked(self) -> None:
        if self.persist_dir is None or self._index_path is None or self._meta_path is None:
            return
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self._index_path))
        self._meta_path.write_text(
            json.dumps(self.metadata, ensure_ascii=False),
            encoding="utf-8",
        )

    def save(self) -> None:
        """Persist index and metadata to disk (no-op for RAM-only collections)."""
        with self._lock:
            self._save_locked()

    def load(self) -> None:
        """Load persisted index and metadata if both files exist."""
        with self._lock:
            if (
                self._index_path is None
                or self._meta_path is None
                or not self._index_path.exists()
                or not self._meta_path.exists()
            ):
                return
            loaded_index = faiss.read_index(str(self._index_path))
            loaded_meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            if loaded_index.ntotal == len(loaded_meta):
                self.index = loaded_index
                self.dim = int(loaded_index.d)
                self.metadata = loaded_meta


def get_collection(
    name: str,
    session_id: Optional[str] = None,
    persist_dir: Optional[Path] = None,
    encoder: Optional[Callable[[list[str], bool], np.ndarray]] = None,
) -> FaissCollection:
    """Return a normal disk-backed collection or an isolated RAM-only Incognito one."""
    if session_id:
        with _incognito_lock:
            if session_id not in _incognito_collections:
                if len(_incognito_collections) >= _MAX_INCOGNITO_VECTOR_SESSIONS:
                    oldest_key = next(iter(_incognito_collections))
                    _incognito_collections.pop(oldest_key, None)
                _incognito_collections[session_id] = {}
            bucket = _incognito_collections[session_id]
            if name not in bucket:
                bucket[name] = FaissCollection(
                    name=name,
                    persist_dir=None,  # strictly RAM-only in Incognito mode
                    encoder=encoder,
                )
            return bucket[name]

    target_dir = Path(persist_dir) if persist_dir is not None else DEFAULT_FAISS_DIR
    key = (str(target_dir.resolve()), name)
    with _normal_lock:
        if key not in _normal_collections:
            _normal_collections[key] = FaissCollection(
                name=name,
                persist_dir=target_dir,
                encoder=encoder,
            )
        return _normal_collections[key]


def clear_incognito_vectors(session_id: Optional[str]) -> bool:
    """Drop all in-memory FAISS collections (chunks, entities, etc.) for a session."""
    if not session_id:
        return False
    with _incognito_lock:
        removed = _incognito_collections.pop(session_id, None)
    return removed is not None


# ─── Transcript Chunk Vector Store Convenience API ──────────────────────────

def get_chunk_store(
    session_id: Optional[str] = None,
    persist_dir: Optional[Path] = None,
) -> FaissCollection:
    return get_collection(name="chunks", session_id=session_id, persist_dir=persist_dir)


def add_chunks(
    chunks: list[dict],
    session_id: Optional[str] = None,
    persist_dir: Optional[Path] = None,
) -> int:
    """Index speaker-turn transcript chunks into the chunk FAISS collection."""
    if not chunks:
        return 0
    store = get_chunk_store(session_id=session_id, persist_dir=persist_dir)
    texts = [c.get("text", "") for c in chunks]
    return store.add(items=chunks, texts=texts)


def delete_meeting_chunks(
    meeting_id: int,
    session_id: Optional[str] = None,
    persist_dir: Optional[Path] = None,
) -> int:
    """Remove all indexed chunks belonging to ``meeting_id``."""
    store = get_chunk_store(session_id=session_id, persist_dir=persist_dir)
    return store.delete_where(lambda meta: meta.get("meeting_id") == meeting_id)


def search_chunks(
    query: str,
    top_k: int = 5,
    meeting_id: Optional[int] = None,
    session_id: Optional[str] = None,
    persist_dir: Optional[Path] = None,
) -> list[dict]:
    """Retrieve the top-k semantically similar transcript chunks."""
    store = get_chunk_store(session_id=session_id, persist_dir=persist_dir)
    filter_fn = (
        (lambda meta: meta.get("meeting_id") == meeting_id)
        if meeting_id is not None
        else None
    )
    return store.search(query=query, top_k=top_k, filter_fn=filter_fn)
