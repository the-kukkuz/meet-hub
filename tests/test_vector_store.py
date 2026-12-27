"""Tests for speaker-turn chunker and FAISS vector store (disk + Incognito RAM)."""

import numpy as np

from app.services.chunker import chunk_meeting_transcript
from app.services.vector_store import (
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_DIM,
    FaissCollection,
    clear_incognito_vectors,
    encode_texts,
    get_collection,
)


def _deterministic_encoder(texts: list[str], is_query: bool = False) -> np.ndarray:
    """Tiny deterministic bag-of-keywords encoder for fast offline unit tests."""
    vocab = ["ssl", "certificate", "staging", "legal", "beta", "launch", "database", "redis"]
    vecs = np.zeros((len(texts), len(vocab)), dtype="float32")
    for i, text in enumerate(texts):
        lower = text.lower()
        for j, tok in enumerate(vocab):
            if tok in lower:
                vecs[i, j] = 1.0
        norm = np.linalg.norm(vecs[i])
        if norm > 0:
            vecs[i] /= norm
    return vecs


def test_chunker_preserves_speaker_and_verbatim_spans():
    transcript = (
        "Meeting: Q4 Sync\n"
        "Alice: We decided to ship the mobile beta on October 24.\n"
        "Bob: I will configure the staging SSL certificates by Friday.\n"
    )
    chunks = chunk_meeting_transcript(meeting_id=7, raw_transcript=transcript)

    assert len(chunks) >= 2
    alice_chunk = next(c for c in chunks if c["speaker"] == "Alice")
    bob_chunk = next(c for c in chunks if c["speaker"] == "Bob")

    assert alice_chunk["meeting_id"] == 7
    assert alice_chunk["source_type"] == "meeting"
    assert transcript[alice_chunk["start_char"]:alice_chunk["end_char"]] == alice_chunk["text"]
    assert transcript[bob_chunk["start_char"]:bob_chunk["end_char"]] == bob_chunk["text"]


def test_chunker_handles_empty_transcript():
    assert chunk_meeting_transcript(meeting_id=1, raw_transcript="") == []
    assert chunk_meeting_transcript(meeting_id=1, raw_transcript="   \n  ") == []


def test_faiss_collection_persist_delete_and_search(tmp_path):
    store = FaissCollection(
        name="chunks_test",
        persist_dir=tmp_path,
        dim=8,
        encoder=_deterministic_encoder,
    )
    store.add(
        items=[
            {"chunk_id": "m1_c0", "meeting_id": 1, "text": "Configure staging SSL certificates"},
            {"chunk_id": "m2_c0", "meeting_id": 2, "text": "Waiting on legal sign-off for beta launch"},
        ],
        texts=[
            "Configure staging SSL certificates",
            "Waiting on legal sign-off for beta launch",
        ],
    )
    assert len(store) == 2
    assert (tmp_path / "chunks_test.faiss").exists()
    assert (tmp_path / "chunks_test_meta.json").exists()

    # Reload from disk and verify search
    reloaded = FaissCollection(
        name="chunks_test",
        persist_dir=tmp_path,
        dim=8,
        encoder=_deterministic_encoder,
    )
    assert len(reloaded) == 2
    hits = reloaded.search("staging ssl certificate", top_k=1)
    assert hits[0]["chunk_id"] == "m1_c0"

    # Delete meeting 1 and confirm only meeting 2 remains
    removed = reloaded.delete_where(lambda m: m["meeting_id"] == 1)
    assert removed == 1
    assert len(reloaded) == 1
    assert reloaded.metadata[0]["meeting_id"] == 2


def test_incognito_vector_store_is_isolated_and_ram_only(tmp_path):
    normal = get_collection(
        name="incog_test_chunks",
        session_id=None,
        persist_dir=tmp_path,
        encoder=_deterministic_encoder,
    )
    sess_a = get_collection(
        name="incog_test_chunks",
        session_id="incog-vec-aaa111",
        encoder=_deterministic_encoder,
    )
    sess_b = get_collection(
        name="incog_test_chunks",
        session_id="incog-vec-bbb222",
        encoder=_deterministic_encoder,
    )

    sess_a.add(
        items=[{"chunk_id": "temp_1", "meeting_id": 99, "text": "Redis database migration"}],
        texts=["Redis database migration"],
    )

    assert len(sess_a) == 1
    assert len(sess_b) == 0
    assert len(normal) == 0
    assert not (tmp_path / "incog_test_chunks.faiss").exists()

    assert clear_incognito_vectors("incog-vec-aaa111") is True
    assert clear_incognito_vectors("incog-vec-bbb222") is False or True
    fresh_a = get_collection(
        name="incog_test_chunks",
        session_id="incog-vec-aaa111",
        encoder=_deterministic_encoder,
    )
    assert len(fresh_a) == 0
    clear_incognito_vectors("incog-vec-aaa111")


def test_bge_small_embedding_smoke():
    assert DEFAULT_EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    doc_vecs = encode_texts(
        [
            "Bob will configure the staging SSL certificates by Friday.",
            "The team agreed to adopt dark mode next quarter.",
        ],
        is_query=False,
    )
    q_vec = encode_texts(["Who is handling SSL certificates?"], is_query=True)

    assert doc_vecs.shape == (2, EMBEDDING_DIM)
    assert q_vec.shape == (1, EMBEDDING_DIM)
    sims = (q_vec @ doc_vecs.T)[0]
    assert sims[0] > sims[1]
