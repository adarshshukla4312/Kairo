"""Persistent Hybrid Local RAG Store: chunking, BM25 + ONNX dense embeddings + RRF."""
from __future__ import annotations

import math
import re
import sqlite3
import threading
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.telemetry.tracing import trace_span
from app.tools.local_tools import LOCAL_KB

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_STOPWORDS = {
    "is", "in", "on", "at", "to", "of", "or", "by", "as", "an", "be", "do", "if", "it",
    "no", "so", "up", "we", "my", "me", "am", "us", "he", "hi",
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "can", "you",
    "your", "what", "how", "when", "where", "should", "would", "could", "have", "has", "not",
    "but", "all", "any", "into", "about", "there", "their", "they", "them", "been", "being",
    "does", "will", "just", "than", "then", "also", "very", "more", "most", "some", "such",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def chunk_text(text: str, *, max_chars: int = 420, overlap_chars: int = 80) -> list[str]:
    """Sentence-aware overlapping chunker for RAG ingestion."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    sentences = _SENTENCE_SPLIT_RE.split(clean)
    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(cur) + len(sent) + (1 if cur else 0) <= max_chars:
            cur = f"{cur} {sent}".strip()
        else:
            if cur:
                chunks.append(cur)
                tail = cur[-overlap_chars:].strip() if overlap_chars > 0 else ""
                # Snap overlap tail to word boundary
                if tail and " " in tail:
                    tail = tail.split(" ", 1)[1]
                cur = f"{tail} {sent}".strip() if tail else sent
            else:
                # Single sentence longer than max_chars: hard-slice with overlap
                step = max(64, max_chars - overlap_chars)
                for i in range(0, len(sent), step):
                    piece = sent[i : i + max_chars].strip()
                    if piece:
                        chunks.append(piece)
                cur = ""
    if cur:
        chunks.append(cur)
    return chunks


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    title: str
    source: str
    text: str
    bm25_score: float
    dense_score: float
    rrf_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.doc_id,
            "chunk_id": self.chunk_id,
            "title": self.title,
            "source": self.source,
            "text": self.text,
            "bm25_score": round(self.bm25_score, 4),
            "dense_score": round(self.dense_score, 4),
            "score": round(self.rrf_score, 4),
        }


class LocalRAGStore:
    """SQLite-backed Hybrid RAG store (overlapping chunks + BM25 + ONNX dense vectors + RRF)."""

    def __init__(
        self,
        db_path: Path,
        *,
        embed_fn: Callable[[str], np.ndarray | None] | None = None,
        seed_defaults: bool = True,
    ) -> None:
        self._path = db_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._embed_fn = embed_fn
        self._lock = threading.Lock()
        self._chunks: list[dict[str, Any]] = []
        self._chunk_tokens: list[Counter[str]] = []
        self._chunk_lens: list[int] = []
        self._avgdl: float = 1.0
        self._idf: dict[str, float] = {}
        self._dense_mean: np.ndarray | None = None
        self._dense_centered: np.ndarray | None = None

        self._init_db()
        if seed_defaults:
            self._seed_default_kb()
        self._rebuild_index()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    text TEXT NOT NULL,
                    embedding BLOB,
                    FOREIGN KEY(doc_id) REFERENCES rag_documents(doc_id) ON DELETE CASCADE
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc ON rag_chunks(doc_id)")

    def _seed_default_kb(self) -> None:
        with trace_span("rag", "seed_defaults") as sp:
            with self._connect() as conn:
                existing = {r[0] for r in conn.execute("SELECT doc_id FROM rag_documents").fetchall()}
            seeded = 0
            for item in LOCAL_KB:
                doc_id = str(item["id"])
                if doc_id in existing:
                    continue
                self.ingest_document(
                    title=str(item["title"]),
                    text=str(item["text"]),
                    source="builtin_kb",
                    doc_id=doc_id,
                    rebuild=False,
                )
                seeded += 1
            sp.set_attributes(existing_docs=len(existing), seeded_docs=seeded)

    def ingest_document(
        self,
        *,
        title: str,
        text: str,
        source: str = "user_upload",
        doc_id: str | None = None,
        rebuild: bool = True,
    ) -> dict[str, Any]:
        with trace_span("rag", "ingest_document", attributes={"source": source, "title": title[:80]}) as sp:
            did = doc_id or f"doc_{uuid.uuid4().hex[:10]}"
            created_at = datetime.now(timezone.utc).isoformat()
            pieces = chunk_text(text)
            if not pieces:
                raise ValueError("Document text cannot be empty")

            rows: list[tuple[str, str, int, str, str, str, bytes | None]] = []
            for idx, piece in enumerate(pieces):
                cid = f"{did}_c{idx}"
                emb_blob: bytes | None = None
                if self._embed_fn is not None:
                    vec = self._embed_fn(f"{title}. {piece}")
                    if vec is not None:
                        emb_blob = vec.astype(np.float32).tobytes()
                rows.append((cid, did, idx, title.strip(), source.strip(), piece, emb_blob))

            with self._lock:
                with self._connect() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO rag_documents (doc_id, title, source, text, created_at) VALUES (?, ?, ?, ?, ?)",
                        (did, title.strip(), source.strip(), text.strip(), created_at),
                    )
                    conn.execute("DELETE FROM rag_chunks WHERE doc_id = ?", (did,))
                    conn.executemany(
                        "INSERT INTO rag_chunks (chunk_id, doc_id, chunk_index, title, source, text, embedding) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        rows,
                    )
            if rebuild:
                self._rebuild_index()
            sp.set_attributes(doc_id=did, chunks=len(rows), dense_embedded=any(r[6] is not None for r in rows))
            return {"doc_id": did, "title": title.strip(), "source": source.strip(), "chunks": len(rows), "created_at": created_at}

    def delete_document(self, doc_id: str) -> bool:
        with trace_span("rag", "delete_document", attributes={"doc_id": doc_id}) as sp:
            with self._lock:
                with self._connect() as conn:
                    conn.execute("DELETE FROM rag_chunks WHERE doc_id = ?", (doc_id,))
                    cur = conn.execute("DELETE FROM rag_documents WHERE doc_id = ?", (doc_id,))
                    deleted = cur.rowcount > 0
            if deleted:
                self._rebuild_index()
            sp.set_attributes(deleted=deleted)
            return deleted

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.doc_id, d.title, d.source, d.created_at, COUNT(c.chunk_id) AS chunks, SUBSTR(d.text, 1, 180)
                FROM rag_documents d
                LEFT JOIN rag_chunks c ON c.doc_id = d.doc_id
                GROUP BY d.doc_id
                ORDER BY d.created_at DESC
                """
            ).fetchall()
        return [
            {
                "doc_id": r[0],
                "title": r[1],
                "source": r[2],
                "created_at": r[3],
                "chunks": int(r[4]),
                "preview": r[5],
            }
            for r in rows
        ]

    def list_titles(self, limit: int = 24) -> list[str]:
        with self._lock:
            seen: list[str] = []
            for ch in self._chunks:
                t = ch["title"]
                if t not in seen:
                    seen.append(t)
                    if len(seen) >= limit:
                        break
            return seen

    def _rebuild_index(self) -> None:
        with trace_span("rag", "rebuild_index") as sp:
            with self._lock:
                with self._connect() as conn:
                    rows = conn.execute(
                        "SELECT chunk_id, doc_id, chunk_index, title, source, text, embedding FROM rag_chunks ORDER BY doc_id, chunk_index"
                    ).fetchall()

                chunks: list[dict[str, Any]] = []
                tokens_list: list[Counter[str]] = []
                lens: list[int] = []
                df: Counter[str] = Counter()
                raw_vecs: list[np.ndarray] = []
                has_all_vecs = len(rows) > 0

                for cid, did, cidx, title, source, text, emb_blob in rows:
                    chunks.append({"chunk_id": cid, "doc_id": did, "chunk_index": cidx, "title": title, "source": source, "text": text})
                    toks = tokenize(f"{title} {text}")
                    tc = Counter(toks)
                    tokens_list.append(tc)
                    lens.append(len(toks))
                    for t in tc:
                        df[t] += 1

                    vec: np.ndarray | None = None
                    if emb_blob is not None:
                        vec = np.frombuffer(emb_blob, dtype=np.float32)
                    elif self._embed_fn is not None:
                        vec = self._embed_fn(f"{title}. {text}")
                    if vec is not None:
                        raw_vecs.append(vec.astype(np.float32))
                    else:
                        has_all_vecs = False

                n_docs = max(len(chunks), 1)
                self._chunks = chunks
                self._chunk_tokens = tokens_list
                self._chunk_lens = lens
                self._avgdl = sum(lens) / n_docs if lens else 1.0
                self._idf = {t: math.log((n_docs + 1.0) / (freq + 0.5) + 1.0) for t, freq in df.items()}

                if has_all_vecs and raw_vecs:
                    mat = np.vstack(raw_vecs)
                    mean_v = np.mean(mat, axis=0)
                    centered = mat - mean_v
                    norms = np.linalg.norm(centered, axis=1, keepdims=True)
                    self._dense_mean = mean_v
                    self._dense_centered = centered / np.maximum(norms, 1e-9)
                else:
                    self._dense_mean = None
                    self._dense_centered = None
            sp.set_attributes(corpus_chunks=len(chunks), vocab_size=len(self._idf), dense_enabled=self._dense_centered is not None)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        min_bm25: float = 1.4,
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """Hybrid BM25 + ONNX dense cosine search fused with Reciprocal Rank Fusion (RRF)."""
        with trace_span("rag", "retrieve", attributes={"top_k": top_k}) as sp:
            q_toks = tokenize(query)
            if not q_toks:
                sp.set_status("skipped")
                sp.set_attributes(hits=0, corpus_chunks=len(self._chunks), dense_enabled=False)
                return []

            with self._lock:
                chunks = list(self._chunks)
                chunk_tokens = list(self._chunk_tokens)
                chunk_lens = list(self._chunk_lens)
                avgdl = self._avgdl
                idf = dict(self._idf)
                dense_mean = self._dense_mean
                dense_centered = self._dense_centered

            n = len(chunks)
            if n == 0:
                sp.set_status("skipped")
                sp.set_attributes(hits=0, corpus_chunks=0, dense_enabled=False)
                return []

            # 1. Sparse BM25 scores
            bm25_scores = [0.0] * n
            for idx in range(n):
                tc = chunk_tokens[idx]
                dl = chunk_lens[idx]
                score = 0.0
                for qt in q_toks:
                    tf = tc.get(qt, 0)
                    if tf == 0:
                        continue
                    term_idf = idf.get(qt, 0.0)
                    denom = tf + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
                    score += term_idf * ((tf * (k1 + 1.0)) / max(denom, 1e-9))
                bm25_scores[idx] = score

            # 2. Dense ONNX cosine scores (mean-centered to counter classifier cone collapse)
            dense_scores = [0.0] * n
            dense_used = False
            if self._embed_fn is not None and dense_mean is not None and dense_centered is not None:
                q_emb = self._embed_fn(query)
                if q_emb is not None:
                    dense_used = True
                    qc = q_emb.astype(np.float32) - dense_mean
                    qc = qc / max(float(np.linalg.norm(qc)), 1e-9)
                    sims = dense_centered @ qc
                    dense_scores = [max(0.0, float(s)) for s in sims]

            # 3. Reciprocal Rank Fusion (RRF) across BM25 and Dense rankings
            bm25_order = sorted(range(n), key=lambda i: -bm25_scores[i])
            dense_order = sorted(range(n), key=lambda i: -dense_scores[i])
            bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
            dense_rank = {idx: rank + 1 for rank, idx in enumerate(dense_order)}

            results: list[RetrievedChunk] = []
            for idx in range(n):
                b_sc = bm25_scores[idx]
                d_sc = dense_scores[idx]
                # Relevance gate: must clear BM25 lexical floor (or very strong combined signal)
                if b_sc < min_bm25 and not (b_sc >= 0.85 and d_sc >= 0.30):
                    continue
                rrf = (
                    (1.0 / (rrf_k + bm25_rank[idx]))
                    + (0.6 / (rrf_k + dense_rank[idx]) if d_sc > 0.0 else 0.0)
                    + min(b_sc / 15.0, 1.0) * 0.002
                )
                ch = chunks[idx]
                results.append(
                    RetrievedChunk(
                        chunk_id=ch["chunk_id"],
                        doc_id=ch["doc_id"],
                        title=ch["title"],
                        source=ch["source"],
                        text=ch["text"],
                        bm25_score=b_sc,
                        dense_score=d_sc,
                        rrf_score=rrf,
                    )
                )

            results.sort(key=lambda r: (-r.rrf_score, -r.bm25_score))
            # Allow up to 2 top chunks per doc so multi-chunk incident/remediation logs stay intact
            deduped: list[RetrievedChunk] = []
            doc_counts: Counter[str] = Counter()
            for r in results:
                if doc_counts[r.doc_id] >= 2:
                    continue
                doc_counts[r.doc_id] += 1
                deduped.append(r)
                if len(deduped) >= top_k:
                    break
            sp.set_attributes(
                hits=len(deduped),
                corpus_chunks=n,
                dense_enabled=dense_used,
                top_bm25=round(deduped[0].bm25_score, 4) if deduped else 0.0,
                top_dense=round(deduped[0].dense_score, 4) if deduped else 0.0,
                top_rrf=round(deduped[0].rrf_score, 4) if deduped else 0.0,
                doc_ids=[r.doc_id for r in deduped],
            )
            return deduped
