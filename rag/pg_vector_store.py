"""
rag/pg_vector_store.py
Adapter lưu trữ và tìm kiếm vector bằng PostgreSQL + pgvector (Neon/Vercel),
tương thích 100% giao diện ChromaDB Client / Collection mà `ChromaVectorStoreManager`
và `AdvancedRetriever` đang sử dụng.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_schema_lock = threading.Lock()
_initialized_urls: set[str] = set()


def _vec_to_literal(vec: Any) -> str:
    if hasattr(vec, "tolist"):
        vec = vec.tolist()
    return "[" + ",".join(f"{float(x):.8g}" for x in vec) + "]"


def _literal_to_vec(raw: Any) -> List[float]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [float(x) for x in raw]
    text = str(raw).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if not text:
        return []
    return [float(x) for x in text.split(",") if x.strip()]


def _ensure_schema(pg_url: str) -> None:
    if pg_url in _initialized_urls:
        return
    with _schema_lock:
        if pg_url in _initialized_urls:
            return
        import psycopg

        with psycopg.connect(pg_url) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    collection_name TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    document TEXT NOT NULL,
                    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                    embedding vector,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (collection_name, chunk_id)
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rag_chunks_collection ON rag_chunks (collection_name);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rag_chunks_metadata ON rag_chunks USING GIN (metadata_json);"
            )
            conn.commit()
        _initialized_urls.add(pg_url)
        logger.info("Đã khởi tạo schema PostgreSQL + pgvector (`rag_chunks`) thành công.")


class PostgresVectorCollection:
    """Collection tương thích ChromaDB chạy trên PostgreSQL + pgvector."""

    def __init__(self, pg_url: str, name: str) -> None:
        self._pg_url = pg_url
        self.name = name
        _ensure_schema(pg_url)

    def _connect(self) -> Any:
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(self._pg_url, row_factory=dict_row)

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM rag_chunks WHERE collection_name = %s",
                (self.name,),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def upsert(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if not ids:
            return
        metas = metadatas or [{} for _ in ids]
        rows = []
        for cid, emb, doc, meta in zip(ids, embeddings, documents, metas):
            rows.append(
                (
                    self.name,
                    str(cid),
                    str(doc),
                    json.dumps(meta or {}, ensure_ascii=False),
                    _vec_to_literal(emb),
                )
            )
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO rag_chunks (collection_name, chunk_id, document, metadata_json, embedding)
                    VALUES (%s, %s, %s, %s::jsonb, %s::vector)
                    ON CONFLICT (collection_name, chunk_id) DO UPDATE SET
                        document = EXCLUDED.document,
                        metadata_json = EXCLUDED.metadata_json,
                        embedding = EXCLUDED.embedding
                    """,
                    rows,
                )
            conn.commit()

    def get(
        self,
        ids: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None,
        limit: Optional[int] = None,
        include: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        inc = set(include or ["documents", "metadatas"])
        need_emb = "embeddings" in inc
        cols = "chunk_id, document, metadata_json" + (", embedding::text AS embedding_text" if need_emb else "")
        sql = f"SELECT {cols} FROM rag_chunks WHERE collection_name = %s"
        params: List[Any] = [self.name]

        if ids is not None:
            if not ids:
                return {"ids": [], "documents": [], "metadatas": [], "embeddings": []}
            sql += " AND chunk_id = ANY(%s)"
            params.append([str(i) for i in ids])

        if where:
            sql += " AND metadata_json @> %s::jsonb"
            params.append(json.dumps(where, ensure_ascii=False))

        sql += " ORDER BY created_at ASC, chunk_id ASC"
        if limit is not None:
            sql += " LIMIT %s"
            params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        res_ids: List[str] = []
        res_docs: List[str] = []
        res_metas: List[Dict[str, Any]] = []
        res_embs: List[List[float]] = []

        for r in rows:
            res_ids.append(str(r["chunk_id"]))
            res_docs.append(str(r["document"]))
            meta_val = r["metadata_json"]
            if isinstance(meta_val, str):
                meta_val = json.loads(meta_val)
            res_metas.append(dict(meta_val or {}))
            if need_emb:
                res_embs.append(_literal_to_vec(r.get("embedding_text")))

        result: Dict[str, Any] = {
            "ids": res_ids,
            "documents": res_docs,
            "metadatas": res_metas,
        }
        if need_emb:
            result["embeddings"] = res_embs
        return result

    def query(
        self,
        query_embeddings: List[List[float]],
        n_results: int = 10,
        where: Optional[Dict[str, Any]] = None,
        include: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        inc = set(include or ["documents", "metadatas", "distances"])
        need_emb = "embeddings" in inc
        cols = (
            "chunk_id, document, metadata_json, (embedding <=> %s::vector) AS dist"
            + (", embedding::text AS embedding_text" if need_emb else "")
        )

        all_ids: List[List[str]] = []
        all_docs: List[List[str]] = []
        all_metas: List[List[Dict[str, Any]]] = []
        all_dists: List[List[float]] = []
        all_embs: List[List[List[float]]] = []

        with self._connect() as conn:
            for q_emb in query_embeddings:
                q_lit = _vec_to_literal(q_emb)
                q_dim = len(q_emb)
                sql = (
                    f"SELECT {cols} FROM rag_chunks "
                    "WHERE collection_name = %s AND embedding IS NOT NULL AND vector_dims(embedding) = %s"
                )
                params: List[Any] = [q_lit, self.name, q_dim]

                if where:
                    sql += " AND metadata_json @> %s::jsonb"
                    params.append(json.dumps(where, ensure_ascii=False))

                sql += " ORDER BY embedding <=> %s::vector ASC LIMIT %s"
                params.extend([q_lit, int(n_results)])

                rows = conn.execute(sql, params).fetchall()

                ids_i: List[str] = []
                docs_i: List[str] = []
                metas_i: List[Dict[str, Any]] = []
                dists_i: List[float] = []
                embs_i: List[List[float]] = []

                for r in rows:
                    ids_i.append(str(r["chunk_id"]))
                    docs_i.append(str(r["document"]))
                    meta_val = r["metadata_json"]
                    if isinstance(meta_val, str):
                        meta_val = json.loads(meta_val)
                    metas_i.append(dict(meta_val or {}))
                    dists_i.append(float(r["dist"]) if r["dist"] is not None else 0.5)
                    if need_emb:
                        embs_i.append(_literal_to_vec(r.get("embedding_text")))

                all_ids.append(ids_i)
                all_docs.append(docs_i)
                all_metas.append(metas_i)
                all_dists.append(dists_i)
                if need_emb:
                    all_embs.append(embs_i)

        result: Dict[str, Any] = {
            "ids": all_ids,
            "documents": all_docs,
            "metadatas": all_metas,
            "distances": all_dists,
        }
        if need_emb:
            result["embeddings"] = all_embs
        return result

    def delete(self, ids: List[str]) -> None:
        if not ids:
            return
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM rag_chunks WHERE collection_name = %s AND chunk_id = ANY(%s)",
                (self.name, [str(i) for i in ids]),
            )
            conn.commit()


class PostgresVectorClient:
    """Client tương thích ChromaDB PersistentClient quản lý nhiều collection trên pgvector."""

    def __init__(self, pg_url: str) -> None:
        self._pg_url = pg_url
        _ensure_schema(pg_url)

    def get_or_create_collection(self, name: str, metadata: Optional[Dict[str, Any]] = None) -> PostgresVectorCollection:
        return PostgresVectorCollection(self._pg_url, name)

    def delete_collection(self, name: str) -> None:
        import psycopg

        with psycopg.connect(self._pg_url) as conn:
            conn.execute("DELETE FROM rag_chunks WHERE collection_name = %s", (name,))
            conn.commit()
