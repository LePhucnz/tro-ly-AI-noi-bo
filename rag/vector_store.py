"""
rag/vector_store.py
Quản lý ChromaDB chạy ở chế độ Persistent Storage (lưu trữ cục bộ trên ổ cứng).
Hỗ trợ quản lý Collection, sinh Embedding và cơ chế chống nạp trùng lặp dựa trên SHA-256 IDs.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from core.config import get_settings
from core.db import get_postgres_url, has_psycopg
from core.exceptions import VectorStoreConnectionError, VectorStoreError
from documents.hasher import DocumentHasher
from documents.loader_factory import Document

logger = logging.getLogger("chroma_vector_store")

_VI_STOPWORDS: Set[str] = {
    "va", "cua", "la", "cac", "trong", "cho", "voi", "duoc", "theo", "tai",
    "ve", "nay", "co", "khong", "den", "tu", "mot", "nhung", "khi", "neu",
    "thi", "ma", "de", "nhu", "hoac", "da", "se", "dang", "do", "bi", "boi",
    "tren", "duoi", "sau", "truoc", "giua", "bang", "cac", "nhieu", "it",
    "cung", "chi", "nhung", "the", "nao", "bao", "nhieu", "ai", "gi",
}
_TOKEN_RE = re.compile(r"[0-9a-zA-ZÀ-ỹđĐ%]+", re.UNICODE)


def _strip_accents(text: str) -> str:
    s = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


# ============================================================================
# Embedding Providers & Fallback Engine
# ============================================================================

class DeterministicHashEmbeddings:
    """
    Embedding Provider nội bộ không dùng AI API (Offline Vietnamese-aware Feature Hashing).
    Kết hợp:
    - Word unigrams + bigrams + trigrams (tối ưu cho từ ghép tiếng Việt như "hội đồng quản trị", "cổ đông").
    - Chuẩn hóa tiếng Việt không dấu (khớp tốt cả khi người dùng gõ không dấu).
    - Character 4-grams chống lỗi chính tả / lỗi OCR nhẹ.
    - Trọng số sublinear TF (1 + log(tf)) và giảm trọng số stopwords tiếng Việt.
    - Vector 768 chiều chuẩn hóa L2-norm, tương thích hoàn toàn với Neon pgvector & ChromaDB.
    """

    DIMENSION = 768

    def __init__(self, dimension: int = 768) -> None:
        self.dimension = dimension

    def _add_feature(self, vector: List[float], feature: str, weight: float) -> None:
        digest = DocumentHasher.compute_sha256(feature)
        h1 = int(digest[:8], 16)
        h2 = int(digest[8:16], 16)
        idx = h1 % self.dimension
        sign = 1.0 if (h2 & 1) == 0 else -1.0
        vector[idx] += sign * weight

    def _embed_text(self, text: str) -> List[float]:
        vector = [0.0] * self.dimension
        if not text:
            return vector

        raw_tokens = _TOKEN_RE.findall(text.lower())
        if not raw_tokens:
            return vector

        ascii_tokens = [_strip_accents(t) for t in raw_tokens]
        features: Counter[Tuple[str, float]] = Counter()

        # 1. Unigrams (có dấu + không dấu, giảm trọng số stopwords)
        for tok, atok in zip(raw_tokens, ascii_tokens):
            sw_scale = 0.25 if atok in _VI_STOPWORDS else 1.0
            features[(f"u:{tok}", 1.0 * sw_scale)] += 1
            if atok != tok:
                features[(f"au:{atok}", 0.65 * sw_scale)] += 1
            # Character 4-grams cho token dài (>= 5 ký tự) để chịu lỗi OCR/chính tả
            if len(atok) >= 5 and sw_scale > 0.5:
                for ci in range(len(atok) - 3):
                    features[(f"c4:{atok[ci:ci + 4]}", 0.25)] += 1

        # 2. Bigrams (rất quan trọng với từ ghép tiếng Việt)
        for i in range(len(raw_tokens) - 1):
            t1, t2 = raw_tokens[i], raw_tokens[i + 1]
            a1, a2 = ascii_tokens[i], ascii_tokens[i + 1]
            if a1 in _VI_STOPWORDS and a2 in _VI_STOPWORDS:
                continue
            features[(f"b:{t1}_{t2}", 1.6)] += 1
            if (a1 != t1) or (a2 != t2):
                features[(f"ab:{a1}_{a2}", 0.95)] += 1

        # 3. Trigrams (bắt cụm thuật ngữ 3 tiếng như "hội đồng quản", "ban kiểm soát")
        for i in range(len(raw_tokens) - 2):
            a1, a2, a3 = ascii_tokens[i], ascii_tokens[i + 1], ascii_tokens[i + 2]
            if a1 in _VI_STOPWORDS and a2 in _VI_STOPWORDS and a3 in _VI_STOPWORDS:
                continue
            features[(f"t:{raw_tokens[i]}_{raw_tokens[i + 1]}_{raw_tokens[i + 2]}", 1.2)] += 1

        # Cộng dồn với sublinear TF: weight * (1 + log(count))
        for (feat_key, base_w), cnt in features.items():
            w = base_w * (1.0 + math.log(cnt))
            self._add_feature(vector, feat_key, w)

        # Chuẩn hóa L2 norm (Vector độ dài đơn vị)
        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 1e-9:
            vector = [v / norm for v in vector]
        return vector

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_text(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_text(text)

    def __call__(self, input: Union[str, List[str]]) -> Any:
        # Tương thích với ChromaDB EmbeddingFunction protocol
        if isinstance(input, str):
            return self.embed_query(input)
        return self.embed_documents(input)


class GeminiAPIEmbeddings:
    """
    Embedding Provider gọi trực tiếp Google Gemini Embeddings REST API qua httpx.
    Nhẹ RAM (~0 MB model overhead), phù hợp triển khai trên cloud 512 MB RAM (Render Free/Starter).
    """

    DEFAULT_MODEL = "gemini-embedding-001"
    FALLBACK_MODEL = "text-embedding-004"

    def __init__(
        self,
        api_key: str,
        model_name: str = DEFAULT_MODEL,
        output_dimensionality: int = 768,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key
        raw = (model_name or "").strip()
        if not raw or raw.startswith("sentence-transformers/"):
            raw = self.DEFAULT_MODEL
        if raw.startswith("models/"):
            raw = raw[len("models/"):]
        self.model_name = raw
        self.output_dimensionality = output_dimensionality
        self.timeout = timeout

    def _post_with_fallback(self, action: str, payload_builder: Callable[[str], Dict[str, Any]]) -> Dict[str, Any]:
        import httpx
        import time

        models_to_try = [self.model_name]
        if self.model_name == self.DEFAULT_MODEL:
            models_to_try.append(self.FALLBACK_MODEL)

        retry_delays = [2.0, 5.0, 12.0, 20.0]
        last_exc: Optional[Exception] = None
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

        with httpx.Client(timeout=self.timeout) as client:
            for idx, model in enumerate(models_to_try):
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:{action}"
                payload = payload_builder(model)

                for attempt in range(len(retry_delays) + 1):
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 404 and idx + 1 < len(models_to_try):
                        logger.warning(
                            "Gemini embedding model '%s' trả 404, thử fallback '%s'.",
                            model,
                            models_to_try[idx + 1],
                        )
                        break

                    if resp.status_code in (429, 503) and attempt < len(retry_delays):
                        retry_after = resp.headers.get("Retry-After")
                        try:
                            wait_s = float(retry_after) if retry_after else retry_delays[attempt]
                        except ValueError:
                            wait_s = retry_delays[attempt]
                        wait_s = min(max(wait_s, 1.0), 30.0)
                        logger.warning(
                            "Gemini Embeddings trả HTTP %d (lần %d/%d), chờ %.1fs rồi thử lại...",
                            resp.status_code,
                            attempt + 1,
                            len(retry_delays),
                            wait_s,
                        )
                        time.sleep(wait_s)
                        continue

                    try:
                        resp.raise_for_status()
                    except Exception as exc:
                        last_exc = exc
                        if resp.status_code == 429:
                            raise RuntimeError(
                                "Gemini Embeddings API đang bị giới hạn tần suất (429 Too Many Requests). "
                                "Vui lòng thử lại sau ít phút hoặc chuyển EMBEDDING_PROVIDER=openai."
                            ) from None
                        raise
                    if model != self.model_name:
                        self.model_name = model
                    return resp.json()

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Không thể gọi Gemini Embeddings API.")

    def embed_query(self, text: str) -> List[float]:
        data = self._post_with_fallback(
            "embedContent",
            lambda model: {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text or " "}]},
                "taskType": "RETRIEVAL_QUERY",
                "outputDimensionality": self.output_dimensionality,
            },
        )
        return [float(v) for v in data["embedding"]["values"]]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        import time

        if not texts:
            return []
        results: List[List[float]] = []
        batch_size = 40
        for i in range(0, len(texts), batch_size):
            if i > 0:
                time.sleep(1.0)
            batch = texts[i : i + batch_size]
            data = self._post_with_fallback(
                "batchEmbedContents",
                lambda model, _batch=batch: {
                    "requests": [
                        {
                            "model": f"models/{model}",
                            "content": {"parts": [{"text": t or " "}]},
                            "taskType": "RETRIEVAL_DOCUMENT",
                            "outputDimensionality": self.output_dimensionality,
                        }
                        for t in _batch
                    ]
                },
            )
            results.extend([[float(v) for v in item["values"]] for item in data["embeddings"]])
        return results

    def __call__(self, input: Union[str, List[str]]) -> Any:
        if isinstance(input, str):
            return self.embed_query(input)
        return self.embed_documents(input)


class OpenAIAPIEmbeddings:
    """
    Embedding Provider gọi trực tiếp OpenAI SDK đã có sẵn trong requirements.txt (không cần langchain-openai).
    """

    DEFAULT_MODEL = "text-embedding-3-small"

    def __init__(
        self,
        api_key: str,
        model_name: str = DEFAULT_MODEL,
        base_url: Optional[str] = None,
    ) -> None:
        raw = (model_name or "").strip()
        if not raw or raw.startswith("sentence-transformers/"):
            raw = self.DEFAULT_MODEL
        self.model_name = raw
        self.api_key = api_key
        self.base_url = base_url
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            kwargs: Dict[str, Any] = {"api_key": self.api_key}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        client = self._get_client()
        results: List[List[float]] = []
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            batch = [t or " " for t in texts[i : i + batch_size]]
            resp = client.embeddings.create(model=self.model_name, input=batch)
            results.extend([[float(v) for v in item.embedding] for item in resp.data])
        return results

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

    def __call__(self, input: Union[str, List[str]]) -> Any:
        if isinstance(input, str):
            return self.embed_query(input)
        return self.embed_documents(input)


def get_embedding_function() -> Any:
    """
    Khởi tạo mô hình Embedding phù hợp theo cấu hình trong Settings.
    Hỗ trợ 'gemini' (API nhẹ RAM), 'openai' (API nhẹ RAM), 'local' (hash 0 MB), và 'huggingface'.
    """
    settings = get_settings()
    provider = (settings.EMBEDDING_PROVIDER or "huggingface").strip().lower()

    if provider == "gemini" and settings.GOOGLE_API_KEY:
        logger.info("Sử dụng GeminiAPIEmbeddings (model=%s).", settings.EMBEDDING_MODEL_NAME)
        return GeminiAPIEmbeddings(
            api_key=settings.GOOGLE_API_KEY,
            model_name=settings.EMBEDDING_MODEL_NAME,
        )

    if provider == "openai" and settings.OPENAI_API_KEY:
        try:
            logger.info("Sử dụng OpenAIAPIEmbeddings (model=%s).", settings.EMBEDDING_MODEL_NAME)
            return OpenAIAPIEmbeddings(
                api_key=settings.OPENAI_API_KEY,
                model_name=settings.EMBEDDING_MODEL_NAME,
                base_url=settings.OPENAI_BASE_URL,
            )
        except Exception as e:
            logger.warning("Không thể khởi tạo OpenAIAPIEmbeddings (%s), thử fallback.", e)

    if provider in ("local", "hash", "deterministic"):
        logger.info("Sử dụng DeterministicHashEmbeddings (0 MB RAM).")
        return DeterministicHashEmbeddings(dimension=384)

    if provider == "huggingface":
        try:
            import os
            # Kích hoạt chế độ offline để tải tức thì từ local cache, không chờ network timeout
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            from langchain_community.embeddings import HuggingFaceEmbeddings
            return HuggingFaceEmbeddings(
                model_name=settings.EMBEDDING_MODEL_NAME,
                model_kwargs={"device": settings.EMBEDDING_DEVICE},
            )
        except Exception as e:
            logger.info("Chưa có huggingface embeddings (%s), kiểm tra API/Deterministic fallback.", e)
            if settings.GOOGLE_API_KEY:
                logger.info("Tự động chuyển sang GeminiAPIEmbeddings do thiếu HuggingFace.")
                return GeminiAPIEmbeddings(
                    api_key=settings.GOOGLE_API_KEY,
                    model_name=settings.EMBEDDING_MODEL_NAME,
                )
            if settings.OPENAI_API_KEY:
                logger.info("Tự động chuyển sang OpenAIAPIEmbeddings do thiếu HuggingFace.")
                return OpenAIAPIEmbeddings(
                    api_key=settings.OPENAI_API_KEY,
                    model_name=settings.EMBEDDING_MODEL_NAME,
                    base_url=settings.OPENAI_BASE_URL,
                )

    return DeterministicHashEmbeddings(dimension=384)


# ============================================================================
# Persistent ChromaDB Manager
# ============================================================================

class ChromaVectorStoreManager:
    """
    Bộ quản trị ChromaDB hoạt động hoàn toàn ở chế độ Persistent Storage.
    Tích hợp cơ chế kiểm tra chống nạp trùng lặp dữ liệu bằng mã băm SHA-256.
    """

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_function: Optional[Any] = None,
        shared_client: Optional[Any] = None,
    ) -> None:
        settings = get_settings()
        self.persist_directory = str(
            Path(persist_directory or settings.CHROMA_PERSIST_DIR).resolve()
        )
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        self.embedding_function = embedding_function or get_embedding_function()

        self._client: Any = shared_client
        self._collection: Any = None
        self._in_memory_docs: Dict[str, Document] = {}  # Fallback buffer nếu chromadb chưa cài

        pg_url = get_postgres_url() if (persist_directory is None and shared_client is None and has_psycopg()) else None
        if self._client is not None:
            try:
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception as e:
                logger.exception("Không thể tạo/mở collection '%s': %s", self.collection_name, e)
                raise VectorStoreConnectionError(self.persist_directory, str(e))
        elif pg_url:
            try:
                from rag.pg_vector_store import PostgresVectorClient

                self._client = PostgresVectorClient(pg_url)
                self._collection = self._client.get_or_create_collection(name=self.collection_name)
                logger.info(
                    "Đã kết nối thành công PostgreSQL + pgvector (Neon), Collection: '%s'.",
                    self.collection_name,
                )
            except Exception as e:
                logger.exception("Không thể khởi tạo PostgreSQL pgvector: %s", e)
                raise VectorStoreConnectionError("postgresql", str(e))
        else:
            # Tạo thư mục lưu trữ cục bộ nếu chưa có (chỉ khi dùng ChromaDB local)
            Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
            self._init_chroma()

    def _init_chroma(self) -> None:
        """Khởi tạo ChromaDB Persistent Client."""
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "Đã kết nối thành công ChromaDB Persistent Storage tại '%s', Collection: '%s'.",
                self.persist_directory,
                self.collection_name,
            )
        except ImportError:
            logger.warning(
                "Thư viện 'chromadb' chưa được cài đặt trong môi trường. "
                "Hệ thống tự động kích hoạt bộ nhớ tương thích Persistent In-Memory."
            )
            self._client = None
            self._collection = None
        except Exception as e:
            logger.exception("Không thể khởi tạo ChromaDB: %s", e)
            raise VectorStoreConnectionError(self.persist_directory, str(e))

    def get_collection(self) -> Any:
        """Đảm bảo luôn lấy collection hợp lệ từ ChromaDB client."""
        if self._client is not None:
            try:
                if self._collection is not None:
                    self._collection.count()
                    return self._collection
            except Exception:
                pass
            try:
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception as e:
                logger.warning("Không thể lấy hoặc tạo collection ChromaDB: %s", e)
        return self._collection

    @property
    def is_native_chroma(self) -> bool:
        """Kiểm tra có đang sử dụng ChromaDB gốc hay không."""
        return self._client is not None and self.get_collection() is not None

    def get_existing_ids(self, ids: List[str]) -> Set[str]:
        """
        Kiểm tra danh sách chunk IDs xem những ID nào đã tồn tại trong Vector Store.
        Cơ chế cốt lõi để chống trùng lặp tài liệu.
        """
        if not ids:
            return set()

        col = self.get_collection()
        if col is not None:
            try:
                res = col.get(ids=ids)
                existing = set(res.get("ids", []))
                return existing
            except Exception as e:
                logger.warning("Lỗi kiểm tra ID tồn tại trong ChromaDB: %s", e)
                return set()
        else:
            return {cid for cid in ids if cid in self._in_memory_docs}

    def add_documents(
        self,
        documents: List[Document],
        skip_duplicates: bool = True,
    ) -> List[str]:
        """
        Nạp danh sách Document vào ChromaDB persistent storage.
        Tự động xác định chunk_id và áp dụng cơ chế chống nạp trùng lặp.

        :param documents: Danh sách Document cần nạp.
        :param skip_duplicates: Nếu True, chỉ thêm các chunk chưa từng xuất hiện.
        :return: Danh sách các chunk_id thực sự được thêm mới.
        """
        if not documents:
            return []

        # Chuẩn bị IDs và Metadata
        prepared_docs: List[Document] = []
        target_ids: List[str] = []

        for idx, doc in enumerate(documents):
            meta = dict(doc.metadata or {})
            cid = meta.get("chunk_id")
            if not cid:
                parent_hash = meta.get(
                    "file_hash",
                    DocumentHasher.compute_sha256(doc.page_content),
                )
                chunk_idx = meta.get("chunk_index", idx)
                cid = DocumentHasher.generate_chunk_id(parent_hash, chunk_idx, doc.page_content)
                meta["chunk_id"] = cid

            target_ids.append(cid)
            prepared_docs.append(Document(page_content=doc.page_content, metadata=meta))

        # Kiểm tra trùng lặp
        existing_ids = self.get_existing_ids(target_ids) if skip_duplicates else set()

        docs_to_add: List[Document] = []
        ids_to_add: List[str] = []

        for doc, cid in zip(prepared_docs, target_ids):
            if cid in existing_ids:
                continue
            docs_to_add.append(doc)
            ids_to_add.append(cid)

        if not docs_to_add:
            logger.info("Toàn bộ %d chunks đều đã tồn tại trong Vector Store. Bỏ qua.", len(documents))
            return []

        # Tiến hành nạp dữ liệu vào ChromaDB
        contents = [d.page_content for d in docs_to_add]
        metadatas = [d.metadata for d in docs_to_add]

        # Sinh Embeddings
        if hasattr(self.embedding_function, "embed_documents"):
            embeddings = self.embedding_function.embed_documents(contents)
        elif callable(self.embedding_function):
            embeddings = self.embedding_function(contents)
        else:
            embeddings = DeterministicHashEmbeddings().embed_documents(contents)

        if self.is_native_chroma:
            try:
                # Ép kiểu metadata thành kiểu dữ liệu ChromaDB chấp nhận (str, int, float, bool)
                clean_metadatas = []
                for m in metadatas:
                    clean_m = {}
                    for k, v in m.items():
                        if isinstance(v, (str, int, float, bool)):
                            clean_m[k] = v
                        else:
                            clean_m[k] = str(v)
                    clean_metadatas.append(clean_m)

                col = self.get_collection()
                if col is None:
                    raise VectorStoreError("Không thể kết nối đến collection ChromaDB.")

                col.upsert(
                    ids=ids_to_add,
                    embeddings=embeddings,
                    documents=contents,
                    metadatas=clean_metadatas,
                )
                logger.info("Đã ghi thành công %d chunks mới vào ChromaDB Persistent Storage.", len(ids_to_add))
            except Exception as e:
                logger.exception("Lỗi khi thêm tài liệu vào ChromaDB: %s", e)
                raise VectorStoreError(f"Thao tác thêm tài liệu thất bại: {e}")
        else:
            # Lưu vào bộ nhớ tương thích
            for cid, doc, emb in zip(ids_to_add, docs_to_add, embeddings):
                doc.metadata["_embedding"] = emb
                self._in_memory_docs[cid] = doc

        return ids_to_add

    def count(self) -> int:
        """Đếm tổng số chunk tài liệu trong collection."""
        col = self.get_collection()
        if col is not None:
            return col.count()
        return len(self._in_memory_docs)

    def reset(self) -> None:
        """Xóa toàn bộ dữ liệu trong collection hiện tại."""
        if self._client is not None:
            try:
                self._client.delete_collection(self.collection_name)
            except Exception as e:
                logger.warning("Không thể xóa collection ChromaDB: %s", e)
            try:
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception as e:
                logger.warning("Không thể tạo lại collection ChromaDB: %s", e)
        self._in_memory_docs.clear()

    def list_chunks(self, limit: int = 500) -> List[Dict[str, Any]]:
        """Liệt kê danh sách các chunks đang lưu trong collection."""
        results: List[Dict[str, Any]] = []
        col = self.get_collection()
        if col is not None and self.is_native_chroma:
            try:
                data = col.get(limit=limit, include=["documents", "metadatas"])
                ids = data.get("ids") or []
                docs = data.get("documents") or []
                metas = data.get("metadatas") or []
                for idx, cid in enumerate(ids):
                    meta = metas[idx] if idx < len(metas) and metas[idx] else {}
                    content = docs[idx] if idx < len(docs) and docs[idx] else ""
                    file_name = meta.get("file_name") or Path(str(meta.get("source", "unknown"))).name
                    results.append({
                        "chunk_id": cid,
                        "file_name": file_name,
                        "source": str(meta.get("source", file_name)),
                        "chunk_index": meta.get("chunk_index", idx),
                        "snippet": content[:180].replace("\n", " ").strip(),
                    })
                return results
            except Exception as e:
                logger.warning("Không thể liệt kê chunks ChromaDB: %s", e)

        for idx, (cid, doc) in enumerate(list(self._in_memory_docs.items())[:limit]):
            meta = doc.metadata or {}
            file_name = meta.get("file_name") or Path(str(meta.get("source", "unknown"))).name
            results.append({
                "chunk_id": cid,
                "file_name": file_name,
                "source": str(meta.get("source", file_name)),
                "chunk_index": meta.get("chunk_index", idx),
                "snippet": doc.page_content[:180].replace("\n", " ").strip(),
            })
        return results

    def delete_chunks(self, ids: List[str]) -> int:
        """Xóa các chunks theo danh sách chunk_id."""
        if not ids:
            return 0
        existing = self.get_existing_ids(ids)
        target_ids = [cid for cid in ids if cid in existing]
        if not target_ids:
            return 0

        col = self.get_collection()
        if col is not None and self.is_native_chroma:
            try:
                col.delete(ids=target_ids)
                logger.info("Đã xóa %d chunks khỏi ChromaDB.", len(target_ids))
                return len(target_ids)
            except Exception as e:
                logger.exception("Lỗi khi xóa chunks ChromaDB: %s", e)
                raise VectorStoreError(f"Không thể xóa chunks: {e}")

        deleted = 0
        for cid in target_ids:
            if cid in self._in_memory_docs:
                del self._in_memory_docs[cid]
                deleted += 1
        return deleted

    def delete_by_source(self, file_name: str) -> int:
        """Xóa toàn bộ chunks thuộc về một tệp/nguồn cụ thể."""
        chunks = self.list_chunks(limit=10000)
        matching_ids = [
            c["chunk_id"]
            for c in chunks
            if c["file_name"] == file_name or c["source"] == file_name
        ]
        return self.delete_chunks(matching_ids)


# ============================================================================
# Global Singleton & Per-User Collection Manager
# ============================================================================
_default_vstore_manager: Optional[ChromaVectorStoreManager] = None
_user_vstore_managers: Dict[str, ChromaVectorStoreManager] = {}
_vstore_lock = threading.RLock()


def get_user_collection_name(user_id: Optional[str]) -> str:
    """Sinh tên ChromaDB collection hợp lệ tách biệt theo từng `user_id`."""
    if not user_id or not user_id.strip():
        return get_settings().CHROMA_COLLECTION_NAME
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", user_id.strip())
    if not safe:
        return get_settings().CHROMA_COLLECTION_NAME
    # ChromaDB yêu cầu độ dài 3..63 ký tự, bắt đầu & kết thúc bằng chữ/số
    safe = safe.strip("_-")[:48]
    if not safe:
        return get_settings().CHROMA_COLLECTION_NAME
    return f"kb_user_{safe}"


def get_vector_store_manager(user_id: Optional[str] = None) -> ChromaVectorStoreManager:
    """
    Trả về ChromaVectorStoreManager:
    - Nếu `user_id=None`: trả singleton mặc định (collection chung/tương thích ngược).
    - Nếu có `user_id`: trả manager có collection riêng `kb_user_<user_id>`, dùng chung
      PersistentClient và embedding_function đã nạp để không tốn thêm RAM.
    """
    global _default_vstore_manager
    with _vstore_lock:
        if _default_vstore_manager is None:
            _default_vstore_manager = ChromaVectorStoreManager()

        clean_uid = (user_id or "").strip()
        if not clean_uid:
            return _default_vstore_manager

        if clean_uid not in _user_vstore_managers:
            col_name = get_user_collection_name(clean_uid)
            _user_vstore_managers[clean_uid] = ChromaVectorStoreManager(
                persist_directory=_default_vstore_manager.persist_directory,
                collection_name=col_name,
                embedding_function=_default_vstore_manager.embedding_function,
                shared_client=_default_vstore_manager._client,
            )
        return _user_vstore_managers[clean_uid]


def clear_user_vector_store_cache(user_id: Optional[str] = None) -> None:
    """Xóa cache manager người dùng (hữu ích khi reset hoặc chạy kiểm thử)."""
    with _vstore_lock:
        if user_id:
            _user_vstore_managers.pop(user_id.strip(), None)
        else:
            _user_vstore_managers.clear()
