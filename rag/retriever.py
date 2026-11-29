
"""
rag/retriever.py
Advanced Retriever hỗ trợ linh hoạt 3 chiến lược tìm kiếm tài liệu:
1. 'similarity': Tìm kiếm độ tương đồng Cosine cơ bản.
2. 'mmr': Maximal Marginal Relevance - giảm thiểu lặp ý, tăng tính đa dạng nguồn tin.
3. 'similarity_score_threshold': Lọc bỏ các kết quả có điểm tương đồng thấp hơn ngưỡng.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None  # type: ignore

from core.config import get_settings
from core.exceptions import InvalidRetrieverStrategyError
from documents.loader_factory import Document
from rag.vector_store import ChromaVectorStoreManager

logger = logging.getLogger("advanced_retriever")


_ABBREVIATION_MAP: Dict[str, str] = {
    "hdqt": "hội đồng quản trị",
    "dhdcd": "đại hội đồng cổ đông",
    "bks": "ban kiểm soát",
    "tgd": "tổng giám đốc",
    "ptgd": "phó tổng giám đốc",
    "bdh": "ban điều hành",
    "ktt": "kế toán trưởng",
    "ctcp": "công ty cổ phần",
    "ubcknn": "ủy ban chứng khoán nhà nước",
}


def _remove_accents(input_str: str) -> str:
    """Loại bỏ dấu tiếng Việt (bao gồm đ/Đ) để đối chiếu không dấu."""
    s = input_str.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


def _expand_abbreviations(text: str) -> str:
    """Mở rộng các từ viết tắt phổ biến trong văn bản quản trị doanh nghiệp."""
    expanded_parts = [text]
    unaccent_tokens = re.sub(r"[^\w\s]", " ", _remove_accents(text)).split()
    for tok in unaccent_tokens:
        if tok in _ABBREVIATION_MAP:
            expanded_parts.append(_ABBREVIATION_MAP[tok])
    return " ".join(expanded_parts)


def _tokenize_text(text: str) -> List[str]:
    """Tokenize văn bản, bổ sung từ không dấu và mở rộng viết tắt phục vụ BM25."""
    expanded = _expand_abbreviations(text)
    clean = re.sub(r"[^\w\s]", " ", expanded.lower())
    unaccent = _remove_accents(clean)
    return clean.split() + unaccent.split()


def classify_query_intent(query: str) -> Dict[str, Any]:
    """
    Phân tích ý định truy vấn (Query Understanding), chuẩn hóa (Normalization)
    và mở rộng truy vấn (Query Expansion).
    """
    q_clean = " ".join((query or "").strip().split())
    q_unaccent = _remove_accents(q_clean)
    expanded = _expand_abbreviations(q_clean)

    has_structure = bool(
        re.search(r"\b(?:dieu|khoan|chuong|muc|phan|diem)\s*(?:so)?\s*(?:[ivxlcdm]+|\d+|[a-z])\b", q_unaccent)
    )
    if any(k in q_unaccent for k in ("so sanh", "khac nhau", "giong nhau", "phan biet", "doi chieu")):
        intent = "comparison"
    elif any(k in q_unaccent for k in ("tom tat", "ngan gon", "khai quat", "tong quan", "rut gon")):
        intent = "summary"
    elif any(k in q_unaccent for k in ("giai thich", "la gi", "nghia la", "dinh nghia", "tai sao", "vi sao")):
        intent = "explanation"
    elif any(k in q_unaccent for k in ("tong hop", "tat ca tai lieu", "nhieu tai lieu", "liet ke tat ca")):
        intent = "multi_doc_synthesis"
    elif has_structure or any(k in q_unaccent for k in ("toan bo", "day du", "nguyen van", "chi tiet")):
        intent = "full_content"
    else:
        intent = "specific_fact"

    return {
        "intent": intent,
        "has_structure": has_structure,
        "normalized_query": q_clean,
        "expanded_query": expanded,
    }


def _cosine_similarity(v1: Any, v2: Any) -> float:
    """Tính độ tương đồng Cosine giữa hai vector."""
    if hasattr(v1, "tolist"):
        v1 = v1.tolist()
    if hasattr(v2, "tolist"):
        v2 = v2.tolist()
    dot = sum(float(a) * float(b) for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(float(a) * float(a) for a in v1))
    norm2 = math.sqrt(sum(float(b) * float(b) for b in v2))
    if norm1 < 1e-9 or norm2 < 1e-9:
        return 0.0
    return max(0.0, min(1.0, dot / (norm1 * norm2)))


def _maximal_marginal_relevance(
    query_embedding: List[float],
    doc_embeddings: List[List[float]],
    documents: List[Document],
    k: int = 4,
    lambda_mult: float = 0.7,
) -> List[Document]:
    """
    Thuật toán Maximal Marginal Relevance (MMR) chuẩn quốc tế.
    Cân bằng giữa độ phù hợp với câu hỏi (Relevance) và tính đa dạng thông tin (Diversity):
    MMR = argmax [ lambda * Sim(d, query) - (1 - lambda) * max(Sim(d, d_selected)) ]
    """
    if not documents:
        return []

    if len(documents) <= k:
        return documents

    selected_indices: List[int] = []
    unselected_indices: List[int] = list(range(len(documents)))

    # Tính độ tương đồng giữa query và từng tài liệu ứng viên
    query_sims = [_cosine_similarity(query_embedding, emb) for emb in doc_embeddings]

    # Chọn tài liệu đầu tiên có độ tương đồng cao nhất
    best_first_idx = max(unselected_indices, key=lambda idx: query_sims[idx])
    selected_indices.append(best_first_idx)
    unselected_indices.remove(best_first_idx)

    # Chọn các tài liệu tiếp theo theo công thức MMR
    while len(selected_indices) < k and unselected_indices:
        best_score = -float("inf")
        best_idx = unselected_indices[0]

        for u_idx in unselected_indices:
            relevance = query_sims[u_idx]
            # Tính độ tương đồng lớn nhất với các tài liệu đã chọn
            max_redundancy = max(
                _cosine_similarity(doc_embeddings[u_idx], doc_embeddings[s_idx])
                for s_idx in selected_indices
            )
            mmr_score = (lambda_mult * relevance) - ((1.0 - lambda_mult) * max_redundancy)

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = u_idx

        selected_indices.append(best_idx)
        unselected_indices.remove(best_idx)

    # Gán điểm số vào metadata
    result_docs: List[Document] = []
    for s_idx in selected_indices:
        doc = documents[s_idx]
        doc.metadata["score"] = round(query_sims[s_idx], 4)
        result_docs.append(doc)

    return result_docs


class AdvancedRetriever:
    """
    Advanced Retriever với tham số hóa linh hoạt 3 chiến lược tìm kiếm:
    - 'similarity': Top-k tương đồng cao nhất.
    - 'mmr': Tối ưu đa dạng, loại bỏ trùng lặp thông tin.
    - 'similarity_score_threshold': Lọc chặt chẽ theo ngưỡng tối thiểu.
    """

    SUPPORTED_STRATEGIES = ["similarity", "mmr", "similarity_score_threshold", "hybrid"]
    STRATEGY_ALIASES = {
        "threshold": "similarity_score_threshold",
        "score_threshold": "similarity_score_threshold",
        "similarity_threshold": "similarity_score_threshold",
        "bm25": "hybrid",
        "keyword": "hybrid",
    }

    def __init__(
        self,
        vector_store_manager: Optional[ChromaVectorStoreManager] = None,
    ) -> None:
        self.vector_store_manager = vector_store_manager or ChromaVectorStoreManager()
        self.settings = get_settings()

    def _embed_query(self, query: str) -> List[float]:
        """Tạo vector nhúng cho câu truy vấn."""
        emb_fn = self.vector_store_manager.embedding_function
        if hasattr(emb_fn, "embed_query"):
            return list(emb_fn.embed_query(query))
        elif callable(emb_fn):
            res = emb_fn(query)
            if hasattr(res, "tolist"):
                res = res.tolist()
            if isinstance(res, list) and len(res) > 0 and isinstance(res[0], (list, tuple)):
                return list(res[0])
            return list(res)
        return []

    def retrieve(
        self,
        query: str,
        strategy: str = "similarity",
        k: Optional[int] = None,
        threshold: Optional[float] = None,
        lambda_mult: Optional[float] = None,
        fetch_k: Optional[int] = None,
    ) -> List[Document]:
        """
        Thực hiện tìm kiếm tài liệu từ Vector Store theo chiến lược được chỉ định.

        :param query: Câu hỏi truy vấn của người dùng.
        :param strategy: 'similarity' | 'mmr' | 'similarity_score_threshold'.
        :param k: Số lượng tài liệu cần lấy (mặc định lấy từ Settings.DEFAULT_TOP_K).
        :param threshold: Ngưỡng lọc điểm tương đồng (mặc định lấy từ Settings.DEFAULT_SCORE_THRESHOLD).
        :param lambda_mult: Hệ số lambda cho thuật toán MMR.
        :param fetch_k: Số lượng ứng viên khởi tạo cho MMR.
        :return: Danh sách Document kèm metadata['score'].
        """
        clean_strategy = strategy.strip().lower()
        clean_strategy = self.STRATEGY_ALIASES.get(clean_strategy, clean_strategy)
        if clean_strategy not in self.SUPPORTED_STRATEGIES:
            raise InvalidRetrieverStrategyError(
                strategy=strategy,
                valid_strategies=self.SUPPORTED_STRATEGIES,
            )

        top_k = k or self.settings.DEFAULT_TOP_K
        score_thresh = threshold if threshold is not None else self.settings.DEFAULT_SCORE_THRESHOLD
        l_mult = lambda_mult if lambda_mult is not None else self.settings.MMR_LAMBDA_MULT
        f_k = fetch_k or self.settings.MMR_FETCH_K

        q_info = classify_query_intent(query)
        logger.info(
            "[RAG-TRACE][QueryUnderstanding] query='%s' | intent=%s | has_structure=%s | expanded='%s'",
            q_info["normalized_query"],
            q_info["intent"],
            q_info["has_structure"],
            q_info["expanded_query"],
        )

        # 0. Nhận diện truy vấn có cấu trúc (Chương / Điều / Khoản) -> Ưu tiên Metadata Filtering chính xác
        article_match = re.search(r"(?:điều|dieu)\s*(?:số|so)?\s*(\d+)\b", query, re.IGNORECASE)
        clause_match = re.search(r"(?:khoản|khoan)\s*(?:số|so)?\s*(\d+)\b", query, re.IGNORECASE)
        chapter_match = re.search(r"(?:chương|chuong|chưong)\s*([IVXLCDM]+|\d+)\b", query, re.IGNORECASE)

        if article_match:
            target_article = article_match.group(1)
            target_clause = clause_match.group(1) if clause_match else None
            structured_docs = self._retrieve_by_article_metadata(
                target_article,
                target_clause,
                query=query,
            )
            if structured_docs:
                logger.info(
                    "Structured Retrieval (Điều %s%s): trả về %d chunks theo đúng thứ tự tài liệu.",
                    target_article,
                    f", Khoản {target_clause}" if target_clause else "",
                    len(structured_docs),
                )
                return structured_docs

        if chapter_match and not article_match:
            target_chapter = chapter_match.group(1)
            chapter_docs = self._retrieve_by_chapter_metadata(target_chapter)
            if chapter_docs:
                logger.info(
                    "Structured Retrieval (Chương %s): trả về %d chunks.",
                    target_chapter,
                    len(chapter_docs),
                )
                return chapter_docs[: max(top_k, 16)]

        # 1. Tạo query embedding (mở rộng viết tắt nhẹ để tăng độ phủ ngữ nghĩa)
        expanded_query = q_info["expanded_query"]
        query_embedding = self._embed_query(expanded_query)

        # 2. Lấy dữ liệu ứng viên từ ChromaDB hoặc In-Memory (kết hợp Dense + BM25 Keyword)
        candidate_docs, candidate_embeddings = self._get_candidates(
            query=query,
            query_embedding=query_embedding,
            fetch_limit=max(f_k, top_k * 4),
            strategy=clean_strategy,
        )

        if not candidate_docs:
            logger.info("Vector Store chưa có dữ liệu nào cho truy vấn: '%s'", query)
            return []

        # 3. Áp dụng chiến lược tìm kiếm
        selected: List[Document] = []
        if clean_strategy in ("similarity", "hybrid"):
            ranked = sorted(candidate_docs, key=lambda d: d.metadata.get("score", 0.0), reverse=True)
            selected = ranked[:top_k]

        elif clean_strategy == "similarity_score_threshold":
            filtered = [
                d for d in candidate_docs
                if d.metadata.get("score", 0.0) >= score_thresh
            ]
            ranked = sorted(filtered, key=lambda d: d.metadata.get("score", 0.0), reverse=True)
            logger.info(
                "Chiến lược threshold (>= %.2f): giữ lại %d/%d tài liệu.",
                score_thresh,
                len(ranked[:top_k]),
                len(candidate_docs),
            )
            selected = ranked[:top_k]

        elif clean_strategy == "mmr":
            selected = _maximal_marginal_relevance(
                query_embedding=query_embedding,
                doc_embeddings=candidate_embeddings,
                documents=candidate_docs,
                k=top_k,
                lambda_mult=l_mult,
            )
            logger.info("Chiến lược MMR hoàn tất: chọn %d tài liệu đa dạng.", len(selected))

        # 4. Khử trùng lặp an toàn và mở rộng chunk anh em (Neighbor Expansion) khi một mục đa phần bị thiếu
        deduped = self._deduplicate_retrieved_docs(selected)
        expanded_docs = self._expand_semantic_neighbors(deduped, max_extra=12)
        logger.info(
            "[RAG-TRACE][Retrieval] strategy=%s | candidates=%d | selected=%d | after_neighbor_expansion=%d | ids=%s",
            clean_strategy,
            len(candidate_docs),
            len(deduped),
            len(expanded_docs),
            [d.metadata.get("chunk_id") for d in expanded_docs],
        )
        return expanded_docs

    def _get_candidates(
        self,
        query: str,
        query_embedding: List[float],
        fetch_limit: int,
        strategy: str = "similarity",
    ) -> Tuple[List[Document], List[List[float]]]:
        """Trích xuất tài liệu ứng viên và embedding tương ứng từ Vector Store."""
        docs: List[Document] = []
        embeddings: List[List[float]] = []

        if self.vector_store_manager.is_native_chroma:
            try:
                collection = self.vector_store_manager.get_collection()
                if collection is None:
                    return [], []
                total_in_db = collection.count()
                if total_in_db == 0:
                    return [], []

                n_results = min(fetch_limit, total_in_db)
                results = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=n_results,
                    include=["documents", "metadatas", "distances", "embeddings"],
                )

                docs_list = results.get("documents")
                retrieved_texts = docs_list[0] if docs_list is not None and len(docs_list) > 0 else []
                metas_list = results.get("metadatas")
                retrieved_metas = metas_list[0] if metas_list is not None and len(metas_list) > 0 else []
                dists_list = results.get("distances")
                retrieved_dists = dists_list[0] if dists_list is not None and len(dists_list) > 0 else []
                embs_list = results.get("embeddings")
                retrieved_embs = embs_list[0] if embs_list is not None and len(embs_list) > 0 else None

                doc_id_set = set()
                for i, text in enumerate(retrieved_texts):
                    meta = dict(retrieved_metas[i] if i < len(retrieved_metas) else {})
                    dist = float(retrieved_dists[i]) if i < len(retrieved_dists) else 0.5
                    # Cosine Distance -> Cosine Similarity: 1.0 - distance
                    score = max(0.0, min(1.0, 1.0 - dist))
                    meta["score"] = round(score, 4)

                    chunk_id = meta.get("chunk_id", f"chk_{i}")
                    doc_id_set.add(chunk_id)

                    doc = Document(page_content=text, metadata=meta)
                    docs.append(doc)

                    if retrieved_embs is not None and i < len(retrieved_embs):
                        item_emb = retrieved_embs[i]
                        embeddings.append(item_emb.tolist() if hasattr(item_emb, "tolist") else list(item_emb))
                    else:
                        gen_emb = self.vector_store_manager.embedding_function(text)
                        if hasattr(gen_emb, "tolist"):
                            gen_emb = gen_emb.tolist()
                        if isinstance(gen_emb, list) and len(gen_emb) > 0 and isinstance(gen_emb[0], (list, tuple)):
                            gen_emb = gen_emb[0]
                        embeddings.append(list(gen_emb))

                # --- BM25 Keyword Search & Article Number Boosting ---
                if BM25Okapi is not None and query.strip():
                    try:
                        all_data = collection.get(include=["documents", "metadatas", "embeddings"])
                        all_docs_raw = all_data.get("documents") or []
                        all_metas_raw = all_data.get("metadatas") or []
                        all_embs_raw = all_data.get("embeddings")

                        if all_docs_raw:
                            tokenized_corpus = [_tokenize_text(d) for d in all_docs_raw]
                            bm25 = BM25Okapi(tokenized_corpus)
                            query_tokens = _tokenize_text(query)
                            bm25_scores = bm25.get_scores(query_tokens)
                            max_bm25 = float(max(bm25_scores)) if len(bm25_scores) > 0 and max(bm25_scores) > 0 else 1.0

                            # 1. Kiểm tra truy vấn có chứa số hiệu Điều/Khoản cụ thể (ví dụ: 'điều 26', 'dieu so 26')
                            article_match = re.search(
                                r"(?:điều|dieu|khoản|khoan|mục|muc)\s*(?:số|so)?\s*(\d+)",
                                query,
                                re.IGNORECASE,
                            )
                            target_num = article_match.group(1) if article_match else None
                            article_pattern = (
                                re.compile(rf"(?:Điều|Điêu|Khoản|Mục)\s+{target_num}\b", re.IGNORECASE)
                                if target_num
                                else None
                            )
                            next_article_pattern = re.compile(r"(?:Điều|Điêu)\s+\d+\b", re.IGNORECASE)

                            # Thu thập các chunk thuộc về cùng Điều khoản (qua metadata article_number hoặc Neighbor Chunk Expansion)
                            article_chunk_indices = set()
                            if target_num:
                                for j, raw_text in enumerate(all_docs_raw):
                                    j_meta_check = all_metas_raw[j] if j < len(all_metas_raw) and all_metas_raw[j] else {}
                                    if str(j_meta_check.get("article_number", "")) == str(target_num):
                                        article_chunk_indices.add(j)
                                    elif article_pattern and article_pattern.search(raw_text):
                                        article_chunk_indices.add(j)
                                        # Nối tiếp các chunk lân cận cùng thuộc Điều khoản đó (tối đa 4 chunk)
                                        for offset in range(1, 5):
                                            nxt = j + offset
                                            if nxt < len(all_docs_raw):
                                                nxt_text = all_docs_raw[nxt]
                                                nxt_match = next_article_pattern.search(nxt_text)
                                                if nxt_match and not article_pattern.search(nxt_text):
                                                    break
                                                article_chunk_indices.add(nxt)

                            # Thu thập thứ hạng BM25 để tính RRF (Reciprocal Rank Fusion)
                            bm25_order = sorted(range(len(all_docs_raw)), key=lambda idx: float(bm25_scores[idx]), reverse=True)
                            bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
                            dense_ranks: Dict[str, int] = {}
                            for d_rank, d_doc in enumerate(docs, start=1):
                                d_cid = d_doc.metadata.get("chunk_id")
                                if d_cid:
                                    dense_ranks[d_cid] = d_rank
                            rrf_k = 60

                            # Tìm các chunk chứa đích danh điều khoản hoặc có điểm BM25 cao
                            for j, raw_text in enumerate(all_docs_raw):
                                j_meta = dict(all_metas_raw[j] if j < len(all_metas_raw) else {})
                                j_cid = j_meta.get("chunk_id", f"all_chk_{j}")
                                is_article_match = j in article_chunk_indices

                                norm_bm25 = float(bm25_scores[j]) / max_bm25 if max_bm25 > 0 else 0.0

                                # Nếu thuộc Điều luật được tìm kiếm -> gán điểm ưu tiên cực đại (0.95)
                                if is_article_match:
                                    boosted_score = 0.95
                                    j_meta["score"] = round(boosted_score, 4)

                                    if j_cid in doc_id_set:
                                        for d in docs:
                                            if d.metadata.get("chunk_id") == j_cid:
                                                d.metadata["score"] = round(boosted_score, 4)
                                    else:
                                        docs.append(Document(page_content=raw_text, metadata=j_meta))
                                        doc_id_set.add(j_cid)
                                        if all_embs_raw is not None and j < len(all_embs_raw):
                                            embeddings.append(list(all_embs_raw[j]))
                                        else:
                                            embeddings.append(list(self.vector_store_manager.embedding_function(raw_text)))

                                # Nếu là chiến lược hybrid, kết hợp RRF + điểm dense + điểm BM25
                                elif strategy == "hybrid":
                                    b_rank = bm25_ranks.get(j, len(all_docs_raw) + 1)
                                    if j_cid in doc_id_set:
                                        d_rank = dense_ranks.get(j_cid, len(docs) + 1)
                                        rrf_score = (1.0 / (rrf_k + d_rank)) + (1.0 / (rrf_k + b_rank))
                                        rrf_norm = min(1.0, rrf_score * (rrf_k / 2.0))
                                        for d in docs:
                                            if d.metadata.get("chunk_id") == j_cid:
                                                dense_sc = d.metadata.get("score", 0.5)
                                                blended = 0.45 * dense_sc + 0.35 * norm_bm25 + 0.20 * rrf_norm
                                                d.metadata["score"] = round(blended, 4)
                                    elif norm_bm25 >= 0.55 or b_rank <= 5:
                                        rrf_score = 1.0 / (rrf_k + b_rank)
                                        rrf_norm = min(1.0, rrf_score * rrf_k)
                                        j_meta["score"] = round(0.55 * norm_bm25 + 0.25 * rrf_norm, 4)
                                        docs.append(Document(page_content=raw_text, metadata=j_meta))
                                        doc_id_set.add(j_cid)
                                        if all_embs_raw is not None and j < len(all_embs_raw):
                                            embeddings.append(list(all_embs_raw[j]))
                                        else:
                                            embeddings.append(list(self.vector_store_manager.embedding_function(raw_text)))

                    except Exception as bm_err:
                        logger.warning("BM25 / Keyword boosting error: %s", bm_err)

                return docs, embeddings

            except Exception as e:
                logger.warning("Truy vấn ChromaDB thất bại (%s), sử dụng fallback buffer.", e)

        # Fallback từ in-memory buffer
        in_mem_items = list(self.vector_store_manager._in_memory_docs.values())
        if not in_mem_items:
            return [], []

        for doc in in_mem_items:
            doc_emb = doc.metadata.get("_embedding")
            if not doc_emb:
                doc_emb = self.vector_store_manager.embedding_function(doc.page_content)
                if isinstance(doc_emb, list) and doc_emb and isinstance(doc_emb[0], list):
                    doc_emb = doc_emb[0]

            score = _cosine_similarity(query_embedding, doc_emb)
            new_meta = dict(doc.metadata)
            new_meta["score"] = round(score, 4)
            d = Document(page_content=doc.page_content, metadata=new_meta)
            docs.append(d)
            embeddings.append(doc_emb)

        # Sắp xếp trước theo điểm similarity
        combined = list(zip(docs, embeddings))
        combined.sort(key=lambda item: item[0].metadata.get("score", 0.0), reverse=True)
        combined = combined[:fetch_limit]

        return [c[0] for c in combined], [c[1] for c in combined]

    def _retrieve_by_article_metadata(
        self,
        article_number: str,
        clause_number: Optional[str] = None,
        query: str = "",
    ) -> List[Document]:
        """
        Truy xuất các chunks thuộc Điều luật (qua metadata `article_number`,
        hoặc fallback regex tiêu đề `Điều N.` cho dữ liệu cũ):
        - Phân biệt các mục trùng số Điều nhưng khác tài liệu, Chương hoặc Tiêu đề Điều.
        - Nếu người dùng cung cấp thêm tiêu đề/từ khóa (vd: "Điều 2 Giải thích thuật ngữ"),
          ưu tiên lọc đúng mục khớp tiêu đề đó.
        - Nếu chỉ hỏi "Điều X" và có nhiều mục trùng số Điều, trả về tách biệt tất cả các mục
          và gắn cờ `ambiguous_article=True` để LLM liệt kê rõ ràng, không tự ý gộp.
        """
        matched_docs: List[Document] = []
        seen_ids = set()
        title_re = re.compile(rf"^\s*(?:\[[^\]]*\]\s*)?(?:Điều|Điêu)\s+{re.escape(article_number)}[\.:]", re.IGNORECASE)

        if self.vector_store_manager.is_native_chroma:
            try:
                col = self.vector_store_manager.get_collection()
                if col is not None:
                    res = col.get(
                        where={"article_number": str(article_number)},
                        include=["documents", "metadatas"],
                    )
                    ids = res.get("ids") or []
                    texts = res.get("documents") or []
                    metas = res.get("metadatas") or []

                    # Fallback nếu dữ liệu cũ chưa có metadata article_number
                    if not texts:
                        all_res = col.get(include=["documents", "metadatas"])
                        all_ids = all_res.get("ids") or []
                        all_texts = all_res.get("documents") or []
                        all_metas = all_res.get("metadatas") or []
                        for cid, txt, m in zip(all_ids, all_texts, all_metas):
                            if title_re.search(txt or ""):
                                ids.append(cid)
                                texts.append(txt)
                                metas.append(m)

                    for cid, txt, m in zip(ids, texts, metas):
                        meta = dict(m or {})
                        doc_cid = meta.get("chunk_id") or cid
                        if doc_cid in seen_ids:
                            continue
                        seen_ids.add(doc_cid)
                        meta["score"] = 1.0
                        matched_docs.append(Document(page_content=txt, metadata=meta))
            except Exception as e:
                logger.warning("Lỗi metadata lookup Điều %s: %s", article_number, e)
        else:
            for cid, doc in self.vector_store_manager._in_memory_docs.items():
                meta = dict(doc.metadata or {})
                if str(meta.get("article_number", "")) == str(article_number) or title_re.search(doc.page_content):
                    doc_cid = meta.get("chunk_id") or cid
                    if doc_cid in seen_ids:
                        continue
                    seen_ids.add(doc_cid)
                    meta["score"] = 1.0
                    matched_docs.append(Document(page_content=doc.page_content, metadata=meta))

        if not matched_docs:
            return []

        # Nhóm các chunks theo parent_id (định danh ưu tiên của từng Điều), fallback theo (file, chapter, title)
        from pathlib import Path
        groups: Dict[str, List[Document]] = {}
        group_meta_info: Dict[str, Tuple[str, str, str]] = {}
        for d in matched_docs:
            m = d.metadata
            fname = str(m.get("file_name") or (Path(str(m.get("source", ""))).name if m.get("source") else "unknown"))
            chap = str(m.get("chapter") or "")
            art_title = str(m.get("article_title") or "")
            pid = m.get("parent_id")
            g_key = str(pid) if pid else f"{fname}||{chap}||{art_title}"
            groups.setdefault(g_key, []).append(d)
            group_meta_info.setdefault(g_key, (fname, chap, art_title))

        # Sắp xếp chunks trong từng nhóm theo đúng thứ tự tài liệu
        for g_docs in groups.values():
            g_docs.sort(key=lambda d: (int(d.metadata.get("chunk_index", 0)), str(d.metadata.get("chunk_id", ""))))

        # Nếu có nhiều mục cùng số Điều (trùng số Điều trong 1 file hoặc nhiều file)
        selected_groups: List[Tuple[str, List[Document]]] = sorted(
            groups.items(),
            key=lambda item: (group_meta_info[item[0]][0], int(item[1][0].metadata.get("chunk_index", 0))),
        )

        if len(selected_groups) > 1 and query.strip():
            # Tách phần gợi ý tiêu đề/chương từ truy vấn (loại bỏ "Điều số X", "Khoản Y", từ nối)
            cleaned_q = re.sub(r"(?:điều|dieu)\s*(?:số|so)?\s*\d+", " ", query, flags=re.IGNORECASE)
            cleaned_q = re.sub(r"(?:khoản|khoan)\s*(?:số|so)?\s*\d+", " ", cleaned_q, flags=re.IGNORECASE)
            stopwords = {
                "la", "gi", "ve", "noi", "dung", "cua", "trong", "cho", "toi",
                "biet", "hay", "xem", "co", "nhung", "nao", "quy", "dinh", "chi", "tiet",
                "o", "tai", "muc", "phan", "the", "nao", "nhu", "sau", "day",
            }
            hint_tokens = [
                tok for tok in re.sub(r"[^\w\s]", " ", _remove_accents(cleaned_q)).split()
                if tok not in stopwords and len(tok) > 1
            ]
            hint_phrase = " ".join(hint_tokens)

            if hint_tokens:
                scored_groups: List[Tuple[float, str, List[Document]]] = []
                for g_key, g_docs in selected_groups:
                    fname, chap, art_title = group_meta_info[g_key]
                    target_text = _remove_accents(f"{art_title} {chap} {fname}")
                    target_tokens = set(re.sub(r"[^\w\s]", " ", target_text).split())
                    overlap = sum(1 for t in hint_tokens if t in target_tokens)
                    phrase_bonus = 2.0 if (hint_phrase and len(hint_phrase) >= 4 and hint_phrase in target_text) else 0.0
                    match_score = overlap + phrase_bonus
                    scored_groups.append((match_score, g_key, g_docs))

                max_match = max(s[0] for s in scored_groups)
                if max_match > 0:
                    # Chỉ giữ lại nhóm khớp tiêu đề/chương tốt nhất
                    selected_groups = [(g_key, g_docs) for sc, g_key, g_docs in scored_groups if sc == max_match]

        is_ambiguous = len(selected_groups) > 1
        ordered_docs: List[Document] = []
        for g_key, g_docs in selected_groups:
            for d in g_docs:
                if is_ambiguous:
                    d.metadata["ambiguous_article"] = True
                    d.metadata["ambiguous_group_count"] = len(selected_groups)
                ordered_docs.append(d)

        # Nếu người dùng hỏi đích danh Khoản X trong Điều Y (và không mơ hồ):
        # LỌC CHẶT chỉ trả về các chunk thuộc đúng Khoản X (bao gồm cả chunk tiếp nối), KHÔNG trả các khoản khác!
        if clause_number and not is_ambiguous:
            target_c = str(clause_number).strip()
            clause_re = re.compile(rf"^\s*{re.escape(target_c)}\.\s+", re.MULTILINE)
            other_clause_re = re.compile(r"^\s*(\d+)\.\s+", re.MULTILINE)

            # Ưu tiên 1: Lọc chính xác qua metadata truyền từ khoản cha (clause_id / clauses / clause_number)
            meta_matched: List[Document] = []
            for d in ordered_docs:
                m = d.metadata or {}
                cid_str = str(m.get("clause_id") or "")
                clauses_csv = [c.strip() for c in str(m.get("clauses") or "").split(",") if c.strip()]
                c_num_meta = str(m.get("clause_number") or "")
                if (
                    cid_str.endswith(f"_khoan_{target_c}")
                    or target_c in clauses_csv
                    or c_num_meta == target_c
                ):
                    meta_matched.append(d)

            if meta_matched:
                meta_matched.sort(key=lambda d: (
                    int(d.metadata.get("chunk_index", 0)),
                    int(d.metadata.get("clause_part_index", 0)),
                ))
                for d in meta_matched:
                    d.metadata["score"] = 1.0
                return meta_matched

            # Ưu tiên 2 (tương thích dữ liệu cũ chưa có clause_id):
            # Tìm chunk bắt đầu Khoản X và gom các chunk nối tiếp cho đến trước Khoản khác
            clause_filtered: List[Document] = []
            in_target_clause = False
            for d in ordered_docs:
                txt = d.page_content
                if not in_target_clause:
                    if clause_re.search(txt):
                        in_target_clause = True
                        d.metadata["score"] = 1.0
                        clause_filtered.append(d)
                else:
                    # Nếu chunk tiếp theo bắt đầu ngay bằng một Khoản khác (!= target_c) -> dừng lại
                    m_other = other_clause_re.search(txt)
                    if m_other and m_other.group(1) != target_c and not txt.lstrip().startswith("["):
                        break
                    # Nếu sau header [...] là số khoản khác (và không có nội dung tiếp nối của target_c) -> dừng
                    lines_after_hdr = [ln for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("[")]
                    if lines_after_hdr and other_clause_re.match(lines_after_hdr[0]) and other_clause_re.match(lines_after_hdr[0]).group(1) != target_c:
                        break
                    d.metadata["score"] = 0.95
                    clause_filtered.append(d)
                    # Nếu ở giữa/cuối chunk này xuất hiện Khoản tiếp theo -> vẫn giữ chunk này để không mất đuôi Khoản X, rồi dừng ở chunk sau
                    other_nums = [num for num in other_clause_re.findall(txt) if num != target_c]
                    if other_nums and int(other_nums[-1]) > int(target_c):
                        break

            if clause_filtered:
                return clause_filtered

        return ordered_docs

    @staticmethod
    def _chapter_variants(chapter_num: str) -> List[str]:
        """Sinh các biến thể số Ả Rập <-> số La Mã cho số Chương (vd: '1' <-> 'I')."""
        roman_map = {
            "1": "I", "2": "II", "3": "III", "4": "IV", "5": "V",
            "6": "VI", "7": "VII", "8": "VIII", "9": "IX", "10": "X",
            "11": "XI", "12": "XII", "13": "XIII", "14": "XIV", "15": "XV",
            "16": "XVI", "17": "XVII", "18": "XVIII", "19": "XIX", "20": "XX",
        }
        rev_map = {v: k for k, v in roman_map.items()}
        key = chapter_num.strip().upper()
        variants = [key]
        if key in roman_map:
            variants.append(roman_map[key])
        elif key in rev_map:
            variants.append(rev_map[key])
        return list(dict.fromkeys(variants))

    def _retrieve_by_chapter_metadata(self, chapter_num: str) -> List[Document]:
        """Truy xuất các chunks thuộc Chương X (hỗ trợ cả số Ả Rập và số La Mã) theo đúng thứ tự tài liệu."""
        variants = self._chapter_variants(chapter_num)
        variants_alt = "|".join(re.escape(v) for v in variants)
        chap_re = re.compile(
            rf"^(?:\[[^\]]*?)?(?:Chương|Chưong)\s+(?:{variants_alt})(?=[\.\s:\-\]]|$)",
            re.IGNORECASE,
        )
        matched_docs: List[Document] = []
        seen_ids = set()

        items: List[Tuple[str, str, Dict[str, Any]]] = []
        if self.vector_store_manager.is_native_chroma:
            try:
                col = self.vector_store_manager.get_collection()
                if col is not None:
                    all_res = col.get(include=["documents", "metadatas"])
                    for cid, txt, m in zip(
                        all_res.get("ids") or [],
                        all_res.get("documents") or [],
                        all_res.get("metadatas") or [],
                    ):
                        items.append((cid, txt, dict(m or {})))
            except Exception as e:
                logger.warning("Lỗi metadata lookup Chương %s: %s", chapter_num, e)
        else:
            for cid, doc in self.vector_store_manager._in_memory_docs.items():
                items.append((cid, doc.page_content, dict(doc.metadata or {})))

        for cid, txt, meta in items:
            chap_meta = str(meta.get("chapter", ""))
            if chap_re.search(chap_meta) or chap_re.search(txt):
                doc_cid = meta.get("chunk_id") or cid
                if doc_cid in seen_ids:
                    continue
                seen_ids.add(doc_cid)
                meta["score"] = 0.98
                matched_docs.append(Document(page_content=txt, metadata=meta))

        matched_docs.sort(key=lambda d: (int(d.metadata.get("chunk_index", 0)), str(d.metadata.get("chunk_id", ""))))
        return matched_docs

    @staticmethod
    def _deduplicate_retrieved_docs(docs: List[Document]) -> List[Document]:
        """
        Khử trùng lặp theo chunk_id hoặc nội dung trùng trong CÙNG ngữ cảnh (cùng file, chương, điều).
        Không loại bỏ những đoạn trùng câu chữ nhưng thuộc các tài liệu/chương/điều khác nhau.
        """
        result: List[Document] = []
        seen_keys: set = set()
        for d in docs:
            m = d.metadata or {}
            cid = m.get("chunk_id")
            ctx_sig = (
                m.get("file_name") or m.get("source") or "",
                m.get("chapter") or "",
                m.get("article_number") or "",
                m.get("heading") or "",
                d.page_content.strip(),
            )
            key = str(cid) if cid else ctx_sig
            if key in seen_keys:
                continue
            seen_keys.add(key)
            result.append(d)
        return result

    def _expand_semantic_neighbors(self, selected_docs: List[Document], max_extra: int = 2) -> List[Document]:
        """
        Mở rộng có kiểm soát các chunk liền kề cùng một đơn vị nội dung (parent_id hoặc (Phần X/Y))
        khi chunk được chọn có điểm liên quan cao (>= 0.65) và bị chia làm nhiều phần.
        """
        if not selected_docs or max_extra <= 0:
            return selected_docs

        existing_ids = {str(d.metadata.get("chunk_id")) for d in selected_docs if d.metadata.get("chunk_id")}
        extra_docs: List[Document] = []

        for d in selected_docs:
            if len(extra_docs) >= max_extra:
                break
            m = d.metadata or {}
            score = float(m.get("score", 0.0))
            if score < 0.65:
                continue
            is_multipart = "(Phần " in d.page_content
            parent_id = m.get("parent_id")
            clause_id = m.get("clause_id")
            if not is_multipart and not parent_id and not clause_id:
                continue

            # Ưu tiên mở rộng theo clause_id khi chunk gắn với một Khoản cụ thể; ngược lại mở rộng theo parent_id
            if self.vector_store_manager.is_native_chroma and (clause_id or (parent_id and ("_dieu_" in str(parent_id) or "_sec_" in str(parent_id)))):
                try:
                    col = self.vector_store_manager.get_collection()
                    if col is not None:
                        where_filter = {"clause_id": str(clause_id)} if clause_id else {"parent_id": str(parent_id)}
                        res = col.get(where=where_filter, include=["documents", "metadatas"])
                        sib_items = sorted(
                            zip(res.get("ids") or [], res.get("documents") or [], res.get("metadatas") or []),
                            key=lambda it: int((it[2] or {}).get("chunk_index", 0)),
                        )
                        for cid, txt, sib_m in sib_items:
                            sib_meta = dict(sib_m or {})
                            sib_cid = str(sib_meta.get("chunk_id") or cid)
                            if sib_cid not in existing_ids and len(extra_docs) < max_extra:
                                existing_ids.add(sib_cid)
                                sib_meta["score"] = round(max(0.5, score - 0.05), 4)
                                sib_meta["neighbor_expanded"] = True
                                extra_docs.append(Document(page_content=txt, metadata=sib_meta))
                except Exception:
                    pass

        if extra_docs:
            logger.info("[RAG-TRACE][NeighborExpansion] Đã bổ sung %d chunk anh em để hoàn thiện ngữ cảnh.", len(extra_docs))
        return selected_docs + extra_docs
