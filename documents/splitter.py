"""
documents/splitter.py
Bộ chia tách văn bản tích hợp RecursiveCharacterTextSplitter theo thông số tối ưu:
chunk_size=1000, chunk_overlap=200.
Tự động làm giàu Metadata cho từng chunk: chunk_index, total_chunks, chunk_id, chunk_hash.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from core.config import get_settings
from core.exceptions import DocumentSplitError
from documents.hasher import DocumentHasher
from documents.loader_factory import Document

logger = logging.getLogger("document_splitter")

# Cố gắng import RecursiveCharacterTextSplitter từ LangChain
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore
    except ImportError:
        # Fallback triển khai đệ quy chuẩn xác theo đúng thuật toán LangChain
        class RecursiveCharacterTextSplitter:  # type: ignore
            def __init__(
                self,
                chunk_size: int = 1000,
                chunk_overlap: int = 200,
                separators: Optional[List[str]] = None,
            ):
                self.chunk_size = chunk_size
                self.chunk_overlap = chunk_overlap
                self.separators = separators or ["\n\n", "\n", " ", ""]

            def split_text(self, text: str) -> List[str]:
                if not text:
                    return []
                if len(text) <= self.chunk_size:
                    return [text]

                separator = self.separators[-1]
                for s in self.separators:
                    if s == "":
                        separator = ""
                        break
                    if s in text:
                        separator = s
                        break

                splits = text.split(separator) if separator else list(text)
                good_splits: List[str] = []
                current_chunk: List[str] = []
                current_len = 0

                for piece in splits:
                    piece_len = len(piece) + (len(separator) if current_chunk else 0)
                    if current_len + piece_len > self.chunk_size and current_chunk:
                        chunk_str = separator.join(current_chunk)
                        good_splits.append(chunk_str)

                        # Giữ lại phần overlap
                        overlap_chunks: List[str] = []
                        overlap_len = 0
                        for p in reversed(current_chunk):
                            if overlap_len + len(p) <= self.chunk_overlap:
                                overlap_chunks.insert(0, p)
                                overlap_len += len(p) + len(separator)
                            else:
                                break
                        current_chunk = overlap_chunks
                        current_len = sum(len(p) for p in current_chunk) + (
                            len(separator) * (len(current_chunk) - 1) if current_chunk else 0
                        )

                    current_chunk.append(piece)
                    current_len += piece_len

                if current_chunk:
                    good_splits.append(separator.join(current_chunk))

                return [s for s in good_splits if s.strip()]


_CHAPTER_RE = re.compile(
    r"^\s*((?:Chương|Chưong)\s+[IVXLCDM\d]+[\.:]?\s*.*)$",
    re.IGNORECASE,
)
_ARTICLE_RE = re.compile(
    r"^\s*((?:Điều|Điêu)\s+(\d+)[\.:]\s*(.*))$",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(
    r"^\s*(?:#{1,4}\s+.+|(?:PHẦN|Phần|MỤC|Mục)\s+[IVXLCDM\d]+[\.:]?\s+.+|[IVXLCDM]+\.\s+[A-ZÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ].+)$"
)
_TABLE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")
_PAGE_MARKER_RE = re.compile(r"<<<PAGE:([^>]+)>>>")
_SENTENCE_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]


class DocumentSplitter:
    """
    Bộ chia tách văn bản chuẩn hóa.
    - Hỗ trợ tự động nhận diện văn bản Quy chế / Pháp quy (Chương, Điều, Khoản) để ghép trang
      và chia tách chuẩn xác theo từng Điều luật, giữ nguyên ngữ cảnh Chương/Điều cho mọi chunk.
    - Với văn bản thông thường: sử dụng RecursiveCharacterTextSplitter (chunk_size=1000, overlap=200).
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        separators: Optional[List[str]] = None,
    ) -> None:
        settings = get_settings()
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP
        default_seps = settings.CHUNK_SEPARATORS
        if separators:
            self.separators = separators
        elif default_seps == ["\n\n", "\n", " ", ""]:
            self.separators = _SENTENCE_SEPARATORS
        else:
            self.separators = default_seps

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap phải nhỏ hơn chunk_size.")

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
        )
        self._no_overlap_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=0,
            separators=_SENTENCE_SEPARATORS,
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Chia tách danh sách Document thành các chunks nhỏ hơn.
        Gán mã ID duy nhất (Deterministic ID) và mã SHA-256 cho từng chunk.
        """
        if not documents:
            return []

        try:
            # 1. Kiểm tra văn bản Quy chế / Điều luật (Chương, Điều, Khoản)
            if self._is_structured_regulation(documents):
                chunks = self._split_structured_regulations(documents)
                if chunks:
                    logger.info(
                        "Chia tách Quy chế theo cấu trúc Chương/Điều: %d tài liệu -> %d chunks.",
                        len(documents),
                        len(chunks),
                    )
                    return chunks

            # 2. Kiểm tra tài liệu có cấu trúc Heading / Mục lớn / Bảng biểu Markdown
            if self._has_structured_headings_or_tables(documents):
                chunks = self._split_by_headings_and_tables(documents)
                if chunks:
                    logger.info(
                        "Chia tách theo cấu trúc Heading/Table: %d tài liệu -> %d chunks.",
                        len(documents),
                        len(chunks),
                    )
                    return chunks

            # 3. Văn bản tự do (Sentence-aware Recursive Chunking)
            chunks = []
            for doc in documents:
                raw_text = doc.page_content.strip()
                if not raw_text:
                    continue

                split_texts = self._splitter.split_text(raw_text)
                total_chunks = len(split_texts)

                doc_hash = doc.metadata.get(
                    "file_hash",
                    DocumentHasher.compute_sha256(raw_text),
                )
                from pathlib import Path
                doc_name = str(
                    doc.metadata.get("file_name")
                    or doc.metadata.get("document_name")
                    or (Path(str(doc.metadata["source"])).name if doc.metadata.get("source") else "unknown")
                )
                page_num = doc.metadata.get("page") or doc.metadata.get("page_number") or 1

                for chunk_idx, text_chunk in enumerate(split_texts):
                    # Sinh ID tiền định và hash cho từng chunk
                    chunk_hash = DocumentHasher.compute_sha256(text_chunk)
                    chunk_id = DocumentHasher.generate_chunk_id(
                        doc_hash=doc_hash,
                        chunk_index=chunk_idx,
                        chunk_content=text_chunk,
                    )

                    # Kế thừa toàn bộ metadata của tài liệu gốc và bổ sung thông tin chunk
                    chunk_metadata = dict(doc.metadata)
                    chunk_metadata.update(
                        {
                            "document_id": doc_hash[:16],
                            "document_name": doc_name,
                            "file_name": doc_name,
                            "page": page_num,
                            "page_number": page_num,
                            "page_start": page_num if isinstance(page_num, int) else 1,
                            "page_end": page_num if isinstance(page_num, int) else 1,
                            "chunk_id": chunk_id,
                            "chunk_index": chunk_idx,
                            "total_chunks": total_chunks,
                            "chunk_char_count": len(text_chunk),
                            "chunk_hash": chunk_hash,
                            "parent_doc_hash": doc_hash,
                            "parent_id": doc_hash[:16],
                            "parent_chunk_id": doc_hash[:16],
                            "content_type": "prose",
                        }
                    )

                    chunks.append(
                        Document(
                            page_content=text_chunk,
                            metadata=chunk_metadata,
                        )
                    )

                # Liên kết previous_chunk_id và next_chunk_id trong cùng tài liệu
                start_offset = len(chunks) - total_chunks
                for idx in range(total_chunks):
                    cur_meta = chunks[start_offset + idx].metadata
                    if idx > 0:
                        cur_meta["previous_chunk_id"] = chunks[start_offset + idx - 1].metadata["chunk_id"]
                    if idx < total_chunks - 1:
                        cur_meta["next_chunk_id"] = chunks[start_offset + idx + 1].metadata["chunk_id"]

            logger.info(
                "Chia tách thành công %d tài liệu ban đầu thành %d chunks "
                "(chunk_size=%d, overlap=%d).",
                len(documents),
                len(chunks),
                self.chunk_size,
                self.chunk_overlap,
            )
            return chunks

        except Exception as e:
            logger.exception("Lỗi khi chia tách tài liệu: %s", e)
            raise DocumentSplitError(str(e))

    @staticmethod
    def _is_structured_regulation(documents: List[Document]) -> bool:
        """Nhận diện văn bản có cấu trúc Điều/Chương (tối thiểu 3 Điều)."""
        article_hits = 0
        for doc in documents:
            for line in doc.page_content.splitlines():
                if _ARTICLE_RE.match(line):
                    article_hits += 1
                    if article_hits >= 3:
                        return True
        return False

    def _split_structured_regulations(self, documents: List[Document]) -> List[Document]:
        """
        Ghép các trang cùng nguồn thành luồng liên tục, sau đó tách chuẩn theo từng Chương / Điều.
        Nếu một Điều dài hơn ngưỡng cho phép, chia nhỏ theo Khoản/đoạn nhưng vẫn gắn tiêu đề
        [Chương ... | Điều N. ...] ở đầu mỗi chunk.
        """
        # Gom các trang theo source
        grouped: Dict[str, List[Document]] = {}
        for doc in documents:
            src = str(doc.metadata.get("source") or doc.metadata.get("file_name") or "default")
            grouped.setdefault(src, []).append(doc)

        all_chunks: List[Document] = []
        max_article_chars = max(self.chunk_size, 1600)

        for src, group_docs in grouped.items():
            base_meta = dict(group_docs[0].metadata)
            merged_parts: List[str] = []
            for d in group_docs:
                page_val = d.metadata.get("page")
                if page_val is not None:
                    merged_parts.append(f"<<<PAGE:{page_val}>>>\n{d.page_content.strip()}")
                else:
                    merged_parts.append(d.page_content.strip())

            full_text = "\n".join(p for p in merged_parts if p)
            doc_hash = base_meta.get("file_hash", DocumentHasher.compute_sha256(full_text))

            # Tách thành các block theo Chương và Điều
            sections: List[Dict[str, Any]] = []
            current_chapter = ""
            current_article_num = ""
            current_article_title = ""
            current_lines: List[str] = []
            last_page: Optional[str] = (
                str(base_meta.get("page")) if base_meta.get("page") is not None else None
            )
            current_pages: List[str] = [last_page] if last_page is not None else []

            def flush_section() -> None:
                nonlocal current_pages
                raw_body = "\n".join(current_lines).strip()
                clean_body = _PAGE_MARKER_RE.sub("", raw_body).strip()
                pages_unique = list(dict.fromkeys(p for p in current_pages if p))
                current_pages = [last_page] if last_page is not None else []
                if not clean_body:
                    return

                page_start_val: Optional[int] = None
                page_end_val: Optional[int] = None
                if pages_unique:
                    try:
                        page_start_val = int(pages_unique[0])
                        page_end_val = int(pages_unique[-1])
                    except ValueError:
                        pass

                page_str = (
                    pages_unique[0]
                    if len(pages_unique) == 1
                    else f"{pages_unique[0]}-{pages_unique[-1]}"
                    if pages_unique
                    else base_meta.get("page")
                )
                sections.append({
                    "chapter": current_chapter,
                    "article_number": current_article_num,
                    "article_title": current_article_title,
                    "page": page_str,
                    "page_start": page_start_val,
                    "page_end": page_end_val,
                    "content": clean_body,
                })

            lines = full_text.splitlines()
            i = 0
            while i < len(lines):
                line = lines[i]
                pm = _PAGE_MARKER_RE.search(line)
                if pm:
                    last_page = pm.group(1)
                    current_pages.append(last_page)
                    line = _PAGE_MARKER_RE.sub("", line).strip()
                    if not line:
                        i += 1
                        continue

                chap_match = _CHAPTER_RE.match(line)
                art_match = _ARTICLE_RE.match(line)

                if chap_match:
                    flush_section()
                    current_lines = []
                    current_article_num = ""
                    current_article_title = ""
                    chap_header = chap_match.group(1).strip()
                    # Nếu dòng tiếp theo là tên Chương viết hoa (vd: QUY ĐỊNH CHUNG)
                    if i + 1 < len(lines):
                        next_l = _PAGE_MARKER_RE.sub("", lines[i + 1]).strip()
                        if next_l and not _ARTICLE_RE.match(next_l) and not _CHAPTER_RE.match(next_l) and len(next_l) < 120:
                            chap_header = f"{chap_header} {next_l}".strip()
                            i += 1
                    current_chapter = chap_header
                    i += 1
                    continue

                if art_match:
                    flush_section()
                    current_lines = []
                    current_article_num = art_match.group(2).strip()
                    art_title = art_match.group(1).strip()
                    # Ghép thêm dòng tiếp theo nếu tiêu đề Điều bị ngắt dòng (trước khi vào khoản "1." hoặc đoạn văn)
                    if i + 1 < len(lines):
                        next_l = _PAGE_MARKER_RE.sub("", lines[i + 1]).strip()
                        if (
                            next_l
                            and not re.match(r"^\d+\.\s+", next_l)
                            and not _ARTICLE_RE.match(next_l)
                            and not _CHAPTER_RE.match(next_l)
                            and len(art_title) < 90
                            and len(next_l) < 60
                            and not next_l.endswith((".", ":", ";"))
                        ):
                            art_title = f"{art_title} {next_l}".strip()
                            i += 1
                    current_article_title = art_title
                    current_lines.append(art_title)
                    i += 1
                    continue

                current_lines.append(line)
                i += 1

            flush_section()

            # Tạo các chunks từ sections (chia theo Khoản, không overlap để tránh lặp nội dung)
            raw_chunk_records: List[Tuple[str, Dict[str, Any], int, Dict[str, Any]]] = []
            for sec_idx, sec in enumerate(sections):
                content = sec["content"]
                prefix_parts = []
                if sec["chapter"]:
                    prefix_parts.append(sec["chapter"])
                if sec["article_title"]:
                    prefix_parts.append(sec["article_title"])

                if len(content) <= max_article_chars:
                    header_prefix = f"[{sec['chapter']}]\n" if (sec["chapter"] and sec["article_title"]) else (
                        f"[{' | '.join(prefix_parts)}]\n" if prefix_parts and not content.startswith(sec["article_title"]) else ""
                    )
                    raw_chunk_records.append((f"{header_prefix}{content}".strip(), sec, sec_idx, {}))
                else:
                    sub_items = self._split_article_by_clauses_with_meta(content, max_article_chars)
                    total_sub = len(sub_items)
                    for sub_idx, item in enumerate(sub_items, 1):
                        sub_header = f"[{' | '.join(prefix_parts)} (Phần {sub_idx}/{total_sub})]\n\n" if prefix_parts else ""
                        raw_chunk_records.append((f"{sub_header}{item['text'].strip()}".strip(), sec, sec_idx, item))

            total_chunks = len(raw_chunk_records)
            doc_chunks: List[Document] = []
            clause_num_re = re.compile(r"^\s*(\d+)\.\s+", re.MULTILINE)
            point_num_re = re.compile(r"^\s*([a-zđ])\)\s+", re.MULTILINE | re.IGNORECASE)
            from pathlib import Path
            for chunk_idx, (text_chunk, sec, sec_idx, clause_info) in enumerate(raw_chunk_records):
                chunk_hash = DocumentHasher.compute_sha256(text_chunk)
                chunk_id = DocumentHasher.generate_chunk_id(
                    doc_hash=doc_hash,
                    chunk_index=chunk_idx,
                    chunk_content=text_chunk,
                )
                section_label = " | ".join(
                    p for p in [sec.get("chapter"), sec.get("article_title")] if p
                )
                parent_id = (
                    f"{doc_hash[:12]}_dieu_{sec['article_number']}_{sec_idx}"
                    if sec.get("article_number")
                    else f"{doc_hash[:12]}_sec_{sec_idx}"
                )
                clauses_found = clause_info.get("clauses_list") or list(dict.fromkeys(clause_num_re.findall(text_chunk)))
                points_found = list(dict.fromkeys(point_num_re.findall(text_chunk)))

                chunk_metadata = dict(base_meta)
                doc_name = str(
                    chunk_metadata.get("file_name")
                    or chunk_metadata.get("document_name")
                    or (Path(str(chunk_metadata["source"])).name if chunk_metadata.get("source") else "unknown")
                )
                chunk_metadata.update({
                    "document_id": doc_hash[:16],
                    "document_name": doc_name,
                    "file_name": doc_name,
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_idx,
                    "total_chunks": total_chunks,
                    "chunk_char_count": len(text_chunk),
                    "chunk_hash": chunk_hash,
                    "parent_doc_hash": doc_hash,
                    "parent_id": parent_id,
                    "parent_chunk_id": parent_id,
                    "content_type": "regulation",
                })
                if clauses_found:
                    chunk_metadata["clauses"] = ",".join(clauses_found)
                    chunk_metadata["clause_number"] = clauses_found[0] if len(clauses_found) == 1 else f"{clauses_found[0]}-{clauses_found[-1]}"
                    if len(clauses_found) == 1:
                        chunk_metadata["clause_id"] = f"{parent_id}_khoan_{clauses_found[0]}"
                if clause_info.get("clause_part_index") is not None:
                    chunk_metadata["clause_part_index"] = int(clause_info["clause_part_index"])
                    chunk_metadata["clause_total_parts"] = int(clause_info.get("clause_total_parts", 1))
                    chunk_metadata["is_clause_continuation"] = bool(clause_info.get("is_clause_continuation", False))
                if points_found:
                    chunk_metadata["point_number"] = ",".join(points_found)
                if section_label:
                    chunk_metadata["section"] = section_label
                    chunk_metadata["heading"] = sec.get("article_title") or sec.get("chapter") or section_label
                if sec.get("page") is not None:
                    chunk_metadata["page"] = sec["page"]
                    chunk_metadata["page_number"] = sec["page"]
                if sec.get("page_start") is not None:
                    chunk_metadata["page_start"] = sec["page_start"]
                if sec.get("page_end") is not None:
                    chunk_metadata["page_end"] = sec["page_end"]
                if sec.get("chapter"):
                    chunk_metadata["chapter"] = sec["chapter"]
                if sec.get("article_number"):
                    chunk_metadata["article_number"] = sec["article_number"]
                if sec.get("article_title"):
                    chunk_metadata["article_title"] = sec["article_title"]

                doc_chunks.append(Document(page_content=text_chunk, metadata=chunk_metadata))

            for idx, ch_doc in enumerate(doc_chunks):
                if idx > 0:
                    ch_doc.metadata["previous_chunk_id"] = doc_chunks[idx - 1].metadata["chunk_id"]
                if idx < len(doc_chunks) - 1:
                    ch_doc.metadata["next_chunk_id"] = doc_chunks[idx + 1].metadata["chunk_id"]

            all_chunks.extend(doc_chunks)

        return all_chunks

    def _split_article_by_clauses(self, content: str, max_chars: int) -> List[str]:
        """Giữ tương thích: trả về danh sách chuỗi đã tách theo Khoản."""
        return [item["text"] for item in self._split_article_by_clauses_with_meta(content, max_chars)]

    def _split_article_by_clauses_with_meta(self, content: str, max_chars: int) -> List[Dict[str, Any]]:
        """
        Chia một Điều dài thành các phần theo ranh giới Khoản (1., 2., 3., ...)
        với 0 overlap và truyền đầy đủ metadata của khoản cha xuống từng chunk con
        (kể cả các chunk tiếp nối không có nhãn '2.' ở đầu).
        """
        clause_start_re = re.compile(r"^\s*(\d+)\.\s+")
        blocks: List[Tuple[Optional[str], str]] = []
        current_lines: List[str] = []
        current_clause_num: Optional[str] = None

        for line in content.splitlines():
            m = clause_start_re.match(line)
            if m and current_lines:
                blocks.append((current_clause_num, "\n".join(current_lines).strip()))
                current_lines = [line]
                current_clause_num = m.group(1)
            else:
                if m and current_clause_num is None:
                    current_clause_num = m.group(1)
                current_lines.append(line)
        if current_lines:
            blocks.append((current_clause_num, "\n".join(current_lines).strip()))

        results: List[Dict[str, Any]] = []
        buf_texts: List[str] = []
        buf_nums: List[str] = []
        buf_len = 0

        def _flush_buf() -> None:
            if not buf_texts:
                return
            joined = "\n".join(buf_texts).strip()
            if joined:
                results.append({
                    "text": joined,
                    "clauses_list": list(dict.fromkeys(buf_nums)),
                    "clause_part_index": 1 if len(dict.fromkeys(buf_nums)) == 1 else None,
                    "clause_total_parts": 1 if len(dict.fromkeys(buf_nums)) == 1 else None,
                    "is_clause_continuation": False,
                })

        for c_num, blk in blocks:
            if not blk:
                continue
            if len(blk) > max_chars:
                _flush_buf()
                buf_texts = []
                buf_nums = []
                buf_len = 0

                sub_parts = [s.strip() for s in self._no_overlap_splitter.split_text(blk) if s.strip()]
                total_parts = len(sub_parts)
                for p_idx, sp in enumerate(sub_parts, 1):
                    results.append({
                        "text": sp,
                        "clauses_list": [c_num] if c_num else [],
                        "clause_part_index": p_idx if c_num else None,
                        "clause_total_parts": total_parts if c_num else None,
                        "is_clause_continuation": bool(c_num and p_idx > 1),
                    })
                continue

            added_len = len(blk) + (1 if buf_texts else 0)
            if buf_texts and buf_len + added_len > max_chars:
                _flush_buf()
                buf_texts = [blk]
                buf_nums = [c_num] if c_num else []
                buf_len = len(blk)
            else:
                buf_texts.append(blk)
                if c_num:
                    buf_nums.append(c_num)
                buf_len += added_len

        _flush_buf()
        return results

    @staticmethod
    def _has_structured_headings_or_tables(documents: List[Document]) -> bool:
        """Nhận diện tài liệu có tiêu đề phân cấp (Markdown #, Mục I/II) hoặc bảng Markdown."""
        heading_hits = 0
        table_hits = 0
        for doc in documents:
            for line in doc.page_content.splitlines():
                if _HEADING_RE.match(line):
                    heading_hits += 1
                elif _TABLE_ROW_RE.match(line):
                    table_hits += 1
                if heading_hits >= 2 or table_hits >= 3:
                    return True
        return False

    def _split_by_headings_and_tables(self, documents: List[Document]) -> List[Document]:
        """
        Chia tách tài liệu doanh nghiệp theo Heading / Mục và bảo toàn cấu trúc Bảng (Markdown Table).
        - Không tách rời tiêu đề khỏi nội dung; gắn nhãn `[Mục: <heading>]` cho các chunk con.
        - Nếu bảng dài phải chia làm nhiều chunk, lặp lại dòng tiêu đề bảng ở mỗi chunk.
        """
        from pathlib import Path
        grouped: Dict[str, List[Document]] = {}
        for doc in documents:
            src = str(doc.metadata.get("source") or doc.metadata.get("file_name") or "default")
            grouped.setdefault(src, []).append(doc)

        all_chunks: List[Document] = []

        for src, group_docs in grouped.items():
            base_meta = dict(group_docs[0].metadata)
            doc_name = str(
                base_meta.get("file_name")
                or base_meta.get("document_name")
                or (Path(str(base_meta["source"])).name if base_meta.get("source") else "unknown")
            )
            merged_parts: List[str] = []
            for d in group_docs:
                page_val = d.metadata.get("page")
                if page_val is not None:
                    merged_parts.append(f"<<<PAGE:{page_val}>>>\n{d.page_content.strip()}")
                else:
                    merged_parts.append(d.page_content.strip())

            full_text = "\n".join(p for p in merged_parts if p)
            doc_hash = base_meta.get("file_hash", DocumentHasher.compute_sha256(full_text))

            sections: List[Dict[str, Any]] = []
            current_heading = ""
            current_lines: List[str] = []
            last_page: Optional[str] = str(base_meta.get("page")) if base_meta.get("page") is not None else "1"
            current_pages: List[str] = [last_page] if last_page else []

            def flush_heading_sec() -> None:
                nonlocal current_pages
                raw_body = "\n".join(current_lines).strip()
                clean_body = _PAGE_MARKER_RE.sub("", raw_body).strip()
                pages_unique = list(dict.fromkeys(p for p in current_pages if p))
                current_pages = [last_page] if last_page else []
                if not clean_body:
                    return
                page_start = int(pages_unique[0]) if pages_unique and pages_unique[0].isdigit() else 1
                page_end = int(pages_unique[-1]) if pages_unique and pages_unique[-1].isdigit() else page_start
                page_str = pages_unique[0] if len(pages_unique) == 1 else (f"{pages_unique[0]}-{pages_unique[-1]}" if pages_unique else "1")
                has_table = any(_TABLE_ROW_RE.match(l) for l in clean_body.splitlines())
                sections.append({
                    "heading": current_heading,
                    "page": page_str,
                    "page_start": page_start,
                    "page_end": page_end,
                    "content": clean_body,
                    "content_type": "table" if has_table else "structured_section",
                })

            for raw_line in full_text.splitlines():
                line = raw_line
                pm = _PAGE_MARKER_RE.search(line)
                if pm:
                    last_page = pm.group(1)
                    current_pages.append(last_page)
                    line = _PAGE_MARKER_RE.sub("", line).strip()
                    if not line:
                        continue
                if _HEADING_RE.match(line):
                    flush_heading_sec()
                    current_lines = [line.strip()]
                    current_heading = line.strip().lstrip("#").strip()
                else:
                    current_lines.append(line)
            flush_heading_sec()

            raw_records: List[Tuple[str, Dict[str, Any], int]] = []
            for sec_idx, sec in enumerate(sections):
                body = sec["content"]
                heading = sec["heading"]
                if len(body) <= self.chunk_size:
                    raw_records.append((body, sec, sec_idx))
                else:
                    sub_pieces = self._split_section_preserving_tables(body, self.chunk_size)
                    for p_idx, piece in enumerate(sub_pieces, 1):
                        prefix = f"[Mục: {heading} (Phần {p_idx}/{len(sub_pieces)})]\n" if heading and not piece.startswith(heading) else ""
                        raw_records.append((f"{prefix}{piece}".strip(), sec, sec_idx))

            total_chunks = len(raw_records)
            doc_chunks: List[Document] = []
            for chunk_idx, (text_chunk, sec, sec_idx) in enumerate(raw_records):
                chunk_hash = DocumentHasher.compute_sha256(text_chunk)
                chunk_id = DocumentHasher.generate_chunk_id(doc_hash=doc_hash, chunk_index=chunk_idx, chunk_content=text_chunk)
                parent_id = f"{doc_hash[:12]}_sec_{sec_idx}"
                meta = dict(base_meta)
                meta.update({
                    "document_id": doc_hash[:16],
                    "document_name": doc_name,
                    "file_name": doc_name,
                    "page": sec["page"],
                    "page_number": sec["page"],
                    "page_start": sec["page_start"],
                    "page_end": sec["page_end"],
                    "heading": sec["heading"],
                    "section": sec["heading"],
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_idx,
                    "total_chunks": total_chunks,
                    "chunk_char_count": len(text_chunk),
                    "chunk_hash": chunk_hash,
                    "parent_doc_hash": doc_hash,
                    "parent_id": parent_id,
                    "parent_chunk_id": parent_id,
                    "content_type": sec["content_type"],
                })
                doc_chunks.append(Document(page_content=text_chunk, metadata=meta))

            for idx, ch_doc in enumerate(doc_chunks):
                if idx > 0:
                    ch_doc.metadata["previous_chunk_id"] = doc_chunks[idx - 1].metadata["chunk_id"]
                if idx < len(doc_chunks) - 1:
                    ch_doc.metadata["next_chunk_id"] = doc_chunks[idx + 1].metadata["chunk_id"]

            all_chunks.extend(doc_chunks)

        return all_chunks

    def _split_section_preserving_tables(self, text: str, max_chars: int) -> List[str]:
        """Chia đoạn văn dài thành các phần <= max_chars, giữ nguyên dòng tiêu đề bảng nếu cắt bảng."""
        lines = text.splitlines()
        pieces: List[str] = []
        buf: List[str] = []
        buf_len = 0
        table_header: List[str] = []
        in_table = False

        for line in lines:
            is_tbl = bool(_TABLE_ROW_RE.match(line))
            if is_tbl:
                if not in_table:
                    in_table = True
                    table_header = [line]
                elif len(table_header) == 1 and "---" in line:
                    table_header.append(line)
            else:
                in_table = False
                table_header = []

            line_len = len(line) + (1 if buf else 0)
            if buf and buf_len + line_len > max_chars:
                pieces.append("\n".join(buf).strip())
                if is_tbl and table_header:
                    buf = list(table_header) + [line]
                    buf_len = sum(len(x) for x in buf) + len(buf) - 1
                else:
                    buf = [line]
                    buf_len = len(line)
            else:
                buf.append(line)
                buf_len += line_len

        if buf:
            pieces.append("\n".join(buf).strip())

        final_pieces: List[str] = []
        for p in pieces:
            if len(p) <= max_chars:
                final_pieces.append(p)
            else:
                final_pieces.extend(self._no_overlap_splitter.split_text(p))
        return [fp for fp in final_pieces if fp.strip()]
