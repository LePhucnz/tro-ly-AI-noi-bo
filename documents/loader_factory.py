"""
documents/loader_factory.py
Loader Factory tự động nhận diện định dạng tệp và khởi tạo Document Loader tương ứng.
Hỗ trợ đầy đủ các định dạng: .pdf, .docx, .txt, .csv, .md.
Chuẩn hóa dữ liệu đầu ra thành danh sách LangChain Document kèm Metadata chi tiết.
"""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

from core.exceptions import DocumentLoadError, UnsupportedFileTypeError
from documents.hasher import DocumentHasher

logger = logging.getLogger("document_loader_factory")

# Khởi tạo hoặc tương thích với LangChain Document
try:
    from langchain_core.documents import Document
except ImportError:
    try:
        from langchain.docstore.document import Document  # type: ignore
    except ImportError:
        class Document:  # type: ignore
            """Fallback tương thích 100% với LangChain Document."""
            def __init__(self, page_content: str, metadata: Optional[Dict[str, Any]] = None):
                self.page_content = page_content
                self.metadata = metadata or {}

            def __repr__(self) -> str:
                return f"Document(page_content={self.page_content[:30]!r}..., metadata={self.metadata})"


class BaseFileParser:
    """Interface cơ sở cho các parser đọc tệp tin."""
    def parse(self, file_path: Path) -> List[Document]:
        raise NotImplementedError


class TextFileParser(BaseFileParser):
    """Parser xử lý tệp văn bản thuần (.txt)."""

    def parse(self, file_path: Path) -> List[Document]:
        encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252", "cp1258"]
        content = None
        for enc in encodings:
            try:
                with open(file_path, "r", encoding=enc) as f:
                    content = f.read()
                break
            except (UnicodeDecodeError, LookupError):
                continue

        if content is None:
            raise DocumentLoadError(
                str(file_path),
                "Không thể giải mã tệp văn bản với các bảng mã UTF-8/CP1258.",
            )

        return [
            Document(
                page_content=content,
                metadata={"source": str(file_path), "file_name": file_path.name},
            )
        ]


class MarkdownFileParser(BaseFileParser):
    """Parser xử lý tệp Markdown (.md)."""

    def parse(self, file_path: Path) -> List[Document]:
        text_parser = TextFileParser()
        docs = text_parser.parse(file_path)
        for doc in docs:
            doc.metadata["format"] = "markdown"
        return docs


class CSVFileParser(BaseFileParser):
    """Parser xử lý tệp dữ liệu bảng (.csv)."""

    def parse(self, file_path: Path) -> List[Document]:
        encodings = ["utf-8", "utf-8-sig", "cp1258", "latin-1"]
        content = None
        used_enc = "utf-8"
        for enc in encodings:
            try:
                with open(file_path, "r", encoding=enc) as f:
                    content = f.read()
                used_enc = enc
                break
            except UnicodeDecodeError:
                continue

        if content is None:
            raise DocumentLoadError(str(file_path), "Không thể đọc nội dung tệp CSV.")

        docs: List[Document] = []
        reader = csv.DictReader(io.StringIO(content))
        for row_idx, row in enumerate(reader, start=1):
            row_text = ", ".join(f"{k}: {v}" for k, v in row.items() if v is not None)
            if row_text.strip():
                docs.append(
                    Document(
                        page_content=row_text,
                        metadata={
                            "source": str(file_path),
                            "file_name": file_path.name,
                            "row": row_idx,
                            "page": row_idx,
                        },
                    )
                )

        if not docs:
            docs.append(
                Document(
                    page_content=content,
                    metadata={"source": str(file_path), "file_name": file_path.name, "page": 1},
                )
            )

        return docs


class PDFFileParser(BaseFileParser):
    """Parser xử lý tệp tài liệu PDF (.pdf) giữ nguyên thứ tự trang và cảnh báo trang nghi ngờ lỗi OCR."""

    @staticmethod
    def _assess_text_quality(text: str) -> str:
        if not text or not text.strip():
            return "empty"
        printable_ratio = sum(1 for c in text if c.isprintable() or c in "\n\r\t") / max(len(text), 1)
        alnum_ratio = sum(1 for c in text if c.isalnum()) / max(len(text), 1)
        if printable_ratio < 0.85 or alnum_ratio < 0.20:
            return "low_ocr_quality"
        return "good"

    def parse(self, file_path: Path) -> List[Document]:
        # Thử sử dụng LangChain PyPDFLoader
        try:
            from langchain_community.document_loaders import PyPDFLoader
            loader = PyPDFLoader(str(file_path))
            raw_docs = loader.load()
            docs: List[Document] = []
            for idx, doc in enumerate(raw_docs, start=1):
                text = (doc.page_content or "").strip()
                if not text:
                    continue
                if "page" in doc.metadata and isinstance(doc.metadata["page"], int):
                    page_num = doc.metadata["page"] + 1
                else:
                    page_num = idx
                doc.metadata["page"] = page_num
                doc.metadata["page_number"] = page_num
                doc.metadata.setdefault("file_name", file_path.name)
                doc.metadata.setdefault("document_name", file_path.name)
                doc.metadata["ocr_quality"] = self._assess_text_quality(text)
                docs.append(doc)
            if docs:
                return docs
        except ImportError:
            pass
        except Exception as e:
            logger.warning("PyPDFLoader thất bại: %s, chuyển sang pypdf native", e)

        # Fallback sang thư viện pypdf trực tiếp
        try:
            import pypdf
            reader = pypdf.PdfReader(str(file_path))
            docs = []
            for i, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": str(file_path),
                                "file_name": file_path.name,
                                "document_name": file_path.name,
                                "page": i,
                                "page_number": i,
                                "ocr_quality": self._assess_text_quality(text),
                            },
                        )
                    )
            if docs:
                return docs
        except ImportError:
            pass
        except Exception as e:
            raise DocumentLoadError(str(file_path), f"Lỗi đọc nội dung PDF: {e}")

        # Fallback đọc binary / plain nếu chưa cài pypdf
        raise DocumentLoadError(
            str(file_path),
            "Vui lòng cài đặt thư viện 'pypdf' hoặc 'langchain-community' để đọc định dạng .pdf.",
        )


class DocxFileParser(BaseFileParser):
    """
    Parser xử lý tệp Microsoft Word (.docx):
    - Duyệt tuần tự đúng thứ tự xuất hiện của Paragraphs (kèm Heading level) và Tables trong body XML.
    - Bảo toàn cấu trúc bảng dưới dạng Markdown Table (`| col1 | col2 |`).
    """

    def parse(self, file_path: Path) -> List[Document]:
        # Ưu tiên python-docx để bảo toàn đúng thứ tự Heading, Paragraph và Table
        try:
            import docx
            from docx.oxml.table import CT_Tbl
            from docx.oxml.text.paragraph import CT_P
            from docx.table import Table
            from docx.text.paragraph import Paragraph

            doc = docx.Document(str(file_path))
            blocks: List[str] = []

            for child in doc.element.body.iterchildren():
                if isinstance(child, CT_P):
                    para = Paragraph(child, doc)
                    text = para.text.strip()
                    if not text:
                        continue
                    style_name = (para.style.name if para.style and para.style.name else "").lower()
                    if "heading 1" in style_name or "title" in style_name:
                        blocks.append(f"# {text}")
                    elif "heading 2" in style_name:
                        blocks.append(f"## {text}")
                    elif "heading 3" in style_name:
                        blocks.append(f"### {text}")
                    elif "list" in style_name and not text.startswith(("-", "•", "*")):
                        blocks.append(f"- {text}")
                    else:
                        blocks.append(text)
                elif isinstance(child, CT_Tbl):
                    table = Table(child, doc)
                    table_rows: List[str] = []
                    for r_idx, row in enumerate(table.rows):
                        cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                        if any(cells):
                            table_rows.append("| " + " | ".join(cells) + " |")
                            if r_idx == 0 and len(cells) > 0:
                                table_rows.append("| " + " | ".join(["---"] * len(cells)) + " |")
                    if table_rows:
                        blocks.append("\n".join(table_rows))

            if not blocks:
                # Fallback nếu iterchildren không khớp
                for p in doc.paragraphs:
                    if p.text.strip():
                        blocks.append(p.text.strip())
                for table in doc.tables:
                    for row in table.rows:
                        row_text = " | ".join(cell.text.strip() for cell in row.cells)
                        if row_text.strip():
                            blocks.append(f"| {row_text} |")

            content = "\n\n".join(blocks)
            return [
                Document(
                    page_content=content,
                    metadata={
                        "source": str(file_path),
                        "file_name": file_path.name,
                        "document_name": file_path.name,
                        "page": 1,
                        "page_number": 1,
                    },
                )
            ]
        except ImportError:
            pass
        except Exception as e:
            logger.warning("python-docx parse thất bại (%s), thử Docx2txtLoader / XML fallback", e)

        # Thử sử dụng LangChain Docx2txtLoader
        try:
            from langchain_community.document_loaders import Docx2txtLoader
            loader = Docx2txtLoader(str(file_path))
            docs = loader.load()
            for d in docs:
                d.metadata.setdefault("source", str(file_path))
                d.metadata.setdefault("file_name", file_path.name)
                d.metadata.setdefault("document_name", file_path.name)
                d.metadata.setdefault("page", 1)
                d.metadata.setdefault("page_number", 1)
            return docs
        except ImportError:
            pass
        except Exception as e:
            logger.warning("Docx2txtLoader thất bại: %s, chuyển sang XML fallback", e)

        # Fallback giải nén file XML bên trong docx (docx thực chất là file zip)
        try:
            import xml.etree.ElementTree as ET
            import zipfile
            with zipfile.ZipFile(str(file_path)) as zf:
                xml_content = zf.read("word/document.xml")
            tree = ET.fromstring(xml_content)
            texts = [node.text for node in tree.iter() if node.text and node.text.strip()]
            content = "\n".join(texts)
            return [
                Document(
                    page_content=content,
                    metadata={
                        "source": str(file_path),
                        "file_name": file_path.name,
                        "document_name": file_path.name,
                        "page": 1,
                        "page_number": 1,
                    },
                )
            ]
        except Exception as e:
            raise DocumentLoadError(
                str(file_path),
                f"Không thể đọc tệp docx. Vui lòng cài đặt thư viện 'python-docx' hoặc 'docx2txt': {e}",
            )


class DocumentLoaderFactory:
    """
    Factory tự động nhận diện và đọc nội dung tài liệu dựa trên phần mở rộng tệp.
    Hỗ trợ: .pdf, .docx, .txt, .csv, .md.
    """

    SUPPORTED_EXTENSIONS = {
        ".pdf": PDFFileParser,
        ".docx": DocxFileParser,
        ".txt": TextFileParser,
        ".csv": CSVFileParser,
        ".md": MarkdownFileParser,
    }

    @classmethod
    def get_supported_extensions(cls) -> list[str]:
        """Trả về danh sách phần mở rộng tệp được hệ thống hỗ trợ."""
        return list(cls.SUPPORTED_EXTENSIONS.keys())

    @classmethod
    def is_supported(cls, file_path: Union[str, Path]) -> bool:
        """Kiểm tra tệp có nằm trong danh sách hỗ trợ không."""
        suffix = Path(file_path).suffix.lower()
        return suffix in cls.SUPPORTED_EXTENSIONS

    @classmethod
    def load_document(cls, file_path: Union[str, Path]) -> List[Document]:
        """
        Nhận diện phần mở rộng, chọn Parser phù hợp và bóc tách nội dung tài liệu.
        Tự động bổ sung Metadata: source, file_name, file_type, file_size_bytes, file_hash.
        """
        path = Path(file_path)
        if not path.exists():
            raise DocumentLoadError(str(path), f"Tệp tin không tồn tại tại đường dẫn: {path}")

        if not path.is_file():
            raise DocumentLoadError(str(path), f"Đường dẫn không phải là một tệp hợp lệ: {path}")

        ext = path.suffix.lower()
        parser_cls = cls.SUPPORTED_EXTENSIONS.get(ext)
        if not parser_cls:
            raise UnsupportedFileTypeError(
                file_extension=ext,
                supported_types=cls.get_supported_extensions(),
            )

        try:
            # 1. Tính mã băm SHA-256 của tệp gốc
            file_hash = DocumentHasher.compute_file_sha256(path)
            file_size = path.stat().st_size

            # 2. Phân tích nội dung tệp
            parser = parser_cls()
            docs = parser.parse(path)

            if not docs:
                raise DocumentLoadError(str(path), "Tài liệu rỗng, không chứa nội dung văn bản.")

            # 3. Chuẩn hóa Metadata phong phú cho từng Document
            for idx, doc in enumerate(docs, start=1):
                doc.metadata.setdefault("source", str(path))
                doc.metadata["file_name"] = path.name
                doc.metadata["file_type"] = ext.lstrip(".")
                doc.metadata["file_size_bytes"] = file_size
                doc.metadata["file_hash"] = file_hash
                if "page" not in doc.metadata:
                    doc.metadata["page"] = idx

            return docs

        except (UnsupportedFileTypeError, DocumentLoadError):
            raise
        except Exception as e:
            logger.exception("Lỗi bất ngờ khi đọc tài liệu %s: %s", path, e)
            raise DocumentLoadError(str(path), str(e))
