"""Layout-aware document parser.

Uses PyMuPDF for PDFs (with table detection), python-docx for DOCX,
BeautifulSoup for HTML, and plain-text passthrough for MD/TXT/CSV.
Preserves document structure (headings, tables, lists) as metadata.
"""

import io
import csv
import logging
from pathlib import Path
from typing import List, Optional

from app.models.document import ParsedDocument, ParsedSection

logger = logging.getLogger(__name__)


async def parse_document(file_bytes: bytes, filename: str, file_type: str) -> ParsedDocument:
    """Parse a document into structured sections with metadata."""
    ext = Path(filename).suffix.lower()

    if ext == ".pdf" or file_type == "application/pdf":
        return await _parse_pdf(file_bytes, filename)
    elif ext in (".docx",) or file_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return await _parse_docx(file_bytes, filename)
    elif ext in (".html", ".htm") or file_type == "text/html":
        return _parse_html(file_bytes, filename)
    elif ext == ".csv" or file_type == "text/csv":
        return _parse_csv(file_bytes, filename)
    elif ext == ".md":
        return _parse_markdown(file_bytes, filename)
    else:
        return _parse_plaintext(file_bytes, filename)


async def _parse_pdf(file_bytes: bytes, filename: str) -> ParsedDocument:
    """Layout-aware PDF parsing with PyMuPDF table detection."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        logger.warning("PyMuPDF not installed, falling back to basic text extraction")
        return _parse_plaintext(file_bytes, filename)

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    sections: List[ParsedSection] = []
    full_text_parts: List[str] = []

    for page_num in range(len(doc)):
        page = doc[page_num]

        # --- Extract tables first ---
        try:
            tables = page.find_tables()
            table_rects = []
            for table in tables:
                table_data = table.extract()
                if table_data and len(table_data) > 0:
                    # Format table as markdown
                    md_table = _table_to_markdown(table_data)
                    sections.append(ParsedSection(
                        title=f"Table (Page {page_num + 1})",
                        content=md_table,
                        page_number=page_num + 1,
                        section_type="table",
                    ))
                    full_text_parts.append(md_table)
                    table_rects.append(table.bbox)
        except Exception as e:
            logger.debug(f"Table detection failed on page {page_num + 1}: {e}")
            table_rects = []

        # --- Extract text blocks (excluding table areas) ---
        blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]

        current_heading = None
        current_text_parts: List[str] = []

        for block in blocks:
            if block["type"] != 0:  # Skip image blocks
                continue

            # Check if block overlaps with any table
            block_rect = fitz.Rect(block["bbox"])
            in_table = any(
                block_rect.intersects(fitz.Rect(tr)) for tr in table_rects
            )
            if in_table:
                continue

            for line in block.get("lines", []):
                line_text = ""
                max_font_size = 0
                is_bold = False

                for span in line.get("spans", []):
                    line_text += span.get("text", "")
                    max_font_size = max(max_font_size, span.get("size", 12))
                    if "bold" in span.get("font", "").lower() or (span.get("flags", 0) & 2**4):
                        is_bold = True

                line_text = line_text.strip()
                if not line_text:
                    continue

                # Detect headings by font size (heuristic: >14pt or bold >12pt)
                is_heading = max_font_size > 14 or (is_bold and max_font_size > 12)

                if is_heading:
                    # Flush current section
                    if current_text_parts:
                        content = "\n".join(current_text_parts)
                        sections.append(ParsedSection(
                            title=current_heading,
                            content=content,
                            page_number=page_num + 1,
                            section_type="text",
                        ))
                        full_text_parts.append(content)
                        current_text_parts = []

                    current_heading = line_text
                else:
                    current_text_parts.append(line_text)

        # Flush remaining text
        if current_text_parts:
            content = "\n".join(current_text_parts)
            sections.append(ParsedSection(
                title=current_heading,
                content=content,
                page_number=page_num + 1,
                section_type="text",
            ))
            full_text_parts.append(content)

    page_count = len(doc)
    doc.close()

    return ParsedDocument(
        name=filename,
        file_type="pdf",
        sections=sections,
        raw_text="\n\n".join(full_text_parts),
        page_count=page_count,
        metadata={"parser": "pymupdf", "table_count": sum(1 for s in sections if s.section_type == "table")},
    )


async def _parse_docx(file_bytes: bytes, filename: str) -> ParsedDocument:
    """Parse DOCX preserving headings, lists, and tables."""
    try:
        from docx import Document as DocxDocument
    except ImportError:
        logger.warning("python-docx not installed, falling back to basic text")
        return _parse_plaintext(file_bytes, filename)

    doc = DocxDocument(io.BytesIO(file_bytes))
    sections: List[ParsedSection] = []
    full_text_parts: List[str] = []
    current_heading = None
    current_text_parts: List[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue

        if para.style and para.style.name.startswith("Heading"):
            # Flush current section
            if current_text_parts:
                content = "\n".join(current_text_parts)
                sections.append(ParsedSection(
                    title=current_heading,
                    content=content,
                    section_type="text",
                    level=_heading_level(para.style.name),
                ))
                full_text_parts.append(content)
                current_text_parts = []

            current_heading = text
        elif para.style and "List" in para.style.name:
            current_text_parts.append(f"• {text}")
        else:
            current_text_parts.append(text)

    # Flush remaining
    if current_text_parts:
        content = "\n".join(current_text_parts)
        sections.append(ParsedSection(
            title=current_heading,
            content=content,
            section_type="text",
        ))
        full_text_parts.append(content)

    # Parse tables
    for i, table in enumerate(doc.tables):
        table_data = []
        for row in table.rows:
            table_data.append([cell.text.strip() for cell in row.cells])
        if table_data:
            md_table = _table_to_markdown(table_data)
            sections.append(ParsedSection(
                title=f"Table {i + 1}",
                content=md_table,
                section_type="table",
            ))
            full_text_parts.append(md_table)

    return ParsedDocument(
        name=filename,
        file_type="docx",
        sections=sections,
        raw_text="\n\n".join(full_text_parts),
        metadata={"parser": "python-docx"},
    )


def _parse_html(file_bytes: bytes, filename: str) -> ParsedDocument:
    """Parse HTML preserving semantic structure."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(file_bytes, "html.parser")
    sections: List[ParsedSection] = []
    full_text_parts: List[str] = []

    # Remove script/style tags
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()

    # Process headings and their content
    for element in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "table", "ul", "ol"]):
        tag_name = element.name

        if tag_name.startswith("h"):
            level = int(tag_name[1])
            text = element.get_text(strip=True)
            if text:
                sections.append(ParsedSection(
                    title=text,
                    content="",
                    section_type="heading",
                    level=level,
                ))
        elif tag_name == "table":
            rows = []
            for tr in element.find_all("tr"):
                cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                rows.append(cells)
            if rows:
                md_table = _table_to_markdown(rows)
                sections.append(ParsedSection(
                    content=md_table,
                    section_type="table",
                ))
                full_text_parts.append(md_table)
        elif tag_name in ("ul", "ol"):
            items = [f"• {li.get_text(strip=True)}" for li in element.find_all("li")]
            content = "\n".join(items)
            sections.append(ParsedSection(
                content=content,
                section_type="list",
            ))
            full_text_parts.append(content)
        elif tag_name == "p":
            text = element.get_text(strip=True)
            if text:
                sections.append(ParsedSection(
                    content=text,
                    section_type="text",
                ))
                full_text_parts.append(text)

    return ParsedDocument(
        name=filename,
        file_type="html",
        sections=sections,
        raw_text="\n\n".join(full_text_parts),
        metadata={"parser": "beautifulsoup"},
    )


def _parse_csv(file_bytes: bytes, filename: str) -> ParsedDocument:
    """Parse CSV as a structured table."""
    text = file_bytes.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)

    if not rows:
        return ParsedDocument(name=filename, file_type="csv", raw_text="")

    md_table = _table_to_markdown(rows)
    sections = [ParsedSection(
        title=filename,
        content=md_table,
        section_type="table",
    )]

    return ParsedDocument(
        name=filename,
        file_type="csv",
        sections=sections,
        raw_text=md_table,
        metadata={"parser": "csv", "row_count": len(rows)},
    )


def _parse_markdown(file_bytes: bytes, filename: str) -> ParsedDocument:
    """Parse Markdown preserving heading structure."""
    text = file_bytes.decode("utf-8", errors="replace")
    sections: List[ParsedSection] = []
    current_heading = None
    current_level = 0
    current_lines: List[str] = []

    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#"):
            # Flush current section
            if current_lines:
                content = "\n".join(current_lines)
                sections.append(ParsedSection(
                    title=current_heading,
                    content=content,
                    section_type="text",
                    level=current_level,
                ))

            # Parse heading
            level = len(stripped) - len(stripped.lstrip("#"))
            current_heading = stripped.lstrip("# ").strip()
            current_level = level
            current_lines = []
        else:
            current_lines.append(line)

    # Flush remaining
    if current_lines:
        content = "\n".join(current_lines)
        sections.append(ParsedSection(
            title=current_heading,
            content=content,
            section_type="text",
            level=current_level,
        ))

    return ParsedDocument(
        name=filename,
        file_type="markdown",
        sections=sections,
        raw_text=text,
        metadata={"parser": "markdown"},
    )


def _parse_plaintext(file_bytes: bytes, filename: str) -> ParsedDocument:
    """Fallback plain text parser."""
    text = file_bytes.decode("utf-8", errors="replace")
    sections = [ParsedSection(content=text, section_type="text")]

    return ParsedDocument(
        name=filename,
        file_type="text",
        sections=sections,
        raw_text=text,
        metadata={"parser": "plaintext"},
    )


def _table_to_markdown(rows: List[List[str]]) -> str:
    """Convert a 2D table to markdown format."""
    if not rows:
        return ""

    # Normalize column count
    max_cols = max(len(row) for row in rows)
    normalized = [row + [""] * (max_cols - len(row)) for row in rows]

    lines = []
    # Header
    lines.append("| " + " | ".join(normalized[0]) + " |")
    lines.append("| " + " | ".join(["---"] * max_cols) + " |")
    # Body
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def _heading_level(style_name: str) -> int:
    """Extract heading level from DOCX style name."""
    try:
        return int(style_name.replace("Heading", "").strip())
    except (ValueError, AttributeError):
        return 1
