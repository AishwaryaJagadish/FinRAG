from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import warnings

from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from finrag.config import CHUNK_OVERLAP_CHARS, CHUNK_TARGET_CHARS

ITEM_RE = re.compile(
    r"^\s*item\s+(\d+[a-z]?)\s*[\.:\-\u2014]?\s*(.*)$",
    re.IGNORECASE,
)
PAGE_FOOTER_RE = re.compile(
    r"(?:form\s+10-[kq].{0,40}?|page\s+)(\d{1,3})\s*$",
    re.IGNORECASE,
)
PAGE_ONLY_RE = re.compile(r"^\s*(\d{1,3})\s*$")
FOOTNOTE_RE = re.compile(r"^\s*(?:\(?\d+\)|\*|note\s+\d+)\s+", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"[ \t\xa0]+")
MULTI_NL_RE = re.compile(r"\n{3,}")

SECTION_TITLES = {
    "1": "Item 1. Business",
    "1A": "Item 1A. Risk Factors",
    "1B": "Item 1B. Unresolved Staff Comments",
    "2": "Item 2. Properties",
    "3": "Item 3. Legal Proceedings",
    "4": "Item 4. Mine Safety Disclosures",
    "5": "Item 5. Market for Registrant's Common Equity",
    "6": "Item 6. Selected Financial Data",
    "7": "Item 7. Management's Discussion and Analysis",
    "7A": "Item 7A. Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Item 8. Financial Statements and Supplementary Data",
    "9": "Item 9. Changes in and Disagreements with Accountants",
    "9A": "Item 9A. Controls and Procedures",
}


@dataclass
class Block:
    kind: str
    text: str
    page: int | None
    section: str


@dataclass
class Chunk:
    id: str
    ticker: str
    company: str
    form: str
    filing_date: str
    report_date: str
    fiscal_year: int | None
    accession: str
    section: str
    page: int | None
    chunk_type: str
    text: str
    source_url: str

    def to_dict(self) -> dict:
        return asdict(self)


def _clean_text(text: str) -> str:
    text = WHITESPACE_RE.sub(" ", text.replace("\r", "\n"))
    text = MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def _visible_text(node: Tag | NavigableString) -> str:
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""
    if node.name in {"script", "style", "noscript"}:
        return ""
    style = _style_text(node).lower()
    if "display:none" in style.replace(" ", "") or _has_hidden(node):
        return ""
    parts = [_visible_text(child) for child in node.children]
    if node.name in {"br", "p", "div", "tr", "h1", "h2", "h3", "h4", "li"}:
        return "\n".join(part for part in parts if part) + "\n"
    if node.name in {"td", "th"}:
        return " ".join(part.strip() for part in parts if part.strip())
    return "".join(parts)


def _table_to_markdown(table: Tag) -> str:
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = []
        for cell in tr.find_all(["th", "td"]):
            value = _clean_text(_visible_text(cell)).replace("\n", " ")
            cells.append(value)
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    compacted = [_compact_row(row) for row in rows]
    compacted = [row for row in compacted if any(row)]
    if not compacted:
        return ""
    width = max(len(row) for row in compacted)
    normalized = [row + [""] * (width - len(row)) for row in compacted]
    header = normalized[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    caption = table.find("caption")
    prefix = _clean_text(_visible_text(caption)) + "\n" if caption else ""
    return prefix + "\n".join(lines)


def _compact_row(row: list[str]) -> list[str]:
    compacted: list[str] = []
    for cell in row:
        value = cell.strip()
        if not value or value in {"$", "—", "-"}:
            continue
        if value == "%" and compacted:
            compacted[-1] = compacted[-1] + "%"
            continue
        compacted.append(value)
    return compacted


def _maybe_page(text: str, current: int | None) -> int | None:
    stripped = text.strip()
    footer = PAGE_FOOTER_RE.search(stripped)
    if footer:
        return int(footer.group(1))
    only = PAGE_ONLY_RE.match(stripped)
    if only:
        value = int(only.group(1))
        if 1 <= value <= 250:
            return value
    return current


def _maybe_section(text: str, current: str) -> str:
    first_line = text.strip().split("\n", 1)[0]
    match = ITEM_RE.match(first_line)
    if not match:
        return current
    item = match.group(1).upper()
    title = match.group(2).strip(" .:-")
    if item in SECTION_TITLES:
        return SECTION_TITLES[item]
    if title:
        return f"Item {item}. {title}"
    return f"Item {item}"


def _style_text(node: Tag) -> str:
    attrs = getattr(node, "attrs", None) or {}
    return str(attrs.get("style") or "")


def _has_hidden(node: Tag) -> bool:
    attrs = getattr(node, "attrs", None) or {}
    return "hidden" in attrs


def html_to_blocks(html: str) -> list[Block]:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    for tag in soup.find_all(style=True):
        if not isinstance(tag, Tag) or tag.attrs is None:
            continue
        style = _style_text(tag).lower().replace(" ", "")
        if "display:none" in style:
            tag.decompose()

    root = soup.body or soup
    blocks: list[Block] = []
    page: int | None = None
    section = "Cover / Front Matter"
    seen_tables: set[int] = set()

    def emit_text(raw: str) -> None:
        nonlocal page, section
        text = _clean_text(raw)
        if not text:
            return
        page = _maybe_page(text, page)
        section = _maybe_section(text, section)
        if PAGE_ONLY_RE.match(text) or PAGE_FOOTER_RE.search(text):
            return
        blocks.append(Block(kind="text", text=text, page=page, section=section))

    def walk(node: Tag) -> None:
        nonlocal page, section
        for child in node.children:
            if isinstance(child, NavigableString):
                emit_text(str(child))
                continue
            if not isinstance(child, Tag):
                continue
            if child.name in {"script", "style", "noscript"}:
                continue
            if child.name == "table":
                ident = id(child)
                if ident in seen_tables:
                    continue
                seen_tables.add(ident)
                markdown = _table_to_markdown(child)
                if markdown:
                    blocks.append(Block(kind="table", text=markdown, page=page, section=section))
                continue
            if child.find("table"):
                walk(child)
            else:
                emit_text(_visible_text(child))

    walk(root)
    blocks = _merge_text_blocks(blocks)
    soup.decompose()
    return blocks


def _merge_text_blocks(blocks: list[Block]) -> list[Block]:
    merged: list[Block] = []
    for block in blocks:
        if (
            merged
            and block.kind == "text"
            and merged[-1].kind == "text"
            and merged[-1].section == block.section
            and merged[-1].page == block.page
            and len(merged[-1].text) + len(block.text) < 600
        ):
            merged[-1].text = merged[-1].text + "\n" + block.text
        else:
            merged.append(block)
    return merged


def _split_text(text: str) -> list[str]:
    if len(text) <= CHUNK_TARGET_CHARS:
        return [text]
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + CHUNK_TARGET_CHARS)
        if end < len(text):
            split_at = text.rfind("\n", start + CHUNK_TARGET_CHARS // 2, end)
            if split_at == -1:
                split_at = text.rfind(". ", start + CHUNK_TARGET_CHARS // 2, end)
            if split_at != -1:
                end = split_at + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP_CHARS, start + 1)
    return [piece for piece in pieces if piece]


def chunk_filing(html: str, meta: dict) -> list[Chunk]:
    blocks = html_to_blocks(html)
    chunks: list[Chunk] = []
    text_buffer: list[str] = []
    buffer_page: int | None = None
    buffer_section = "Cover / Front Matter"

    def flush_text() -> None:
        nonlocal text_buffer, buffer_page, buffer_section
        if not text_buffer:
            return
        joined = "\n\n".join(text_buffer).strip()
        text_buffer = []
        for piece in _split_text(joined):
            chunks.append(_make_chunk(meta, piece, "text", buffer_section, buffer_page, len(chunks)))

    i = 0
    while i < len(blocks):
        block = blocks[i]
        if block.kind == "table":
            flush_text()
            table_text = block.text
            footnotes: list[str] = []
            j = i + 1
            while j < len(blocks) and blocks[j].kind == "text" and FOOTNOTE_RE.match(blocks[j].text):
                footnotes.append(blocks[j].text)
                j += 1
            if footnotes:
                table_text = table_text + "\n\nFootnotes:\n" + "\n".join(footnotes)
            years = _years_from_text(table_text) or _years_from_text(" ".join(text_buffer[-2:] if text_buffer else []))
            if not years and chunks:
                years = _years_from_text(chunks[-1].text)
            if years and not _years_from_text(table_text.split("\n", 1)[0]):
                table_text = "| " + " | ".join([""] + years) + " |\n" + table_text
            chunks.append(
                _make_chunk(meta, table_text, "table", block.section, block.page, len(chunks))
            )
            i = j
            continue
        if text_buffer and (block.section != buffer_section or (block.page and buffer_page and block.page != buffer_page)):
            flush_text()
        if not text_buffer:
            buffer_page = block.page
            buffer_section = block.section
        text_buffer.append(block.text)
        if sum(len(part) for part in text_buffer) >= CHUNK_TARGET_CHARS:
            flush_text()
        i += 1
    flush_text()
    return chunks


def _years_from_text(text: str) -> list[str]:
    years = re.findall(r"20\d{2}", text or "")
    ordered: list[str] = []
    for year in years:
        if year not in ordered:
            ordered.append(year)
    return ordered[:4]


def _make_chunk(
    meta: dict,
    text: str,
    chunk_type: str,
    section: str,
    page: int | None,
    index: int,
) -> Chunk:
    ticker = meta["ticker"]
    form = meta["form"]
    year = meta.get("fiscal_year") or (meta.get("report_date") or "")[:4]
    chunk_id = f"{ticker}-{form}-{year}-{chunk_type}-{index:04d}"
    return Chunk(
        id=chunk_id,
        ticker=ticker,
        company=meta.get("company") or ticker,
        form=form,
        filing_date=meta.get("filing_date") or "",
        report_date=meta.get("report_date") or "",
        fiscal_year=meta.get("fiscal_year"),
        accession=meta.get("accession") or "",
        section=section,
        page=page,
        chunk_type=chunk_type,
        text=text,
        source_url=meta.get("source_url") or "",
    )


def load_filing_meta(path: Path) -> dict:
    meta_path = path.with_suffix(path.suffix + ".json")
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    raise FileNotFoundError(f"Missing metadata for {path}")


def naive_chunks(html: str, meta: dict, size: int = 800) -> list[Chunk]:
    """Fixed-size chunks used as the basic RAG baseline."""
    soup = BeautifulSoup(html, "lxml")
    text = _clean_text(soup.get_text("\n"))
    chunks: list[Chunk] = []
    for index, start in enumerate(range(0, len(text), size)):
        piece = text[start : start + size]
        chunks.append(_make_chunk(meta, piece, "naive", "Unstructured", None, index))
    return chunks
